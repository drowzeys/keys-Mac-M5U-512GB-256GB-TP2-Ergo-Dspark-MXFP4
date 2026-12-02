//! glm_ax two-Mac pair over MCDMA:
//! - Decode (n <= 16): core/pair.metal style 32-bit atomic_uint in-encoder spin-wait (zero encoder breaks, zero GPU yield).
//! - Prefill (n > 16): MTLSharedEvent in-CB hand-off with bf16 half-size payload (zero GPU spin during multi-MB RDMA).
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
const fabric = @import("fabric");
const settings = @import("../flashnext/tp_settings.zig");
const tp = @import("tp.zig");

const PAGE = 16384;
const JOBS = 4096;
const SEAM_FAILED: u64 = 0xFFFF_FFFF_0000_0000;

fn pages(n: usize) usize {
    return (n + PAGE - 1) / PAGE * PAGE;
}

const Layout = struct {
    slot: usize,
    fn flags(_: Layout) usize {
        return 0;
    }
    fn sync(_: Layout) usize {
        return PAGE;
    }
    fn recv(l: Layout, x: u64) usize {
        return 2 * PAGE + @as(usize, @intCast(x % 2)) * l.slot;
    }
    fn send(l: Layout, x: u64) usize {
        return 2 * PAGE + 2 * l.slot + PAGE + @as(usize, @intCast(x % 2)) * (l.slot + PAGE);
    }
    fn window(l: Layout) usize {
        return l.send(1) + l.slot;
    }
};
const FLAG = 0; // u64: last exchange whose peer bytes have landed here (low u32 read by GPU atomic_uint)
const HELLO = 64; // u64: peer is up
const POSTED_U32 = 0; // u32 in sync page
const GAVE_UP_U32 = 16 * 4; // u32 in sync page

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn reached32(a: u32, b: u32) bool {
    return @as(i32, @bitCast(a -% b)) >= 0;
}

threadlocal var raised = false;
pub fn raise() void {
    if (raised) return;
    _ = platform.c.pthread_set_qos_class_self_np(.USER_INTERACTIVE, 0);
    raised = true;
}

const JobKind = enum(u8) { cpu = 0, gpu_event = 1, gpu_spin = 2 };

pub const McdmaPair = struct {
    gpa: std.mem.Allocator,
    rank: u32,
    peer: u32,
    l: Layout,
    ep: *fabric.mcdma.Endpoint,
    rd: fabric.rdma.Rdma,
    win: []u8,
    wbuf: mtl.Buffer,
    posted: mtl.SharedEvent,
    landed: mtl.SharedEvent,
    x: u64 = 0,
    queued: std.atomic.Value(u64) = .init(0),
    bytes_ring: [JOBS]usize = @splat(0),
    kind_ring: [JOBS]JobKind = @splat(.cpu),
    thread: ?std.Thread = null,
    stop: std.atomic.Value(bool) = .init(false),
    failed: std.atomic.Value(bool) = .init(false),
    landed_ns: [2]tp.Samples = .{ .{}, .{} },
    /// Host swaps wait without a limit (behind the server: rank 1 between rank 0's commands, either rank while the
    /// other still runs), sleeping in turns after a spell of spinning.
    patient: bool = false,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, settings_path: []const u8, rank: u32, bytes: usize) !*McdmaPair {
        const l: Layout = .{ .slot = pages(@max(bytes, 64)) };
        const text = try std.Io.Dir.cwd().readFileAlloc(io, settings_path, gpa, .limited(1 << 20));
        const s = try settings.read(gpa, text);
        if (s.rank > 1 or s.links.len != 1) return error.GlmTpTwoRanksOneLink;
        if (s.rank != rank) return error.GlmTpSettingsRank;
        const lib = try gpa.dupeSentinel(u8, s.library, 0);
        _ = setenv("MCDMA_FABRIC_QOS", "1", 1);
        std.log.info("glm_ax: pair rank {d}: connecting to rank {d} over {s} ({s}), a {d:.1} MiB window", .{ s.rank, 1 - s.rank, s.links[0].device, s.links[0].via, @as(f64, @floatFromInt(l.window())) / (1 << 20) });
        const ep = try fabric.mcdma.Endpoint.create(gpa, lib, .{ .rank = s.rank, .ranks = 2, .window_bytes = l.window(), .staging_bytes = 4 << 20, .links = s.links, .timeout_ns = 60 * std.time.ns_per_s, .connect_timeout_ns = 300 * std.time.ns_per_s });
        errdefer ep.deinit();
        const rd = ep.rdma();
        const win = rd.window();
        @memset(win[0 .. 2 * PAGE], 0);
        const posted = try device.sharedEvent();
        errdefer posted.deinit();
        const landed = try device.sharedEvent();
        errdefer landed.deinit();
        const p = try gpa.create(McdmaPair);
        errdefer gpa.destroy(p);
        p.* = .{
            .gpa = gpa,
            .rank = s.rank,
            .peer = 1 - s.rank,
            .l = l,
            .ep = ep,
            .rd = rd,
            .win = win,
            .wbuf = try device.bufferNoCopy(win.ptr, win.len, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked),
            .posted = posted,
            .landed = landed,
        };
        try rd.signal(p.peer, l.flags() + HELLO, 1);
        try p.reach(l.flags() + HELLO, 1);
        p.thread = try std.Thread.spawn(.{}, service, .{p});
        std.log.info("glm_ax: pair rank {d}: connected (hybrid spin/SharedEvent in-CB relay)", .{p.rank});
        return p;
    }

    pub fn gaveUp(p: *const McdmaPair) u32 {
        return @atomicLoad(u32, p.word32(p.l.sync() + GAVE_UP_U32), .acquire);
    }

    pub fn deinit(p: *McdmaPair) void {
        const gu = p.gaveUp();
        if (gu != 0) std.log.err("glm_ax: pair rank {d}: GPU spin gave up {d} time(s)!", .{ p.rank, gu });
        for (&p.landed_ns, [_][]const u8{ "up to 1 MiB", "over 1 MiB" }) |*l, what| if (l.v.items.len > 0) {
            const n = l.v.items.len;
            const q = l.quantiles();
            const tot_ms = l.totalMs();
            const p90 = @as(f64, @floatFromInt(l.v.items[n * 90 / 100])) / 1e3;
            const p95 = @as(f64, @floatFromInt(l.v.items[n * 95 / 100])) / 1e3;
            std.log.info("glm_ax: pair rank {d}: {d} exchanges {s}: total {d:.1} ms (mean {d:.1} us), p50 {d:.1} us, p90 {d:.1} us, p95 {d:.1} us, p99 {d:.1} us", .{ p.rank, n, what, tot_ms, tot_ms * 1e3 / @as(f64, @floatFromInt(n)), q[0], p90, p95, q[1] });
        };
        for (&p.landed_ns) |*l| l.deinit(p.gpa);
        p.rd.flush() catch {};
        p.stop.store(true, .release);
        p.landed.set(SEAM_FAILED);
        if (p.thread) |t| t.join();
        p.posted.deinit();
        p.landed.deinit();
        p.wbuf.deinit();
        p.ep.deinit();
        p.gpa.destroy(p);
    }

    pub fn pair(p: *McdmaPair) tp.Pair {
        const use_gpu = std.c.getenv("GLM_AX_TP_CPU_SYNC") == null;
        return .{ .rank = p.rank, .ctx = p, .swapFn = swapImpl, .abortFn = abortImpl, .gpuBeginFn = if (use_gpu) gpuBeginImpl else null };
    }

    fn abortImpl(ctx: *anyopaque) void {
        const p: *McdmaPair = @ptrCast(@alignCast(ctx));
        p.failed.store(true, .release);
        p.landed.set(SEAM_FAILED);
    }

    fn word64(p: *const McdmaPair, off: usize) *u64 {
        return @ptrCast(@alignCast(p.win.ptr + off));
    }
    fn word32(p: *const McdmaPair, off: usize) *u32 {
        return @ptrCast(@alignCast(p.win.ptr + off));
    }

    fn reach(p: *McdmaPair, off: usize, value: u64) !void {
        raise();
        const t0 = nowNs();
        const limit: u64 = 120 * std.time.ns_per_s;
        var spins: u64 = 0;
        while (@atomicLoad(u64, p.word64(off), .acquire) < value) {
            if (p.failed.load(.acquire)) return error.GlmTpLinkFailed;
            spins += 1;
            if (spins % 65536 == 0) {
                var buf: [256]u8 = undefined;
                if (p.ep.peerStatus(p.peer, &buf)) |why| {
                    std.log.err("glm_ax: pair rank {d}: link down: {s}", .{ p.rank, why });
                    p.failed.store(true, .release);
                    p.landed.set(SEAM_FAILED);
                    return error.GlmTpLinkFailed;
                }
                if (!p.patient and nowNs() - t0 > limit) return error.GlmTpPeerSilent;
            }
            if (p.patient and spins > 4_000_000) {
                const ts: platform.c.timespec = .{ .sec = 0, .nsec = 50_000 };
                _ = platform.c.nanosleep(&ts, null);
            } else std.atomic.spinLoopHint();
        }
    }

    fn gpuBeginImpl(ctx: *anyopaque, bytes: usize, spin: bool) anyerror!tp.GpuSlot {
        const p: *McdmaPair = @ptrCast(@alignCast(ctx));
        if (bytes > p.l.slot) return error.GlmTpExchangeTooLarge;
        if (p.failed.load(.acquire)) return error.GlmTpLinkFailed;
        p.x += 1;
        const x = p.x;
        p.bytes_ring[x % JOBS] = bytes;
        p.kind_ring[x % JOBS] = if (spin) .gpu_spin else .gpu_event;
        p.queued.store(x, .release);
        return .{
            .wbuf = p.wbuf,
            .posted = p.posted,
            .landed = p.landed,
            .sync_off = p.l.sync(),
            .flag_off = p.l.flags() + FLAG,
            .send_off = p.l.send(x),
            .recv_off = p.l.recv(x),
            .x = x,
            .spin = spin,
        };
    }

    fn swapImpl(ctx: *anyopaque, _: u32, send: []const u8, recv: []u8) anyerror!void {
        const p: *McdmaPair = @ptrCast(@alignCast(ctx));
        if (send.len > p.l.slot) return error.GlmTpExchangeTooLarge;
        if (p.failed.load(.acquire)) return error.GlmTpLinkFailed;
        raise();
        p.x += 1;
        const x = p.x;
        @memcpy(p.win[p.l.send(x)..][0..send.len], send);
        p.bytes_ring[x % JOBS] = send.len;
        p.kind_ring[x % JOBS] = .cpu;
        p.queued.store(x, .release);
        try p.reach(p.l.flags() + FLAG, x);
        @memcpy(recv, p.win[p.l.recv(x)..][0..recv.len]);
    }

    fn service(p: *McdmaPair) void {
        raise();
        var next: u64 = 1;
        var idle: u64 = 0;
        while (!p.stop.load(.acquire)) {
            if (p.queued.load(.acquire) < next) {
                idle += 1;
                if (idle > 5_000_000) {
                    const ts: platform.c.timespec = .{ .sec = 0, .nsec = 20_000 };
                    _ = platform.c.nanosleep(&ts, null);
                } else std.atomic.spinLoopHint();
                continue;
            }
            const at = next % JOBS;
            const kind = p.kind_ring[at];
            const ready = switch (kind) {
                .cpu => true,
                .gpu_spin => reached32(@atomicLoad(u32, p.word32(p.l.sync() + POSTED_U32), .acquire), @truncate(next)),
                .gpu_event => p.posted.value() >= next,
            };
            if (!ready) {
                idle += 1;
                if (idle == 20_000_000) {
                    std.log.warn("glm_ax: pair rank {d}: waiting next={d} kind={s} queued={d} sync0={d} flag={d} gaveup={d}", .{
                        p.rank, next, @tagName(kind), p.queued.load(.acquire),
                        @atomicLoad(u32, p.word32(p.l.sync() + POSTED_U32), .acquire),
                        @atomicLoad(u64, p.word64(p.l.flags() + FLAG), .acquire),
                        p.gaveUp(),
                    });
                }
                if (idle > 50_000_000) {
                    const ts: platform.c.timespec = .{ .sec = 0, .nsec = 20_000 };
                    _ = platform.c.nanosleep(&ts, null);
                } else std.atomic.spinLoopHint();
                continue;
            }
            idle = 0;
            const nb = p.bytes_ring[at];
            const t0 = nowNs();
            if (!p.failed.load(.acquire)) {
                p.ep.writeSignalFrom(p.peer, p.l.send(next), p.l.recv(next), nb, p.l.flags() + FLAG, next) catch |err| {
                    std.log.err("glm_ax: pair rank {d}: exchange {d} failed: {s}", .{ p.rank, next, @errorName(err) });
                    p.failed.store(true, .release);
                    p.landed.set(SEAM_FAILED);
                };
            }
            if (p.failed.load(.acquire)) {
                @atomicStore(u64, p.word64(p.l.flags() + FLAG), next, .release);
                p.landed.set(SEAM_FAILED);
            } else if (kind == .gpu_event or kind == .gpu_spin) {
                const limit: u64 = 120 * std.time.ns_per_s;
                while (@atomicLoad(u64, p.word64(p.l.flags() + FLAG), .acquire) < next) {
                    if (p.stop.load(.acquire) or p.failed.load(.acquire)) {
                        p.landed.set(SEAM_FAILED);
                        return;
                    }
                    if (nowNs() - t0 > limit) {
                        std.log.err("glm_ax: pair rank {d}: peer silent at exchange {d}", .{ p.rank, next });
                        p.failed.store(true, .release);
                        p.landed.set(SEAM_FAILED);
                        return;
                    }
                    std.atomic.spinLoopHint();
                }
                p.landed_ns[@intFromBool(nb > 1 << 20)].add(p.gpa, nowNs() - t0);
                if (kind == .gpu_event) p.landed.set(next);
            }
            next += 1;
        }
    }
};

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;

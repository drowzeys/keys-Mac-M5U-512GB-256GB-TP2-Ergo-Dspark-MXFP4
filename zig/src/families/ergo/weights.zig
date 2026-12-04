//! Direct sliced safetensors loader for Amazon Ergo MXFP4:
//! - Reads ONLY this rank's uneven slices ([e0..e1) experts, [kv0..kv1) GQA heads, shared expert only on shared_rank,
//!   embed/lm_head only on rank 0) directly into untracked Metal buffers.
//! - Supports BOTH local pread AND 4xTB5 remote shard_srv (ERGO_REMOTE_SHARDS / GLM_AX_REMOTE_SHARDS) with 0 SSD on Mac B!
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
const st = @import("../../core/safetensors.zig");
const file_cache = @import("../../core/checkpoint_file_cache.zig");
const cfg = @import("config.zig");

const opt_shared = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

pub const DenseMlp = struct {
    up: mtl.Buffer,   // bf16 OR packed q4/q8 [d_local, hidden]
    up_s_off: usize = 0,
    down: mtl.Buffer, // bf16 OR packed q4/q8 [hidden, d_local]
    down_s_off: usize = 0,
    is_q4: bool = false,
};

pub const SharedExpert = struct {
    up: mtl.Buffer,    // bf16 OR packed q8/q4 (w @ 0, f16 s @ up_s_off)
    up_s_off: usize = 0,
    down: mtl.Buffer,  // bf16 OR packed q8/q4 (w @ 0, f16 s @ down_s_off)
    down_s_off: usize = 0,
    is_q4: bool = false,
    norm: mtl.Buffer,  // f32 [hidden]
};

pub const Tfq5Moe = struct {
    weights: mtl.Buffer,    // packed u32 words for local experts [e0..e1)
    scales: mtl.Buffer,     // f16 scales for local experts
    su_sv: mtl.Buffer,      // f16 su/sv equilibration vectors for local experts
    up_descs: mtl.Buffer,   // Tfq5ExpertDesc[e_local]
    down_descs: mtl.Buffer, // Tfq5ExpertDesc[e_local]
    uniform_r6: bool = false,

    pub fn deinit(t: Tfq5Moe) void {
        inline for (.{ t.weights, t.scales, t.su_sv, t.up_descs, t.down_descs }) |b| b.deinit();
    }
    pub fn appendBuffers(t: Tfq5Moe, gpa: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer)) !void {
        inline for (.{ t.weights, t.scales, t.su_sv, t.up_descs, t.down_descs }) |b| try list.append(gpa, b);
    }
};

pub const Moe = struct {
    router: mtl.Buffer,       // bf16 [experts, hidden] (transposed from [hidden, experts])
    router_bias: mtl.Buffer,  // f32 [experts]
    up_p: ?mtl.Buffer = null,         // u8 [e_local, moe_inter, hidden/2] (MXFP4)
    up_s: ?mtl.Buffer = null,         // u8 [e_local, moe_inter, hidden/32] (MXFP4)
    down_p: ?mtl.Buffer = null,       // u8 [e_local, hidden, moe_inter/2] (MXFP4)
    down_s: ?mtl.Buffer = null,       // u8 [e_local, hidden, moe_inter/32] (MXFP4)
    tfq5: ?Tfq5Moe = null,            // TFQ5 3.0 bpw routed experts (Ergo-TFQ-Balanced)
    exp_norm: mtl.Buffer,     // f32 [e_local, hidden]
    shared: ?SharedExpert,
};

pub const Ffn = union(enum) {
    dense: DenseMlp,
    moe: Moe,
};

pub const Layer = struct {
    attn_norm: mtl.Buffer,      // f32 [hidden]
    post_attn_norm: mtl.Buffer, // f32 [hidden]
    attn_gates: mtl.Buffer,     // f32 [2 * hidden] (precomputed branch_gate, residual_gate)
    ffn_norm: mtl.Buffer,       // f32 [hidden]
    post_ffn_norm: mtl.Buffer,  // f32 [hidden]
    ffn_gates: mtl.Buffer,      // f32 [2 * hidden]
    q_norm: mtl.Buffer,         // f32 [head_dim]
    k_norm: mtl.Buffer,         // f32 [head_dim]
    wqkv: mtl.Buffer,           // bf16 OR packed q8/q4
    wqkv_s_off: usize = 0,
    wqkv_q4: bool = false,
    wo: mtl.Buffer,             // bf16 OR packed q8/q4
    wo_s_off: usize = 0,
    wo_q4: bool = false,
    ffn: Ffn,
};

pub const Weights = struct {
    gpa: std.mem.Allocator,
    embed: ?mtl.Buffer = null, // f32 [vocab, hidden] (rank 0 only)
    norm: mtl.Buffer,          // f32 [hidden]
    head: ?mtl.Buffer = null,  // bf16 [vocab, hidden] (rank 0 only)
    head_q8_w: ?mtl.Buffer = null,
    head_q8_s: ?mtl.Buffer = null,
    head_v0: u32 = 0,
    head_v1: u32 = 0,
    tfq5_lut: ?mtl.Buffer = null,
    layers: []Layer,
    resident_bytes: usize = 0,

    pub fn deinit(w: *Weights) void {
        if (w.embed) |b| b.deinit();
        w.norm.deinit();
        if (w.head) |b| b.deinit();
        if (w.head_q8_w) |b| b.deinit();
        if (w.head_q8_s) |b| b.deinit();
        if (w.tfq5_lut) |b| b.deinit();
        for (w.layers) |l| {
            inline for (.{ l.attn_norm, l.post_attn_norm, l.attn_gates, l.ffn_norm, l.post_ffn_norm, l.ffn_gates, l.q_norm, l.k_norm, l.wqkv, l.wo }) |b| b.deinit();
            switch (l.ffn) {
                .dense => |d| {
                    d.up.deinit();
                    d.down.deinit();
                },
                .moe => |m| {
                    inline for (.{ m.router, m.router_bias, m.exp_norm }) |b| b.deinit();
                    if (m.up_p) |b| b.deinit();
                    if (m.up_s) |b| b.deinit();
                    if (m.down_p) |b| b.deinit();
                    if (m.down_s) |b| b.deinit();
                    if (m.tfq5) |tq| tq.deinit();
                    if (m.shared) |sh| {
                        sh.up.deinit();
                        sh.down.deinit();
                        sh.norm.deinit();
                    }
                },
            }
        }
        w.gpa.free(w.layers);
    }

    pub fn appendBuffers(w: *const Weights, gpa: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer)) !void {
        if (w.embed) |b| try list.append(gpa, b);
        try list.append(gpa, w.norm);
        if (w.head) |b| try list.append(gpa, b);
        if (w.head_q8_w) |b| try list.append(gpa, b);
        if (w.head_q8_s) |b| try list.append(gpa, b);
        if (w.tfq5_lut) |b| try list.append(gpa, b);
        for (w.layers) |l| {
            inline for (.{ l.attn_norm, l.post_attn_norm, l.attn_gates, l.ffn_norm, l.post_ffn_norm, l.ffn_gates, l.q_norm, l.k_norm, l.wqkv, l.wo }) |b| try list.append(gpa, b);
            switch (l.ffn) {
                .dense => |d| {
                    try list.append(gpa, d.up);
                    try list.append(gpa, d.down);
                },
                .moe => |m| {
                    inline for (.{ m.router, m.router_bias, m.exp_norm }) |b| try list.append(gpa, b);
                    if (m.up_p) |b| try list.append(gpa, b);
                    if (m.up_s) |b| try list.append(gpa, b);
                    if (m.down_p) |b| try list.append(gpa, b);
                    if (m.down_s) |b| try list.append(gpa, b);
                    if (m.tfq5) |tq| try tq.appendBuffers(gpa, list);
                    if (m.shared) |sh| {
                        try list.append(gpa, sh.up);
                        try list.append(gpa, sh.down);
                        try list.append(gpa, sh.norm);
                    }
                },
            }
        }
    }
};

// --- Minimal local + 4xTB5 remote shard reader (talks shard_srv protocol) ---
const RemotePool = struct {
    const MAX_LINKS = 8;
    const POOL_SZ = 8;
    const Link = struct { src: [64]u8 = @splat(0), dst: [64]u8 = @splat(0), has_src: bool = false, port: u16 = 0 };
    const Slot = struct { mu: std.atomic.Mutex = .unlocked, sock: c_int = -1, link: usize = 0 };

    links: [MAX_LINKS]Link = undefined,
    nlinks: usize = 0,
    slots: [POOL_SZ]Slot = @splat(.{}),
    rr: std.atomic.Value(usize) = .init(0),

    fn parse(spec: []const u8) ?RemotePool {
        var rp = RemotePool{};
        var it = std.mem.tokenizeScalar(u8, spec, ',');
        while (it.next()) |item| {
            if (rp.nlinks >= MAX_LINKS) break;
            var lk = Link{};
            var rest = item;
            if (std.mem.indexOfScalar(u8, rest, '@')) |at| {
                const s = rest[0..at];
                if (s.len >= lk.src.len) continue;
                @memcpy(lk.src[0..s.len], s);
                lk.has_src = true;
                rest = rest[at + 1 ..];
            }
            const colon = std.mem.lastIndexOfScalar(u8, rest, ':') orelse continue;
            const d = rest[0..colon];
            if (d.len >= lk.dst.len) continue;
            @memcpy(lk.dst[0..d.len], d);
            lk.port = std.fmt.parseInt(u16, rest[colon + 1 ..], 10) catch continue;
            rp.links[rp.nlinks] = lk;
            rp.nlinks += 1;
        }
        if (rp.nlinks == 0) return null;
        for (&rp.slots, 0..) |*sl, i| sl.link = i % rp.nlinks;
        return rp;
    }

    fn connectOne(lk: *const Link) !c_int {
        const c = std.c;
        const fd = c.socket(c.AF.INET, c.SOCK.STREAM, 0);
        if (fd < 0) return error.RemoteConnectFailed;
        errdefer _ = c.close(fd);
        var one: c_int = 1;
        _ = c.setsockopt(fd, c.IPPROTO.TCP, 1, &one, @sizeOf(c_int)); // TCP_NODELAY
        var rcvbuf: c_int = 4 * 1024 * 1024;
        _ = c.setsockopt(fd, c.SOL.SOCKET, c.SO.RCVBUF, &rcvbuf, @sizeOf(c_int));
        if (lk.has_src) {
            var sa: c.sockaddr.in = std.mem.zeroes(c.sockaddr.in);
            sa.family = c.AF.INET;
            sa.port = 0;
            if (inet_pton(c.AF.INET, @ptrCast(&lk.src), &sa.addr) != 1) return error.RemoteBadAddr;
            if (c.bind(fd, @ptrCast(&sa), @sizeOf(c.sockaddr.in)) < 0) return error.RemoteBindFailed;
        }
        var da: c.sockaddr.in = std.mem.zeroes(c.sockaddr.in);
        da.family = c.AF.INET;
        da.port = std.mem.nativeToBig(u16, lk.port);
        if (inet_pton(c.AF.INET, @ptrCast(&lk.dst), &da.addr) != 1) return error.RemoteBadAddr;
        if (c.connect(fd, @ptrCast(&da), @sizeOf(c.sockaddr.in)) < 0) return error.RemoteConnectFailed;
        return fd;
    }

    fn sendAll(fd: c_int, buf: []const u8) !void {
        var off: usize = 0;
        while (off < buf.len) {
            const r = std.c.send(fd, buf.ptr + off, buf.len - off, 0);
            if (r <= 0) return error.RemoteIo;
            off += @intCast(r);
        }
    }

    fn recvAll(fd: c_int, buf: []u8) !void {
        var off: usize = 0;
        while (off < buf.len) {
            const r = std.c.recv(fd, buf.ptr + off, buf.len - off, 0);
            if (r <= 0) return error.RemoteIo;
            off += @intCast(r);
        }
    }

    fn acquire(rp: *RemotePool) !*Slot {
        const idx = rp.rr.fetchAdd(1, .monotonic) % POOL_SZ;
        const sl = &rp.slots[idx];
        while (!sl.mu.tryLock()) std.atomic.spinLoopHint();
        if (sl.sock < 0) {
            sl.sock = connectOne(&rp.links[sl.link]) catch |err| {
                sl.mu.unlock();
                return err;
            };
        }
        return sl;
    }

    fn openRemote(rp: *RemotePool, basename: []const u8) !struct { id: u32, size: u64 } {
        const sl = try rp.acquire();
        defer sl.mu.unlock();
        var hdr: [3]u8 = undefined;
        hdr[0] = 1;
        std.mem.writeInt(u16, hdr[1..3], @intCast(basename.len), .little);
        try sendAll(sl.sock, &hdr);
        try sendAll(sl.sock, basename);
        var rep: [12]u8 = undefined;
        try recvAll(sl.sock, &rep);
        const id = std.mem.readInt(u32, rep[0..4], .little);
        const sz = std.mem.readInt(u64, rep[4..12], .little);
        if (id == 0xFFFFFFFF) return error.RemoteFileNotFound;
        return .{ .id = id, .size = sz };
    }

    fn readRemote(rp: *RemotePool, id: u32, off: u64, dst: []u8) !void {
        const sl = try rp.acquire();
        defer sl.mu.unlock();
        var req: [21]u8 = undefined;
        req[0] = 2;
        std.mem.writeInt(u32, req[1..5], id, .little);
        std.mem.writeInt(u64, req[5..13], off, .little);
        std.mem.writeInt(u64, req[13..21], @intCast(dst.len), .little);
        sendAll(sl.sock, &req) catch |err| {
            _ = std.c.close(sl.sock);
            sl.sock = -1;
            return err;
        };
        recvAll(sl.sock, dst) catch |err| {
            _ = std.c.close(sl.sock);
            sl.sock = -1;
            return err;
        };
    }

    fn deinit(rp: *RemotePool) void {
        for (&rp.slots) |*sl| {
            if (sl.sock >= 0) {
                _ = std.c.close(sl.sock);
                sl.sock = -1;
            }
        }
    }
};

extern "c" fn inet_pton(af: c_int, src: [*:0]const u8, dst: *anyopaque) c_int;

const ShardHandle = struct {
    local_fd: c_int = -1,
    remote_id: u32 = 0,
    remote: ?*RemotePool = null,
    file_size: u64 = 0,
    data_start: u64 = 0,
    entries: st.Header = undefined,
    arena: std.heap.ArenaAllocator = undefined,

    fn openRaw(gpa: std.mem.Allocator, dir: []const u8, basename: []const u8, remote: ?*RemotePool) !ShardHandle {
        var sh = ShardHandle{ .remote = remote, .arena = std.heap.ArenaAllocator.init(gpa) };
        errdefer sh.deinit();
        if (remote) |rp| {
            const info = try rp.openRemote(basename);
            sh.remote_id = info.id;
            sh.file_size = info.size;
        } else {
            const full = try std.fs.path.joinZ(gpa, &.{ dir, basename });
            defer gpa.free(full);
            const fd = std.c.open(full.ptr, .{ .ACCMODE = .RDONLY });
            if (fd < 0) return error.FileNotFound;
            _ = std.c.fcntl(fd, std.c.F.NOCACHE, @as(c_int, 1));
            sh.local_fd = fd;
            var stat_buf: std.c.Stat = undefined;
            if (std.c.fstat(fd, &stat_buf) < 0) return error.FstatFailed;
            sh.file_size = @intCast(stat_buf.size);
        }
        return sh;
    }

    fn open(gpa: std.mem.Allocator, dir: []const u8, basename: []const u8, remote: ?*RemotePool) !ShardHandle {
        var sh = try openRaw(gpa, dir, basename, remote);
        errdefer sh.deinit();
        var head: [8]u8 = undefined;
        try sh.readExact(0, &head);
        const hlen = try st.headerSize(std.mem.readInt(u64, &head, .little), @intCast(sh.file_size));
        const hbuf = try sh.arena.allocator().alloc(u8, hlen);
        try sh.readExact(8, hbuf);
        sh.data_start = 8 + hlen;
        sh.entries = try st.parseHeaderPrefixes(sh.arena.allocator(), hbuf, @intCast(sh.file_size - sh.data_start), &.{});
        return sh;
    }

    fn deinit(sh: *ShardHandle) void {
        if (sh.local_fd >= 0) {
            file_cache.release(sh.local_fd);
            _ = std.c.close(sh.local_fd);
        }
        sh.arena.deinit();
    }

    fn readExact(sh: *const ShardHandle, off: u64, dst: []u8) !void {
        if (dst.len == 0) return;
        if (sh.remote) |rp| {
            // Split large reads (>8 MiB) across pool connections in parallel if needed, else single read
            return rp.readRemote(sh.remote_id, off, dst);
        }
        var done: usize = 0;
        while (done < dst.len) {
            // an unaligned file offset sends a no-cache read through the file cache: read up to the next page first
            const mis: usize = @intCast((off + done) & 16383);
            const want = if (mis != 0) @min(dst.len - done, 16384 - mis) else @min(dst.len - done, 16 * 1024 * 1024);
            const r = std.c.pread(sh.local_fd, dst.ptr + done, want, @intCast(off + done));
            if (r <= 0) return error.ShortRead;
            done += @intCast(r);
        }
    }

    fn readParallel(sh: *const ShardHandle, off: u64, dst: []u8) !void {
        if (dst.len < 16 * 1024 * 1024) return sh.readExact(off, dst);
        const nthreads: usize = 4;
        const chunk = (dst.len + nthreads - 1) / nthreads;
        var threads: [nthreads]?std.Thread = @splat(null);
        var errs: [nthreads]?anyerror = @splat(null);
        const Worker = struct {
            fn run(s: *const ShardHandle, o: u64, d: []u8, e: *?anyerror) void {
                s.readExact(o, d) catch |err| {
                    e.* = err;
                };
            }
        };
        for (0..nthreads) |i| {
            const b0 = i * chunk;
            if (b0 >= dst.len) break;
            const b1 = @min(b0 + chunk, dst.len);
            threads[i] = try std.Thread.spawn(.{}, Worker.run, .{ sh, off + b0, dst[b0..b1], &errs[i] });
        }
        for (threads, 0..) |mt, i| {
            if (mt) |th| th.join();
            if (errs[i]) |e| return e;
        }
    }

    fn entry(sh: *const ShardHandle, name: []const u8) !st.Entry {
        return sh.entries.get(name) orelse {
            std.log.err("ergo weights: missing tensor {s}", .{name});
            return error.MissingTensor;
        };
    }

    fn loadFull(sh: *const ShardHandle, device: mtl.Device, name: []const u8, total_bytes: *usize) !mtl.Buffer {
        const e = try sh.entry(name);
        const n = e.end - e.begin;
        const buf = try device.buffer(@max(n, 16), opt_shared);
        errdefer buf.deinit();
        try sh.readParallel(sh.data_start + e.begin, buf.contents()[0..n]);
        total_bytes.* += n;
        return buf;
    }

    fn loadSlice(sh: *const ShardHandle, device: mtl.Device, name: []const u8, byte_off: usize, byte_len: usize, total_bytes: *usize) !mtl.Buffer {
        const e = try sh.entry(name);
        if (byte_off + byte_len > e.end - e.begin) return error.SliceOutOfBounds;
        const buf = try device.buffer(@max(byte_len, 16), opt_shared);
        errdefer buf.deinit();
        try sh.readParallel(sh.data_start + e.begin + byte_off, buf.contents()[0..byte_len]);
        total_bytes.* += byte_len;
        return buf;
    }
};

fn buildResidualGates(gpa: std.mem.Allocator, device: mtl.Device, sh: *const ShardHandle, name: []const u8, hidden: usize, total_bytes: *usize) !mtl.Buffer {
    const e = try sh.entry(name);
    const nbytes = hidden * 4;
    if (e.end - e.begin != nbytes) return error.BadGateShape;
    const raw = try gpa.alloc(f32, hidden);
    defer gpa.free(raw);
    try sh.readExact(sh.data_start + e.begin, std.mem.sliceAsBytes(raw));
    const buf = try device.buffer(2 * nbytes, opt_shared);
    const dst = buf.slice(f32, 2 * hidden);
    for (0..hidden) |i| {
        const w: f64 = @floatCast(raw[i]);
        const bg: f64 = 1.0 / (1.0 + @exp(-w));
        // Numerically stable softplus(w) = max(w, 0) + log1p(exp(-|w|))
        const sp: f64 = @max(w, 0.0) + std.math.log1p(@exp(-@abs(w)));
        const rg: f64 = @sqrt(1.0 + bg) * @exp(-0.5 * sp);
        dst[i] = @floatCast(bg);
        dst[hidden + i] = @floatCast(rg);
    }
    total_bytes.* += 2 * nbytes;
    return buf;
}

fn loadTransposedBf16(gpa: std.mem.Allocator, device: mtl.Device, sh: *const ShardHandle, name: []const u8, k_in: usize, n_out: usize, total_bytes: *usize) !mtl.Buffer {
    const e = try sh.entry(name);
    const nbytes = k_in * n_out * 2;
    if (e.end - e.begin != nbytes) return error.BadSharedShape;
    const buf = try device.buffer(nbytes, opt_shared);
    errdefer buf.deinit();
    if (k_in == n_out) {
        // Fast zero-extra-RAM in-place transpose for square [8192, 8192]
        try sh.readParallel(sh.data_start + e.begin, buf.contents()[0..nbytes]);
        const d = buf.slice(u16, k_in * n_out);
        const Ctx = struct {
            d: []u16,
            n: usize,
            tid: usize,
            nt: usize,
            fn run(ctx: *@This()) void {
                const B: usize = 32;
                const n = ctx.n;
                var br: usize = 0;
                var bi: usize = 0;
                while (br < n) : ({ br += B; bi += 1; }) {
                    if (bi % ctx.nt == ctx.tid) {
                        const r_end = @min(br + B, n);
                        for (br..r_end) |r| {
                            for (r + 1..r_end) |c| {
                                const tmp = ctx.d[r * n + c];
                                ctx.d[r * n + c] = ctx.d[c * n + r];
                                ctx.d[c * n + r] = tmp;
                            }
                        }
                        var bc: usize = br + B;
                        while (bc < n) : (bc += B) {
                            const c_end = @min(bc + B, n);
                            for (br..r_end) |r| {
                                for (bc..c_end) |c| {
                                    const tmp = ctx.d[r * n + c];
                                    ctx.d[r * n + c] = ctx.d[c * n + r];
                                    ctx.d[c * n + r] = tmp;
                                }
                            }
                        }
                    }
                }
            }
        };
        const NT: usize = 8;
        var ctxs: [NT]Ctx = undefined;
        var threads: [NT]std.Thread = undefined;
        var spawned: usize = 0;
        for (0..NT) |ti| {
            ctxs[ti] = .{ .d = d, .n = n_out, .tid = ti, .nt = NT };
            threads[ti] = std.Thread.spawn(.{}, Ctx.run, .{&ctxs[ti]}) catch {
                Ctx.run(&ctxs[ti]);
                continue;
            };
            spawned += 1;
        }
        for (0..spawned) |ti| threads[ti].join();
    } else {
        const raw = try gpa.alloc(u16, k_in * n_out);
        defer gpa.free(raw);
        try sh.readParallel(sh.data_start + e.begin, std.mem.sliceAsBytes(raw));
        const d = buf.slice(u16, n_out * k_in);
        for (0..k_in) |k| {
            for (0..n_out) |n| d[n * k_in + k] = raw[k * n_out + n];
        }
    }
    total_bytes.* += nbytes;
    return buf;
}

fn loadTransposedRouter(gpa: std.mem.Allocator, device: mtl.Device, sh: *const ShardHandle, name: []const u8, hidden: usize, experts: usize, total_bytes: *usize) !mtl.Buffer {
    const e = try sh.entry(name);
    const nbytes = hidden * experts * 2;
    if (e.end - e.begin != nbytes) return error.BadRouterShape;
    const raw = try gpa.alloc(u16, hidden * experts);
    defer gpa.free(raw);
    try sh.readExact(sh.data_start + e.begin, std.mem.sliceAsBytes(raw));
    const buf = try device.buffer(nbytes, opt_shared);
    const dst = buf.slice(u16, experts * hidden);
    // gate_kernel in checkpoint is [hidden, experts] -> transpose to [experts, hidden]
    if (e.shape[0] == hidden and e.shape[1] == experts) {
        for (0..hidden) |k| {
            for (0..experts) |n| dst[n * hidden + k] = raw[k * experts + n];
        }
    } else {
        @memcpy(dst, raw);
    }
    total_bytes.* += nbytes;
    return buf;
}

fn loadColSlicedBf16(gpa: std.mem.Allocator, device: mtl.Device, sh: *const ShardHandle, name: []const u8, out_rows: usize, full_k: usize, k0: usize, k1: usize, total_bytes: *usize) !mtl.Buffer {
    const e = try sh.entry(name);
    const lk = k1 - k0;
    const dst_bytes = out_rows * lk * 2;
    const buf = try device.buffer(dst_bytes, opt_shared);
    errdefer buf.deinit();
    if (k0 == 0 and k1 == full_k) {
        try sh.readParallel(sh.data_start + e.begin, buf.contents()[0..dst_bytes]);
    } else {
        // Stream in 64-row blocks to keep temp RAM tiny (~4 MiB)
        const blk_rows: usize = 64;
        const tmp = try gpa.alloc(u16, blk_rows * full_k);
        defer gpa.free(tmp);
        const dst = buf.slice(u16, out_rows * lk);
        var r: usize = 0;
        while (r < out_rows) {
            const rn = @min(blk_rows, out_rows - r);
            try sh.readExact(sh.data_start + e.begin + r * full_k * 2, std.mem.sliceAsBytes(tmp[0 .. rn * full_k]));
            for (0..rn) |j| {
                @memcpy(dst[(r + j) * lk ..][0..lk], tmp[j * full_k + k0 ..][0..lk]);
            }
            r += rn;
        }
    }
    total_bytes.* += dst_bytes;
    return buf;
}

fn loadWqkvSliced(device: mtl.Device, sh: *const ShardHandle, name: []const u8, c: *const cfg.Config, tp: cfg.Tp, total_bytes: *usize) !mtl.Buffer {
    const e = try sh.entry(name);
    const h: usize = c.hidden;
    const hd: usize = c.head_dim;
    const ql: usize = tp.localQ();
    const kvl: usize = tp.localKv();
    const q_rows = ql * hd;
    const kv_rows = kvl * hd;
    const total_rows = q_rows + 2 * kv_rows;
    const dst_bytes = total_rows * h * 2;
    const buf = try device.buffer(dst_bytes, opt_shared);
    errdefer buf.deinit();
    const out = buf.contents();
    const base = sh.data_start + e.begin;
    // Q rows: [q0*hd .. q1*hd)
    const q_src = @as(usize, tp.q0) * hd * h * 2;
    const q_len = q_rows * h * 2;
    try sh.readParallel(base + q_src, out[0..q_len]);
    // K rows: [heads*hd + kv0*hd .. + kv_rows)
    const k_base = @as(usize, c.heads) * hd;
    const k_src = (k_base + @as(usize, tp.kv0) * hd) * h * 2;
    const kv_len = kv_rows * h * 2;
    try sh.readParallel(base + k_src, out[q_len .. q_len + kv_len]);
    // V rows: [(heads + kv_heads)*hd + kv0*hd .. + kv_rows)
    const v_base = @as(usize, c.heads + c.kv_heads) * hd;
    const v_src = (v_base + @as(usize, tp.kv0) * hd) * h * 2;
    try sh.readParallel(base + v_src, out[q_len + kv_len .. q_len + 2 * kv_len]);
    total_bytes.* += dst_bytes;
    return buf;
}


fn q8HeadWorker(src: [*]const u16, dst_w: [*]i8, dst_s: [*]f16, n0: usize, n1: usize, k: usize) void {
    const groups = k >> 5;
    for (n0..n1) |r| {
        const sr = src + r * k;
        const wr = dst_w + r * k;
        const srow = dst_s + r * groups;
        for (0..groups) |g| {
            const sg = sr + g * 32;
            var amax: f32 = 0.0;
            var vals: [32]f32 = undefined;
            for (0..32) |i| {
                const v: f32 = @bitCast(@as(u32, sg[i]) << 16);
                vals[i] = v;
                const av = @abs(v);
                if (av > amax) amax = av;
            }
            const sc: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
            const inv: f32 = if (sc > 0.0) 1.0 / sc else 0.0;
            srow[g] = @floatCast(sc);
            const wg = wr + g * 32;
            for (0..32) |i| wg[i] = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round(vals[i] * inv))), -127, 127));
        }
    }
}

fn loadHeadQ8Slice(gpa: std.mem.Allocator, device: mtl.Device, sh: *const ShardHandle, v0: usize, v1: usize, k: usize, total_bytes: *usize) !struct { w: mtl.Buffer, s: mtl.Buffer } {
    const n = v1 - v0;
    const e = try sh.entry("output.weight");
    const row_b = k * 2;
    const tmp = try gpa.alloc(u8, n * row_b);
    defer gpa.free(tmp);
    try sh.readParallel(sh.data_start + e.begin + v0 * row_b, tmp);
    const groups = k >> 5;
    const wb = try device.buffer(n * k, opt_shared);
    errdefer wb.deinit();
    const sb = try device.buffer(n * groups * 2, opt_shared);
    errdefer sb.deinit();
    const src_u16: [*]const u16 = @ptrCast(@alignCast(tmp.ptr));
    const dst_w: [*]i8 = @ptrCast(wb.contents());
    const dst_s: [*]f16 = @ptrCast(@alignCast(sb.contents()));
    const n_thr: usize = 8;
    var threads: [8]?std.Thread = @splat(null);
    const step = (n + n_thr - 1) / n_thr;
    for (0..n_thr) |ti| {
        const a0 = ti * step;
        const a1 = @min(n, a0 + step);
        if (a0 < a1) threads[ti] = try std.Thread.spawn(.{}, q8HeadWorker, .{ src_u16, dst_w, dst_s, a0, a1, k });
    }
    for (threads) |th| if (th) |t| t.join();
    total_bytes.* += n * k + n * groups * 2;
    return .{ .w = wb, .s = sb };
}


const PackedQ8 = struct { buf: mtl.Buffer, s_off: usize };
fn quantizeCpuPackedQ8(device: mtl.Device, src_u16: [*]const u16, n: usize, k: usize, transposed: bool, src_stride: usize, col_off: usize, total_bytes: *usize) !PackedQ8 {
    return quantizeCpuPacked(device, src_u16, n, k, transposed, src_stride, col_off, false, total_bytes);
}

fn quantizeCpuPacked(device: mtl.Device, src_u16: [*]const u16, n: usize, k: usize, transposed: bool, src_stride: usize, col_off: usize, is_q4: bool, total_bytes: *usize) !PackedQ8 {
    const groups = k >> 5;
    const w_bytes = if (is_q4) n * (k >> 1) else n * k;
    const s_off = std.mem.alignForward(usize, w_bytes, 64);
    const total = s_off + n * groups * 2;
    const buf = try device.buffer(@max(total, 64), opt_shared);
    errdefer buf.deinit();
    const dst_w: [*]u8 = @ptrCast(buf.contents());
    const dst_s: [*]f16 = @ptrCast(@alignCast(buf.contents() + s_off));
    const Ctx = struct {
        src: [*]const u16,
        dw: [*]u8,
        ds: [*]f16,
        n0: usize,
        n1: usize,
        src_stride: usize,
        col_off: usize,
        k: usize,
        tr: bool,
        q4: bool,
        fn run(ctx: *@This()) void {
            const g_cnt = ctx.k >> 5;
            const row_w = if (ctx.q4) (ctx.k >> 1) else ctx.k;
            for (ctx.n0..ctx.n1) |r| {
                const wr = ctx.dw + r * row_w;
                const srow = ctx.ds + r * g_cnt;
                for (0..g_cnt) |g| {
                    var amax: f32 = 0.0;
                    var vals: [32]f32 = undefined;
                    const base_k = g * 32;
                    if (!ctx.tr) {
                        const sg = ctx.src + r * ctx.k + base_k;
                        for (0..32) |j| {
                            const v: f32 = @bitCast(@as(u32, sg[j]) << 16);
                            vals[j] = v;
                            const av = @abs(v);
                            if (av > amax) amax = av;
                        }
                    } else {
                        for (0..32) |j| {
                            const v: f32 = @bitCast(@as(u32, ctx.src[(base_k + j) * ctx.src_stride + (ctx.col_off + r)]) << 16);
                            vals[j] = v;
                            const av = @abs(v);
                            if (av > amax) amax = av;
                        }
                    }
                    if (ctx.q4) {
                        const sc: f32 = if (amax > 0.0) amax / 7.0 else 0.0;
                        const inv: f32 = if (sc > 0.0) 1.0 / sc else 0.0;
                        srow[g] = @floatCast(sc);
                        const wg = wr + g * 16;
                        for (0..16) |j| {
                            const q0: u8 = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round(vals[2 * j] * inv))) + 8, 1, 15));
                            const q1: u8 = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round(vals[2 * j + 1] * inv))) + 8, 1, 15));
                            wg[j] = q0 | (q1 << 4);
                        }
                    } else {
                        const sc: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
                        const inv: f32 = if (sc > 0.0) 1.0 / sc else 0.0;
                        srow[g] = @floatCast(sc);
                        const wg: [*]i8 = @ptrCast(wr + base_k);
                        for (0..32) |j| {
                            wg[j] = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round(vals[j] * inv))), -127, 127));
                        }
                    }
                }
            }
        }
    };
    const nt: usize = @min(@as(usize, 8), @max(@as(usize, 1), n / 256));
    var ctxs: [8]Ctx = undefined;
    var ths: [8]?std.Thread = @splat(null);
    const step = (n + nt - 1) / nt;
    for (0..nt) |ti| {
        const a0 = ti * step;
        const a1 = @min(n, a0 + step);
        if (a0 < a1) {
            ctxs[ti] = .{ .src = src_u16, .dw = dst_w, .ds = dst_s, .n0 = a0, .n1 = a1, .src_stride = src_stride, .col_off = col_off, .k = k, .tr = transposed, .q4 = is_q4 };
            ths[ti] = try std.Thread.spawn(.{}, Ctx.run, .{&ctxs[ti]});
        }
    }
    for (ths) |th| if (th) |t| t.join();
    total_bytes.* += total;
    return .{ .buf = buf, .s_off = s_off };
}

fn loadWqkvPackedQ8(device: mtl.Device, sh: *const ShardHandle, name: []const u8, c: *const cfg.Config, tp: cfg.Tp, cpu_tmp: []u8, is_q4: bool, total_bytes: *usize) !PackedQ8 {
    const e = try sh.entry(name);
    const h: usize = c.hidden;
    const hd: usize = c.head_dim;
    const q_rows = @as(usize, tp.localQ()) * hd;
    const kv_rows = @as(usize, tp.localKv()) * hd;
    const total_rows = q_rows + 2 * kv_rows;
    const base = sh.data_start + e.begin;
    const q_len = q_rows * h * 2;
    const kv_len = kv_rows * h * 2;
    try sh.readParallel(base + @as(usize, tp.q0) * hd * h * 2, cpu_tmp[0..q_len]);
    try sh.readParallel(base + (@as(usize, c.heads) * hd + @as(usize, tp.kv0) * hd) * h * 2, cpu_tmp[q_len .. q_len + kv_len]);
    try sh.readParallel(base + (@as(usize, c.heads + c.kv_heads) * hd + @as(usize, tp.kv0) * hd) * h * 2, cpu_tmp[q_len + kv_len .. q_len + 2 * kv_len]);
    const src_u16: [*]const u16 = @ptrCast(@alignCast(cpu_tmp.ptr));
    return try quantizeCpuPacked(device, src_u16, total_rows, h, false, h, 0, is_q4, total_bytes);
}

fn loadColSlicedPackedQ8(gpa: std.mem.Allocator, device: mtl.Device, sh: *const ShardHandle, name: []const u8, out_rows: usize, full_k: usize, k0: usize, k1: usize, cpu_tmp: []u8, is_q4: bool, total_bytes: *usize) !PackedQ8 {
    const e = try sh.entry(name);
    const lk = k1 - k0;
    const dst_u16: [*]u16 = @ptrCast(@alignCast(cpu_tmp.ptr));
    if (k0 == 0 and k1 == full_k) {
        try sh.readParallel(sh.data_start + e.begin, cpu_tmp[0 .. out_rows * lk * 2]);
    } else {
        const blk_rows: usize = 64;
        const blk = try gpa.alloc(u16, blk_rows * full_k);
        defer gpa.free(blk);
        var r: usize = 0;
        while (r < out_rows) {
            const rn = @min(blk_rows, out_rows - r);
            try sh.readExact(sh.data_start + e.begin + r * full_k * 2, std.mem.sliceAsBytes(blk[0 .. rn * full_k]));
            for (0..rn) |j| @memcpy(dst_u16[(r + j) * lk ..][0..lk], blk[j * full_k + k0 ..][0..lk]);
            r += rn;
        }
    }
    return try quantizeCpuPacked(device, dst_u16, out_rows, lk, false, lk, 0, is_q4, total_bytes);
}

fn loadTransposedColSlicedPackedQ8(device: mtl.Device, sh: *const ShardHandle, name: []const u8, k_in: usize, full_n_out: usize, col0: usize, col1: usize, cpu_tmp: []u8, is_q4: bool, total_bytes: *usize) !PackedQ8 {
    const e = try sh.entry(name);
    const nbytes = k_in * full_n_out * 2;
    if (e.end - e.begin != nbytes) return error.BadSharedShape;
    try sh.readParallel(sh.data_start + e.begin, cpu_tmp[0..nbytes]);
    const src_u16: [*]const u16 = @ptrCast(@alignCast(cpu_tmp.ptr));
    return try quantizeCpuPacked(device, src_u16, col1 - col0, k_in, true, full_n_out, col0, is_q4, total_bytes);
}

fn loadTransposedRowSlicedPackedQ8(device: mtl.Device, sh: *const ShardHandle, name: []const u8, full_k_in: usize, row0: usize, row1: usize, n_out: usize, cpu_tmp: []u8, is_q4: bool, total_bytes: *usize) !PackedQ8 {
    const e = try sh.entry(name);
    if (e.end - e.begin != full_k_in * n_out * 2) return error.BadSharedShape;
    const lk = row1 - row0;
    const rbytes = lk * n_out * 2;
    try sh.readParallel(sh.data_start + e.begin + row0 * n_out * 2, cpu_tmp[0..rbytes]);
    const src_u16: [*]const u16 = @ptrCast(@alignCast(cpu_tmp.ptr));
    return try quantizeCpuPacked(device, src_u16, n_out, lk, true, n_out, 0, is_q4, total_bytes);
}

fn loadTransposedSlicedBf16(gpa: std.mem.Allocator, device: mtl.Device, sh: *const ShardHandle, name: []const u8, full_k_in: usize, full_n_out: usize, row0: usize, row1: usize, col0: usize, col1: usize, total_bytes: *usize) !mtl.Buffer {
    const lk = row1 - row0;
    const ln = col1 - col0;
    if (row0 == 0 and row1 == full_k_in and col0 == 0 and col1 == full_n_out) {
        return try loadTransposedBf16(gpa, device, sh, name, full_k_in, full_n_out, total_bytes);
    }
    const e = try sh.entry(name);
    if (e.end - e.begin != full_k_in * full_n_out * 2) return error.BadSharedShape;
    const raw = try gpa.alloc(u16, lk * full_n_out);
    defer gpa.free(raw);
    try sh.readParallel(sh.data_start + e.begin + row0 * full_n_out * 2, std.mem.sliceAsBytes(raw));
    const nbytes = ln * lk * 2;
    const buf = try device.buffer(nbytes, opt_shared);
    errdefer buf.deinit();
    const d = buf.slice(u16, ln * lk);
    for (0..lk) |k| {
        for (0..ln) |n| d[n * lk + k] = raw[k * full_n_out + (col0 + n)];
    }
    total_bytes.* += nbytes;
    return buf;
}

// --- TensorFold TFQ5 (PWV5 + TFP5 v5) loader for Ergo-TFQ-Balanced ---
const Tfp5Header = extern struct {
    magic: u32,
    version: u32,
    num_tensors: u32,
    flags: u32,
    off_meta: u64,
    off_scales: u64,
    off_su_sv: u64,
    off_weights: u64,
    total_scale_halfs: u64,
    total_weight_words: u64,
};

const Tfp5TensorMeta = extern struct {
    name: [56]u8,
    R: u32,
    C: u32,
    orig_R: u32,
    orig_C: u32,
    rate_x2: u32,
    flags: u32,
    sc_off: u32,
    su_off: u32,
    sv_off: u32,
    snr_db: f32,
    word_off: u64,
    word_count: u64,
    weight_xxh64: u64,
    block_meta_off: u64,

    fn nameSlice(self: *const Tfp5TensorMeta) []const u8 {
        const end = std.mem.indexOfScalar(u8, &self.name, 0) orelse self.name.len;
        return self.name[0..end];
    }
    fn hasSu(self: *const Tfp5TensorMeta) bool {
        return (self.flags & 1) != 0 and self.su_off != 0xFFFFFFFF;
    }
    fn hasSv(self: *const Tfp5TensorMeta) bool {
        return (self.flags & 2) != 0 and self.sv_off != 0xFFFFFFFF;
    }
};

const Tfq5ExpertDesc = extern struct {
    word_off: u64 = 0,
    sc_off: u32 = 0,
    su_off: u32 = 0xFFFFFFFF,
    sv_off: u32 = 0xFFFFFFFF,
    rate_x2: u32 = 6,
    flags: u32 = 0,
    rb_rates_off: u32 = 0,
    rb_woffs_off: u32 = 0,
    pad0: u32 = 0,
};

comptime {
    if (@sizeOf(Tfp5Header) != 64) @compileError("Tfp5Header must be 64 bytes");
    if (@sizeOf(Tfp5TensorMeta) != 128) @compileError("Tfp5TensorMeta must be 128 bytes");
    if (@sizeOf(Tfq5ExpertDesc) != 40) @compileError("Tfq5ExpertDesc must be 40 bytes");
}

fn loadTfq5Lut(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, dir: []const u8, total_bytes: *usize) !mtl.Buffer {
    const path = try std.fs.path.join(gpa, &.{ dir, "pw_v5_tables.bin" });
    defer gpa.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(65536));
    defer gpa.free(bytes);
    if (bytes.len < 64 + 4096) return error.Tfq5InvalidTables;
    const magic = std.mem.readInt(u32, bytes[0..4], .little);
    const ver = std.mem.readInt(u32, bytes[4..8], .little);
    if (magic != 0x35565750 or ver != 5) return error.Tfq5InvalidTables;
    // Pack fp16 LUT at offset 0 (4096 B) + fp32 LUT at offset 4096 (8192 B) in one buffer (zero f16->f32 casts in hot loop!)
    const buf = try device.buffer(4096 + 8192, opt_shared);
    @memcpy(buf.contents()[0..4096], bytes[64 .. 64 + 4096]);
    const h_lut: [*]const f16 = @ptrCast(@alignCast(buf.contents()));
    const f_lut: [*]f32 = @ptrCast(@alignCast(buf.contents() + 4096));
    for (0..2048) |i| f_lut[i] = @floatCast(h_lut[i]);
    total_bytes.* += 4096 + 8192;
    return buf;
}

const IndexShardCache = struct {
    gpa: std.mem.Allocator,
    dir: []const u8,
    remote: ?*RemotePool,
    arena: std.heap.ArenaAllocator,
    weight_map: std.StringHashMapUnmanaged([]const u8) = .empty,
    shards: std.StringHashMapUnmanaged(*ShardHandle) = .empty,

    fn init(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, remote: ?*RemotePool) !IndexShardCache {
        var sc = IndexShardCache{
            .gpa = gpa,
            .dir = dir,
            .remote = remote,
            .arena = std.heap.ArenaAllocator.init(gpa),
        };
        errdefer sc.deinit();
        const path = try std.fs.path.join(gpa, &.{ dir, "model.safetensors.index.json" });
        defer gpa.free(path);
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(16 << 20));
        defer gpa.free(bytes);
        var doc = try std.json.parseFromSlice(std.json.Value, sc.arena.allocator(), bytes, .{});
        _ = &doc;
        if (doc.value != .object) return error.BadIndexJson;
        const wm = doc.value.object.get("weight_map") orelse return error.BadIndexJson;
        if (wm != .object) return error.BadIndexJson;
        var it = wm.object.iterator();
        while (it.next()) |kv| {
            if (kv.value_ptr.* == .string) {
                try sc.weight_map.put(sc.arena.allocator(), kv.key_ptr.*, kv.value_ptr.*.string);
            }
        }
        return sc;
    }

    fn deinit(sc: *IndexShardCache) void {
        var it = sc.shards.valueIterator();
        while (it.next()) |sp| {
            sp.*.deinit();
            sc.gpa.destroy(sp.*);
        }
        sc.shards.deinit(sc.gpa);
        sc.arena.deinit();
    }

    fn shardFor(sc: *IndexShardCache, tensor_name: []const u8) !*const ShardHandle {
        const fname = sc.weight_map.get(tensor_name) orelse {
            std.log.err("ergo tfq5: missing tensor {s} in index.json", .{tensor_name});
            return error.MissingTensor;
        };
        if (sc.shards.get(fname)) |existing| return existing;
        const sp = try sc.gpa.create(ShardHandle);
        errdefer sc.gpa.destroy(sp);
        sp.* = try ShardHandle.open(sc.gpa, sc.dir, fname, sc.remote);
        try sc.shards.put(sc.gpa, fname, sp);
        return sp;
    }
};

fn parseTfq5ExpertName(raw: []const u8) ?struct { eid: u32, is_up: bool } {
    if (raw.len < 5 or raw[0] != 'e') return null;
    const dot = std.mem.indexOfScalar(u8, raw, '.') orelse return null;
    const eid = std.fmt.parseInt(u32, raw[1..dot], 10) catch return null;
    const suf = raw[dot + 1 ..];
    if (std.mem.eql(u8, suf, "up") or std.mem.eql(u8, suf, "up_proj")) return .{ .eid = eid, .is_up = true };
    if (std.mem.eql(u8, suf, "down") or std.mem.eql(u8, suf, "down_proj")) return .{ .eid = eid, .is_up = false };
    return null;
}

fn loadTfq5MoeLayer(
    gpa: std.mem.Allocator,
    device: mtl.Device,
    dir: []const u8,
    layer_idx: usize,
    e0: usize,
    el: usize,
    remote: ?*RemotePool,
    total_bytes: *usize,
) !Tfq5Moe {
    var sb: [64]u8 = undefined;
    const fname = try std.fmt.bufPrint(&sb, "moe_L{d:0>2}.tffp5", .{layer_idx});
    var raw = try ShardHandle.openRaw(gpa, dir, fname, remote);
    defer raw.deinit();

    var hdr: Tfp5Header = undefined;
    try raw.readExact(0, std.mem.asBytes(&hdr));
    if (hdr.magic != 0x35504654 or hdr.version != 5) return error.Tfq5BadHeader;

    const metas = try gpa.alloc(Tfp5TensorMeta, hdr.num_tensors);
    defer gpa.free(metas);
    try raw.readExact(hdr.off_meta, std.mem.sliceAsBytes(metas));

    const Sel = struct {
        meta_idx: usize,
        local_e: usize,
        is_up: bool,
        word_off: u64,
        word_count: u64,
        sc_off: u32,
        sc_count: u32,
    };
    var sels: std.ArrayList(Sel) = .empty;
    defer sels.deinit(gpa);
    try sels.ensureTotalCapacity(gpa, el * 2);

    var tot_words: u64 = 0;
    var tot_scales: u64 = 0;
    var tot_susv: u64 = 0;
    var all_r6: bool = true;
    for (metas, 0..) |*m, mi| {
        const p = parseTfq5ExpertName(m.nameSlice()) orelse continue;
        if (p.eid < e0 or p.eid >= e0 + el) continue;
        if ((m.flags & 4) != 0) return error.Tfq5PerRowblkNotSupported;
        if (m.rate_x2 != 6) all_r6 = false;
        const sc_cnt: u32 = (m.R / 128) * (m.C / 128);
        try sels.append(gpa, .{
            .meta_idx = mi,
            .local_e = p.eid - e0,
            .is_up = p.is_up,
            .word_off = m.word_off,
            .word_count = m.word_count,
            .sc_off = m.sc_off,
            .sc_count = sc_cnt,
        });
        tot_words += m.word_count;
        tot_scales += sc_cnt;
        if (m.hasSu()) tot_susv += m.C;
        if (m.hasSv()) tot_susv += m.R;
    }
    if (sels.items.len != el * 2) return error.Tfq5MissingExperts;

    const w_bytes: usize = @intCast(tot_words * 4);
    const sc_bytes: usize = @intCast(tot_scales * 2);
    const sv_bytes: usize = @intCast(@max(tot_susv * 2, 64));
    const desc_bytes: usize = el * @sizeOf(Tfq5ExpertDesc);

    const w_buf = try device.buffer(@max(w_bytes, 64), opt_shared);
    errdefer w_buf.deinit();
    const sc_buf = try device.buffer(@max(sc_bytes, 64), opt_shared);
    errdefer sc_buf.deinit();
    const sv_buf = try device.buffer(sv_bytes, opt_shared);
    errdefer sv_buf.deinit();
    const up_d_buf = try device.buffer(@max(desc_bytes, 64), opt_shared);
    errdefer up_d_buf.deinit();
    const dn_d_buf = try device.buffer(@max(desc_bytes, 64), opt_shared);
    errdefer dn_d_buf.deinit();

    const up_descs = up_d_buf.slice(Tfq5ExpertDesc, el);
    const dn_descs = dn_d_buf.slice(Tfq5ExpertDesc, el);
    @memset(up_descs, .{});
    @memset(dn_descs, .{});

    // 1. Coalesced streaming of weights sorted by file offset (typically 1 single readParallel per layer!)
    std.mem.sort(Sel, sels.items, {}, struct {
        fn lt(_: void, a: Sel, b: Sel) bool {
            return a.word_off < b.word_off;
        }
    }.lt);
    var dst_w_word: u64 = 0;
    var si: usize = 0;
    while (si < sels.items.len) {
        const span_file_word = sels.items[si].word_off;
        const span_dst_word = dst_w_word;
        var span_words: u64 = 0;
        var sj = si;
        while (sj < sels.items.len and sels.items[sj].word_off == span_file_word + span_words) : (sj += 1) {
            const it = sels.items[sj];
            const d_ptr = if (it.is_up) &up_descs[it.local_e] else &dn_descs[it.local_e];
            d_ptr.word_off = dst_w_word;
            d_ptr.rate_x2 = metas[it.meta_idx].rate_x2;
            d_ptr.flags = metas[it.meta_idx].flags;
            dst_w_word += it.word_count;
            span_words += it.word_count;
        }
        try raw.readParallel(hdr.off_weights + span_file_word * 4, w_buf.contents()[@intCast(span_dst_word * 4) .. @intCast((span_dst_word + span_words) * 4)]);
        si = sj;
    }

    // 2. Coalesced streaming of scales sorted by sc_off
    std.mem.sort(Sel, sels.items, {}, struct {
        fn lt(_: void, a: Sel, b: Sel) bool {
            return a.sc_off < b.sc_off;
        }
    }.lt);
    var dst_sc: u32 = 0;
    si = 0;
    while (si < sels.items.len) {
        const span_file_sc = sels.items[si].sc_off;
        const span_dst_sc = dst_sc;
        var span_cnt: u32 = 0;
        var sj = si;
        while (sj < sels.items.len and sels.items[sj].sc_off == span_file_sc + span_cnt) : (sj += 1) {
            const it = sels.items[sj];
            const d_ptr = if (it.is_up) &up_descs[it.local_e] else &dn_descs[it.local_e];
            d_ptr.sc_off = dst_sc;
            dst_sc += it.sc_count;
            span_cnt += it.sc_count;
        }
        try raw.readParallel(hdr.off_scales + @as(u64, span_file_sc) * 2, sc_buf.contents()[@as(usize, span_dst_sc) * 2 .. @as(usize, span_dst_sc + span_cnt) * 2]);
        si = sj;
    }

    // 3. Copy local su/sv vectors (full layer su_sv is only ~12 MiB -> single fast read + pack local!)
    const full_susv_bytes: usize = @intCast(hdr.off_weights - hdr.off_su_sv);
    if (tot_susv > 0 and full_susv_bytes > 0) {
        const tmp_sv = try gpa.alloc(u8, full_susv_bytes);
        defer gpa.free(tmp_sv);
        try raw.readParallel(hdr.off_su_sv, tmp_sv);
        var dst_sv_h: u32 = 0;
        for (sels.items) |it| {
            const m = &metas[it.meta_idx];
            const d_ptr = if (it.is_up) &up_descs[it.local_e] else &dn_descs[it.local_e];
            if (m.hasSu()) {
                const nb = @as(usize, m.C) * 2;
                @memcpy(sv_buf.contents()[@as(usize, dst_sv_h) * 2 ..][0..nb], tmp_sv[@as(usize, m.su_off) * 2 ..][0..nb]);
                d_ptr.su_off = dst_sv_h;
                dst_sv_h += m.C;
            }
            if (m.hasSv()) {
                const nb = @as(usize, m.R) * 2;
                @memcpy(sv_buf.contents()[@as(usize, dst_sv_h) * 2 ..][0..nb], tmp_sv[@as(usize, m.sv_off) * 2 ..][0..nb]);
                d_ptr.sv_off = dst_sv_h;
                dst_sv_h += m.R;
            }
        }
    }

    total_bytes.* += w_bytes + sc_bytes + sv_bytes + desc_bytes * 2;
    return .{
        .weights = w_buf,
        .scales = sc_buf,
        .su_sv = sv_buf,
        .up_descs = up_d_buf,
        .down_descs = dn_d_buf,
        .uniform_r6 = all_r6,
    };
}

pub fn load(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, dir: []const u8, c: *const cfg.Config, tp: cfg.Tp, max_layers: ?u32) !Weights {
    const n_layers: usize = @min(@as(usize, max_layers orelse c.layers), @as(usize, c.layers));
    const remote_spec = platform.c.getenv("ERGO_REMOTE_SHARDS") orelse platform.c.getenv("GLM_AX_REMOTE_SHARDS");
    var remote_pool: ?RemotePool = if (remote_spec) |s| RemotePool.parse(std.mem.span(s)) else null;
    defer if (remote_pool) |*rp| rp.deinit();
    const rp_ptr: ?*RemotePool = if (remote_pool) |*rp| rp else null;
    if (rp_ptr != null) std.log.info("ergo weights: remote shards enabled across {d} TB5 link(s)", .{remote_pool.?.nlinks});

    var total_bytes: usize = 0;

    var idx_cache: ?IndexShardCache = if (c.is_tfq5) try IndexShardCache.init(gpa, io, dir, rp_ptr) else null;
    defer if (idx_cache) |*ic| ic.deinit();
    const tfq5_lut: ?mtl.Buffer = if (c.is_tfq5) try loadTfq5Lut(gpa, io, device, dir, &total_bytes) else null;
    errdefer if (tfq5_lut) |b| b.deinit();
    if (c.is_tfq5) std.log.info("ergo weights: TFQ5 mode active (Ergo-TFQ-Balanced, experts [{d},{d}), shared=[{d},{d}) tp={})", .{ tp.e0, tp.e1, tp.s0, tp.s1, tp.shared_tp });

    var sh1_mxfp4: ?ShardHandle = if (!c.is_tfq5) try ShardHandle.open(gpa, dir, "model-00001-of-00065.safetensors", rp_ptr) else null;
    defer if (sh1_mxfp4) |*s| s.deinit();

    const sh_emb: *const ShardHandle = if (idx_cache) |*ic| try ic.shardFor("tok_embeddings.weight") else &sh1_mxfp4.?;
    const sh_norm: *const ShardHandle = if (idx_cache) |*ic| try ic.shardFor("norm.weight") else &sh1_mxfp4.?;
    const sh_head: *const ShardHandle = if (idx_cache) |*ic| try ic.shardFor("output.weight") else &sh1_mxfp4.?;

    const embed = if (tp.has_embed) try sh_emb.loadFull(device, "tok_embeddings.weight", &total_bytes) else null;
    errdefer if (embed) |b| b.deinit();
    const norm = try sh_norm.loadFull(device, "norm.weight", &total_bytes);
    errdefer norm.deinit();
    const want_head = (n_layers == c.layers or platform.c.getenv("ERGO_LOAD_HEAD") != null);
    const use_head_q8 = want_head and platform.c.getenv("ERGO_NO_TP_HEAD") == null and platform.c.getenv("ERGO_NO_Q8_HEAD") == null;
    var head: ?mtl.Buffer = null;
    var head_q8_w: ?mtl.Buffer = null;
    var head_q8_s: ?mtl.Buffer = null;
    var head_v0: u32 = 0;
    var head_v1: u32 = 0;
    if (use_head_q8) {
        if (tp.on()) {
            const half_v: u32 = c.vocab / 2;
            head_v0 = if (tp.rank == 0) 0 else half_v;
            head_v1 = if (tp.rank == 0) half_v else c.vocab;
        } else {
            head_v0 = 0;
            head_v1 = c.vocab;
        }
        const hq = try loadHeadQ8Slice(gpa, device, sh_head, head_v0, head_v1, c.hidden, &total_bytes);
        head_q8_w = hq.w;
        head_q8_s = hq.s;
        if (tp.has_head and platform.c.getenv("ERGO_HEAD_CHECK") != null) head = try sh_head.loadFull(device, "output.weight", &total_bytes);
    } else if (tp.has_head and want_head) {
        head = try sh_head.loadFull(device, "output.weight", &total_bytes);
    }
    errdefer if (head) |b| b.deinit();
    errdefer if (head_q8_w) |b| b.deinit();
    errdefer if (head_q8_s) |b| b.deinit();

    const layers = try gpa.alloc(Layer, n_layers);
    var loaded: usize = 0;
    errdefer {
        var tmp = Weights{ .gpa = gpa, .embed = embed, .norm = norm, .head = head, .tfq5_lut = tfq5_lut, .layers = layers[0..loaded] };
        tmp.deinit();
        gpa.free(layers);
    }

    var nb: [128]u8 = undefined;
    var sb: [64]u8 = undefined;
    const h: usize = c.hidden;
    const hd: usize = c.head_dim;
    const el: usize = tp.localExperts();
    const e0: usize = tp.e0;

    const single_tfq_q4_def = c.is_tfq5 and (!tp.on()) and (platform.c.getenv("ERGO_DENSE_Q8") == null) and (platform.c.getenv("ERGO_NO_Q4_DENSE") == null);
    const use_q4_attn = single_tfq_q4_def or (platform.c.getenv("ERGO_DENSE_Q4") != null) or (platform.c.getenv("ERGO_ATTN_Q4") != null);
    const use_q4_shared = single_tfq_q4_def or (platform.c.getenv("ERGO_DENSE_Q4") != null) or (platform.c.getenv("ERGO_SHARED_Q4") != null);
    const use_q4_dense = use_q4_shared;
    const use_q8_attn = use_q4_attn or ((platform.c.getenv("ERGO_NO_Q8_DENSE") == null) and (platform.c.getenv("ERGO_NO_Q8_ATTN") == null));
    const use_q8_shared = use_q4_shared or ((platform.c.getenv("ERGO_NO_Q8_DENSE") == null) and (platform.c.getenv("ERGO_NO_Q8_SHARED") == null));
    if (use_q4_attn or use_q4_shared) std.log.info("ergo weights: Q4_0 dense active (attn={}, shared={}, dense0={})", .{ use_q4_attn, use_q4_shared, use_q4_dense });
    const cpu_q8_tmp: []u8 = if (use_q8_attn or use_q8_shared) try gpa.alloc(u8, @max(@as(usize, c.shared_inter), (@as(usize, tp.localQ()) + 2 * @as(usize, tp.localKv())) * hd) * h * 2) else &.{};
    defer if (cpu_q8_tmp.len > 0) gpa.free(cpu_q8_tmp);
    for (0..n_layers) |i| {
        var sh_layer: ?ShardHandle = if (!c.is_tfq5) try ShardHandle.open(gpa, dir, try std.fmt.bufPrint(&sb, "model-{d:0>5}-of-00065.safetensors", .{i + 2}), rp_ptr) else null;
        defer if (sh_layer) |*s| s.deinit();
        const getSh = struct {
            fn f(ic: *?IndexShardCache, sl: *const ?ShardHandle, nm: []const u8) !*const ShardHandle {
                if (ic.*) |*cache| return try cache.shardFor(nm);
                return &sl.*.?;
            }
        }.f;

        const k_an = try std.fmt.bufPrint(&nb, "layers.{d}.attention_norm.weight", .{i});
        const attn_norm = try (try getSh(&idx_cache, &sh_layer, k_an)).loadFull(device, k_an, &total_bytes);
        const k_pan = try std.fmt.bufPrint(&nb, "layers.{d}.post_attention_norm.weight", .{i});
        const post_attn_norm = try (try getSh(&idx_cache, &sh_layer, k_pan)).loadFull(device, k_pan, &total_bytes);
        const k_pag = try std.fmt.bufPrint(&nb, "layers.{d}.post_attention_residual.scale", .{i});
        const attn_gates = try buildResidualGates(gpa, device, try getSh(&idx_cache, &sh_layer, k_pag), k_pag, h, &total_bytes);
        const k_fn = try std.fmt.bufPrint(&nb, "layers.{d}.ffn_norm.weight", .{i});
        const ffn_norm = try (try getSh(&idx_cache, &sh_layer, k_fn)).loadFull(device, k_fn, &total_bytes);
        const k_pfn = try std.fmt.bufPrint(&nb, "layers.{d}.post_ffn_norm.weight", .{i});
        const post_ffn_norm = try (try getSh(&idx_cache, &sh_layer, k_pfn)).loadFull(device, k_pfn, &total_bytes);
        const k_pfg = try std.fmt.bufPrint(&nb, "layers.{d}.post_ffn_residual.scale", .{i});
        const ffn_gates = try buildResidualGates(gpa, device, try getSh(&idx_cache, &sh_layer, k_pfg), k_pfg, h, &total_bytes);
        const k_qn = try std.fmt.bufPrint(&nb, "layers.{d}.attention.q_norm.weight", .{i});
        const q_norm = try (try getSh(&idx_cache, &sh_layer, k_qn)).loadFull(device, k_qn, &total_bytes);
        const k_kn = try std.fmt.bufPrint(&nb, "layers.{d}.attention.k_norm.weight", .{i});
        const k_norm = try (try getSh(&idx_cache, &sh_layer, k_kn)).loadFull(device, k_kn, &total_bytes);

        const k_wqkv = try std.fmt.bufPrint(&nb, "layers.{d}.attention.wqkv.weight", .{i});
        const sh_wqkv = try getSh(&idx_cache, &sh_layer, k_wqkv);
        var wqkv: mtl.Buffer = undefined;
        var wqkv_s_off: usize = 0;
        if (use_q8_attn) {
            const qm = try loadWqkvPackedQ8(device, sh_wqkv, k_wqkv, c, tp, cpu_q8_tmp, use_q4_attn, &total_bytes);
            wqkv = qm.buf;
            wqkv_s_off = qm.s_off;
        } else {
            wqkv = try loadWqkvSliced(device, sh_wqkv, k_wqkv, c, tp, &total_bytes);
        }
        const k_wo = try std.fmt.bufPrint(&nb, "layers.{d}.attention.wo.weight", .{i});
        const sh_wo = try getSh(&idx_cache, &sh_layer, k_wo);
        var wo: mtl.Buffer = undefined;
        var wo_s_off: usize = 0;
        if (use_q8_attn) {
            const qm = try loadColSlicedPackedQ8(gpa, device, sh_wo, k_wo, h, @as(usize, c.heads) * hd, @as(usize, tp.q0) * hd, @as(usize, tp.q1) * hd, cpu_q8_tmp, use_q4_attn, &total_bytes);
            wo = qm.buf;
            wo_s_off = qm.s_off;
        } else {
            wo = try loadColSlicedBf16(gpa, device, sh_wo, k_wo, h, @as(usize, c.heads) * hd, @as(usize, tp.q0) * hd, @as(usize, tp.q1) * hd, &total_bytes);
        }

        const ffn: Ffn = if (c.isDense(i)) blk: {
            const k_up = try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.up.weight", .{i});
            const sh_up = try getSh(&idx_cache, &sh_layer, k_up);
            if (use_q4_dense) {
                const dl: usize = tp.localDense();
                const dtmp = try gpa.alloc(u8, dl * h * 2);
                defer gpa.free(dtmp);
                const e_up = try sh_up.entry(k_up);
                try sh_up.readParallel(sh_up.data_start + e_up.begin + @as(usize, tp.d0) * h * 2, dtmp);
                const qu = try quantizeCpuPacked(device, @ptrCast(@alignCast(dtmp.ptr)), dl, h, false, h, 0, true, &total_bytes);
                const k_dn = try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.down.weight", .{i});
                const sh_dn = try getSh(&idx_cache, &sh_layer, k_dn);
                const qd = try loadColSlicedPackedQ8(gpa, device, sh_dn, k_dn, h, c.dense_inter, tp.d0, tp.d1, dtmp, true, &total_bytes);
                break :blk .{ .dense = .{ .up = qu.buf, .up_s_off = qu.s_off, .down = qd.buf, .down_s_off = qd.s_off, .is_q4 = true } };
            }
            const up = try sh_up.loadSlice(device, k_up, @as(usize, tp.d0) * h * 2, @as(usize, tp.localDense()) * h * 2, &total_bytes);
            const k_dn = try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.down.weight", .{i});
            const sh_dn = try getSh(&idx_cache, &sh_layer, k_dn);
            const down = try loadColSlicedBf16(gpa, device, sh_dn, k_dn, h, c.dense_inter, tp.d0, tp.d1, &total_bytes);
            break :blk .{ .dense = .{ .up = up, .down = down } };
        } else blk: {
            const k_rt = try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.gate_kernel", .{i});
            const router = try loadTransposedRouter(gpa, device, try getSh(&idx_cache, &sh_layer, k_rt), k_rt, h, c.experts, &total_bytes);
            const k_rb = try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.router_bias", .{i});
            const router_bias = try (try getSh(&idx_cache, &sh_layer, k_rb)).loadFull(device, k_rb, &total_bytes);

            const en_per = h * 4;
            const k_en = try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.expert_output_norm.scale", .{i});
            const exp_norm = try (try getSh(&idx_cache, &sh_layer, k_en)).loadSlice(device, k_en, e0 * en_per, el * en_per, &total_bytes);

            var up_p: ?mtl.Buffer = null;
            var up_s: ?mtl.Buffer = null;
            var down_p: ?mtl.Buffer = null;
            var down_s: ?mtl.Buffer = null;
            var tfq5_moe: ?Tfq5Moe = null;
            if (c.is_tfq5) {
                tfq5_moe = try loadTfq5MoeLayer(gpa, device, dir, i, e0, el, rp_ptr, &total_bytes);
            } else {
                const sh = &sh_layer.?;
                const mi: usize = c.moe_inter;
                const up_p_per = mi * (h / 2);
                const up_s_per = mi * (h / 32);
                const dn_p_per = h * (mi / 2);
                const dn_s_per = h * (mi / 32);
                const k_upp = try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.up_proj", .{i});
                up_p = try sh.loadSlice(device, k_upp, e0 * up_p_per, el * up_p_per, &total_bytes);
                const k_ups = try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.up_proj_scale", .{i});
                up_s = try sh.loadSlice(device, k_ups, e0 * up_s_per, el * up_s_per, &total_bytes);
                const k_dnp = try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.down_proj", .{i});
                down_p = try sh.loadSlice(device, k_dnp, e0 * dn_p_per, el * dn_p_per, &total_bytes);
                const k_dns = try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.down_proj_scale", .{i});
                down_s = try sh.loadSlice(device, k_dns, e0 * dn_s_per, el * dn_s_per, &total_bytes);
            }

            const shared: ?SharedExpert = if (tp.has_shared) sh_blk: {
                const k_su = try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.shared_up_proj", .{i});
                const sh_su = try getSh(&idx_cache, &sh_layer, k_su);
                var su: mtl.Buffer = undefined;
                var su_s_off: usize = 0;
                if (use_q8_shared) {
                    const qm = try loadTransposedColSlicedPackedQ8(device, sh_su, k_su, h, c.shared_inter, tp.s0, tp.s1, cpu_q8_tmp, use_q4_shared, &total_bytes);
                    su = qm.buf;
                    su_s_off = qm.s_off;
                } else {
                    su = try loadTransposedSlicedBf16(gpa, device, sh_su, k_su, h, c.shared_inter, 0, h, tp.s0, tp.s1, &total_bytes);
                }
                const k_sd = try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.shared_down_proj", .{i});
                const sh_sd = try getSh(&idx_cache, &sh_layer, k_sd);
                var sd: mtl.Buffer = undefined;
                var sd_s_off: usize = 0;
                if (use_q8_shared) {
                    const qm = try loadTransposedRowSlicedPackedQ8(device, sh_sd, k_sd, c.shared_inter, tp.s0, tp.s1, h, cpu_q8_tmp, use_q4_shared, &total_bytes);
                    sd = qm.buf;
                    sd_s_off = qm.s_off;
                } else {
                    sd = try loadTransposedSlicedBf16(gpa, device, sh_sd, k_sd, c.shared_inter, h, tp.s0, tp.s1, 0, h, &total_bytes);
                }
                const k_sn = try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.shared_expert_output_norm.scale", .{i});
                const sn = try (try getSh(&idx_cache, &sh_layer, k_sn)).loadFull(device, k_sn, &total_bytes);
                break :sh_blk .{ .up = su, .up_s_off = su_s_off, .down = sd, .down_s_off = sd_s_off, .is_q4 = use_q4_shared, .norm = sn };
            } else null;

            break :blk .{ .moe = .{
                .router = router,
                .router_bias = router_bias,
                .up_p = up_p,
                .up_s = up_s,
                .down_p = down_p,
                .down_s = down_s,
                .tfq5 = tfq5_moe,
                .exp_norm = exp_norm,
                .shared = shared,
            } };
        };

        layers[i] = .{
            .attn_norm = attn_norm,
            .post_attn_norm = post_attn_norm,
            .attn_gates = attn_gates,
            .ffn_norm = ffn_norm,
            .post_ffn_norm = post_ffn_norm,
            .ffn_gates = ffn_gates,
            .q_norm = q_norm,
            .k_norm = k_norm,
            .wqkv = wqkv,
            .wqkv_s_off = wqkv_s_off,
            .wqkv_q4 = use_q4_attn,
            .wo = wo,
            .wo_s_off = wo_s_off,
            .wo_q4 = use_q4_attn,
            .ffn = ffn,
        };
        loaded += 1;
        if (loaded % 8 == 0 or loaded == n_layers) {
            std.log.info("ergo rank {d}: loaded {d}/{d} layers ({d:.2} GiB)", .{ tp.rank, loaded, n_layers, @as(f64, @floatFromInt(total_bytes)) / (1 << 30) });
        }
    }

    return .{
        .gpa = gpa,
        .embed = embed,
        .norm = norm,
        .head = head,
        .head_q8_w = head_q8_w,
        .head_q8_s = head_q8_s,
        .head_v0 = head_v0,
        .head_v1 = head_v1,
        .tfq5_lut = tfq5_lut,
        .layers = layers,
        .resident_bytes = total_bytes,
    };
}

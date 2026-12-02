//! Tandem (layer-pipeline) parallelism for glm_ax over two Macs: the main layers in blocks (cfg.Tandem), each block
//! on one rank. Rank 0 drives: a forward runs its own blocks and hands the rows (the fp32 residual, the rows after the
//! next layer's input norm, and the key lists when the next block starts on a layer without an indexer) to the
//! peer for its blocks; the tail's rank (final norm, head, MTP layer) returns the normed rows and logits. Every layer
//! runs the single Mac's kernels on the same rows: the output is the single Mac's, bit for bit.
//! The link is a registered window with two receive and two send slots by parity and a flag word: over MCDMA
//! (tp_settings JSON, as --speed-up), or in-process (both ranks in one process: the one-Mac check). Waits spin.
const std = @import("std");
const builtin = @import("builtin");
const mtl = @import("metal");
const platform = @import("sys");
const fabric = @import("fabric");
const settings = @import("../flashnext/tp_settings.zig");
const cfg = @import("config.zig");
const st = @import("state.zig");
const fwd = @import("forward.zig");
const Model = @import("model.zig").Model;

pub const Op = enum(u32) { hello = 1, create, destroy, hop, result, mtp, mtp_result, stop, bye };
/// Flags of a hop, result or MTP message.
pub const F = struct {
    pub const all: u32 = 1; // every row's logits (a verify window's), else the last row's
    pub const head: u32 = 2; // logits wanted
    pub const hidden: u32 = 4; // the normed rows wanted (the draft head's input)
    pub const keys: u32 = 8; // the hop carries the rows' key lists (the next block starts on a shared layer)
    pub const ref: u32 = 16; // MTP: its hidden rows are the tail's own s.hid of that scratch (from row `block`)
    pub const big: u32 = 32; // the prompt scratch (rows past a decode window)
    pub const failed: u32 = 64; // a result: the peer failed this forward
    pub const mtp: u32 = 128; // a prompt chunk's hop: the MTP layer absorbs it after the tail
    pub const lazy: u32 = 256; // a forward whose blocks each rank commits ahead, behind a shared event
};

/// A message's head; the payload follows (sizes implied by op, rows and flags).
pub const Head = extern struct { op: u32, stream: u32 = 0, start: u32 = 0, rows: u32 = 0, block: u32 = 0, flags: u32 = 0, a: u64 = 0, b: u64 = 0, bytes: u64 = 0 };

const PAGE = 16384;
fn pages(n: usize) usize {
    return (n + PAGE - 1) / PAGE * PAGE;
}
/// [flags page][recv 0][recv 1][page][send 0][page][send 1]: a page before each send slot (MCDMA's message head).
const Layout = struct {
    slot: usize,
    fn recv(l: Layout, x: u64) usize {
        return PAGE + @as(usize, @intCast(x % 2)) * l.slot;
    }
    fn send(l: Layout, x: u64) usize {
        return PAGE + 2 * l.slot + PAGE + @as(usize, @intCast(x % 2)) * (l.slot + PAGE);
    }
    fn window(l: Layout) usize {
        return l.send(1) + l.slot;
    }
};
const FLAG = 0; // u64: the last message landed here
const ACK = 64; // u64: the last of this rank's messages the peer has read (its slot free again)

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

threadlocal var raised = false;
fn raise() void {
    if (raised) return;
    if (builtin.os.tag == .macos) _ = platform.c.pthread_set_qos_class_self_np(.USER_INTERACTIVE, 0);
    raised = true;
}

/// What the window's bytes cross by: MCDMA, or a copy into the other in-process rank's window.
const Wire = union(enum) {
    mcdma: struct { ep: *fabric.mcdma.Endpoint, rd: fabric.rdma.Rdma, peer: u32 },
    local: *Link,
};

pub const Stats = struct {
    runs: u64 = 0,
    hops_out: u64 = 0,
    hops_in: u64 = 0,
    bytes_out: u64 = 0,
    wait_ns: u64 = 0, // spinning for the peer's message
    send_ns: u64 = 0, // copying into the window and posting
    gpu_s: f64 = 0, // this rank's blocks
    wall_ns: u64 = 0, // rank 0's forwards, end to end
    peer_gpu_s: f64 = 0, // the peer's GPU seconds so far, from its last result
    mbs: u64 = 0, // micro-batches through the pipeline, and their wall from start to outputs
    mb_ns: u64 = 0,
    last_mbs: usize = 0,
    last_rows: usize = 0,
    last_busy: [2]f64 = .{ 0, 0 }, // the last forward's GPU busy fraction here and on the peer
    blk: BlockStats = .{},
};

/// Where this rank's blocks' time goes (seconds summed, the worst kept): encoding on the critical path, the rows'
/// arrival to the commit (or to the event's signal for a block committed ahead), commit to scheduled, scheduled to
/// completed, commit to the GPU's start, the GPU's own span.
pub const BlockStats = struct {
    n: u64 = 0,
    encode: f64 = 0,
    recv_commit: f64 = 0,
    commit_sched: f64 = 0,
    sched_done: f64 = 0,
    commit_gpu: f64 = 0,
    gpu: f64 = 0,
    worst_sched_done: f64 = 0,
    worst_commit_gpu: f64 = 0,
    ahead: u64 = 0, // blocks committed ahead (GLM_AX_TANDEM_LAZY): their "commit" is the event's signal

    fn note(b: *BlockStats, tm: fwd.BlockTimes, encode: f64, recv_at: ?f64, ahead: bool) void {
        b.n += 1;
        b.encode += encode;
        if (recv_at) |r| b.recv_commit += @max(0, tm.commit - r);
        b.commit_sched += @max(0, tm.scheduled - tm.commit);
        b.sched_done += @max(0, tm.done - tm.scheduled);
        b.commit_gpu += @max(0, tm.gpu_start - tm.commit);
        b.gpu += tm.gpu_end - tm.gpu_start;
        b.worst_sched_done = @max(b.worst_sched_done, tm.done - tm.scheduled);
        b.worst_commit_gpu = @max(b.worst_commit_gpu, tm.gpu_start - tm.commit);
        if (ahead) b.ahead += 1;
    }
};

pub const Link = struct {
    gpa: std.mem.Allocator,
    rank: u32,
    l: Layout,
    win: []u8,
    owned_win: ?[]align(PAGE) u8 = null,
    wire: Wire = undefined,
    sent: u64 = 0,
    got: u64 = 0,
    stop: std.atomic.Value(bool) = .init(false),
    failed: std.atomic.Value(bool) = .init(false),
    stats: Stats = .{},
    /// Rank 0: the next stream id its caches get.
    next_id: u32 = 1,
    log: bool = false,
    /// When the last message was taken (fwd.upNow seconds): a block's rows arrived then.
    recv_at: f64 = 0,
    /// GLM_AX_TANDEM_LAZY: the shared event this rank's blocks committed ahead wait on, its last value given.
    event: ?mtl.SharedEvent = null,
    ev_value: u64 = 0,
    /// The residency set's hook for the caches this rank makes as a follower (the one-Mac harness).
    resident: ?mtl.ResidencySet.Follow = null,
    /// GLM_AX_TANDEM_LAZY rounds: the second micro-batch's own decode-window scratch (both commit at once).
    extra: ?st.Scratch = null,

    /// The largest message for prompt chunks of `rows` rows (the hop) and decode windows (results, MTP).
    pub fn bytesFor(c: *const cfg.Config, rows: usize) usize {
        const h: usize = c.hidden;
        // a hop: its head, the segment table, the MTP tokens (a prompt chunk's, on the hop to the tail), the ids, the
        // fp32 residual, the normed rows and the key lists
        const hop = @sizeOf(Head) + max_segs * 12 + rows * (4 + 4 + h * 4 + h * 2 + @as(usize, c.i_topk) * 4);
        // a result: a window's normed rows and logits (a prompt chunk's carry its last row only)
        const res = @sizeOf(Head) + st.window_rows * (h * 2 + @as(usize, c.vocab) * 2);
        // an MTP request (tokens and a window's rows) and its reply
        const mtp_req = @sizeOf(Head) + st.window_rows * (4 + h * 2);
        return @max(@max(hop, res), mtp_req);
    }

    /// Two in-process ranks' links (the one-Mac check): each one's messages copied into the other's window.
    pub fn initLocalPair(gpa: std.mem.Allocator, bytes: usize) ![2]*Link {
        var out: [2]*Link = undefined;
        for (&out, 0..) |*k, r| {
            k.* = try gpa.create(Link);
            const l: Layout = .{ .slot = pages(bytes) };
            const w = try gpa.alignedAlloc(u8, .fromByteUnits(PAGE), l.window());
            @memset(w[0..PAGE], 0);
            k.*.* = .{ .gpa = gpa, .rank = @intCast(r), .l = l, .win = w, .owned_win = w, .log = std.c.getenv("GLM_AX_TANDEM_LOG") != null };
        }
        out[0].wire = .{ .local = out[1] };
        out[1].wire = .{ .local = out[0] };
        return out;
    }

    /// Rank `rank`'s link to the peer named in `settings_path` (tp_settings.zig's JSON; one link). Rank 1 starts
    /// first; both processes stay attached to a terminal (Local Network permission).
    pub fn initMcdma(gpa: std.mem.Allocator, io: std.Io, settings_path: []const u8, rank: u32, bytes: usize) !*Link {
        const l: Layout = .{ .slot = pages(bytes) };
        const text = try std.Io.Dir.cwd().readFileAlloc(io, settings_path, gpa, .limited(1 << 20));
        const s = try settings.read(gpa, text);
        if (s.rank > 1 or s.links.len != 1) return error.GlmTandemTwoRanksOneLink;
        if (s.rank != rank) return error.GlmTandemSettingsRank;
        const lib = try gpa.dupeSentinel(u8, s.library, 0);
        std.log.info("glm_ax tandem: rank {d}: connecting to rank {d} over {s} ({s}), a {d:.1} MiB window", .{ s.rank, 1 - s.rank, s.links[0].device, s.links[0].via, @as(f64, @floatFromInt(l.window())) / (1 << 20) });
        const ep = try fabric.mcdma.Endpoint.create(gpa, lib, .{ .rank = s.rank, .ranks = 2, .window_bytes = l.window(), .staging_bytes = 4 << 20, .links = s.links, .timeout_ns = 60 * std.time.ns_per_s, .connect_timeout_ns = 300 * std.time.ns_per_s });
        errdefer ep.deinit();
        const k = try gpa.create(Link);
        const rd = ep.rdma();
        k.* = .{ .gpa = gpa, .rank = s.rank, .l = l, .win = rd.window(), .wire = .{ .mcdma = .{ .ep = ep, .rd = rd, .peer = 1 - s.rank } }, .log = std.c.getenv("GLM_AX_TANDEM_LOG") != null };
        std.log.info("glm_ax tandem: rank {d}: connected", .{s.rank});
        return k;
    }

    pub fn deinit(k: *Link) void {
        k.stop.store(true, .release);
        if (k.event) |e| e.deinit();
        if (k.extra) |*x| x.deinit();
        switch (k.wire) {
            .mcdma => |x| {
                x.rd.flush() catch {};
                x.ep.deinit();
            },
            .local => {},
        }
        if (k.owned_win) |w| k.gpa.free(w);
        k.gpa.destroy(k);
    }

    fn word(k: *const Link, off: usize) *u64 {
        return @ptrCast(@alignCast(k.win.ptr + off));
    }

    /// Spin until this rank's word at `off` reaches `value` (a stop or a failed link ends it). `idle`: a follower
    /// between requests: after about a second of spinning it naps 50 us a turn (an idle server costs no core).
    fn reach(k: *Link, off: usize, value: u64) !void {
        return k.reachIdle(off, value, false);
    }

    fn reachIdle(k: *Link, off: usize, value: u64, idle: bool) !void {
        raise();
        var spins: u64 = 0;
        while (@atomicLoad(u64, k.word(off), .acquire) < value) {
            if (k.stop.load(.acquire)) return error.GlmTandemStopped;
            if (k.failed.load(.acquire)) return error.GlmTandemLinkFailed;
            spins += 1;
            if (spins % 65536 == 0) switch (k.wire) {
                .mcdma => |x| {
                    var buf: [256]u8 = undefined;
                    if (x.ep.peerStatus(x.peer, &buf)) |why| {
                        std.log.err("glm_ax tandem: rank {d}: the link to the peer is down: {s}", .{ k.rank, why });
                        k.failed.store(true, .release);
                        return error.GlmTandemLinkFailed;
                    }
                },
                .local => |p| if (p.failed.load(.acquire)) return error.GlmTandemLinkFailed,
            };
            if (idle and spins > 20_000_000) {
                const ts: std.c.timespec = .{ .sec = 0, .nsec = 50_000 };
                _ = std.c.nanosleep(&ts, null);
            } else std.atomic.spinLoopHint();
        }
    }

    fn post(k: *Link, local: usize, remote: usize, len: usize, flag: usize, value: u64) !void {
        switch (k.wire) {
            .mcdma => |x| try x.ep.writeSignalFrom(x.peer, local, remote, len, flag, value),
            .local => |p| {
                @memcpy(p.win[remote..][0..len], k.win[local..][0..len]);
                @atomicStore(u64, p.word(flag), value, .release);
            },
        }
    }

    fn signal(k: *Link, off: usize, value: u64) !void {
        switch (k.wire) {
            .mcdma => |x| try x.rd.signal(x.peer, off, value),
            .local => |p| @atomicStore(u64, p.word(off), value, .release),
        }
    }

    /// A message: its head, then `parts` back to back.
    pub fn send(k: *Link, head: Head, parts: []const []const u8) !void {
        raise();
        const t0 = nowNs();
        defer k.stats.send_ns += nowNs() - t0;
        var h = head;
        var total: usize = @sizeOf(Head);
        for (parts) |p| total += p.len;
        if (total > k.l.slot) {
            std.log.err("glm_ax tandem: rank {d}: a {s} message of {d} bytes is past the window's {d}-byte slot", .{ k.rank, if (std.enums.fromInt(Op, head.op)) |o| @tagName(o) else "?", total, k.l.slot });
            return error.GlmTandemMessageTooLarge;
        }
        h.bytes = total;
        const x = k.sent + 1;
        // the slot of this parity is free once the peer has read message x - 2
        if (x > 2) try k.reach(ACK, x - 2);
        const at = k.l.send(x);
        @memcpy(k.win[at..][0..@sizeOf(Head)], std.mem.asBytes(&h));
        var o: usize = at + @sizeOf(Head);
        for (parts) |p| {
            @memcpy(k.win[o..][0..p.len], p);
            o += p.len;
        }
        try k.post(at, k.l.recv(x), total, FLAG, x);
        k.sent = x;
        k.stats.bytes_out += total;
    }

    /// The next message's head and payload (valid until `done`). `idle`: a follower's wait between requests
    /// (counted apart from a forward's waits).
    pub fn recv(k: *Link, idle: bool) !struct { head: Head, body: []const u8 } {
        const t0 = nowNs();
        try k.reachIdle(FLAG, k.got + 1, idle);
        if (!idle) k.stats.wait_ns += nowNs() - t0;
        k.got += 1;
        k.recv_at = fwd.upNow();
        const at = k.l.recv(k.got);
        const h = std.mem.bytesToValue(Head, k.win[at..][0..@sizeOf(Head)]);
        if (h.bytes < @sizeOf(Head) or h.bytes > k.l.slot) return error.GlmTandemBadMessage;
        if (h.op == @intFromEnum(Op.bye)) {
            const why = k.win[at + @sizeOf(Head) .. at + h.bytes];
            std.log.err("glm_ax tandem: rank {d}: the peer (rank {d}) exited during startup: {s}", .{ k.rank, 1 - k.rank, why });
            k.failed.store(true, .release);
            return error.GlmTandemPeerExited;
        }
        return .{ .head = h, .body = k.win[at + @sizeOf(Head) .. at + h.bytes] };
    }

    /// The last message read: its slot goes back to the peer.
    pub fn done(k: *Link) !void {
        try k.signal(ACK, k.got);
    }

    /// Both ranks' block lists, layer counts and MTP heads compared at connect; returns the peer's MTP flag.
    pub fn hello(k: *Link, t: *const cfg.Tandem, layers: u32, has_mtp: bool) !bool {
        try k.send(.{ .op = @intFromEnum(Op.hello), .a = t.digest(), .b = (@as(u64, layers) << 8) | @intFromBool(has_mtp), .stream = k.rank }, &.{});
        const m = try k.recv(true);
        defer k.done() catch {};
        if (m.head.op != @intFromEnum(Op.hello) or m.head.a != t.digest() or (m.head.b >> 8) != layers or m.head.stream != 1 - k.rank) {
            std.log.err("glm_ax tandem: the peer runs other blocks, another layer count or the same rank: start both with the same GLM_AX_TANDEM_BLOCKS and model, ranks 0 and 1", .{});
            return error.GlmTandemPeerMismatch;
        }
        return (m.head.b & 1) != 0;
    }
};

fn bytesOf(comptime T: type, buf: mtl.Buffer, off: usize, n: usize) []u8 {
    return (buf.contents() + off)[0 .. n * @sizeOf(T)];
}

/// Rank 0's cache hook (st.cache_hook): every cache made or freed here is made or freed on the peer by id.
pub fn hook(k: *Link) st.Hook {
    return .{ .ctx = k, .f = hookFn };
}

fn hookFn(ctx: *anyopaque, cache: *st.Cache, made: bool) void {
    const k: *Link = @ptrCast(@alignCast(ctx));
    if (made) {
        cache.tp_id = k.next_id;
        k.next_id +%= 1;
        k.send(.{ .op = @intFromEnum(Op.create), .stream = cache.tp_id, .a = cache.capacity }, &.{}) catch |err| {
            std.log.err("glm_ax tandem: the peer missed a cache: {s}", .{@errorName(err)});
            k.failed.store(true, .release);
        };
    } else {
        k.send(.{ .op = @intFromEnum(Op.destroy), .stream = cache.tp_id }, &.{}) catch |err| std.log.warn("glm_ax tandem: the peer kept a freed cache: {s}", .{@errorName(err)});
    }
}

/// The pipeline's steps: the layer blocks in order, then (when the tail's rank is not the last block's) a step of
/// no layers on the tail's rank: the final norm and head (the MTP layer after them) on the residual handed back.
pub fn steps(t: *const cfg.Tandem) usize {
    return t.n + @intFromBool(t.tail_rank != t.blocks[t.n - 1].rank);
}
fn rankAt(t: *const cfg.Tandem, j: usize) u32 {
    return if (j < t.n) t.blocks[j].rank else t.tail_rank;
}
fn layersAt(t: *const cfg.Tandem, j: usize) [2]usize {
    if (j < t.n) return .{ t.blocks[j].lo, t.blocks[j].hi };
    const l = t.blocks[t.n - 1].hi;
    return .{ l, l };
}
fn isTail(t: *const cfg.Tandem, j: usize) bool {
    return j + 1 == steps(t);
}

/// Whether step `j`'s first layer has no indexer (it reads the key lists the layer before listed).
fn needsKeys(m: *const Model, j: usize) bool {
    const t = &m.tandem.?;
    if (j >= t.n) return false;
    const lo = t.blocks[j].lo;
    return lo > 0 and !m.config.full.isSet(lo);
}

fn envOn(name: [*:0]const u8) bool {
    const v = std.c.getenv(name) orelse return true;
    return v[0] != '0';
}
/// GLM_AX_TANDEM_MB (on unless 0): a shared decode round's streams in two micro-batches through the pipeline in
/// turn; GLM_AX_TANDEM_OVERLAP (on unless 0): a prompt's chunks two in flight; GLM_AX_TANDEM_PRE (on unless 0): a
/// rank's next block encoded while it waits for the rows.
pub fn microOn() bool {
    return envOn("GLM_AX_TANDEM_MB");
}
pub fn overlapOn() bool {
    return envOn("GLM_AX_TANDEM_OVERLAP");
}
fn preOn() bool {
    return envOn("GLM_AX_TANDEM_PRE");
}
/// GLM_AX_TANDEM_LAZY=1 (off by default): a decode forward's blocks (one window, or a shared round's two
/// micro-batches, each on its own scratch) are encoded and committed ahead on each rank in the pipeline's order, each
/// behind a shared event the host signals once its rows are in place (no commit, no encode between the rows'
/// arrival and the GPU's start).
pub fn lazyOn() bool {
    const v = std.c.getenv("GLM_AX_TANDEM_LAZY") orelse return false;
    return v[0] == '1';
}

/// A block committed now and spun on to completion, its times noted (`encode`: seconds spent encoding it on the
/// critical path; `recv`: its rows arrived by message just before).
fn runTimed(k: *Link, cb: mtl.CommandBuffer, encode: f64, recv: bool) !f64 {
    var tm: fwd.BlockTimes = .{};
    const g = try fwd.finishBlock(cb, &tm, true);
    k.stats.blk.note(tm, encode, if (recv) k.recv_at else null, false);
    return g;
}

fn eventOf(k: *Link, m: *const Model) !mtl.SharedEvent {
    if (k.event) |e| return e;
    k.event = try m.device.sharedEvent();
    k.ev_value = k.event.?.value();
    return k.event.?;
}

/// The second micro-batch's own decode-window scratch (lazy rounds: both micro-batches' blocks are committed at once).
fn extraOf(k: *Link, m: *const Model, capacity: usize) !*st.Scratch {
    if (k.extra) |*x| if (x.capacity >= capacity) return x;
    if (k.extra) |*x| x.deinit();
    k.extra = try st.Scratch.init(m.device, &m.config, capacity, st.window_rows);
    if (k.resident) |f| mtl.resident.fields.apply(&k.extra.?, f, true);
    return &k.extra.?;
}

const max_segs = st.window_rows;

/// A micro-batch: rows of one or more streams that pass the pipeline together (a decode window's streams, or one
/// prompt chunk). Rank 0's: its scratch, the caller's scratch its outputs go to (`dst`, rows from `r0`), and what
/// the tail gives back.
const Mb = struct {
    segs: [max_segs]fwd.Seg = undefined,
    nsegs: usize = 0,
    n: usize = 0,
    r0: usize = 0,
    ids: []const u32 = &.{},
    s: *st.Scratch = undefined,
    dst: *st.Scratch = undefined,
    out: fwd.Out = .{},
    /// A prompt chunk: the tail's last normed row goes to the stream's cache.hidden (as the single Mac's feed copies
    /// it); `mtp`: the MTP layer's tokens for the chunk's rows, run on the tail's rank after the tail.
    feed: bool = false,
    /// Part of several streams' round (runMany): each stream's normed rows go to its cache's hidden.
    many: bool = false,
    mtp: []const u32 = &.{},
    pre: ?mtl.CommandBuffer = null,
    pre_block: usize = 0,
    t0: u64 = 0,

    fn list(mb: *const Mb) []const fwd.Seg {
        return mb.segs[0..mb.nsegs];
    }
};

fn flagsOf(out: fwd.Out) u32 {
    return (if (out.all) F.all else 0) | (if (out.head) F.head else 0) | (if (out.hidden != null) F.hidden else 0);
}

fn encodeStep(m: *const Model, s: *st.Scratch, segs: []const fwd.Seg, j: usize, out: fwd.Out, wait: ?mtl.SharedEvent, value: u64) !mtl.CommandBuffer {
    const t = &m.tandem.?;
    const r = layersAt(t, j);
    return fwd.encodeBlock(m, s, segs, r[0], r[1], .{ .embed = j == 0, .tail = isTail(t, j), .out = out, .wait = wait, .wait_value = value });
}

/// The step's command buffer: the one encoded ahead for it, else encoded now.
fn blockCb(m: *const Model, mb: *Mb, j: usize, out: fwd.Out, encode: *f64) !mtl.CommandBuffer {
    encode.* = 0;
    if (mb.pre) |cb| {
        mb.pre = null;
        if (mb.pre_block == j) return cb;
        cb.release();
    }
    const e0 = fwd.upNow();
    defer encode.* = fwd.upNow() - e0;
    return encodeStep(m, mb.s, mb.list(), j, out, null, 0);
}

/// This rank's next step of the micro-batch (j), encoded while the peer runs the one before it.
fn preEncode(m: *const Model, k: *const Link, mb: *Mb, j: usize, out: fwd.Out) void {
    const t = &m.tandem.?;
    if (!preOn() or j >= steps(t) or rankAt(t, j) != k.rank) return;
    if (mb.pre) |cb| cb.release();
    mb.pre = encodeStep(m, mb.s, mb.list(), j, out, null, 0) catch null;
    mb.pre_block = j;
}

/// The hop of micro-batch `i` (of `count`) to step `j`: its segments (stream id, start, rows), the MTP tokens (on
/// the hop to the tail), the rows' ids, fp32 residual, normed rows and (when needed) key lists.
fn sendHop(m: *const Model, k: *Link, mb: *const Mb, i: usize, count: usize, j: usize, flags: u32) !void {
    const t = &m.tandem.?;
    const h: usize = m.config.hidden;
    const n = mb.n;
    const s = mb.s;
    var sg: [max_segs * 3]u32 = undefined;
    for (mb.list(), 0..) |g, x| {
        sg[3 * x] = g.cache.tp_id;
        sg[3 * x + 1] = @intCast(g.start);
        sg[3 * x + 2] = @intCast(g.n);
    }
    const keys = needsKeys(m, j);
    const kbytes: []const u8 = if (keys) bytesOf(u32, s.keys, 0, n * m.config.i_topk) else &.{};
    const big: u32 = if (n > st.window_rows) F.big else 0;
    const mtp_toks: []const u32 = if (isTail(t, j)) mb.mtp else &.{};
    try k.send(.{ .op = @intFromEnum(Op.hop), .stream = @intCast(count), .rows = @intCast(n), .block = @intCast(j), .start = @intCast(mtp_toks.len), .a = i, .b = mb.nsegs, .flags = flags | big | (if (keys) F.keys else 0) | (if (mtp_toks.len > 0) F.mtp else 0) }, &.{ std.mem.sliceAsBytes(sg[0 .. 3 * mb.nsegs]), std.mem.sliceAsBytes(mtp_toks), bytesOf(u32, s.ids, 0, n), bytesOf(f32, s.resid, 0, n * h), bytesOf(u16, s.x, 0, n * h), kbytes });
    k.stats.hops_out += 1;
}

/// A hop's segments (as the receiving rank's caches), MTP tokens and rows' state into `s`.
fn takeHop(m: *const Model, s: *st.Scratch, head: Head, body: []const u8, segs: []fwd.Seg, caches: ?*const std.AutoHashMapUnmanaged(u32, *st.Cache), mtp_out: []u32) !struct { nsegs: usize, nmtp: usize } {
    const c = &m.config;
    const h: usize = c.hidden;
    const n: usize = head.rows;
    const nsegs: usize = @intCast(head.b);
    const nmtp: usize = head.start;
    if (nsegs == 0 or nsegs > segs.len or nmtp > mtp_out.len) return error.GlmTandemBadMessage;
    var o: usize = 0;
    var rows: usize = 0;
    for (0..nsegs) |x| {
        const w = std.mem.bytesToValue([3]u32, body[o..][0..12]);
        o += 12;
        if (caches) |map| segs[x] = .{ .cache = map.get(w[0]) orelse return error.GlmTandemUnknownStream, .start = w[1], .n = w[2] };
        rows += w[2];
    }
    if (rows != n) return error.GlmTandemBadMessage;
    @memcpy(std.mem.sliceAsBytes(mtp_out[0..nmtp]), body[o..][0 .. nmtp * 4]);
    o += nmtp * 4;
    const idw = s.ids.slice(u32, n);
    @memcpy(std.mem.sliceAsBytes(idw), body[o..][0 .. n * 4]);
    o += n * 4;
    @memcpy(bytesOf(f32, s.resid, 0, n * h), body[o..][0 .. n * h * 4]);
    o += n * h * 4;
    @memcpy(bytesOf(u16, s.x, 0, n * h), body[o..][0 .. n * h * 2]);
    o += n * h * 2;
    if (head.flags & F.keys != 0) {
        @memcpy(bytesOf(u32, s.keys, 0, n * c.i_topk), body[o..][0 .. n * c.i_topk * 4]);
        o += n * c.i_topk * 4;
    }
    if (o != body.len) return error.GlmTandemBadMessage;
    return .{ .nsegs = nsegs, .nmtp = nmtp };
}

/// Rank 0: the tail's outputs for micro-batch `mb` (rows `hr` normed, `lr` logits) where `run` would leave them.
fn takeResult(m: *const Model, mb: *Mb, body: []const u8) !void {
    const c = &m.config;
    const h: usize = c.hidden;
    const n = mb.n;
    const out = mb.out;
    const hr: usize = if (out.hidden != null) (if (n <= st.window_rows) n else 1) else 0;
    const lr: usize = if (out.head) (if (out.all) n else 1) else 0;
    if (body.len != (hr * h + lr * c.vocab) * 2) return error.GlmTandemBadMessage;
    const hid = body[0 .. hr * h * 2];
    if (hr > 0) {
        if (mb.feed) {
            // the chunk's last row: the stream's draft-head input, as the single Mac's feed copies it
            @memcpy(mb.segs[0].cache.hidden.contents()[0 .. h * 2], hid[(hr - 1) * h * 2 ..][0 .. h * 2]);
        } else if (mb.many) {
            var r0: usize = 0;
            for (mb.list()) |g| {
                @memcpy(g.cache.hidden.contents()[0 .. g.n * h * 2], hid[r0 * h * 2 ..][0 .. g.n * h * 2]);
                r0 += g.n;
            }
        } else if (out.hidden) |hb| {
            @memcpy((hb.buf.contents() + hb.off + (n - hr) * h * 2)[0 .. hr * h * 2], hid);
        }
    }
    if (lr > 0) {
        const dst = if (out.all) bytesOf(u16, mb.dst.logits_all, mb.r0 * c.vocab * 2, lr * c.vocab) else bytesOf(u16, mb.segs[0].cache.logits, 0, c.vocab);
        @memcpy(dst, body[hr * h * 2 ..][0 .. lr * c.vocab * 2]);
    }
}

/// Rank 0 with the tail here: a micro-batch's tail ran on this rank's scratch. A round's rows are put at their
/// place in the caller's logits (`held`: rows parked meanwhile, as another micro-batch's tail reuses the scratch);
/// a prompt chunk's last normed row goes to the stream's draft-head input and the MTP layer absorbs the chunk.
fn tailHere(m: *const Model, mb: *Mb, held: []u16) !void {
    const c = &m.config;
    const h: usize = c.hidden;
    if (mb.many and mb.out.all and held.len > 0) {
        const rows = mb.s.logits_all.slice(u16, mb.n * c.vocab);
        @memcpy(held[mb.r0 * c.vocab ..][0 .. mb.n * c.vocab], rows);
    }
    if (mb.feed) {
        if (mb.out.hidden) |hb| @memcpy(mb.segs[0].cache.hidden.contents()[0 .. h * 2], (hb.buf.contents() + hb.off + (mb.n - 1) * h * 2)[0 .. h * 2]);
        if (mb.mtp.len > 0) try fwd.mtp(m, mb.s, mb.segs[0].cache, .{ .buf = mb.s.hid }, mb.mtp, mb.segs[0].start);
    }
}

fn finishStats(k: *Link, t0: u64, gpu0: f64, peer0: f64, mbs: []Mb) void {
    var rows: usize = 0;
    for (mbs) |*mb| rows += mb.n;
    const wall = nowNs() - t0;
    k.stats.runs += 1;
    k.stats.wall_ns += wall;
    k.stats.last_mbs = mbs.len;
    k.stats.last_rows = rows;
    k.stats.last_busy = .{ (k.stats.gpu_s - gpu0) * 1e9 / @as(f64, @floatFromInt(@max(wall, 1))), (k.stats.peer_gpu_s - peer0) * 1e9 / @as(f64, @floatFromInt(@max(wall, 1))) };
    if (k.stats.runs % 500 == 0 or k.log) logStats(k);
}

/// Rank 0's pipeline driver: each micro-batch from step 0 here, at most `limit` in flight, every hop served as it
/// comes (the peer runs micro-batch 1's block while this rank runs micro-batch 2's).
fn drive(m: *const Model, mbs: []Mb, limit: usize) !void {
    const k = m.link.?;
    const t = &m.tandem.?;
    const c = &m.config;
    const t0 = nowNs();
    const gpu0 = k.stats.gpu_s;
    const peer0 = k.stats.peer_gpu_s;
    defer {
        for (mbs) |*mb| if (mb.pre) |cb| {
            cb.release();
            mb.pre = null;
        };
        finishStats(k, t0, gpu0, peer0, mbs);
    }
    // a round's logits parked while its micro-batches' tails share the scratch (the tail on this rank)
    var held: []u16 = &.{};
    defer if (held.len > 0) k.gpa.free(held);
    if (mbs.len > 1 and mbs[0].many and t.tail_rank == k.rank) held = try k.gpa.alloc(u16, st.window_rows * @as(usize, c.vocab));
    var started: usize = 0;
    var finished: usize = 0;
    var inflight: usize = 0;
    errdefer k.failed.store(true, .release);
    while (finished < mbs.len) {
        while (inflight < limit and started < mbs.len) : (started += 1) {
            const mb = &mbs[started];
            mb.t0 = nowNs();
            fwd.tablesSegs(m, mb.s, mb.list(), mb.ids);
            var enc: f64 = 0;
            const g = try runTimed(k, try blockCb(m, mb, 0, mb.out, &enc), enc, false);
            k.stats.gpu_s += g;
            if (isTail(t, 0)) {
                try tailHere(m, mb, held);
                finished += 1;
                continue;
            }
            try sendHop(m, k, mb, started, mbs.len, 1, flagsOf(mb.out));
            preEncode(m, k, mb, 2, mb.out);
            inflight += 1;
        }
        if (finished == mbs.len) break;
        const msg = try k.recv(false);
        const head = msg.head;
        const i: usize = @intCast(head.a);
        if (i >= started) return error.GlmTandemOutOfStep;
        const mb = &mbs[i];
        switch (std.enums.fromInt(Op, head.op) orelse return error.GlmTandemBadMessage) {
            .hop => {
                k.stats.hops_in += 1;
                const j: usize = head.block;
                if (j >= steps(t) or rankAt(t, j) != k.rank) return error.GlmTandemOutOfStep;
                var segs: [max_segs]fwd.Seg = undefined;
                var toks: [1]u32 = undefined;
                _ = try takeHop(m, mb.s, head, msg.body, &segs, null, &toks);
                try k.done();
                fwd.tablesSegs(m, mb.s, mb.list(), mb.ids);
                var enc: f64 = 0;
                const g = try runTimed(k, try blockCb(m, mb, j, mb.out, &enc), enc, true);
                k.stats.gpu_s += g;
                if (isTail(t, j)) {
                    try tailHere(m, mb, held);
                    finished += 1;
                    inflight -= 1;
                    k.stats.mb_ns += nowNs() - mb.t0;
                    k.stats.mbs += 1;
                } else {
                    try sendHop(m, k, mb, i, mbs.len, j + 1, flagsOf(mb.out));
                    preEncode(m, k, mb, j + 2, mb.out);
                }
            },
            .result => {
                if (head.flags & F.failed != 0) {
                    try k.done();
                    return error.GlmTandemPeerFailed;
                }
                k.stats.peer_gpu_s = @bitCast(head.b);
                takeResult(m, mb, msg.body) catch |err| {
                    try k.done();
                    return err;
                };
                try k.done();
                finished += 1;
                inflight -= 1;
                k.stats.mb_ns += nowNs() - mb.t0;
                k.stats.mbs += 1;
            },
            else => return error.GlmTandemOutOfStep,
        }
    }
    if (held.len > 0) {
        var rows: usize = 0;
        for (mbs) |*mb| rows += mb.n;
        @memcpy(mbs[0].dst.logits_all.slice(u16, rows * c.vocab), held[0 .. rows * c.vocab]);
    }
}

/// Rank 0: `ids` at positions out.start.. through every step (this rank's here, the peer's there); the outputs
/// `run` would give (logits in cache.logits or s.logits_all, the normed rows in out.hidden) where run leaves them.
pub fn run(m: *const Model, s: *st.Scratch, cache: *st.Cache, ids: []const u32, out: fwd.Out) !void {
    const n = ids.len;
    if (n == 0 or n > s.rows) return error.GlmRowsExceeded;
    if (out.all and n > st.window_rows) return error.GlmRowsExceeded;
    var mb: [1]Mb = .{.{ .nsegs = 1, .n = n, .ids = ids, .s = s, .dst = s, .out = out }};
    mb[0].segs[0] = .{ .cache = cache, .start = out.start orelse cache.len, .n = n };
    const before = m.link.?.stats.gpu_s;
    defer s.last_gpu = m.link.?.stats.gpu_s - before;
    const t = &m.tandem.?;
    if (lazyOn() and n <= st.window_rows and steps(t) > 1) return driveLazy(m, &mb);
    return drive(m, &mb, 1);
}

/// Rank 0: several streams' decode windows (forward.runMany) in two micro-batches through the pipeline in turn
/// (GLM_AX_TANDEM_MB; one when off): every row's logits in s.logits_all, each stream's normed rows in its cache's
/// hidden, as runMany leaves them. Each micro-batch's rows give the bits they give in one window: every kernel of a
/// decode window is row-independent (the backend's exact width).
pub fn runMany(m: *const Model, s: *st.Scratch, segs: []const fwd.Seg, ids: []const u32, out: fwd.Out) !void {
    const k = m.link.?;
    const t = &m.tandem.?;
    const n = ids.len;
    if (segs.len > max_segs or n > st.window_rows) return error.GlmRowsExceeded;
    const split = microOn() and segs.len > 1;
    var mbs: [2]Mb = .{ .{ .s = s, .dst = s, .out = out }, .{ .s = s, .dst = s, .out = out } };
    var cut: usize = segs.len;
    if (split) {
        var acc: usize = 0;
        for (segs, 0..) |g, x| {
            acc += g.n;
            if (acc * 2 >= n) {
                cut = @min(x + 1, segs.len - 1);
                break;
            }
        }
    }
    var r0: usize = 0;
    for (segs, 0..) |g, x| {
        const mb = &mbs[if (x < cut) 0 else 1];
        if (mb.nsegs == 0) mb.r0 = r0;
        mb.segs[mb.nsegs] = g;
        mb.nsegs += 1;
        mb.n += g.n;
        r0 += g.n;
    }
    mbs[0].ids = ids[0..mbs[0].n];
    mbs[1].ids = ids[mbs[0].n..];
    const count: usize = if (mbs[1].nsegs > 0) 2 else 1;
    var o = out;
    o.all = true;
    for (mbs[0..count]) |*mb| {
        mb.out = o;
        mb.many = true;
    }
    const before = k.stats.gpu_s;
    defer s.last_gpu = k.stats.gpu_s - before;
    if (lazyOn() and steps(t) > 1) {
        // each micro-batch its own scratch: both are committed at once
        if (count == 2) mbs[1].s = try extraOf(k, m, s.capacity);
        return driveLazy(m, mbs[0..count]);
    }
    return drive(m, mbs[0..count], count);
}

/// Rank 0: a prompt's chunks (ends: each chunk's end in `ids`, as the single Mac's feed cuts them), two in flight
/// through the pipeline (GLM_AX_TANDEM_OVERLAP; one when off): chunk k + 1's first block here while chunk k runs on
/// the peer. Each chunk's arithmetic is the single Mac's (the same rows, the same layers in order: a chunk's block j
/// runs after the chunk before's block j on every rank). The MTP layer absorbs each chunk on the tail's rank after
/// it (`mtp`); the last chunk's last row's logits land in cache.logits, its normed row in cache.hidden.
/// `head`: the tail's rank has the head (a GLM_LAYERS check without one: only the layers run).
pub fn feed(m: *const Model, big: *st.Scratch, small: *st.Scratch, cache: *st.Cache, ids: []const u32, ends: []const usize, mtp_on: bool, head: bool) !void {
    const k = m.link.?;
    if (ends.len == 0) return;
    const mbs = try k.gpa.alloc(Mb, ends.len);
    defer k.gpa.free(mbs);
    const base = cache.len;
    var at: usize = 0;
    for (mbs, ends) |*mb, end| {
        const n = end - at;
        const s = if (n > st.window_rows) big else small;
        mb.* = .{ .nsegs = 1, .n = n, .ids = ids[at..end], .s = s, .dst = s, .feed = true, .out = if (head) .{ .head = true, .hidden = .{ .buf = s.hid } } else .{ .head = false } };
        mb.segs[0] = .{ .cache = cache, .start = base + at, .n = n };
        // the MTP layer's rows: each row with a known next token (the prompt's last row has none yet)
        const known = if (end < ids.len) n else n - 1;
        if (head and mtp_on and m.config.mtp > 0 and known > 0) mb.mtp = ids[at + 1 .. at + 1 + known];
        at = end;
    }
    const limit: usize = if (overlapOn()) 2 else 1;
    try drive(m, mbs, limit);
}

/// Rank 0 without the tail: the MTP layer on the tail's rank (`hidden`: this scratch's s.hid rows, which the tail
/// holds too, or rows sent along); its normed rows (a window's) into s.hid and the last row's logits into
/// s.logits_all, as forward.mtp leaves them.
pub fn mtp(m: *const Model, s: *st.Scratch, cache: *st.Cache, hidden: fwd.B, tokens: []const u32, start: usize) !void {
    const k = m.link.?;
    const c = &m.config;
    const h: usize = c.hidden;
    const n = tokens.len;
    if (n == 0 or n > s.rows) return error.GlmRowsExceeded;
    const big = s.rows > st.window_rows;
    const is_ref = hidden.buf.contents() == s.hid.contents();
    if (!is_ref and n > st.window_rows) return error.UnsupportedGlmTandem;
    const content: []const u8 = if (is_ref) &.{} else (hidden.buf.contents() + hidden.off)[0 .. n * h * 2];
    try k.send(.{ .op = @intFromEnum(Op.mtp), .stream = cache.tp_id, .start = @intCast(start), .rows = @intCast(n), .block = @intCast(if (is_ref) hidden.off / (h * 2) else 0), .flags = (if (is_ref) F.ref else 0) | (if (big) F.big else 0) }, &.{ std.mem.sliceAsBytes(tokens), content });
    const msg = try k.recv(false);
    defer k.done() catch {};
    if (msg.head.op != @intFromEnum(Op.mtp_result)) return error.GlmTandemOutOfStep;
    if (msg.head.flags & F.failed != 0) return error.GlmTandemPeerFailed;
    const back = n <= st.window_rows;
    const want: usize = if (back) (n * h + c.vocab) * 2 else 0;
    if (msg.body.len != want) return error.GlmTandemBadMessage;
    if (back) {
        @memcpy(bytesOf(u16, s.hid, 0, n * h), msg.body[0 .. n * h * 2]);
        @memcpy(bytesOf(u16, s.logits_all, 0, c.vocab), msg.body[n * h * 2 ..][0 .. c.vocab * 2]);
    }
}

/// A lazy forward's plan on one rank: its steps of every micro-batch in the pipeline's order (step-major, then by
/// micro-batch: the order the rows arrive in), each one's command buffer and event value.
const Plan = struct {
    const cap = cfg.max_blocks * 2;
    mb: [cap]u8 = undefined,
    step: [cap]u8 = undefined,
    cb: [cap]?mtl.CommandBuffer = @splat(null),
    val: [cap]u64 = @splat(0),
    n: usize = 0,

    fn make(t: *const cfg.Tandem, rank: u32, count: usize) Plan {
        var p: Plan = .{};
        for (0..steps(t)) |j| if (rankAt(t, j) == rank) for (0..count) |i| {
            p.mb[p.n] = @intCast(i);
            p.step[p.n] = @intCast(j);
            p.n += 1;
        };
        return p;
    }

    /// Every entry from `from` on, encoded and committed: each behind the event (its value), none run until its
    /// rows are in place.
    fn commitFrom(p: *Plan, m: *const Model, k: *Link, mbs: []Mb, from: usize) !void {
        const ev = try eventOf(k, m);
        for (from..p.n) |e| {
            if (p.cb[e] != null) continue;
            const mb = &mbs[p.mb[e]];
            k.ev_value += 1;
            p.val[e] = k.ev_value;
            p.cb[e] = try encodeStep(m, mb.s, mb.list(), p.step[e], mb.out, ev, p.val[e]);
            p.cb[e].?.commit();
        }
    }

    /// A failed forward: every wait let go, every buffer dropped.
    fn drop(p: *Plan, k: *Link) void {
        var top: u64 = 0;
        for (p.cb[0..p.n], p.val[0..p.n]) |cb, v| if (cb != null) {
            top = @max(top, v);
        };
        if (top > 0) if (k.event) |e| e.set(top);
        for (p.cb[0..p.n]) |*cb| if (cb.*) |x| {
            x.release();
            cb.* = null;
        };
    }
};

/// A step committed ahead: its rows are in place, the event lets it go; spun on to completion.
fn letGo(k: *Link, cb: mtl.CommandBuffer, value: u64) !f64 {
    var tm: fwd.BlockTimes = .{};
    tm.commit = fwd.upNow();
    k.event.?.set(value);
    const g = try fwd.finishBlock(cb, &tm, false);
    k.stats.blk.note(tm, 0, k.recv_at, true);
    return g;
}

/// A step committed now (its rows already here), spun on.
fn runNow(m: *const Model, k: *Link, mb: *Mb, j: usize, recv: bool) !f64 {
    const e0 = fwd.upNow();
    const cb = try encodeStep(m, mb.s, mb.list(), j, mb.out, null, 0);
    const enc = fwd.upNow() - e0;
    return runTimed(k, cb, enc, recv);
}

/// Rank 0, GLM_AX_TANDEM_LAZY: a decode window, or a shared round's micro-batches (each on its own scratch),
/// through the pipeline with this rank's steps committed ahead in the order their rows will arrive.
fn driveLazy(m: *const Model, mbs: []Mb) !void {
    const k = m.link.?;
    const t = &m.tandem.?;
    const c = &m.config;
    const t0 = nowNs();
    const gpu0 = k.stats.gpu_s;
    const peer0 = k.stats.peer_gpu_s;
    var plan = Plan.make(t, k.rank, mbs.len);
    defer plan.drop(k);
    errdefer k.failed.store(true, .release);
    defer finishStats(k, t0, gpu0, peer0, mbs);
    var held: []u16 = &.{};
    defer if (held.len > 0) k.gpa.free(held);
    if (mbs.len > 1 and t.tail_rank == k.rank) held = try k.gpa.alloc(u16, st.window_rows * @as(usize, c.vocab));
    for (mbs) |*mb| fwd.tablesSegs(m, mb.s, mb.list(), mb.ids);
    // step 0 of every micro-batch now (its rows are its tokens), the rest behind the event
    for (0..mbs.len) |e| {
        plan.cb[e] = try encodeStep(m, mbs[e].s, mbs[e].list(), 0, mbs[e].out, null, 0);
        plan.cb[e].?.commit();
    }
    try plan.commitFrom(m, k, mbs, mbs.len);
    const flags = flagsOf(mbs[0].out) | F.lazy;
    for (0..plan.n) |e| {
        const i: usize = plan.mb[e];
        const j: usize = plan.step[e];
        const mb = &mbs[i];
        const cb = plan.cb[e].?;
        plan.cb[e] = null;
        if (j == 0) {
            var tm: fwd.BlockTimes = .{};
            k.stats.gpu_s += try fwd.finishBlock(cb, &tm, false);
            k.stats.blk.note(tm, 0, null, false);
        } else {
            const msg = try k.recv(false);
            if (msg.head.op == @intFromEnum(Op.result) and msg.head.flags & F.failed != 0) {
                try k.done();
                cb.release();
                return error.GlmTandemPeerFailed;
            }
            if (msg.head.op != @intFromEnum(Op.hop) or msg.head.a != i or msg.head.block != j) {
                cb.release();
                return error.GlmTandemOutOfStep;
            }
            k.stats.hops_in += 1;
            var segs: [max_segs]fwd.Seg = undefined;
            var toks: [1]u32 = undefined;
            _ = try takeHop(m, mb.s, msg.head, msg.body, &segs, null, &toks);
            try k.done();
            k.stats.gpu_s += try letGo(k, cb, plan.val[e]);
        }
        if (isTail(t, j)) try tailHere(m, mb, held) else try sendHop(m, k, mb, i, mbs.len, j + 1, flags);
    }
    // the tail on the peer: each micro-batch's outputs back, in order
    if (t.tail_rank != k.rank) for (mbs, 0..) |*mb, i| {
        const msg = try k.recv(false);
        defer k.done() catch {};
        if (msg.head.op != @intFromEnum(Op.result) or msg.head.a != i) return error.GlmTandemOutOfStep;
        if (msg.head.flags & F.failed != 0) return error.GlmTandemPeerFailed;
        k.stats.peer_gpu_s = @bitCast(msg.head.b);
        try takeResult(m, mb, msg.body);
    };
    if (held.len > 0) {
        var rows: usize = 0;
        for (mbs) |*mb| rows += mb.n;
        @memcpy(mbs[0].dst.logits_all.slice(u16, rows * c.vocab), held[0 .. rows * c.vocab]);
    }
}

/// The outputs a rank-1 step gives for the hop's flags (its scratch's normed rows, the rows' logits).
fn outOf(head: Head, s: *st.Scratch, nsegs: usize) fwd.Out {
    const want_hidden = head.flags & F.hidden != 0;
    return .{ .all = head.flags & F.all != 0, .head = head.flags & F.head != 0, .hidden = if (want_hidden and nsegs == 1) fwd.B{ .buf = s.hid } else null };
}

/// Rank 1 at the tail: micro-batch `i`'s outputs back to rank 0.
fn sendResult(m: *const Model, k: *Link, mb: *const Mb, i: usize, flags: u32) !void {
    const c = &m.config;
    const h: usize = c.hidden;
    const n = mb.n;
    const s = mb.s;
    const out = mb.out;
    const hr: usize = if (flags & F.hidden != 0) (if (n <= st.window_rows) n else 1) else 0;
    const lr: usize = if (out.head) (if (out.all) n else 1) else 0;
    const hid: []const u8 = bytesOf(u16, s.hid, (n - hr) * h * 2, hr * h);
    const logits: []const u8 = if (lr == 0) &.{} else if (out.all) bytesOf(u16, s.logits_all, 0, lr * c.vocab) else bytesOf(u16, mb.segs[0].cache.logits, 0, c.vocab);
    try k.send(.{ .op = @intFromEnum(Op.result), .rows = @intCast(n), .a = i, .b = @bitCast(k.stats.gpu_s), .flags = flags }, &.{ hid, logits });
}

/// Rank 1, GLM_AX_TANDEM_LAZY: a lazy forward from its first hop (micro-batch 0's, already taken into `s0`): each
/// micro-batch's first step here run as its rows come, every later step committed ahead in the pipeline's order.
fn stepLazy(m: *const Model, k: *Link, s0: *st.Scratch, segs0: []const fwd.Seg, head0: Head, caches: *const std.AutoHashMapUnmanaged(u32, *st.Cache)) !void {
    const t = &m.tandem.?;
    const count: usize = @max(1, @min(2, head0.stream));
    var mbs: [2]Mb = .{ .{}, .{} };
    mbs[0] = .{ .nsegs = segs0.len, .n = head0.rows, .s = s0, .dst = s0, .out = outOf(head0, s0, segs0.len) };
    @memcpy(mbs[0].segs[0..segs0.len], segs0);
    var plan = Plan.make(t, k.rank, count);
    defer plan.drop(k);
    const flags_of = head0.flags & (F.all | F.head | F.hidden | F.lazy);
    for (0..plan.n) |e| {
        const i: usize = plan.mb[e];
        const j: usize = plan.step[e];
        const mb = &mbs[i];
        if (e == 0) {
            if (i != 0 or j != head0.block) return error.GlmTandemOutOfStep;
            // micro-batch 0's first step: its rows are here; with one micro-batch, the rest committed behind it
            const c0 = try encodeStep(m, mb.s, mb.list(), j, mb.out, null, 0);
            var tm: fwd.BlockTimes = .{};
            tm.commit = fwd.upNow();
            c0.commit();
            if (count == 1) try plan.commitFrom(m, k, &mbs, 1);
            k.stats.gpu_s += try fwd.finishBlock(c0, &tm, false);
            k.stats.blk.note(tm, 0, k.recv_at, false);
        } else if (e < count) {
            // micro-batch i's first hop: its segments and rows, then every later step of both committed ahead
            const msg = try k.recv(false);
            if (msg.head.op != @intFromEnum(Op.hop) or msg.head.a != i or msg.head.block != j) return error.GlmTandemOutOfStep;
            const s = try extraOf(k, m, s0.capacity);
            mb.s = s;
            mb.dst = s;
            var toks: [1]u32 = undefined;
            const got = try takeHop(m, s, msg.head, msg.body, &mb.segs, caches, &toks);
            try k.done();
            k.stats.hops_in += 1;
            mb.nsegs = got.nsegs;
            mb.n = msg.head.rows;
            mb.out = outOf(msg.head, s, got.nsegs);
            fwd.tablesSegs(m, s, mb.list(), s.ids.slice(u32, mb.n));
            const ci = try encodeStep(m, s, mb.list(), j, mb.out, null, 0);
            var tm: fwd.BlockTimes = .{};
            tm.commit = fwd.upNow();
            ci.commit();
            try plan.commitFrom(m, k, &mbs, count);
            k.stats.gpu_s += try fwd.finishBlock(ci, &tm, false);
            k.stats.blk.note(tm, 0, k.recv_at, false);
        } else {
            const msg = try k.recv(false);
            if (msg.head.op != @intFromEnum(Op.hop) or msg.head.a != i or msg.head.block != j) return error.GlmTandemOutOfStep;
            var segs: [max_segs]fwd.Seg = undefined;
            var toks: [1]u32 = undefined;
            _ = try takeHop(m, mb.s, msg.head, msg.body, &segs, null, &toks);
            try k.done();
            k.stats.hops_in += 1;
            const cb = plan.cb[e].?;
            plan.cb[e] = null;
            k.stats.gpu_s += try letGo(k, cb, plan.val[e]);
        }
        if (isTail(t, j)) try sendResult(m, k, mb, i, flags_of) else try sendHop(m, k, mb, i, count, j + 1, flags_of);
    }
    if (k.log and k.stats.blk.n % 64 < plan.n) logStats(k);
}

fn logStats(k: *Link) void {
    const x = k.stats;
    const b = x.blk;
    const bn: f64 = @floatFromInt(@max(b.n, 1));
    std.log.info("glm_ax tandem rank {d} blocks: {d} ({d} committed ahead); a block: encode {d:.3} ms, rows' arrival to commit {d:.3} ms, commit to scheduled {d:.3} ms, scheduled to done {d:.3} ms (worst {d:.1}), commit to GPU start {d:.3} ms (worst {d:.1}), GPU {d:.3} ms", .{ k.rank, b.n, b.ahead, 1e3 * b.encode / bn, 1e3 * b.recv_commit / bn, 1e3 * b.commit_sched / bn, 1e3 * b.sched_done / bn, 1e3 * b.worst_sched_done, 1e3 * b.commit_gpu / bn, 1e3 * b.worst_commit_gpu, 1e3 * b.gpu / bn });
    const runs: f64 = @floatFromInt(@max(x.runs, 1));
    std.log.info("glm_ax tandem: {d} forwards: {d:.2} ms a forward ({d:.2} ms a micro-batch), {d:.2} ms of this rank's GPU, {d:.2} ms waiting for the peer, {d:.2} ms posting; the last ({d} rows, {d} micro-batches): GPU busy {d:.0}% here, {d:.0}% on the peer; {d} hops out, {d} in, {d:.1} MiB sent", .{ x.runs, @as(f64, @floatFromInt(x.wall_ns)) / 1e6 / runs, @as(f64, @floatFromInt(x.mb_ns)) / 1e6 / @as(f64, @floatFromInt(@max(x.mbs, 1))), x.gpu_s * 1e3 / runs, @as(f64, @floatFromInt(x.wait_ns)) / 1e6 / runs, @as(f64, @floatFromInt(x.send_ns)) / 1e6 / runs, x.last_rows, x.last_mbs, 100 * x.last_busy[0], 100 * x.last_busy[1], x.hops_out, x.hops_in, @as(f64, @floatFromInt(x.bytes_out)) / (1 << 20) });
}

/// Rank 1's micro-batch slots: the next step encoded ahead, for the segments it was encoded for.
const Ahead = struct { cb: ?mtl.CommandBuffer = null, block: usize = 0, sig: u64 = 0 };

fn segSig(segs: []const fwd.Seg) u64 {
    var h = std.hash.Wyhash.init(segs.len);
    for (segs) |g| {
        h.update(std.mem.asBytes(&g.cache.tp_id));
        h.update(std.mem.asBytes(&g.start));
        h.update(std.mem.asBytes(&g.n));
    }
    return h.final();
}

/// Rank 1: rank 0's operations until it stops or this rank's link does. `small`, `big`: its decode-window and
/// prompt scratches (as large as rank 0's context).
pub fn follow(m: *const Model, small: *st.Scratch, big: *st.Scratch, k: *Link) !void {
    const gpa = k.gpa;
    const c = &m.config;
    const h: usize = c.hidden;
    var caches: std.AutoHashMapUnmanaged(u32, *st.Cache) = .empty;
    var ahead: [64]Ahead = @splat(.{});
    defer {
        for (&ahead) |*x| if (x.cb) |cb| cb.release();
        var it = caches.valueIterator();
        while (it.next()) |x| {
            x.*.deinitQuiet();
            gpa.destroy(x.*);
        }
        caches.deinit(gpa);
    }
    const staging = try m.device.buffer(st.window_rows * h * 2, mtl.ResourceOptions.shared);
    defer staging.deinit();
    var set: st.Owned = .empty;
    for (0..c.layers + c.mtp) |i| if (m.weights.has(i)) set.set(i);
    var toks: [st.prompt_rows_max]u32 = undefined;
    while (true) {
        const msg = k.recv(true) catch |err| return if (err == error.GlmTandemStopped) {} else err;
        const head = msg.head;
        const op = std.enums.fromInt(Op, head.op) orelse return error.GlmTandemBadMessage;
        switch (op) {
            .stop => {
                try k.done();
                return;
            },
            .hello => try k.done(),
            .create => {
                defer k.done() catch {};
                const cache = try gpa.create(st.Cache);
                cache.* = st.Cache.initWith(m.device, c, @intCast(head.a), set) catch |err| {
                    gpa.destroy(cache);
                    std.log.err("glm_ax tandem rank {d}: a {d}-position cache: {s}", .{ k.rank, head.a, @errorName(err) });
                    k.failed.store(true, .release);
                    return err;
                };
                cache.tp_id = head.stream;
                if (k.resident) |f| cache.setResident(f);
                if (head.a > small.capacity) std.log.warn("glm_ax tandem rank {d}: rank 0's {d}-position stream is past this rank's context {d}: start both with the same --context", .{ k.rank, head.a, small.capacity });
                try caches.put(gpa, head.stream, cache);
            },
            .destroy => {
                defer k.done() catch {};
                if (caches.fetchRemove(head.stream)) |e| {
                    e.value.deinitQuiet();
                    gpa.destroy(e.value);
                }
            },
            .hop => {
                const n: usize = head.rows;
                const s = if (head.flags & F.big != 0) big else small;
                const i: usize = @intCast(head.a);
                var segs: [max_segs]fwd.Seg = undefined;
                const got = takeHop(m, s, head, msg.body, &segs, &caches, &toks) catch |err| {
                    try k.done();
                    try k.send(.{ .op = @intFromEnum(Op.result), .a = i, .flags = F.failed }, &.{});
                    return err;
                };
                try k.done();
                k.stats.hops_in += 1;
                const list = segs[0..got.nsegs];
                fwd.tablesSegs(m, s, list, s.ids.slice(u32, n));
                if (head.flags & F.lazy != 0) {
                    stepLazy(m, k, s, list, head, &caches) catch |err| {
                        std.log.err("glm_ax tandem rank {d}: a lazy window: {s}", .{ k.rank, @errorName(err) });
                        k.send(.{ .op = @intFromEnum(Op.result), .a = i, .flags = F.failed }, &.{}) catch {};
                        return err;
                    };
                } else try stepFrom(m, k, s, list, head, toks[0..got.nmtp], if (i < ahead.len) &ahead[i] else null);
            },
            .mtp => {
                const cache = caches.get(head.stream) orelse return error.GlmTandemUnknownStream;
                const n: usize = head.rows;
                const s = if (head.flags & F.big != 0) big else small;
                if (n > toks.len) return error.GlmTandemBadMessage;
                @memcpy(std.mem.sliceAsBytes(toks[0..n]), msg.body[0 .. n * 4]);
                var hb: fwd.B = .{ .buf = s.hid, .off = @as(usize, head.block) * h * 2 };
                if (head.flags & F.ref == 0) {
                    if (n > st.window_rows or msg.body.len != n * 4 + n * h * 2) return error.GlmTandemBadMessage;
                    @memcpy(bytesOf(u16, staging, 0, n * h), msg.body[n * 4 ..][0 .. n * h * 2]);
                    hb = .{ .buf = staging };
                }
                try k.done();
                const g0 = nowNs();
                fwd.mtp(m, s, cache, hb, toks[0..n], head.start) catch |err| {
                    std.log.err("glm_ax tandem rank {d}: the MTP layer: {s}", .{ k.rank, @errorName(err) });
                    try k.send(.{ .op = @intFromEnum(Op.mtp_result), .flags = F.failed }, &.{});
                    continue;
                };
                k.stats.gpu_s += @as(f64, @floatFromInt(nowNs() - g0)) / 1e9;
                if (n <= st.window_rows) {
                    try k.send(.{ .op = @intFromEnum(Op.mtp_result), .rows = @intCast(n) }, &.{ bytesOf(u16, s.hid, 0, n * h), bytesOf(u16, s.logits_all, 0, c.vocab) });
                } else try k.send(.{ .op = @intFromEnum(Op.mtp_result), .rows = @intCast(n) }, &.{});
            },
            .result, .mtp_result, .bye => return error.GlmTandemOutOfStep,
        }
    }
}

/// Rank 1: the hop's step here, then the hop on to rank 0, or at the tail the outputs back (and a prompt chunk's
/// MTP layer after them); this micro-batch's next step here is encoded while rank 0 runs its own.
fn stepFrom(m: *const Model, k: *Link, s: *st.Scratch, segs: []const fwd.Seg, head: Head, mtp_toks: []const u32, ahead: ?*Ahead) !void {
    const t = &m.tandem.?;
    const n: usize = head.rows;
    const j: usize = head.block;
    const i = head.a;
    const count: usize = @max(1, head.stream);
    if (j >= steps(t) or rankAt(t, j) != k.rank) return error.GlmTandemOutOfStep;
    const r = layersAt(t, j);
    const out = outOf(head, s, segs.len);
    const sig = segSig(segs);
    var enc: f64 = 0;
    const cb = blk: {
        if (ahead) |x| if (x.cb) |pre| {
            x.cb = null;
            if (x.block == j and x.sig == sig) break :blk pre;
            pre.release();
        };
        const e0 = fwd.upNow();
        defer enc = fwd.upNow() - e0;
        break :blk encodeStep(m, s, segs, j, out, null, 0) catch |err| {
            std.log.err("glm_ax tandem rank {d}: block {d}-{d}: {s}", .{ k.rank, r[0], r[1], @errorName(err) });
            try k.send(.{ .op = @intFromEnum(Op.result), .a = i, .flags = F.failed }, &.{});
            return;
        };
    };
    const g = runTimed(k, cb, enc, true) catch |err| {
        std.log.err("glm_ax tandem rank {d}: block {d}-{d}: {s}", .{ k.rank, r[0], r[1], @errorName(err) });
        try k.send(.{ .op = @intFromEnum(Op.result), .a = i, .flags = F.failed }, &.{});
        return;
    };
    k.stats.gpu_s += g;
    if (k.log and k.rank == 1 and k.stats.blk.n % 64 == 0) logStats(k);
    var mb: Mb = .{ .nsegs = segs.len, .n = n, .s = s, .dst = s, .mtp = mtp_toks, .out = out };
    @memcpy(mb.segs[0..segs.len], segs);
    if (!isTail(t, j)) {
        try sendHop(m, k, &mb, @intCast(i), count, j + 1, head.flags & (F.all | F.head | F.hidden));
        // this rank's next step of the micro-batch, encoded while rank 0 runs step j + 1
        if (ahead) |x| if (preOn() and j + 2 < steps(t) and rankAt(t, j + 2) == k.rank) {
            x.cb = encodeStep(m, s, segs, j + 2, out, null, 0) catch null;
            x.block = j + 2;
            x.sig = sig;
        };
        return;
    }
    try sendResult(m, k, &mb, @intCast(i), head.flags);
    // a prompt chunk: the MTP layer absorbs its rows here, from the tail's normed rows (the single Mac's feed order)
    if (mtp_toks.len > 0) {
        const g0 = nowNs();
        fwd.mtp(m, s, segs[0].cache, .{ .buf = s.hid }, mtp_toks, segs[0].start) catch |err| {
            std.log.err("glm_ax tandem rank {d}: the MTP layer after a prompt chunk: {s}", .{ k.rank, @errorName(err) });
            k.failed.store(true, .release);
            return err;
        };
        k.stats.gpu_s += @as(f64, @floatFromInt(nowNs() - g0)) / 1e9;
    }
}

/// A rank leaving during startup tells the peer why (its waits end with that reason, not a link timeout).
pub fn bye(k: *Link, why: []const u8) void {
    k.send(.{ .op = @intFromEnum(Op.bye) }, &.{why[0..@min(why.len, 4096)]}) catch {};
    switch (k.wire) {
        .mcdma => |x| x.rd.flush() catch {},
        .local => {},
    }
}

/// Rank 0 at close: rank 1's loop ends.
pub fn stop(k: *Link) void {
    k.send(.{ .op = @intFromEnum(Op.stop) }, &.{}) catch {};
}

/// GLM_AX_TANDEM_BLOCKS, or the settings file's "blocks", for `rank`.
pub fn blocksFor(gpa: std.mem.Allocator, io: std.Io, settings_path: ?[]const u8, layers: u32, rank: u32) !cfg.Tandem {
    if (std.c.getenv("GLM_AX_TANDEM_BLOCKS")) |v| return cfg.parseBlocks(std.mem.span(v), layers, rank);
    const path = settings_path orelse return error.GlmTandemNoBlocks;
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 20));
    defer gpa.free(text);
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.GlmTandemNoBlocks;
    const b = parsed.value.object.get("blocks") orelse return error.GlmTandemNoBlocks;
    if (b != .string) return error.GlmTandemNoBlocks;
    return cfg.parseBlocks(b.string, layers, rank);
}

/// The rank in a settings file ("rank").
pub fn rankIn(gpa: std.mem.Allocator, io: std.Io, settings_path: []const u8) !u32 {
    const text = try std.Io.Dir.cwd().readFileAlloc(io, settings_path, gpa, .limited(1 << 20));
    defer gpa.free(text);
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadTpSettings;
    const r = parsed.value.object.get("rank") orelse return error.BadTpSettings;
    if (r != .integer or r.integer < 0 or r.integer > 1) return error.BadTpSettings;
    return @intCast(r.integer);
}

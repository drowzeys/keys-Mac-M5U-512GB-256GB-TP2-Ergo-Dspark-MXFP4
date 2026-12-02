//! Tensor parallel for glm_ax over two ranks.
//! Milestone A: the FFN split by channel (each rank's partial summed at an exchange).
//! Milestone B: the latent and index caches split by token (blocks of 256 positions alternate between the ranks),
//! the indexer's top-k merged from both ranks' candidates, each rank's attention over its own keys merged per head
//! (o, max, sum), and from unembed on each rank's 32 heads (o_proj row-parallel, summed like the FFN).
//! Every exchange point here is CPU-side: the forward ends its command buffer, waits, swaps bytes with the peer
//! through `Pair`, works on them, and continues in a new command buffer. `FakePair` is two threads in one process;
//! tp_mcdma.zig's pair is two Macs over MCDMA. A GPU-side spin-wait pair can stand behind the same `swap` later.
const std = @import("std");
const mtl = @import("metal");

pub const block = 256; // positions a rank owns in a row
pub const topk = 2048; // the indexer's list (GLM-5.3's index_topk; the kernels' TOPK)
/// A head's attention record in the exchange: o[512] unnormalized, max, sum, two floats of padding (16-byte rows).
pub const rec_floats = 516;

/// Whether `rank` owns position `pos`.
pub fn owner(pos: u64) u32 {
    return @intCast((pos / block) % 2);
}
/// Position `pos`'s row in its owner's caches.
pub fn slotOf(pos: u64) u64 {
    return pos / (2 * block) * block + pos % block;
}
/// The position rank `rank`'s slot `slot` holds.
pub fn posOf(slot: u64, rank: u32) u64 {
    return slot / block * (2 * block) + @as(u64, rank) * block + slot % block;
}
/// Positions 0..pos (inclusive) `rank` owns.
pub fn localCount(pos: u64, rank: u32) u64 {
    const n = pos + 1;
    const rem = n % (2 * block);
    const part: u64 = if (rank == 0) @min(rem, block) else (if (rem > block) rem - block else 0);
    return n / (2 * block) * block + part;
}

/// The link between the two ranks: `swap` sends `send` and returns once the peer's same-sized bytes are in `recv`.
pub const GpuSlot = struct {
    wbuf: mtl.Buffer,
    posted: mtl.SharedEvent,
    landed: mtl.SharedEvent,
    sync_off: usize,
    flag_off: usize,
    send_off: usize,
    recv_off: usize,
    x: u64,
    spin: bool,
};

pub const Pair = struct {
    rank: u32,
    ctx: *anyopaque,
    swapFn: *const fn (ctx: *anyopaque, rank: u32, send: []const u8, recv: []u8) anyerror!void,
    abortFn: *const fn (ctx: *anyopaque) void,
    gpuBeginFn: ?*const fn (ctx: *anyopaque, bytes: usize, spin: bool) anyerror!GpuSlot = null,

    pub fn gpuBegin(p: *const Pair, bytes: usize, spin: bool) !?GpuSlot {
        const f = p.gpuBeginFn orelse return null;
        return try f(p.ctx, bytes, spin);
    }

    pub fn swap(p: *const Pair, send: []const u8, recv: []u8) !void {
        if (send.len != recv.len) return error.GlmTpSwapSizes;
        return p.swapFn(p.ctx, p.rank, send, recv);
    }

    /// This rank failed: a peer waiting at a swap returns an error instead of waiting forever.
    pub fn abort(p: *const Pair) void {
        p.abortFn(p.ctx);
    }
};

/// Two ranks in one process: each publishes its bytes, both meet, each copies the other's, both meet again.
pub const FakePair = struct {
    count: std.atomic.Value(u32) = .init(0),
    generation: std.atomic.Value(u32) = .init(0),
    failed: std.atomic.Value(bool) = .init(false),
    sends: [2][]const u8 = .{ &.{}, &.{} },
    /// Swaps done (rank 0 counts them) and each rank's seconds spent waiting at the barriers.
    swaps: u64 = 0,
    wait_ns: [2]u64 = .{ 0, 0 },

    pub fn pair(f: *FakePair, rank: u32) Pair {
        return .{ .rank = rank, .ctx = f, .swapFn = swapImpl, .abortFn = abortImpl };
    }

    fn abortImpl(ctx: *anyopaque) void {
        const f: *FakePair = @ptrCast(@alignCast(ctx));
        f.failed.store(true, .release);
    }

    pub fn nowNs() u64 {
        var ts: std.c.timespec = undefined;
        _ = std.c.clock_gettime(.MONOTONIC, &ts);
        return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
    }

    /// Both ranks here: the second to arrive moves the generation on; a failed peer ends the wait (spins only).
    fn barrier(f: *FakePair, rank: u32) !void {
        const t0 = nowNs();
        defer f.wait_ns[rank] += nowNs() - t0;
        const gen = f.generation.load(.acquire);
        if (f.count.fetchAdd(1, .acq_rel) == 1) {
            f.count.store(0, .monotonic);
            _ = f.generation.fetchAdd(1, .acq_rel);
            return;
        }
        while (f.generation.load(.acquire) == gen) {
            if (f.failed.load(.acquire)) return error.GlmTpPeerFailed;
            std.atomic.spinLoopHint();
        }
    }

    fn swapImpl(ctx: *anyopaque, rank: u32, send: []const u8, recv: []u8) anyerror!void {
        const f: *FakePair = @ptrCast(@alignCast(ctx));
        if (rank > 1) return error.GlmTpBadRank;
        f.sends[rank] = send;
        try f.barrier(rank);
        const theirs = f.sends[1 - rank];
        // both ranks see both lengths, so both refuse alike
        if (f.sends[0].len != f.sends[1].len) return error.GlmTpSwapMismatch;
        @memcpy(recv, theirs);
        // the peer's bytes stay published until both have copied
        try f.barrier(rank);
        if (rank == 0) f.swaps += 1;
    }
};

/// What crosses the pair, by kind (counts and bytes sent): the run's report.
pub const Kind = enum { sum, cands, attn, other };
pub const Stats = struct {
    n: [4]u64 = @splat(0),
    bytes: [4]u64 = @splat(0),
    wait_ns: u64 = 0,
};

/// Up to `cap` nanosecond samples, and their median and 99th percentile.
pub const Samples = struct {
    v: std.ArrayList(u64) = .empty,
    const cap = 1 << 20;
    pub fn add(x: *Samples, gpa: std.mem.Allocator, ns: u64) void {
        if (x.v.items.len < cap) x.v.append(gpa, ns) catch {};
    }
    /// (median, p99) in microseconds; the samples are sorted in place.
    pub fn quantiles(x: *Samples) [2]f64 {
        const v = x.v.items;
        if (v.len == 0) return .{ 0, 0 };
        std.mem.sort(u64, v, {}, std.sort.asc(u64));
        return .{ @as(f64, @floatFromInt(v[v.len / 2])) / 1e3, @as(f64, @floatFromInt(v[@min(v.len - 1, v.len * 99 / 100)])) / 1e3 };
    }
    /// The samples' sum, in milliseconds.
    pub fn totalMs(x: *const Samples) f64 {
        var t: u64 = 0;
        for (x.v.items) |n| t += n;
        return @as(f64, @floatFromInt(t)) / 1e6;
    }
    pub fn deinit(x: *Samples, gpa: std.mem.Allocator) void {
        x.v.deinit(gpa);
    }
};

/// One rank's tensor-parallel buffers (shared storage; the forward's TP kernels and exchanges use them), for
/// windows of up to `rows` rows.
pub const Work = struct {
    gpa: std.mem.Allocator,
    rank: u32,
    rows: usize,
    hidden: usize,
    /// fp32 [rows, hidden]: an FFN's or o_proj's partial, and the peer's beside it.
    part: mtl.Buffer,
    part_in: mtl.Buffer,
    /// The KV split's indexer: (score bits, position) [rows, 2048], then a count a row; the peer's.
    rec: ?mtl.Buffer = null,
    rec_in: ?mtl.Buffer = null,
    /// The KV split's attention: the split kernel's blocks (o fp32 [rows x blocks, 64, 512], max and sum
    /// [rows x blocks, 64]), then each row's 32-head records (rec_floats) for this rank's heads and the peer's, and
    /// the peer's for this rank's heads.
    ao: ?mtl.Buffer = null,
    am: ?mtl.Buffer = null,
    al: ?mtl.Buffer = null,
    mine: ?mtl.Buffer = null,
    theirs: ?mtl.Buffer = null,
    peer: ?mtl.Buffer = null,
    /// bf16 [rows, 32, 512]: this rank's heads' attention output (unembed's input).
    olocal: mtl.Buffer,
    /// GLM_AX_TP_FAST_SYNC: the word a host step's last dispatch (gx_fence) stores its number in, and that number.
    fence: mtl.Buffer,
    fence_seq: u32 = 0,
    /// GLM_AX_SEL_DUMP (rank 0): every indexer layer's global selection, as the single-Mac forward dumps it.
    dump: ?*Dump = null,
    stats: Stats = .{},
    /// Each host step's GPU idle: from its command buffer's end to the next one's commit (the swap, the host work
    /// after it, and encoding the next part), and each swap alone.
    idle: Samples = .{},
    swap_ns: Samples = .{},
    /// Each host step's command buffer: commit to completion on the host (wall), and its GPU time (ns)
    cb_wall: Samples = .{},
    cb_gpu: Samples = .{},
    /// The last merge's longest own list (the decode attention's width).
    longest: usize = 0,

    /// `heads` of `kv_lora` latent dims; `blocks` the decode attention's blocks (state.attn_blocks), `window` its rows.
    pub fn init(gpa: std.mem.Allocator, device: mtl.Device, rank: u32, rows: usize, hidden: usize, heads: usize, kv_lora: usize, blocks: usize, window: usize, sharded: bool) !*Work {
        const w = try gpa.create(Work);
        errdefer gpa.destroy(w);
        const sh = mtl.ResourceOptions.shared;
        const lh = heads / 2;
        w.* = .{ .gpa = gpa, .rank = rank, .rows = rows, .hidden = hidden, .part = try device.buffer(rows * hidden * 4, sh), .part_in = try device.buffer(rows * hidden * 4, sh), .olocal = try device.buffer(rows * lh * kv_lora * 2, sh), .fence = try device.buffer(16384, sh) };
        w.fence.slice(u32, 4)[0] = 0;
        if (sharded) {
            const splits = @max(rows, window * blocks); // a prompt chunk's rows a block each, or a window's blocks
            w.rec = try device.buffer(rows * (topk * 8 + 4), sh);
            w.rec_in = try device.buffer(rows * (topk * 8 + 4), sh);
            w.ao = try device.buffer(splits * heads * kv_lora * 4, sh);
            w.am = try device.buffer(splits * heads * 4, sh);
            w.al = try device.buffer(splits * heads * 4, sh);
            w.mine = try device.buffer(rows * lh * rec_floats * 4, sh);
            w.theirs = try device.buffer(rows * lh * rec_floats * 4, sh);
            w.peer = try device.buffer(rows * lh * rec_floats * 4, sh);
        }
        return w;
    }

    pub fn deinit(w: *Work) void {
        w.idle.deinit(w.gpa);
        w.swap_ns.deinit(w.gpa);
        w.cb_wall.deinit(w.gpa);
        w.cb_gpu.deinit(w.gpa);
        w.part.deinit();
        w.part_in.deinit();
        w.olocal.deinit();
        w.fence.deinit();
        inline for (.{ "rec", "rec_in", "ao", "am", "al", "mine", "theirs", "peer" }) |f| if (@field(w, f)) |x| x.deinit();
        w.gpa.destroy(w);
    }

    /// Swap `bytes` of `send` for the peer's into `recv` (counted under `kind`).
    pub fn swap(w: *Work, p: *const Pair, kind: Kind, send: []const u8, recv: []u8) !void {
        const t0 = FakePair.nowNs();
        defer {
            const dt = FakePair.nowNs() - t0;
            w.stats.wait_ns += dt;
            w.swap_ns.add(w.gpa, dt);
        }
        w.stats.n[@intFromEnum(kind)] += 1;
        w.stats.bytes[@intFromEnum(kind)] += send.len;
        try p.swap(send, recv);
    }

    /// The ranks' partials (`n` rows of `part`) summed into `part`: rank 0's + rank 1's, fp32, alike on both.
    pub fn sum(w: *Work, p: *const Pair, n: usize) ![]f32 {
        const mine = w.part.slice(f32, n * w.hidden);
        const theirs = w.part_in.slice(f32, n * w.hidden);
        try w.swap(p, .sum, std.mem.sliceAsBytes(mine), std.mem.sliceAsBytes(theirs));
        if (w.rank == 0) {
            for (mine, theirs) |*a, b| a.* = a.* + b;
        } else for (mine, theirs) |*a, b| {
            a.* = b + a.*;
        }
        return mine;
    }
};

/// A file of selections: per forward, per indexer layer, per row: a u32 count then that many u32 positions (sorted).
pub const Dump = struct {
    file: *Cfile,
    pub fn open(path: [*:0]const u8) !Dump {
        return .{ .file = fopen(path, "wb") orelse return error.GlmSelDumpOpen };
    }
    pub fn put(d: *Dump, words: []const u32) void {
        if (words.len > 0) _ = fwrite(words.ptr, 4, words.len, d.file);
    }
    pub fn flush(d: *Dump) void {
        _ = fflush(d.file);
    }
};
pub const Cfile = opaque {};
extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*Cfile;
extern "c" fn fwrite(ptr: *const anyopaque, size: usize, n: usize, f: *Cfile) usize;
extern "c" fn fflush(f: ?*Cfile) c_int;

/// fp32 as an unsigned key whose order is the floats' order (glm_ax.metal's gx_order).
pub fn order(bits: u32) u32 {
    return if (bits & 0x8000_0000 != 0) ~bits else bits | 0x8000_0000;
}

/// A candidate's rank key: higher score first, then the lower position (the single-Mac top-k's tie rule).
fn key(c: [2]u32) u64 {
    return (@as(u64, order(c[0])) << 32) | (0xFFFF_FFFF - @as(u64, c[1]));
}

/// The k-th largest (0-based) of `v` (reordered).
pub fn kthLargest(v: []u64, k: usize) u64 {
    std.debug.assert(k < v.len);
    var lo: usize = 0;
    var hi: usize = v.len;
    var rounds: usize = 0;
    while (true) {
        if (hi - lo <= 16 or rounds > 64) {
            std.mem.sort(u64, v[lo..hi], {}, std.sort.desc(u64));
            return v[k];
        }
        rounds += 1;
        const mid = lo + (hi - lo) / 2;
        const a = v[lo];
        const b = v[mid];
        const c = v[hi - 1];
        const pivot = @max(@min(a, b), @min(@max(a, b), c)); // the median of three
        // three ways, descending: [lo, gt) above the pivot, [gt, i) equal, [lt, hi) below
        var gt = lo;
        var i = lo;
        var lt = hi;
        while (i < lt) {
            if (v[i] > pivot) {
                std.mem.swap(u64, &v[i], &v[gt]);
                gt += 1;
                i += 1;
            } else if (v[i] < pivot) {
                lt -= 1;
                std.mem.swap(u64, &v[i], &v[lt]);
            } else i += 1;
        }
        if (k < gt) {
            hi = gt;
        } else if (k < lt) {
            return pivot;
        } else lo = lt;
    }
}

/// One row's merge. `pos`: the row's position; `mine`/`theirs`: each rank's candidates (score bits, position), in
/// position order (rank 0's top-k lists by slot). Writes this rank's list (local slots in position order, then -1
/// up to the row's width, min(2048, pos + 1)) into `list` and returns its length; `sel` (optional): the global
/// selection's positions in order. `scratch`: room for 2 * 2048 keys.
pub fn mergeRow(rank: u32, pos: u64, mine: []const [2]u32, theirs: []const [2]u32, list: []i32, scratch: []u64, sel: ?*std.ArrayList(u32), gpa: std.mem.Allocator) !usize {
    const width: usize = @intCast(@min(@as(u64, topk), pos + 1));
    if (pos < topk) {
        // every visible position is kept: this rank's own, all of them (the top-k listed them by slot)
        const n: usize = @intCast(localCount(pos, rank));
        for (list[0..n], 0..) |*e, j| e.* = @intCast(j);
        for (list[n..width]) |*e| e.* = -1;
        if (sel) |s| for (0..width) |j| try s.append(gpa, @intCast(j));
        return n;
    }
    const total = mine.len + theirs.len;
    var threshold: u64 = 0; // every candidate at or above it is kept (keys are distinct: positions are)
    if (total > topk) {
        for (mine, 0..) |c, j| scratch[j] = key(c);
        for (theirs, 0..) |c, j| scratch[mine.len + j] = key(c);
        threshold = kthLargest(scratch[0..total], topk - 1);
    }
    var n: usize = 0;
    for (mine) |c| if (key(c) >= threshold) {
        list[n] = @intCast(slotOf(c[1]));
        n += 1;
    };
    for (list[n..width]) |*e| e.* = -1;
    if (sel) |s| {
        var i: usize = 0;
        var j: usize = 0;
        while (i < mine.len or j < theirs.len) {
            const take_mine = j >= theirs.len or (i < mine.len and mine[i][1] < theirs[j][1]);
            const c = if (take_mine) mine[i] else theirs[j];
            if (take_mine) i += 1 else j += 1;
            if (key(c) >= threshold) try s.append(gpa, c[1]);
        }
    }
    return n;
}

/// After the candidates' swap: every row's list (`keys`, i32 [rows, 2048], row r's at rows[r].list) rewritten as
/// this rank's share of the global selection, the dump (rank 0) written, `w.longest` set. `rows`: the window's
/// row table (.pos, .list).
pub fn mergeAll(w: *Work, rows: anytype, n: usize, keys: []i32) !void {
    const Job = struct {
        w: *Work,
        rows: @TypeOf(rows),
        keys: []i32,
        mine: []const [2]u32,
        theirs: []const [2]u32,
        cm: []const u32,
        ct: []const u32,
        longest: usize = 0,
        failed: bool = false,

        fn run(j: *@This(), lo: usize, hi: usize, sel: ?*std.ArrayList(u32)) void {
            var scratch: [2 * topk]u64 = undefined;
            for (lo..hi) |r| {
                const row = j.rows[r];
                const list = j.keys[row.list..][0..topk];
                if (sel) |s| {
                    // the row's count first, filled in once the selection is known
                    s.append(j.w.gpa, 0) catch {
                        j.failed = true;
                        return;
                    };
                }
                const at = if (sel) |s| s.items.len else 0;
                const own = mergeRow(j.w.rank, row.pos, j.mine[r * topk ..][0..@min(j.cm[r], topk)], j.theirs[r * topk ..][0..@min(j.ct[r], topk)], list, &scratch, sel, j.w.gpa) catch {
                    j.failed = true;
                    return;
                };
                if (sel) |s| s.items[at - 1] = @intCast(s.items.len - at);
                j.longest = @max(j.longest, own);
            }
        }
    };
    const rb = w.rec.?.contents();
    const ib = w.rec_in.?.contents();
    var job: Job = .{
        .w = w,
        .rows = rows,
        .keys = keys,
        .mine = @as([*]const [2]u32, @ptrCast(@alignCast(rb)))[0 .. n * topk],
        .theirs = @as([*]const [2]u32, @ptrCast(@alignCast(ib)))[0 .. n * topk],
        .cm = @as([*]const u32, @ptrCast(@alignCast(rb + n * topk * 8)))[0..n],
        .ct = @as([*]const u32, @ptrCast(@alignCast(ib + n * topk * 8)))[0..n],
    };
    if (w.dump) |d| {
        var sel: std.ArrayList(u32) = .empty;
        defer sel.deinit(w.gpa);
        job.run(0, n, &sel);
        d.put(sel.items);
        d.flush();
    } else if (n < 256) {
        job.run(0, n, null);
    } else {
        // a prompt chunk's rows over up to 8 threads (each row's merge is independent)
        const parts = 8;
        var jobs: [parts]Job = @splat(job);
        var threads: [parts]?std.Thread = @splat(null);
        const per = (n + parts - 1) / parts;
        for (0..parts) |k| {
            const lo = @min(n, k * per);
            const hi = @min(n, lo + per);
            threads[k] = std.Thread.spawn(.{}, Job.run, .{ &jobs[k], lo, hi, null }) catch null;
            if (threads[k] == null) jobs[k].run(lo, hi, null);
        }
        for (threads) |t| if (t) |x| x.join();
        for (jobs) |j| {
            job.failed = job.failed or j.failed;
            job.longest = @max(job.longest, j.longest);
        }
    }
    if (job.failed) return error.GlmTpMergeFailed;
    w.longest = job.longest;
}

test "slots: blocks of 256 alternate, local slots dense and in position order" {
    var seen = [2]u64{ 0, 0 };
    for (0..5000) |p| {
        const r = owner(p);
        try std.testing.expectEqual(seen[r], slotOf(p));
        try std.testing.expectEqual(@as(u64, p), posOf(slotOf(p), r));
        seen[r] += 1;
        try std.testing.expectEqual(seen[0], localCount(p, 0));
        try std.testing.expectEqual(seen[1], localCount(p, 1));
    }
}

test "the merged selection is the single top-k: higher score, then the lower position" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(7);
    const rnd = prng.random();
    var scratch: [2 * topk]u64 = undefined;
    for ([_]u64{ 100, 2047, 2048, 2049, 3000, 4500, 9000 }) |pos| {
        const n: usize = @intCast(pos + 1);
        const scores = try gpa.alloc(u32, n);
        defer gpa.free(scores);
        // few distinct values: many ties at the threshold
        for (scores) |*s| s.* = @bitCast(@as(f32, @floatFromInt(rnd.intRangeAtMost(i32, -20, 20))) * 0.25);
        // the single Mac: every visible key sorted by (score desc, position asc), the first 2048, by position
        const all = try gpa.alloc(u64, n);
        defer gpa.free(all);
        for (all, 0..) |*k, p| k.* = key(.{ scores[p], @intCast(p) });
        std.mem.sort(u64, all, {}, std.sort.desc(u64));
        var want: std.ArrayList(u32) = .empty;
        defer want.deinit(gpa);
        for (all[0..@min(n, topk)]) |k| try want.append(gpa, @intCast(0xFFFF_FFFF - (k & 0xFFFF_FFFF)));
        std.mem.sort(u32, want.items, {}, std.sort.asc(u32));
        // each rank: its own keys' top 2048 the same way, listed by position
        var cands: [2]std.ArrayList([2]u32) = .{ .empty, .empty };
        defer for (&cands) |*x| x.deinit(gpa);
        for (0..2) |r| {
            var own: std.ArrayList(u64) = .empty;
            defer own.deinit(gpa);
            for (0..n) |p| if (owner(p) == r) try own.append(gpa, key(.{ scores[p], @intCast(p) }));
            std.mem.sort(u64, own.items, {}, std.sort.desc(u64));
            const keep = own.items[0..@min(own.items.len, topk)];
            var ps: std.ArrayList(u32) = .empty;
            defer ps.deinit(gpa);
            for (keep) |k| try ps.append(gpa, @intCast(0xFFFF_FFFF - (k & 0xFFFF_FFFF)));
            std.mem.sort(u32, ps.items, {}, std.sort.asc(u32));
            for (ps.items) |p| try cands[r].append(gpa, .{ scores[p], p });
        }
        for (0..2) |r| {
            var sel: std.ArrayList(u32) = .empty;
            defer sel.deinit(gpa);
            var list: [topk]i32 = undefined;
            const got = try mergeRow(@intCast(r), pos, cands[r].items, cands[1 - r].items, &list, &scratch, &sel, gpa);
            try std.testing.expectEqualSlices(u32, want.items, sel.items);
            var own: usize = 0;
            for (want.items) |p| if (owner(p) == r) {
                try std.testing.expectEqual(@as(i32, @intCast(slotOf(p))), list[own]);
                own += 1;
            };
            try std.testing.expectEqual(own, got);
            for (list[got..@intCast(@min(@as(u64, topk), pos + 1))]) |e| try std.testing.expectEqual(@as(i32, -1), e);
        }
    }
}

test "the fake pair swaps two ranks' bytes" {
    var f: FakePair = .{};
    var a = [_]u8{ 1, 2, 3 };
    var b = [_]u8{ 7, 8, 9 };
    var ra: [3]u8 = undefined;
    var rb: [3]u8 = undefined;
    const T = struct {
        fn run(fp: *FakePair, s: []const u8, r: []u8) void {
            FakePair.swapImpl(fp, 1, s, r) catch unreachable;
        }
    };
    const t = try std.Thread.spawn(.{}, T.run, .{ &f, @as([]const u8, &b), @as([]u8, &rb) });
    try FakePair.swapImpl(&f, 0, &a, &ra);
    t.join();
    try std.testing.expectEqualSlices(u8, &b, &ra);
    try std.testing.expectEqualSlices(u8, &a, &rb);
}

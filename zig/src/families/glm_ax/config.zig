//! GLM-5.3's shape for the affine engine: glm_dsa's config.json reader, one Mac.
const std = @import("std");
const dsa = @import("../glm_dsa/config.zig");

pub const Config = dsa.Config;
pub const max_layers = dsa.max_layers;
/// The longest context the engine serves.
pub const max_context = 1048576; // the checkpoint's max_position_embeddings (was 262144)

pub fn read(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Config {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 22));
    defer gpa.free(bytes);
    return dsa.parse(gpa, bytes);
}

/// Tensor parallel over two ranks, milestone A: only the FFN splits (attention, router and head whole on both).
/// Each rank holds channels [c0, c1) of every routed and shared expert's moe_inter and [d0, d1) of the dense
/// MLPs' dense_inter; ranks 1 (the default) holds them all and changes nothing.
pub const Tp = struct {
    rank: u32 = 0,
    ranks: u32 = 1,
    c0: u32 = 0,
    c1: u32 = 0,
    d0: u32 = 0,
    d1: u32 = 0,
    /// Milestone B: from unembed on, this rank's attention heads [h0, h0 + lheads) (o_proj row-parallel over them).
    h0: u32 = 0,
    lheads: u32 = 0,
    /// GLM_AX_TP_KV: the latent and index caches split by token (sharded, the default) or whole on both ranks.
    kv_sharded: bool = false,
    /// The model folder holds this rank's FFN already cut (tools/glm_ax_slice.py's tp_slice.json): its expert,
    /// shared and dense matrices are stored at this rank's widths, read whole.
    presliced: bool = false,

    pub fn on(t: Tp) bool {
        return t.ranks > 1;
    }
    pub fn moeLocal(t: Tp) u32 {
        return t.c1 - t.c0;
    }
    pub fn denseLocal(t: Tp) u32 {
        return t.d1 - t.d0;
    }
};

fn envU32(name: [*:0]const u8) !?u32 {
    const v = std.c.getenv(name) orelse return null;
    return std.fmt.parseInt(u32, std.mem.span(v), 10) catch return error.BadGlmTpEnv;
}

/// The split from GLM_AX_TP_RANKS (1 | 2), GLM_AX_TP_RANK (0 | 1; `rank` overrides it: the one-process harness) and
/// GLM_AX_TP_CHANNELS (rank 0's share of moe_inter, a multiple of 64, default half; rank 1 takes the rest; the
/// dense MLPs split in the same proportion, rounded to a multiple of 64).
pub fn tpFromEnv(c: *const Config, rank: ?u32) !Tp {
    const ranks = (try envU32("GLM_AX_TP_RANKS")) orelse 1;
    if (ranks == 1) return .{ .c1 = c.moe_inter, .d1 = c.dense_inter, .lheads = c.heads };
    if (ranks != 2) {
        std.log.err("glm_ax: GLM_AX_TP_RANKS={d}: only 1 or 2", .{ranks});
        return error.BadGlmTpEnv;
    }
    const r = rank orelse (try envU32("GLM_AX_TP_RANK")) orelse 0;
    const mi = c.moe_inter;
    const di = c.dense_inter;
    const ch = (try envU32("GLM_AX_TP_CHANNELS")) orelse mi / 2;
    if (r > 1 or ch % 64 != 0 or ch < 64 or ch + 64 > mi or di % 64 != 0 or di < 128) {
        std.log.err("glm_ax: GLM_AX_TP_RANK={d}, GLM_AX_TP_CHANNELS={d}: the rank is 0 or 1, the channels a multiple of 64 in [64, {d}]", .{ r, ch, mi - 64 });
        return error.BadGlmTpEnv;
    }
    // the dense share in the same proportion, to the nearest multiple of 64, at least 64 on each side
    const groups: u64 = (@as(u64, ch) * di + @as(u64, mi) * 32) / (@as(u64, mi) * 64);
    const dch: u32 = @intCast(std.math.clamp(groups * 64, 64, @as(u64, di) - 64));
    const kv: []const u8 = if (std.c.getenv("GLM_AX_TP_KV")) |v| std.mem.span(v) else "sharded";
    const sharded = std.mem.eql(u8, kv, "sharded");
    if (!sharded and !std.mem.eql(u8, kv, "replicated")) {
        std.log.err("glm_ax: GLM_AX_TP_KV={s}: sharded or replicated", .{kv});
        return error.BadGlmTpEnv;
    }
    if (c.heads % 2 != 0 or c.heads != 64) return error.BadGlmTpEnv; // the TP kernels take 64 heads, 32 a rank
    const lh = c.heads / 2;
    var t: Tp = if (r == 0) .{ .rank = 0, .ranks = 2, .c0 = 0, .c1 = ch, .d0 = 0, .d1 = dch } else .{ .rank = 1, .ranks = 2, .c0 = ch, .c1 = mi, .d0 = dch, .d1 = di };
    t.h0 = r * lh;
    t.lheads = lh;
    t.kv_sharded = sharded;
    return t;
}

/// Tandem (layer-pipeline) parallelism over two Macs: the main layers in blocks, each block on one rank, the rows'
/// residual passing between them. Rank 0 serves and runs the block holding layer 0 (and the embedding); the last
/// block's rank runs the final norm, the head and the MTP layer.
pub const max_blocks = 32;
pub const Block = struct { lo: u32, hi: u32, rank: u32 };
pub const Tandem = struct {
    rank: u32,
    blocks: [max_blocks]Block = undefined,
    n: usize = 0,
    /// The rank running the final norm, the head and the MTP layer (GLM_AX_TANDEM_TAIL, default 0: the serving Mac
    /// samples and drafts without a round trip; the last layer block's rank hands the residual back to it).
    tail_rank: u32 = 0,

    pub fn list(t: *const Tandem) []const Block {
        return t.blocks[0..t.n];
    }
    /// Whether this rank runs main layer i.
    pub fn owns(t: *const Tandem, i: usize) bool {
        for (t.list()) |b| if (i >= b.lo and i < b.hi) return b.rank == t.rank;
        return false;
    }
    /// The rank running the embedding (layer 0's block) and the one running the tail (final norm, head, MTP).
    pub fn embedRank(t: *const Tandem) u32 {
        return t.blocks[0].rank;
    }
    pub fn tailRank(t: *const Tandem) u32 {
        return t.tail_rank;
    }
    /// Whether this rank ends a block at layer `b` handing its rows to the other rank: it then holds layer b's
    /// input norm (the fused add and norm at the block's end is the single Mac's).
    pub fn handsAt(t: *const Tandem, b: usize) bool {
        for (t.list()) |x| if (x.hi == b and x.rank == t.rank) return true;
        return false;
    }
    /// A small digest of the block list and the tail's rank (both ranks compare theirs at connect).
    pub fn digest(t: *const Tandem) u64 {
        var h = std.hash.Wyhash.init(t.blockDigest());
        h.update(std.mem.asBytes(&t.tail_rank));
        return h.final();
    }
    /// The block list's alone (a sliced folder's marker: the layers it holds).
    pub fn blockDigest(t: *const Tandem) u64 {
        var h = std.hash.Wyhash.init(0x7a6d);
        for (t.list()) |b| h.update(std.mem.asBytes(&b));
        return h.final();
    }
};

/// "0-11:0,12-26:1,...": inclusive layer ranges and their rank, covering 0..layers in order, blocks alternating
/// ranks (neighbouring blocks of one rank are merged); `rank` is this process's.
pub fn parseBlocks(text: []const u8, layers: u32, rank: u32) !Tandem {
    if (rank > 1) return error.BadGlmTandemBlocks;
    var t: Tandem = .{ .rank = rank };
    var next: u32 = 0;
    var it = std.mem.tokenizeAny(u8, text, ", \n");
    while (it.next()) |item| {
        const colon = std.mem.indexOfScalar(u8, item, ':') orelse return error.BadGlmTandemBlocks;
        const dash = std.mem.indexOfScalar(u8, item[0..colon], '-') orelse return error.BadGlmTandemBlocks;
        const lo = std.fmt.parseInt(u32, item[0..dash], 10) catch return error.BadGlmTandemBlocks;
        const hi = (std.fmt.parseInt(u32, item[dash + 1 .. colon], 10) catch return error.BadGlmTandemBlocks) + 1;
        const r = std.fmt.parseInt(u32, item[colon + 1 ..], 10) catch return error.BadGlmTandemBlocks;
        if (lo != next or hi <= lo or r > 1) return error.BadGlmTandemBlocks;
        next = hi;
        if (t.n > 0 and t.blocks[t.n - 1].rank == r) {
            t.blocks[t.n - 1].hi = hi;
            continue;
        }
        if (t.n == max_blocks) return error.BadGlmTandemBlocks;
        t.blocks[t.n] = .{ .lo = lo, .hi = hi, .rank = r };
        t.n += 1;
    }
    if (std.c.getenv("GLM_AX_TANDEM_TAIL")) |v| {
        t.tail_rank = std.fmt.parseInt(u32, std.mem.span(v), 10) catch return error.BadGlmTandemBlocks;
        if (t.tail_rank > 1) return error.BadGlmTandemBlocks;
    }
    if (next != layers or t.n == 0 or t.blocks[0].rank != 0) {
        std.log.err("glm_ax: tandem blocks \"{s}\": inclusive ranges lo-hi:rank covering layers 0-{d} in order, the first on rank 0", .{ text, layers - 1 });
        return error.BadGlmTandemBlocks;
    }
    return t;
}

/// A folder written by tools/glm_ax_slice.py --layers (tandem_slice.json): its rank and block list must be this
/// process's. No marker: nothing to check.
pub fn checkTandemSlice(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, t: *const Tandem, layers: u32) !void {
    const path = try std.fs.path.join(gpa, &.{ dir, "tandem_slice.json" });
    defer gpa.free(path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 16)) catch |e| switch (e) {
        error.FileNotFound => return,
        else => return e,
    };
    defer gpa.free(bytes);
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, bytes, .{}) catch return error.BadGlmTandemSlice;
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadGlmTandemSlice;
    const o = parsed.value.object;
    const r = o.get("rank") orelse return error.BadGlmTandemSlice;
    const b = o.get("blocks") orelse return error.BadGlmTandemSlice;
    if (r != .integer or b != .string) return error.BadGlmTandemSlice;
    const theirs = parseBlocks(b.string, layers, @intCast(r.integer)) catch return error.BadGlmTandemSlice;
    if (theirs.rank != t.rank or theirs.blockDigest() != t.blockDigest()) {
        std.log.err("glm_ax: {s} holds rank {d}'s layers of blocks \"{s}\"; this process is rank {d} with other blocks (GLM_AX_TANDEM_BLOCKS / the settings' \"blocks\")", .{ path, r.integer, b.string, t.rank });
        return error.GlmTandemSliceMismatch;
    }
}

/// A folder written by tools/glm_ax_slice.py (tp_slice.json): checked against this process's split, which it must
/// equal (rank, channels and both windows); `t.presliced` set. No marker: `t` as it was.
pub fn checkSlice(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, t: *Tp) !void {
    const path = try std.fs.path.join(gpa, &.{ dir, "tp_slice.json" });
    defer gpa.free(path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 16)) catch |e| switch (e) {
        error.FileNotFound => return,
        else => return e,
    };
    defer gpa.free(bytes);
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, bytes, .{}) catch return error.BadGlmTpSlice;
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadGlmTpSlice;
    const o = parsed.value.object;
    var v: [6]i64 = undefined;
    for ([_][]const u8{ "rank", "ranks", "c0", "c1", "d0", "d1" }, &v) |k, *x| {
        const e = o.get(k) orelse return error.BadGlmTpSlice;
        if (e != .integer) return error.BadGlmTpSlice;
        x.* = e.integer;
    }
    const want = [6]i64{ t.rank, t.ranks, t.c0, t.c1, t.d0, t.d1 };
    if (!t.on() or !std.mem.eql(i64, &v, &want)) {
        std.log.err("glm_ax: {s} holds rank {d} of {d}'s FFN, experts [{d}, {d}), dense [{d}, {d}) (tools/glm_ax_slice.py); this process is rank {d} of {d}, experts [{d}, {d}), dense [{d}, {d}) (GLM_AX_TP_RANKS, GLM_AX_TP_RANK, GLM_AX_TP_CHANNELS): set those to the slice's, or load the whole checkpoint", .{ path, v[0], v[1], v[2], v[3], v[4], v[5], t.rank, t.ranks, t.c0, t.c1, t.d0, t.d1 });
        return error.GlmTpSliceMismatch;
    }
    t.presliced = true;
}

/// True when `dir` holds MLX shards (model*.safetensors) and no EXLR8 manifest.
pub fn isMlx(io: std.Io, dir: []const u8) bool {
    var buf: [1024]u8 = undefined;
    const m = std.fmt.bufPrint(&buf, "{s}/manifests", .{dir}) catch return false;
    if (std.Io.Dir.cwd().access(io, m, .{})) |_| return false else |_| {}
    const idx = std.fmt.bufPrint(&buf, "{s}/model.safetensors.index.json", .{dir}) catch return false;
    if (std.Io.Dir.cwd().access(io, idx, .{})) |_| return true else |_| {}
    const one = std.fmt.bufPrint(&buf, "{s}/model.safetensors", .{dir}) catch return false;
    if (std.Io.Dir.cwd().access(io, one, .{})) |_| return true else |_| {}
    return false;
}

//! Amazon Ergo behind the lane host: one stream at a time, its prompt in chunks of up to `prompt_rows`, then one-row
//! steps and verify windows of up to `window_rows` rows. On a pair, rank 0 serves and tells rank 1 each forward
//! (`Cmd`) before running its own; rank 1 runs `follow`.
const std = @import("std");
const lanes = @import("lanes");
const st = @import("state.zig");
const fwd = @import("forward.zig");
const Model = @import("model.zig").Model;
const tp_mod = @import("../glm_ax/tp.zig");
const be = lanes.backend;

/// What rank 0 tells rank 1 before a forward: the cache length it starts from, its rows' tokens, its outputs.
pub const Cmd = extern struct {
    op: u32 = 0,
    start: u32 = 0,
    n: u32 = 0,
    flags: u32 = 0,
    ids: [st.prompt_rows]u32 = @splat(0),
};
/// Cache rows a follow-up request may roll back over: the sliding-window rings keep this many rows more.
pub const reuse_rows: usize = 8192;
pub const op_forward: u32 = 1;
pub const op_stop: u32 = 2;
const flag_head: u32 = 1;
const flag_all: u32 = 2;

/// fp32 to bf16 bits, round to nearest even (NaN stays NaN).
fn bf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if (std.math.isNan(x)) return @truncate((u >> 16) | 0x40);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

fn words(dst: []u16, src: []const f32) void {
    for (dst, src) |*d, v| d.* = bf16(v);
}

pub const Backend = struct {
    gpa: std.mem.Allocator,
    model: *Model,
    small: st.Scratch, // one-row steps and verify windows
    big: st.Scratch, // prompt chunks
    cache: st.Cache,
    /// The stream being served (one at a time), and the token of each cache row: the last request's prompt and
    /// reply stay in the cache, so a follow-up that shares their prefix fills only what is new.
    owner: ?*lanes.Stream = null,
    rows: std.ArrayList(u32) = .empty,
    last: []u16, // the newest row's logits as bf16 words (what the first draw reads)
    win: []u16, // a verify window's rows' logits
    cmd: *Cmd,
    back: *Cmd,
    reused: u64 = 0,

    pub fn init(gpa: std.mem.Allocator, model: *Model, capacity: usize) !*Backend {
        const c = &model.config;
        const self = try gpa.create(Backend);
        errdefer gpa.destroy(self);
        var small = try st.Scratch.init(model.device, c, model.tp, st.window_rows);
        errdefer small.deinit();
        var big = try st.Scratch.init(model.device, c, model.tp, st.prompt_rows);
        errdefer big.deinit();
        var cache = try st.Cache.init(gpa, model.device, c, model.tp, model.weights.layers.len, capacity, st.prompt_rows + reuse_rows);
        errdefer cache.deinit();
        const last = try gpa.alloc(u16, c.vocab);
        errdefer gpa.free(last);
        const win = try gpa.alloc(u16, @as(usize, c.vocab) * st.window_rows);
        errdefer gpa.free(win);
        const cmd = try gpa.create(Cmd);
        errdefer gpa.destroy(cmd);
        const back = try gpa.create(Cmd);
        self.* = .{ .gpa = gpa, .model = model, .small = small, .big = big, .cache = cache, .last = last, .win = win, .cmd = cmd, .back = back };
        return self;
    }

    pub fn deinit(self: *Backend) void {
        self.rows.deinit(self.gpa);
        self.gpa.free(self.last);
        self.gpa.free(self.win);
        self.gpa.destroy(self.cmd);
        self.gpa.destroy(self.back);
        self.cache.deinit();
        self.big.deinit();
        self.small.deinit();
        self.gpa.destroy(self);
    }

    pub fn facts(_: *const Backend) lanes.Model {
        // a window's rows take other kernels than a one-row step, so only width one keeps a step's bits
        return .{ .exact_width = 1, .mtp = false, .speculate = false, .speculate_early = false, .drafts = 1, .max_streams = 1, .streams_exact = true, .copy_drafts = false };
    }

    pub fn backend(self: *Backend) be.Backend {
        return .{ .ptr = self, .vtable = &.{ .prefill = prefillFn, .first = firstFn, .queue = queueFn, .read = readFn, .verify = verifyFn, .keep = keepFn, .draft = draftFn, .release = releaseFn } };
    }

    fn cast(ptr: *anyopaque) *Backend {
        return @ptrCast(@alignCast(ptr));
    }

    /// Rows `ids` from cache length `start` on both ranks; the scratch that ran them.
    fn step(self: *Backend, ids: []const u32, start: usize, head: bool, all: bool) !*st.Scratch {
        if (ids.len == 0 or ids.len > st.prompt_rows or start + ids.len > self.cache.capacity) return error.ErgoContextFull;
        self.cache.len = start;
        if (self.model.pair) |p| {
            self.cmd.* = .{ .op = op_forward, .start = @intCast(start), .n = @intCast(ids.len), .flags = (if (head) flag_head else 0) | (if (all) flag_all else 0) };
            @memcpy(self.cmd.ids[0..ids.len], ids);
            try p.swap(std.mem.asBytes(self.cmd), std.mem.asBytes(self.back));
        }
        const sc = if (ids.len > st.window_rows) &self.big else &self.small;
        try fwd.run(self.model, sc, &self.cache, ids, .{ .head = head, .all_logits = all });
        self.cache.len = start + ids.len;
        return sc;
    }

    /// Tell rank 1 to stop following (rank 0, at close).
    pub fn stop(self: *Backend) void {
        const p = self.model.pair orelse return;
        self.cmd.* = .{ .op = op_stop };
        p.swap(std.mem.asBytes(self.cmd), std.mem.asBytes(self.back)) catch {};
    }

    fn prefillFn(ptr: *anyopaque, s: *lanes.Stream) !void {
        const self = cast(ptr);
        if (self.owner != null) return error.ErgoServesOneStream;
        const ids = s.prompt();
        const vocab = self.model.config.vocab;
        if (ids.len == 0 or ids.len + s.max_new + st.window_rows + 1 > self.cache.capacity) return error.InvalidErgoPrompt;
        for (ids) |t| if (t >= vocab) return error.InvalidErgoToken;
        // the shared prefix with what the cache holds (never the whole prompt: its last row is run for its logits);
        // rows further back than the sliding-window rings keep behind the newest row cannot be rolled back to
        var common: usize = 0;
        const have = self.rows.items;
        while (common < have.len and common + 1 < ids.len and have[common] == ids[common]) common += 1;
        if (have.len - common > reuse_rows or std.c.getenv("ERGO_NO_REUSE") != null) common = 0;
        self.rows.shrinkRetainingCapacity(common);
        self.reused = common;
        self.owner = s;
        errdefer {
            self.owner = null;
            self.rows.clearRetainingCapacity();
        }
        var at = common;
        var sc: *st.Scratch = &self.small;
        while (at < ids.len) {
            if (s.isCancelled()) return error.Cancelled;
            const n = @min(st.prompt_rows, ids.len - at);
            sc = try self.step(ids[at..][0..n], at, at + n == ids.len, false);
            try self.rows.appendSlice(self.gpa, ids[at..][0..n]);
            at += n;
        }
        words(self.last, sc.logits.slice(f32, vocab));
        if (common > 0) std.log.info("ergo: prompt of {d} tokens: {d} already in the cache, {d} filled", .{ ids.len, common, ids.len - common });
    }

    fn firstFn(ptr: *anyopaque, s: *lanes.Stream, position: u64) !u64 {
        const self = cast(ptr);
        if (self.owner != s or position != self.cache.len) return error.InvalidErgoPosition;
        return try lanes.sampling_row.draw(self.gpa, self.last, s.sampling, position, &.{});
    }

    fn queueFn(ptr: *anyopaque, s: *lanes.Stream, f: be.Feed, position: u64) !u64 {
        const self = cast(ptr);
        if (self.owner != s or position != self.cache.len + 1) return error.InvalidErgoPosition;
        const token: u32 = switch (f) {
            .value => |v| v,
            .handle => |h| @intCast(h),
        };
        const vocab = self.model.config.vocab;
        if (token >= vocab) return error.InvalidErgoToken;
        const sc = try self.step(&.{token}, self.cache.len, true, false);
        try self.rows.append(self.gpa, token);
        words(self.last, sc.logits.slice(f32, vocab));
        return try lanes.sampling_row.draw(self.gpa, self.last, s.sampling, position, &.{});
    }

    fn readFn(ptr: *anyopaque, handle: u64) !u32 {
        if (handle >= cast(ptr).model.config.vocab) return error.InvalidErgoToken;
        return @intCast(handle);
    }

    /// The window's pending token and its drafts in one forward, every row drawn; `keep` rolls back.
    fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) !void {
        const self = cast(ptr);
        if (windows.len != 1) return error.ErgoServesOneStream;
        const w = windows[0];
        const o = out[0];
        const vocab: usize = self.model.config.vocab;
        const n = w.rows();
        if (self.owner != w.stream or w.held != 0 or w.parents != null or n > st.window_rows or o.sampled.len != n) return error.UnsupportedErgoWindow;
        if (w.positions[0] != self.cache.len + 1) return error.InvalidErgoPosition;
        var ids: [st.window_rows]u32 = undefined;
        ids[0] = w.pending;
        @memcpy(ids[1..n], w.tokens);
        for (ids[0..n]) |t| if (t >= vocab) return error.InvalidErgoToken;
        const sc = try self.step(ids[0..n], self.cache.len, true, true);
        try self.rows.appendSlice(self.gpa, ids[0..n]);
        const all = sc.logits.slice(f32, n * vocab);
        const mask_words = (vocab + 31) / 32;
        for (0..n) |r| {
            const l = self.win[r * vocab ..][0..vocab];
            words(l, all[r * vocab ..][0..vocab]);
            const mask: []const u32 = if (w.masks.len >= (r + 1) * mask_words) w.masks[r * mask_words ..][0..mask_words] else &.{};
            o.sampled[r] = try lanes.sampling_row.draw(self.gpa, l, w.stream.sampling, w.positions[r], mask);
        }
    }

    fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) !void {
        const self = cast(ptr);
        for (windows, paths) |w, path| {
            for (path, 0..) |r, i| if (r != i) return error.UnsupportedErgoWindow;
            if (path.len == 0 or path.len > w.rows() or w.rows() > self.cache.len) return error.UnsupportedErgoWindow;
            self.cache.len = self.cache.len - w.rows() + path.len;
            self.rows.shrinkRetainingCapacity(self.cache.len);
        }
    }

    fn draftFn(_: *anyopaque, requests: []const be.DraftRequest) !void {
        for (requests) |r| if (r.depth != 0) return error.ErgoHasNoDraftHead;
    }

    fn releaseFn(ptr: *anyopaque, s: *lanes.Stream) void {
        const self = cast(ptr);
        if (self.owner == s) self.owner = null;
    }
};

/// Rank 1: run each forward rank 0 names until it says stop (or the link fails).
pub fn follow(model: *Model, small: *st.Scratch, big: *st.Scratch, cache: *st.Cache, pair: *const tp_mod.Pair, gpa: std.mem.Allocator) !void {
    const mine = try gpa.create(Cmd);
    defer gpa.destroy(mine);
    const cmd = try gpa.create(Cmd);
    defer gpa.destroy(cmd);
    mine.* = .{};
    while (true) {
        try pair.swap(std.mem.asBytes(mine), std.mem.asBytes(cmd));
        switch (cmd.op) {
            op_forward => {
                const n: usize = cmd.n;
                if (n == 0 or n > st.prompt_rows or cmd.start + n > cache.capacity) return error.ErgoBadCommand;
                cache.len = cmd.start;
                const sc = if (n > st.window_rows) big else small;
                try fwd.run(model, sc, cache, cmd.ids[0..n], .{ .head = cmd.flags & flag_head != 0, .all_logits = cmd.flags & flag_all != 0 });
                cache.len = cmd.start + n;
            },
            op_stop => return,
            else => return error.ErgoBadCommand,
        }
    }
}

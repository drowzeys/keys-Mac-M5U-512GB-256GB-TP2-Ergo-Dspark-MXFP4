//! Amazon Ergo behind the lane host: one stream at a time, its prompt in chunks of up to `prompt_rows`, then one-row
//! steps and verify windows of up to `window_rows` rows. On a pair, rank 0 serves and tells rank 1 each forward
//! (`Cmd`) before running its own; rank 1 runs `follow`.
//!
//! With an Ergo-dspark drafter (rank 0 only) every forward also keeps the drafter's tapped rows: the prompt's rows
//! go to the drafter as they are filled, a verify's kept rows before the next draft. The drafter proposes a block of
//! up to eight tokens after the pending one; the target verifies them in one window and every token of the reply is
//! the target's own draw. A window's rows take other kernels than a one-row step, so a drafted greedy reply can differ
//! from an undrafted one.
const std = @import("std");
const lanes = @import("lanes");
const st = @import("state.zig");
const fwd = @import("forward.zig");
const Model = @import("model.zig").Model;
const Drafter = @import("dspark.zig").Drafter;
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
    /// The drafter (rank 0), the drafts it holds for the stream with each one's running chance, the cache rows it
    /// has absorbed, and which cache rows the small scratch's tapped rows are.
    drafter: ?*Drafter = null,
    floor: ?f64 = null,
    top_k: u32 = 1024,
    held: [8]u32 = @splat(0),
    chance: [8]f64 = @splat(0),
    nheld: usize = 0,
    absorbed: usize = 0,
    tap_start: usize = 0,
    tap_n: usize = 0,
    rounds: u64 = 0,
    drafted: u64 = 0,
    accepted: u64 = 0,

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

    pub fn facts(self: *const Backend) lanes.Model {
        // with a drafter, windows are verified at their full width (see the note at the top of this file)
        if (self.drafter != null) return .{ .exact_width = st.window_rows, .mtp = true, .speculate = true, .speculate_early = false, .drafts = 8, .max_streams = 1, .streams_exact = true, .copy_drafts = false, .draft_confidence = self.floor, .draft_probabilities = self.floor != null };
        // a window's rows take other kernels than a one-row step, so only width one keeps a step's bits
        return .{ .exact_width = 1, .mtp = false, .speculate = false, .speculate_early = false, .drafts = 1, .max_streams = 1, .streams_exact = true, .copy_drafts = false };
    }

    pub fn backend(self: *Backend) be.Backend {
        return .{ .ptr = self, .vtable = &.{ .prefill = prefillFn, .first = firstFn, .queue = queueFn, .read = readFn, .verify = verifyFn, .keep = keepFn, .draft = draftFn, .release = releaseFn, .probabilities = probabilitiesFn } };
    }

    /// A sampled request that names no top-k draws among the `top_k` likeliest tokens: a draw over the whole
    /// 262,144-token vocabulary costs about 13 ms a token here. ERGO_TOP_K=0 keeps the whole vocabulary.
    fn settings(self: *const Backend, given: anytype) @TypeOf(given) {
        var out = given;
        if (out) |*v| if (v.top_k == 0 and v.temperature > 0 and self.top_k != 0) {
            v.top_k = @intCast(self.top_k);
        };
        return out;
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
        try fwd.run(self.model, sc, &self.cache, ids, .{ .head = head, .all_logits = all, .capture_taps = self.drafter != null, .tap_shift = 1 });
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
        if (self.drafter) |d| {
            // the drafter keeps what it absorbed of the shared prefix; the rest is filled again
            common = @min(common, self.absorbed);
            if (common == 0) d.reset() else d.ctx_len = common;
            self.absorbed = common;
            self.nheld = 0;
        }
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
            if (self.drafter) |d| {
                try d.absorb(sc.taps, at, n);
                self.absorbed = at + n;
            }
            try self.rows.appendSlice(self.gpa, ids[at..][0..n]);
            at += n;
        }
        words(self.last, sc.logits.slice(f32, vocab));
        if (common > 0) std.log.info("ergo: prompt of {d} tokens: {d} already in the cache, {d} filled", .{ ids.len, common, ids.len - common });
    }

    fn firstFn(ptr: *anyopaque, s: *lanes.Stream, position: u64) !u64 {
        const self = cast(ptr);
        if (self.owner != s or position != self.cache.len) return error.InvalidErgoPosition;
        return try lanes.sampling_row.draw(self.gpa, self.last, self.settings(s.sampling), position, &.{});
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
        const at = self.cache.len;
        const sc = try self.step(&.{token}, at, true, false);
        self.nheld = 0;
        self.tap_start = at;
        self.tap_n = 1;
        try self.rows.append(self.gpa, token);
        words(self.last, sc.logits.slice(f32, vocab));
        return try lanes.sampling_row.draw(self.gpa, self.last, self.settings(s.sampling), position, &.{});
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
        if (self.owner != w.stream or w.parents != null or n > st.window_rows or o.sampled.len != n) return error.UnsupportedErgoWindow;
        if (w.held > self.nheld) return error.ErgoDraftsNotHeld;
        if (w.positions[0] != self.cache.len + 1) return error.InvalidErgoPosition;
        var ids: [st.window_rows]u32 = undefined;
        ids[0] = w.pending;
        @memcpy(ids[1..][0..w.held], self.held[0..w.held]);
        @memcpy(ids[1 + w.held ..][0..w.tokens.len], w.tokens);
        if (o.drafts.len == n - 1) @memcpy(o.drafts, ids[1..n]) else if (o.drafts.len != 0) return error.UnsupportedErgoWindow;
        self.tap_start = self.cache.len;
        self.tap_n = n;
        self.nheld = 0;
        self.rounds += 1;
        self.drafted += n - 1;
        self.accepted += n - 1; // keep (called when a window is cut) takes back the rejected
        for (ids[0..n]) |t| if (t >= vocab) return error.InvalidErgoToken;
        const sc = try self.step(ids[0..n], self.cache.len, true, true);
        try self.rows.appendSlice(self.gpa, ids[0..n]);
        const all = sc.logits.slice(f32, n * vocab);
        const mask_words = (vocab + 31) / 32;
        for (0..n) |r| {
            const l = self.win[r * vocab ..][0..vocab];
            words(l, all[r * vocab ..][0..vocab]);
            const mask: []const u32 = if (w.masks.len >= (r + 1) * mask_words) w.masks[r * mask_words ..][0..mask_words] else &.{};
            o.sampled[r] = try lanes.sampling_row.draw(self.gpa, l, self.settings(w.stream.sampling), w.positions[r], mask);
            // a row whose draw is not the next row's draft ends the kept rows: the rows after it are not drawn
            if (r + 1 < n and o.sampled[r] != ids[r + 1]) {
                @memset(o.sampled[r + 1 ..], o.sampled[r]);
                break;
            }
        }
    }

    fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) !void {
        const self = cast(ptr);
        for (windows, paths) |w, path| {
            for (path, 0..) |r, i| if (r != i) return error.UnsupportedErgoWindow;
            if (path.len == 0 or path.len > w.rows() or w.rows() > self.cache.len) return error.UnsupportedErgoWindow;
            self.cache.len = self.cache.len - w.rows() + path.len;
            self.accepted -= w.rows() - path.len;
            self.rows.shrinkRetainingCapacity(self.cache.len);
        }
    }

    /// Give the drafter the rows kept since its last pass, then hold its block after the pending token.
    fn draftFn(ptr: *anyopaque, requests: []const be.DraftRequest) !void {
        const self = cast(ptr);
        for (requests) |r| {
            self.nheld = 0;
            const d = self.drafter orelse {
                if (r.depth != 0) return error.ErgoHasNoDraftHead;
                continue;
            };
            if (self.owner != r.stream) return error.ErgoServesOneStream;
            const len = self.cache.len;
            if (self.absorbed > len) return error.ErgoDrafterAhead;
            if (self.absorbed < len) {
                // the rows not yet absorbed are the front of the last forward's kept rows
                if (self.absorbed < self.tap_start or len > self.tap_start + self.tap_n) return error.ErgoTapsNotHeld;
                try d.absorbSlot(0, self.small.taps, self.absorbed - self.tap_start, self.absorbed, len - self.absorbed);
                self.absorbed = len;
            }
            if (r.depth == 0) continue;
            if (r.position != len + 1) return error.InvalidErgoPosition;
            const anchor: u32 = if (r.follow.len > 0) r.follow[r.follow.len - 1] else switch (r.first orelse return error.NoFirstToken) {
                .value => |v| v,
                .handle => |h| @intCast(h),
            };
            var toks: [8]u32 = undefined;
            var conf: [8]f32 = undefined;
            try d.draft(anchor, len, &toks, &conf);
            const depth = @min(@as(usize, r.depth), 8, st.window_rows - 1);
            var run: f64 = 1;
            for (0..depth) |k| {
                run *= @as(f64, conf[k]);
                self.held[k] = toks[k];
                self.chance[k] = run;
            }
            self.nheld = depth;
        }
    }

    /// Each held draft's running chance by the drafter's own confidence.
    fn probabilitiesFn(ptr: *anyopaque, s: *lanes.Stream, out: []f64) !bool {
        const self = cast(ptr);
        if (self.drafter == null or self.floor == null or self.owner != s) return false;
        for (out, 0..) |*o, i| o.* = if (i < self.nheld) self.chance[i] else 0;
        if (self.nheld < out.len) s.draft_chances_cut = self.nheld;
        return true;
    }

    fn releaseFn(ptr: *anyopaque, s: *lanes.Stream) void {
        const self = cast(ptr);
        if (self.owner == s) {
            self.owner = null;
            if (self.drafter != null and self.rounds > 0) std.log.info("ergo dspark: {d} verify rounds, {d}/{d} drafts accepted", .{ self.rounds, self.accepted, self.drafted });
            self.rounds = 0;
            self.drafted = 0;
            self.accepted = 0;
        }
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

//! Amazon Ergo behind the lane host: one stream at a time, its prompt in chunks of up to `prompt_rows`, then one-row
//! steps and verify windows of up to `window_rows` rows. On a pair, rank 0 serves and tells rank 1 each forward
//! (`Cmd`) before running its own; rank 1 runs `follow`.
//!
//! On a pair the output head is two 8-bit halves, one on each rank (unless ERGO_NO_TP_HEAD): after a forward with
//! logits rank 1 sends its half's rows as bf16 words and rank 0 draws from both halves. ERGO_HEAD_CHECK=1 also keeps
//! the head as stored on rank 0 and reports how far the 8-bit halves' logits are from it.
//!
//! With an Ergo-dspark drafter every forward also keeps the drafter's tapped rows: the prompt's rows go to the
//! drafter as they are filled, a verify's kept rows before the next draft. The drafter proposes a block of up to
//! eight tokens after the pending one; the target verifies them in one window and every token of the reply is the
//! target's own draw. With the split head the drafter is split over both ranks too (rank 0 names each pass to rank
//! 1); otherwise it runs on rank 0 alone. A window's rows take other kernels than a one-row step, so a drafted greedy
//! reply can differ from an undrafted one.
const std = @import("std");
const lanes = @import("lanes");
const st = @import("state.zig");
const fwd = @import("forward.zig");
const Model = @import("model.zig").Model;
const Drafter = @import("dspark.zig").Drafter;
const tp_mod = @import("../glm_ax/tp.zig");
const be = lanes.backend;
const mtl = @import("metal");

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
/// The drafter on both ranks: absorb `n` tapped rows from row `ids[0]` of a scratch (flags 1: the prompt one) at
/// cache row `start`; draft after token `ids[0]` at cache length `start`; keep only the first `start` rows.
pub const op_absorb: u32 = 3;
pub const op_draft: u32 = 4;
pub const op_drafter_len: u32 = 5;
const flag_head: u32 = 1;
const flag_all: u32 = 2;

/// fp32 to bf16 bits, round to nearest even (NaN stays NaN).
fn bf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if (std.math.isNan(x)) return @truncate((u >> 16) | 0x40);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

fn words(dst: []u16, src: []const f32) void {
    const V = 16;
    var i: usize = 0;
    while (i + V <= src.len) : (i += V) {
        const x: @Vector(V, f32) = src[i..][0..V].*;
        const u: @Vector(V, u32) = @bitCast(x);
        const hi = u >> @splat(16);
        const r = (u +% @as(@Vector(V, u32), @splat(0x7fff)) +% (hi & @as(@Vector(V, u32), @splat(1)))) >> @splat(16);
        const out = @select(u32, x != x, hi | @as(@Vector(V, u32), @splat(0x40)), r);
        dst[i..][0..V].* = @as(@Vector(V, u16), @truncate(out));
    }
    while (i < src.len) : (i += 1) dst[i] = bf16(src[i]);
}

fn wide(w: u16) f32 {
    return @bitCast(@as(u32, w) << 16);
}

/// How many rows of logits a forward of `n` rows leaves in `sc`.
fn logitRows(sc: *const st.Scratch, n: usize, all: bool) usize {
    return if (all and n <= sc.logits_rows) n else 1;
}

/// How far the split 8-bit head's logits are from the stored head's, over the rows compared so far.
pub const HeadCheck = struct {
    ref: mtl.Buffer, // f32 [window_rows, vocab]: the stored head's logits
    rows: u64 = 0,
    same_top: u64 = 0,
    kl_sum: f64 = 0,
    kl_max: f64 = 0,
    top_gap_sum: f64 = 0, // the stored head's probability of its own pick minus its probability of the 8-bit pick
    diff_max: f64 = 0, // the largest difference at the stored head's top logit
};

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
    /// With the split head: rank 1's half of the last forward's logits rows (bf16 words), and what rank 0 sends for
    /// them (nothing rank 1 reads).
    peer: []u16 = &.{},
    filler: []u16 = &.{},
    check: ?HeadCheck = null,
    /// The drafter (rank 0), the drafts it holds for the stream with each one's running chance, the cache rows it
    /// has absorbed, and which cache rows the small scratch's tapped rows are.
    drafter: ?*Drafter = null,
    floor: ?f64 = null,
    top_k: u32 = 1024,
    held: [8]u32 = @splat(0),
    chance: [8]f64 = @splat(0),
    raw_conf: [8]f32 = @splat(0),
    nheld: usize = 0,
    absorbed: usize = 0,
    tap_start: usize = 0,
    tap_n: usize = 0,
    rounds: u64 = 0,
    drafted: u64 = 0,
    accepted: u64 = 0,
    /// 2-bucket online martingale calibration + concave Bayes depth selector for TFQ5.
    auto_bayes: bool = false,
    cal0_acc: f64 = 3.0,
    cal0_pred: f64 = 3.0,
    calt_acc: f64 = 3.0,
    calt_pred: f64 = 3.0,
    last_kd: usize = 0,
    last_acc: usize = 0,
    have_obs: bool = false,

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
        errdefer gpa.destroy(back);
        self.* = .{ .gpa = gpa, .model = model, .small = small, .big = big, .cache = cache, .last = last, .win = win, .cmd = cmd, .back = back };
        if (model.weights.head_q8_w != null and model.tp.on()) {
            const half = (@as(usize, c.vocab) - c.vocab / 2) * st.window_rows;
            self.peer = try gpa.alloc(u16, half);
            errdefer gpa.free(self.peer);
            self.filler = try gpa.alloc(u16, half);
            @memset(self.filler, 0);
            if (model.weights.head != null) self.check = .{ .ref = try model.device.buffer(@as(usize, c.vocab) * st.window_rows * 4, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked) };
        }
        return self;
    }

    pub fn deinit(self: *Backend) void {
        self.rows.deinit(self.gpa);
        if (self.check) |k| k.ref.deinit();
        self.gpa.free(self.peer);
        self.gpa.free(self.filler);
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
        if (head and self.peer.len != 0) if (self.model.pair) |p| {
            const lv = @as(usize, self.model.config.vocab) - self.model.weights.head_v1;
            const count = logitRows(sc, ids.len, all) * lv;
            try p.swap(std.mem.sliceAsBytes(self.filler[0..count]), std.mem.sliceAsBytes(self.peer[0..count]));
            if (self.check != null) try self.compare(sc, ids.len, all);
        };
        return sc;
    }

    /// Row `r` of the last forward's logits as bf16 words.
    fn row(self: *const Backend, sc: *const st.Scratch, r: usize, dst: []u16) void {
        const vocab: usize = self.model.config.vocab;
        if (self.peer.len == 0) return words(dst, sc.logits.slice(f32, (r + 1) * vocab)[r * vocab ..]);
        const lv: usize = self.model.weights.head_v1;
        words(dst[0..lv], sc.logits.slice(f32, (r + 1) * lv)[r * lv ..]);
        @memcpy(dst[lv..], self.peer[r * (vocab - lv) ..][0 .. vocab - lv]);
    }

    /// ERGO_HEAD_CHECK: the stored head over the same rows, against the two 8-bit halves.
    fn compare(self: *Backend, sc: *st.Scratch, n: usize, all: bool) !void {
        const k = &self.check.?;
        const m = self.model;
        const vocab: usize = m.config.vocab;
        const h: usize = m.config.hidden;
        const lrows = logitRows(sc, n, all);
        const cb = m.queue.commandBuffer();
        const e = cb.compute(.serial);
        fwd.dispatchBf16Proj(m, e, sc.x, if (lrows == 1) (n - 1) * h * 2 else 0, m.weights.head.?, k.ref, 0, lrows, vocab, h, .f32);
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("ergo head check failed: {s}", .{msg});
            return error.GpuFailed;
        }
        const got = try self.gpa.alloc(u16, vocab);
        defer self.gpa.free(got);
        for (0..lrows) |r| {
            self.row(sc, r, got);
            const ref = k.ref.slice(f32, (r + 1) * vocab)[r * vocab ..];
            var top_ref: usize = 0;
            var top_got: usize = 0;
            for (0..vocab) |i| {
                if (ref[i] > ref[top_ref]) top_ref = i;
                if (wide(got[i]) > wide(got[top_got])) top_got = i;
            }
            var zr: f64 = 0;
            var zg: f64 = 0;
            const mr: f64 = ref[top_ref];
            const mg: f64 = wide(got[top_got]);
            for (0..vocab) |i| {
                zr += @exp(@as(f64, ref[i]) - mr);
                zg += @exp(@as(f64, wide(got[i])) - mg);
            }
            var kl: f64 = 0;
            for (0..vocab) |i| {
                const lr = @as(f64, ref[i]) - mr - @log(zr);
                if (lr < -40) continue;
                kl += @exp(lr) * (lr - (@as(f64, wide(got[i])) - mg - @log(zg)));
            }
            k.rows += 1;
            if (top_ref == top_got) k.same_top += 1;
            k.kl_sum += kl;
            k.kl_max = @max(k.kl_max, kl);
            k.top_gap_sum += (1.0 - @exp(@as(f64, ref[top_got]) - mr)) / zr;
            k.diff_max = @max(k.diff_max, @abs(@as(f64, ref[top_ref]) - @as(f64, wide(got[top_ref]))));
        }
    }

    /// Whether the drafter runs on both ranks.
    fn shared(self: *const Backend) bool {
        const d = self.drafter orelse return false;
        return d.tp_on and self.model.pair != null;
    }

    fn tell(self: *Backend, op: u32, start: usize, n: usize, flags: u32, arg: u32) !void {
        if (!self.shared()) return;
        self.cmd.op = op;
        self.cmd.start = @intCast(start);
        self.cmd.n = @intCast(n);
        self.cmd.flags = flags;
        self.cmd.ids[0] = arg;
        try self.model.pair.?.swap(std.mem.asBytes(self.cmd), std.mem.asBytes(self.back));
    }

    fn absorb(self: *Backend, sc: *st.Scratch, tap_row: usize, start: usize, n: usize) !void {
        try self.tell(op_absorb, start, n, if (sc == &self.big) 1 else 0, @intCast(tap_row));
        try self.drafter.?.absorbSlot(0, sc.taps, tap_row, start, n);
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
            d.ctx_len = common;
            try self.tell(op_drafter_len, common, 0, 0, 0);
            self.absorbed = common;
            self.nheld = 0;
            self.cal0_acc = 3.0;
            self.cal0_pred = 3.0;
            self.calt_acc = 3.0;
            self.calt_pred = 3.0;
            self.last_kd = 0;
            self.last_acc = 0;
            self.have_obs = false;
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
            if (self.drafter != null) {
                try self.absorb(sc, 0, at, n);
                self.absorbed = at + n;
            }
            try self.rows.appendSlice(self.gpa, ids[at..][0..n]);
            at += n;
        }
        self.row(sc, 0, self.last);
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
        self.row(sc, 0, self.last);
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
        self.last_kd = n - 1;
        self.last_acc = n - 1;
        self.have_obs = (n > 1);
        for (ids[0..n]) |t| if (t >= vocab) return error.InvalidErgoToken;
        const sc = try self.step(ids[0..n], self.cache.len, true, true);
        try self.rows.appendSlice(self.gpa, ids[0..n]);
        const mask_words = (vocab + 31) / 32;
        for (0..n) |r| {
            const l = self.win[r * vocab ..][0..vocab];
            self.row(sc, r, l);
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
            const rej = w.rows() - path.len;
            self.accepted -= rej;
            if (self.have_obs and rej <= self.last_acc) self.last_acc -= rej;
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
                try self.absorb(&self.small, self.absorbed - self.tap_start, self.absorbed, len - self.absorbed);
                self.absorbed = len;
            }
            if (self.have_obs and self.last_kd > 0) {
                self.cal0_acc = self.cal0_acc * 0.88 + (if (self.last_acc >= 1) @as(f64, 1.0) else 0.0);
                self.cal0_pred = self.cal0_pred * 0.88 + @as(f64, self.raw_conf[0]);
                if (self.last_acc >= 1 and self.last_kd > 1) {
                    const obs_end = @min(self.last_acc + 1, self.last_kd);
                    var pred_t: f64 = 0;
                    for (1..obs_end) |j| pred_t += @as(f64, self.raw_conf[j]);
                    self.calt_acc = self.calt_acc * 0.88 + @as(f64, @floatFromInt(self.last_acc - 1));
                    self.calt_pred = self.calt_pred * 0.88 + pred_t;
                }
                self.have_obs = false;
            }
            if (r.depth == 0) continue;
            if (r.position != len + 1) return error.InvalidErgoPosition;
            const anchor: u32 = if (r.follow.len > 0) r.follow[r.follow.len - 1] else switch (r.first orelse return error.NoFirstToken) {
                .value => |v| v,
                .handle => |h| @intCast(h),
            };
            var toks: [8]u32 = undefined;
            var conf: [8]f32 = undefined;
            try self.tell(op_draft, len, 0, 0, anchor);
            try d.draft(anchor, len, &toks, &conf);
            const depth = @min(@as(usize, r.depth), 8, st.window_rows - 1);
            const is_tfq = self.model.config.is_tfq5;
            const cal0: f64 = if (is_tfq) std.math.clamp(self.cal0_acc / @max(self.cal0_pred, 1e-3), 0.45, 1.20) else 1.0;
            const cal_t: f64 = if (is_tfq) std.math.clamp(self.calt_acc / @max(self.calt_pred, 1e-3), 0.35, 1.35) else 1.0;
            if (is_tfq and self.auto_bayes) {
                const tfq_tbl_2m = [9]f64{ 48.5, 56.0, 68.5, 82.0, 95.5, 109.0, 122.5, 136.0, 149.5 };
                const tfq_tbl_1m = [9]f64{ 62.3, 87.5, 106.0, 124.5, 143.0, 161.5, 180.0, 198.5, 217.0 };
                const tfq_tbl = if (self.model.tp.on()) tfq_tbl_2m else tfq_tbl_1m;
                var best_k: usize = 0;
                var best_tps: f64 = 1.0 / tfq_tbl[0];
                var prod: f64 = 1.0;
                var etok: f64 = 1.0;
                for (0..depth) |k| {
                    self.raw_conf[k] = conf[k];
                    self.held[k] = toks[k];
                    const c_j = if (k == 0) cal0 else cal_t;
                    prod *= std.math.clamp(@as(f64, conf[k]) * c_j, 0.0, 0.995);
                    etok += prod;
                    const tps = etok / tfq_tbl[k + 1];
                    if (tps > best_tps) {
                        best_tps = tps;
                        best_k = k + 1;
                    }
                }
                for (0..depth) |k| self.chance[k] = if (k < best_k) 1.0 else 0.0;
                self.nheld = best_k;
            } else {
                var run: f64 = 1;
                for (0..depth) |k| {
                    self.raw_conf[k] = conf[k];
                    const c_j = if (k == 0) cal0 else cal_t;
                    run *= std.math.clamp(@as(f64, conf[k]) * c_j, 0.0, 0.995);
                    self.held[k] = toks[k];
                    self.chance[k] = run;
                }
                self.nheld = depth;
            }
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
            if (self.check) |*k| if (k.rows > 0) {
                const nr: f64 = @floatFromInt(k.rows);
                std.log.info("ergo head check: {d} rows, same top token {d} ({d:.3}%), KL mean {e:.3} max {e:.3}, mean probability given up at the top {e:.3}, top logit off by at most {d:.4}", .{ k.rows, k.same_top, 100.0 * @as(f64, @floatFromInt(k.same_top)) / nr, k.kl_sum / nr, k.kl_max, k.top_gap_sum / nr, k.diff_max });
            };
            if (self.drafter != null and self.rounds > 0) std.log.info("ergo dspark: {d} verify rounds, {d}/{d} drafts accepted", .{ self.rounds, self.accepted, self.drafted });
            self.rounds = 0;
            self.drafted = 0;
            self.accepted = 0;
        }
    }
};

/// Rank 1: run each forward rank 0 names until it says stop (or the link fails).
pub fn follow(model: *Model, small: *st.Scratch, big: *st.Scratch, cache: *st.Cache, pair: *const tp_mod.Pair, drafter: ?*Drafter, gpa: std.mem.Allocator) !void {
    const vocab: usize = model.config.vocab;
    const lv: usize = vocab - model.weights.head_v0;
    const split = model.weights.head_q8_w != null;
    const half = try gpa.alloc(u16, if (split) lv * st.window_rows else 0);
    defer gpa.free(half);
    const got = try gpa.alloc(u16, half.len);
    defer gpa.free(got);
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
                const head = cmd.flags & flag_head != 0;
                const all = cmd.flags & flag_all != 0;
                try fwd.run(model, sc, cache, cmd.ids[0..n], .{ .head = head, .all_logits = all, .capture_taps = drafter != null, .tap_shift = 1 });
                cache.len = cmd.start + n;
                if (head and split) {
                    const count = logitRows(sc, n, all) * lv;
                    words(half[0..count], sc.logits.slice(f32, count));
                    try pair.swap(std.mem.sliceAsBytes(half[0..count]), std.mem.sliceAsBytes(got[0..count]));
                }
            },
            op_absorb => {
                const d = drafter orelse return error.ErgoBadCommand;
                try d.absorbSlot(0, if (cmd.flags & 1 != 0) big.taps else small.taps, cmd.ids[0], cmd.start, cmd.n);
            },
            op_draft => {
                const d = drafter orelse return error.ErgoBadCommand;
                var toks: [8]u32 = undefined;
                var conf: [8]f32 = undefined;
                try d.draft(cmd.ids[0], cmd.start, &toks, &conf);
            },
            op_drafter_len => (drafter orelse return error.ErgoBadCommand).ctx_len = cmd.start,
            op_stop => return,
            else => return error.ErgoBadCommand,
        }
    }
}

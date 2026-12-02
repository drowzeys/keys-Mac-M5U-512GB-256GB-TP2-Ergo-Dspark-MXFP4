//! glm_ax tensor parallel behind the server: rank 0 serves and, before each forward it runs, tells rank 1 to run the
//! same one (the two meet at every layer's exchanges); rank 1 follows on a thread and serves nothing. Caches are
//! made and freed on both by id (state.cache_hook), and the host-side copies between hidden buffers are repeated.
//! A command is one host swap of a fixed-size message (rank 1's half carries nothing).
const std = @import("std");
const mtl = @import("metal");
const st = @import("state.zig");
const tp = @import("tp.zig");
const fwd = @import("forward.zig");
const Model = @import("model.zig").Model;

pub const Op = enum(u32) { create = 1, destroy, run, mtp, copy, stop };
/// Which buffer a hidden-row argument names (the same one on both ranks).
pub const Buf = enum(u32) { none = 0, small_hid, big_hid, small_chain, big_chain, cache_hidden };
pub const head_words = 8;
pub const max_words = st.prompt_rows_max + 3 * 64;
pub const Msg = extern struct { op: u32 = 0, a: u32 = 0, b: u32 = 0, c: u32 = 0, d: u32 = 0, e: u32 = 0, f: u32 = 0, n: u32 = 0, w: [max_words]u32 = undefined };

const F_ALL = 1;
const F_HEAD = 2;
const F_BIG = 4;

pub const Driver = struct {
    gpa: std.mem.Allocator,
    pair: *const tp.Pair,
    work: *tp.Work,
    small: *st.Scratch,
    big: *st.Scratch,
    out: *Msg,
    in: *Msg,
    next_id: u32 = 1,
    /// A cache's hidden buffer to its id (the copies' and the forwards' hidden arguments).
    hidden_of: std.AutoHashMapUnmanaged(usize, u32) = .empty,
    lock: std.atomic.Mutex = .unlocked,
    failed: std.atomic.Value(bool) = .init(false),
    sent: u64 = 0,

    pub fn init(gpa: std.mem.Allocator, pair: *const tp.Pair, work: *tp.Work, small: *st.Scratch, big: *st.Scratch) !*Driver {
        const d = try gpa.create(Driver);
        d.* = .{ .gpa = gpa, .pair = pair, .work = work, .small = small, .big = big, .out = try gpa.create(Msg), .in = try gpa.create(Msg) };
        return d;
    }

    pub fn deinit(d: *Driver) void {
        d.hidden_of.deinit(d.gpa);
        d.gpa.destroy(d.out);
        d.gpa.destroy(d.in);
        d.gpa.destroy(d);
    }

    fn take(d: *Driver) void {
        while (!d.lock.tryLock()) std.atomic.spinLoopHint();
    }

    fn send(d: *Driver) !void {
        if (d.failed.load(.acquire)) return error.GlmTpPeerLost;
        d.work.swap(d.pair, .other, std.mem.asBytes(d.out), std.mem.asBytes(d.in)) catch |err| {
            d.failed.store(true, .release);
            return err;
        };
        d.sent += 1;
    }

    fn bufOf(d: *Driver, b: mtl.Buffer) ![2]u32 {
        if (b.id == d.small.hid.id) return .{ @intFromEnum(Buf.small_hid), 0 };
        if (b.id == d.big.hid.id) return .{ @intFromEnum(Buf.big_hid), 0 };
        if (b.id == d.small.chain.id) return .{ @intFromEnum(Buf.small_chain), 0 };
        if (b.id == d.big.chain.id) return .{ @intFromEnum(Buf.big_chain), 0 };
        if (d.hidden_of.get(@intFromPtr(b.id))) |id| return .{ @intFromEnum(Buf.cache_hidden), id };
        return error.UnsupportedGlmTp;
    }

    fn scratchFlag(d: *Driver, s: *const st.Scratch) !u32 {
        if (s == d.small) return 0;
        if (s == d.big) return F_BIG;
        return error.UnsupportedGlmTp;
    }

    pub fn sendRun(d: *Driver, s: *const st.Scratch, segs: []const fwd.Seg, ids: []const u32, out: fwd.Out) !void {
        // a drafter is rank 0 only: its taps are read from the summed residual here, rank 1 runs the forward without them
        if (out.profile != null or out.only != null or out.pending != null) return error.UnsupportedGlmTp;
        if (segs.len == 0 or segs.len > 64 or ids.len + 3 * segs.len > max_words) return error.UnsupportedGlmTp;
        d.take();
        defer d.lock.unlock();
        var flags: u32 = try d.scratchFlag(s);
        if (out.all) flags |= F_ALL;
        if (out.head) flags |= F_HEAD;
        const hb: [2]u32 = if (out.hidden) |h| try d.bufOf(h.buf) else .{ 0, 0 };
        const off: usize = if (out.hidden) |h| h.off else 0;
        d.out.* = .{ .op = @intFromEnum(Op.run), .a = @intCast(segs.len), .b = flags, .c = hb[0], .d = hb[1], .e = @intCast(off), .n = @intCast(ids.len) };
        for (segs, 0..) |g, i| {
            if (g.cache.tp_id == 0) return error.UnsupportedGlmTp;
            d.out.w[3 * i] = g.cache.tp_id;
            d.out.w[3 * i + 1] = @intCast(g.start);
            d.out.w[3 * i + 2] = @intCast(g.n);
        }
        @memcpy(d.out.w[3 * segs.len ..][0..ids.len], ids);
        try d.send();
    }

    pub fn sendMtp(d: *Driver, s: *const st.Scratch, cache: *const st.Cache, hidden: fwd.B, tokens: []const u32, start: usize) !void {
        if (cache.tp_id == 0 or tokens.len > max_words) return error.UnsupportedGlmTp;
        d.take();
        defer d.lock.unlock();
        const hb = try d.bufOf(hidden.buf);
        d.out.* = .{ .op = @intFromEnum(Op.mtp), .a = cache.tp_id, .b = @intCast(start), .c = hb[0], .d = hb[1], .e = @intCast(hidden.off), .f = try d.scratchFlag(s), .n = @intCast(tokens.len) };
        @memcpy(d.out.w[0..tokens.len], tokens);
        try d.send();
    }
};

/// Rank 0's driver (null: one Mac, or the two-rank harness, or rank 1).
pub var driver: ?*Driver = null;

/// Rank 0's cache hook: each cache made or freed here is made or freed on rank 1 by id.
pub fn hook(d: *Driver) st.Hook {
    return .{ .ctx = d, .f = hookFn };
}

fn hookFn(ctx: *anyopaque, cache: *st.Cache, made: bool) void {
    const d: *Driver = @ptrCast(@alignCast(ctx));
    d.take();
    defer d.lock.unlock();
    if (made) {
        cache.tp_id = d.next_id;
        d.next_id +%= 1;
        if (d.next_id == 0) d.next_id = 1;
        d.hidden_of.put(d.gpa, @intFromPtr(cache.hidden.id), cache.tp_id) catch {};
        d.out.* = .{ .op = @intFromEnum(Op.create), .a = cache.tp_id, .b = @intCast(cache.capacity) };
    } else {
        _ = d.hidden_of.remove(@intFromPtr(cache.hidden.id));
        d.out.* = .{ .op = @intFromEnum(Op.destroy), .a = cache.tp_id };
    }
    d.send() catch |err| std.log.err("glm_ax tp: rank 1 missed a cache {s}: {s}", .{ if (made) "made" else "freed", @errorName(err) });
}

/// After a host-side copy of hidden rows on rank 0 (dst and src among the buffers `Buf` names): the same on rank 1.
pub fn copied(dst: mtl.Buffer, dst_off: usize, src: mtl.Buffer, src_off: usize, len: usize) void {
    const d = driver orelse return;
    d.take();
    defer d.lock.unlock();
    const to = d.bufOf(dst) catch return d.failed.store(true, .release);
    const from = d.bufOf(src) catch return d.failed.store(true, .release);
    d.out.* = .{ .op = @intFromEnum(Op.copy), .a = to[0], .b = to[1], .c = from[0], .d = from[1], .e = @intCast(src_off), .f = @intCast(dst_off), .n = @intCast(len) };
    d.send() catch |err| std.log.err("glm_ax tp: rank 1 missed a copy: {s}", .{@errorName(err)});
}

/// Rank 0 at close: rank 1's loop ends.
pub fn stop(d: *Driver) void {
    d.take();
    defer d.lock.unlock();
    d.out.* = .{ .op = @intFromEnum(Op.stop) };
    d.send() catch {};
}

/// Rank 1: run rank 0's commands until it stops (or the link fails).
pub fn follow(gpa: std.mem.Allocator, m: *const Model, small: *st.Scratch, big: *st.Scratch, pair: *const tp.Pair, work: *tp.Work, resident: ?mtl.ResidencySet.Follow) !void {
    const c = &m.config;
    var caches: std.AutoHashMapUnmanaged(u32, *st.Cache) = .empty;
    defer {
        var it = caches.valueIterator();
        while (it.next()) |x| {
            x.*.deinitQuiet();
            gpa.destroy(x.*);
        }
        caches.deinit(gpa);
    }
    const in = try gpa.create(Msg);
    defer gpa.destroy(in);
    const out = try gpa.create(Msg);
    defer gpa.destroy(out);
    out.* = .{};
    @memset(&out.w, 0);
    var segs: [64]fwd.Seg = undefined;
    var done: u64 = 0;
    const Ctx = struct {
        small: *st.Scratch,
        big: *st.Scratch,
        caches: *std.AutoHashMapUnmanaged(u32, *st.Cache),
        fn buf(x: @This(), which: u32, id: u32) !mtl.Buffer {
            return switch (std.enums.fromInt(Buf, which) orelse return error.GlmTpBadCommand) {
                .none => error.GlmTpBadCommand,
                .small_hid => x.small.hid,
                .big_hid => x.big.hid,
                .small_chain => x.small.chain,
                .big_chain => x.big.chain,
                .cache_hidden => (x.caches.get(id) orelse return error.GlmTpUnknownCache).hidden,
            };
        }
    };
    const cx = Ctx{ .small = small, .big = big, .caches = &caches };
    while (true) {
        try work.swap(pair, .other, std.mem.asBytes(out), std.mem.asBytes(in));
        const op = std.enums.fromInt(Op, in.op) orelse return error.GlmTpBadCommand;
        done += 1;
        switch (op) {
            .stop => {
                std.log.info("glm_ax tp rank 1: rank 0 is done after {d} commands", .{done});
                return;
            },
            .create => {
                const cache = try gpa.create(st.Cache);
                cache.* = st.Cache.initWith(m.device, c, in.b, null) catch |err| {
                    gpa.destroy(cache);
                    std.log.err("glm_ax tp rank 1: a {d}-position cache: {s}", .{ in.b, @errorName(err) });
                    return err;
                };
                cache.tp_id = in.a;
                if (resident) |f| cache.setResident(f);
                try caches.put(gpa, in.a, cache);
            },
            .destroy => if (caches.fetchRemove(in.a)) |e| {
                e.value.deinitQuiet();
                gpa.destroy(e.value);
            },
            .run => {
                const nsegs: usize = in.a;
                const n: usize = in.n;
                if (nsegs == 0 or nsegs > 64 or n + 3 * nsegs > max_words) return error.GlmTpBadCommand;
                for (segs[0..nsegs], 0..) |*g, i| g.* = .{ .cache = caches.get(in.w[3 * i]) orelse return error.GlmTpUnknownCache, .start = in.w[3 * i + 1], .n = in.w[3 * i + 2] };
                const s = if (in.b & F_BIG != 0) big else small;
                const o: fwd.Out = .{ .all = in.b & F_ALL != 0, .head = in.b & F_HEAD != 0, .hidden = if (in.c != 0) .{ .buf = try cx.buf(in.c, in.d), .off = in.e } else null, .start = segs[0].start };
                const ids = in.w[3 * nsegs ..][0..n];
                if (nsegs == 1) try fwd.run(m, s, segs[0].cache, ids, o) else try fwd.runMany(m, s, segs[0..nsegs], ids, o);
            },
            .mtp => {
                const cache = caches.get(in.a) orelse return error.GlmTpUnknownCache;
                const s = if (in.f & F_BIG != 0) big else small;
                try fwd.mtp(m, s, cache, .{ .buf = try cx.buf(in.c, in.d), .off = in.e }, in.w[0..in.n], in.b);
            },
            .copy => {
                const to = try cx.buf(in.a, in.b);
                const from = try cx.buf(in.c, in.d);
                @memcpy((to.contents() + in.f)[0..in.n], (from.contents() + in.e)[0..in.n]);
            },
        }
    }
}

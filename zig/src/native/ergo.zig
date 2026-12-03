//! Amazon Ergo (MXFP4) served by the lane host. One Mac when the weights fit; on a pair (ERGO_TP_SETTINGS=<json>,
//! ERGO_TP_RANK=0|1) rank 0 serves and rank 1 follows its forwards and refuses requests.
const std = @import("std");
const mtl = @import("metal");
const api = @import("engine_api");
const tf = @import("tensorfold");
const ergo = tf.ergo;
const lanes = tf.lanes;
const tp_mod = tf.glm_ax.tp;
const mcdma = tf.glm_ax.tp_mcdma;
const Resident = mtl.resident.Resident;

const Host = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *ergo.Model,
    be: *ergo.serve.Backend,
    drafter: ?*ergo.dspark.Drafter = null,
    resident: ?Resident = null,
    warm: mtl.keepalive.Target = undefined,
    config: lanes.Config,
    clock: lanes.backend.WallClock,
    core: lanes.Engine,
    host: api.LaneHost,
    stub: Stub = .{},
    mc: ?*mcdma.McdmaPair = null,
    link: tp_mod.Pair = undefined,
    follower: ?std.Thread = null,

    fn close(ctx: *anyopaque) void {
        const h: *Host = @ptrCast(@alignCast(ctx));
        h.host.stop();
        if (h.follower) |th| {
            h.link.abort();
            th.join();
        } else h.be.stop();
        h.core.deinit();
        h.config.deinit(h.gpa);
        if (h.resident) |*r| r.deinit();
        h.model.pair = null;
        if (h.drafter) |d| d.deinit();
        h.be.deinit();
        if (h.mc) |mc| mc.deinit();
        h.model.deinit();
        h.gpa.destroy(h);
    }
};

/// Rank 1's lane core: every request refused (rank 0 serves).
const Stub = struct {
    fn no(_: *anyopaque, _: *lanes.Stream) anyerror!void {
        return error.FollowsPeer;
    }
    fn first(_: *anyopaque, _: *lanes.Stream, _: u64) anyerror!u64 {
        return error.FollowsPeer;
    }
    fn queue(_: *anyopaque, _: *lanes.Stream, _: lanes.backend.Feed, _: u64) anyerror!u64 {
        return error.FollowsPeer;
    }
    fn read(_: *anyopaque, _: u64) anyerror!u32 {
        return error.FollowsPeer;
    }
    fn verify(_: *anyopaque, _: []const lanes.backend.Window, _: []lanes.backend.Verified) anyerror!void {
        return error.FollowsPeer;
    }
    fn keep(_: *anyopaque, _: []const lanes.backend.Window, _: []const []const u32) anyerror!void {
        return error.FollowsPeer;
    }
    fn draft(_: *anyopaque, _: []const lanes.backend.DraftRequest) anyerror!void {
        return error.FollowsPeer;
    }
    fn release(_: *anyopaque, _: *lanes.Stream) void {}
    fn backend(st: *Stub) lanes.backend.Backend {
        return .{ .ptr = st, .vtable = &.{ .prefill = no, .first = first, .queue = queue, .read = read, .verify = verify, .keep = keep, .draft = draft, .release = release } };
    }
};

fn follow(h: *Host) void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    ergo.serve.follow(h.model, &h.be.small, &h.be.big, &h.be.cache, &h.link, h.drafter, h.gpa) catch |err| std.log.err("ergo rank 1: following rank 0 ended: {s}", .{@errorName(err)});
}

fn envInt(name: [*:0]const u8) ?u64 {
    const v = std.c.getenv(name) orelse return null;
    return std.fmt.parseInt(u64, std.mem.span(v), 10) catch null;
}

pub fn open(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    const sp: ?[]const u8 = if (std.c.getenv("ERGO_TP_SETTINGS")) |v| std.mem.span(v) else null;
    const two = sp != null;
    const rank: u32 = if (two) @intCast(envInt("ERGO_TP_RANK") orelse 0) else 0;
    if (rank > 1) {
        problem.* = "ERGO_TP_RANK: 0 (the Mac that serves) or 1";
        return null;
    }
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const layers: ?u32 = if (envInt("ERGO_LAYERS")) |n| @intCast(n) else null;
    // on a pair the output head is two 8-bit halves, one a rank, and rank 1 sends its half's logits to rank 0
    // (ERGO_NO_TP_HEAD=1: the whole head as stored on rank 0; ERGO_HEAD_CHECK=1: both, compared)
    if (layers != null) _ = setenv("ERGO_LOAD_HEAD", "1", 1);
    const model = ergo.Model.load(gpa, io, o.dir, .{ .layers = layers, .tp_ranks = if (two) 2 else 1, .tp_rank = rank }) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "Amazon Ergo at {s} cannot load ({s})", .{ o.dir, @errorName(err) });
        return null;
    };
    errdefer model.deinit();
    const window: i64 = o.context orelse 32768;
    if (window < 1 or window > 1048576) {
        problem.* = "--context: 1 to 1048576 tokens";
        return null;
    }
    const capacity: usize = @as(usize, @intCast(window)) + ergo.state.window_rows + 2;
    const h = try gpa.create(Host);
    errdefer gpa.destroy(h);
    h.gpa = gpa;
    h.io = io;
    h.model = model;
    h.resident = null;
    h.stub = .{};
    h.mc = null;
    h.follower = null;
    h.be = try ergo.serve.Backend.init(gpa, model, capacity);
    errdefer h.be.deinit();
    if (envInt("ERGO_TOP_K")) |k| h.be.top_k = @intCast(@min(k, 262144));
    h.drafter = null;
    // ERGO_DSPARK=<Ergo-dspark folder>: the drafter, on the Mac that serves; ERGO_DSPARK_FLOOR (default 0.5, "off" for
    // none): a draft is verified only while the drafter's running confidence stays at the floor or more
    // with the split head the drafter is split over both ranks too (ERGO_NO_TP_DSPARK=1: on rank 0 alone)
    const both = two and model.weights.head_q8_w != null and std.c.getenv("ERGO_NO_TP_DSPARK") == null;
    if (rank == 0 or both) if (std.c.getenv("ERGO_DSPARK")) |dv| {
        const ddir = std.mem.span(dv);
        h.drafter = ergo.dspark.Drafter.init(gpa, io, model, ddir) catch |err| {
            problem.* = try std.fmt.allocPrint(a, "ERGO_DSPARK={s}: the drafter cannot load ({s})", .{ ddir, @errorName(err) });
            return null;
        };
        h.be.drafter = h.drafter;
        const def_floor: f64 = if (model.config.is_tfq5) 0.62 else 0.5;
        h.be.floor = def_floor;
        h.be.auto_bayes = model.config.is_tfq5;
        if (std.c.getenv("ERGO_DSPARK_FLOOR")) |fv| {
            const text = std.mem.span(fv);
            h.be.auto_bayes = false;
            h.be.floor = if (std.mem.eql(u8, text, "off")) null else std.fmt.parseFloat(f64, text) catch def_floor;
        }
    };
    if (sp) |path| {
        std.log.info("ergo: rank {d} of 2 loaded; waiting for the other Mac over {s}", .{ rank, path });
        const mc = mcdma.McdmaPair.init(gpa, io, model.device, path, rank, @min(ergo.state.prompt_rows, 1024) * @as(usize, model.config.hidden) * 4) catch |err| {
            problem.* = try std.fmt.allocPrint(a, "ERGO_TP_SETTINGS={s}: the link to the other Mac did not come up ({s})", .{ path, @errorName(err) });
            h.be.deinit();
            gpa.destroy(h);
            model.deinit();
            return null;
        };
        mc.patient = true; // rank 1 waits at a swap between requests
        h.mc = mc;
        h.link = mc.pair();
        model.pair = &h.link;
    }
    // weights, scratches, the cache and the pair's window in one residency set, committed once
    {
        var bufs: std.ArrayList(mtl.Buffer) = .empty;
        defer bufs.deinit(gpa);
        try model.weights.appendBuffers(gpa, &bufs);
        try h.be.small.appendBuffers(gpa, &bufs);
        try h.be.big.appendBuffers(gpa, &bufs);
        try h.be.cache.appendBuffers(gpa, &bufs);
        if (h.drafter) |d| try d.appendBuffers(gpa, &bufs);
        if (h.mc) |mc| try bufs.append(gpa, mc.wbuf);
        const limit: ?u64 = blk: {
            if (envInt("ERGO_LOAD_LIMIT_GB")) |gb| break :blk gb * (1 << 30);
            if (mtl.ResidencySet.totalRam()) |ram| {
                const guard: u64 = 42 * (1 << 30);
                if (ram > guard) break :blk ram - guard;
            }
            break :blk null;
        };
        h.resident = try Resident.holdUnder(gpa, io, model.device, model.queue, bufs.items, "ergo", limit);
    }
    errdefer if (h.resident) |*r| r.deinit();
    h.warm = if (h.resident) |*r| r.target() else .{ .queue = model.queue };
    if (two) {
        // both ranks meet once before the first forward
        var mine = [1]u64{1};
        var theirs = [1]u64{0};
        try h.link.swap(std.mem.sliceAsBytes(&mine), std.mem.sliceAsBytes(&theirs));
    }
    std.log.info("ergo: Amazon Ergo ({s}) rank {d}/{d}, {d} layers, {d:.1} GiB of weights, context up to {d} tokens", .{ if (model.config.is_tfq5) "TFQ5-3bpw" else "MXFP4", rank, @as(u32, if (two) 2 else 1), model.weights.layers.len, @as(f64, @floatFromInt(model.weights.resident_bytes)) / (1 << 30), window });
    h.config = try lanes.Config.init(gpa, h.be.facts(), if (h.drafter != null) ergo.state.window_rows else 1, if (h.drafter != null) 8 else 0);
    errdefer h.config.deinit(gpa);
    h.clock = .{ .io = io };
    const follows = two and rank == 1;
    h.core = lanes.Engine.init(gpa, &h.config, if (follows) h.stub.backend() else h.be.backend(), h.clock.clock());
    errdefer h.core.deinit();
    h.host = api.LaneHost.init(gpa, io, &h.core, .{ .lanes = 1, .context_window = @intCast(window), .prefill_step = @intCast(ergo.state.prompt_rows), .decode_share = o.decode_share, .structures = true, .logprobs = false });
    if (follows) h.follower = try std.Thread.spawn(.{ .stack_size = 64 << 20 }, follow, .{h});
    if (std.c.getenv("ERGO_NO_KEEPALIVE") == null) h.host.keepalive_target = .{ .ctx = &h.warm, .tick = mtl.keepalive.Target.tick };
    try h.host.start();
    return .{ .engine = h.host.engine(), .close = Host.close, .ctx = h };
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;

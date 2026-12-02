//! GLM-5.3 on MLX affine weights served by the lane host on one Mac, contexts as far as its cache budget reaches.
const std = @import("std");
const mtl = @import("metal");
const api = @import("engine_api");
const tf = @import("tensorfold");
const s5 = tf.glm_ax;
const lanes = tf.lanes;
const Resident = @import("resident.zig").Resident;

const Host = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *s5.Model,
    metal: *s5.backend.Metal,
    warm: mtl.keepalive.Target = undefined, // the residency set's, or the bare queue's, for the lane host's idle ticker
    resident: ?Resident = null, // weights and scratch kept wired between requests, inside the load limit
    limit: ?u64 = null, // GLM_AX_LOAD_LIMIT_GB's bytes, when set: the residency set's ceiling
    config: lanes.Config,
    clock: lanes.backend.WallClock,
    core: lanes.Engine,
    /// GLM_AX_DFLASH2=<dir>: incoai's DFlash2 drafter, and the lane engine's wrapper that drafts with it.
    drafter: ?*s5.dflash2.Drafter = null,
    /// GLM_AX_DSPARK=<dir>: RedHat's DSpark drafter instead (its confidence head's chances: GLM_AX_DSPARK_FLOOR).
    dspark: ?*s5.dspark.Drafter = null,
    wrap: ?lanes.drafted.Drafted = null,
    host: api.LaneHost,
    cache: ?api.prompt_cache.Store = null, // kept prompt states, in what the streams' caches leave of the budget
    cache_cap: u64 = 0, // --prompt-cache-gib's bytes (the budget when unset)
    /// GLM_AX_TANDEM=<settings.json>: the link to the other Mac of a layer pipeline; rank 1's loop running rank 0's
    /// forwards; rank 1's lane core refuses requests (stub).
    link: ?*s5.tandem.Link = null,
    follower: ?std.Thread = null,
    stub: Stub = .{},
    /// GLM_AX_TP_SETTINGS=<settings.json> with GLM_AX_TP_RANKS=2, GLM_AX_TP_RANK=r, GLM_AX_TP_KV=replicated: tensor
    /// parallel over two Macs. Rank 0 serves and tells rank 1 each forward (tp_serve); rank 1 follows and refuses requests.
    tp_pair: ?*s5.tp_mcdma.McdmaPair = null,
    tp_link: s5.tp.Pair = undefined,
    tp_work: ?*s5.tp.Work = null,
    tp_driver: ?*s5.tp_serve.Driver = null,
    tp_follower: ?std.Thread = null,

    fn close(ctx: *anyopaque) void {
        const h: *Host = @ptrCast(@alignCast(ctx));
        h.host.stop();
        if (h.link) |k| {
            if (h.follower) |th| {
                k.stop.store(true, .release);
                th.join();
            } else s5.tandem.stop(k);
            s5.state.cache_hook = null;
        }
        if (h.tp_driver) |d| {
            s5.tp_serve.stop(d);
            s5.tp_serve.driver = null;
            s5.state.cache_hook = null;
        }
        if (h.tp_follower) |th| {
            h.tp_link.abort();
            th.join();
        }
        if (h.cache) |*store| store.deinit();
        h.core.deinit();
        if (h.wrap) |*w| w.deinit();
        if (h.drafter) |d| d.deinit();
        if (h.dspark) |d| d.deinit();
        h.config.deinit(h.gpa);
        s5.residency.drop(h);
        h.metal.deinit();
        if (h.tp_pair) |mc| {
            h.model.pair = null;
            h.model.tpw = null;
            mc.deinit();
            if (h.tp_work) |w| w.deinit();
            if (h.tp_driver) |d| d.deinit();
        }
        h.model.deinit();
        if (h.link) |k| k.deinit();
        h.gpa.destroy(h);
    }
};

fn followTp(h: *Host) void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    s5.tp_serve.follow(h.gpa, h.model, &h.metal.scratch, &h.metal.prompt, &h.tp_link, h.tp_work.?, if (h.resident) |*r| r.follow() else null) catch |err| std.log.err("glm_ax tp rank 1: following rank 0 ended: {s}", .{@errorName(err)});
}

/// Tandem rank 1's lane core: every request refused (rank 0 serves; this Mac runs its forwards' blocks).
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
    s5.tandem.follow(h.model, &h.metal.scratch, &h.metal.prompt, h.link.?) catch |err| std.log.err("glm_ax tandem rank 1: following rank 0 ended: {s}", .{@errorName(err)});
}

pub fn open(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (try o.slideRefusal(a, "Macs")) |why| {
        problem.* = why;
        return null;
    }
    // GLM_AX_TANDEM=<settings.json> (tp_settings' JSON plus "blocks", or GLM_AX_TANDEM_BLOCKS): this Mac's layer
    // blocks of a two-Mac pipeline; rank 0 serves, rank 1 follows (start rank 1 first, both attached to a terminal)
    const tandem_path: ?[]const u8 = if (std.c.getenv("GLM_AX_TANDEM")) |v| std.mem.span(v) else null;
    var tandem: ?s5.config.Tandem = null;
    var link: ?*s5.tandem.Link = null;
    errdefer if (link) |k| k.deinit();
    // a tandem rank that does not come up tells the peer why before it goes (else the peer sees a link timeout)
    var opened = false;
    defer if (!opened) if (link) |k| s5.tandem.bye(k, problem.*);
    if (tandem_path) |sp| {
        problem.* = "startup failed (see that Mac's log)"; // what the peer hears when no other reason is set
        if (std.c.getenv("GLM_AX_DFLASH2") != null or std.c.getenv("GLM_AX_DSPARK") != null) {
            problem.* = "GLM_AX_TANDEM: the drafters (GLM_AX_DFLASH2, GLM_AX_DSPARK) run on one Mac; the pipeline drafts with the MTP head";
            return null;
        }
        const c0 = s5.config.read(gpa, io, o.dir) catch |err| {
            problem.* = try std.fmt.allocPrint(a, "GLM_AX_TANDEM: cannot read {s}/config.json ({s})", .{ o.dir, @errorName(err) });
            return null;
        };
        const rank = s5.tandem.rankIn(gpa, io, sp) catch |err| {
            problem.* = try std.fmt.allocPrint(a, "GLM_AX_TANDEM={s}: no rank 0 or 1 in it ({s})", .{ sp, @errorName(err) });
            return null;
        };
        tandem = s5.tandem.blocksFor(gpa, io, sp, c0.layers, rank) catch |err| {
            problem.* = try std.fmt.allocPrint(a, "GLM_AX_TANDEM={s}: its \"blocks\" (or GLM_AX_TANDEM_BLOCKS) are not layer blocks lo-hi:rank covering 0-{d} from rank 0 ({s})", .{ sp, c0.layers - 1, @errorName(err) });
            return null;
        };
        // connected first (the loads take minutes; both wait for each other at hello)
        link = s5.tandem.Link.initMcdma(gpa, io, sp, rank, s5.tandem.Link.bytesFor(&c0, s5.state.prompt_rows)) catch |err| {
            problem.* = try std.fmt.allocPrint(a, "GLM_AX_TANDEM={s}: the link to the other Mac did not come up ({s})", .{ sp, @errorName(err) });
            return null;
        };
    }
    const tp_path: ?[]const u8 = if (std.c.getenv("GLM_AX_TP_SETTINGS")) |v| std.mem.span(v) else null;
    if (tp_path != null) {
        if (tandem_path != null) {
            problem.* = "GLM_AX_TP_SETTINGS: tensor parallel and GLM_AX_TANDEM are two different two-Mac modes";
            return null;
        }
        const kv: []const u8 = if (std.c.getenv("GLM_AX_TP_KV")) |v| std.mem.span(v) else "";
        const ranks: []const u8 = if (std.c.getenv("GLM_AX_TP_RANKS")) |v| std.mem.span(v) else "";
        if (!std.mem.eql(u8, kv, "replicated") or !std.mem.eql(u8, ranks, "2")) {
            problem.* = "GLM_AX_TP_SETTINGS: set GLM_AX_TP_RANKS=2, GLM_AX_TP_RANK=0|1 and GLM_AX_TP_KV=replicated on both Macs";
            return null;
        }
    }
    if (tp_path == null) if (std.c.getenv("GLM_AX_TP_RANKS")) |v| if (!std.mem.eql(u8, std.mem.span(v), "1")) {
        // tensor parallel runs only under the two-rank harness so far (tf-glm-ax-tp)
        problem.* = "GLM_AX_TP_RANKS is set: the glm_ax engine serves one Mac; tensor parallel runs only in tf-glm-ax-tp for now (unset it)";
        return null;
    };
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const tail = if (tandem) |t| t.rank == t.tailRank() else true;
    const model = s5.Model.load(gpa, io, o.dir, .{ .mtp = o.drafts, .require_mtp = o.drafts and tail, .tandem = tandem }) catch |err| {
        problem.* = if (err == error.GlmMtpHeadMissing) try std.fmt.allocPrint(a, "drafts are on but {s} has no GLM-5.3 MTP head under mtp.* names: serve it with --no-drafts, or the folder that holds the head", .{o.dir}) else try std.fmt.allocPrint(a, "the native GLM-5.3 (MLX affine) engine cannot load this checkpoint ({s})", .{@errorName(err)});
        return null;
    };
    errdefer model.deinit();
    if (link) |k| {
        model.link = k;
        const t = &model.tandem.?;
        const peer_mtp = k.hello(t, model.config.layers, model.tail and model.config.mtp > 0) catch |err| {
            problem.* = try std.fmt.allocPrint(a, "GLM_AX_TANDEM: the other Mac does not run the same pipeline ({s})", .{@errorName(err)});
            model.deinit();
            return null;
        };
        // the MTP head is the tail's: a rank without it drafts through it when the tail has it, and only with
        // GLM_AX_TANDEM_SOLO_MTP=1 (each draft step is a round trip to the other Mac, which costs more than it saves)
        if (!model.tail and !peer_mtp) model.config.mtp = 0;
        if (!model.tail and model.config.mtp > 0) {
            const solo = if (std.c.getenv("GLM_AX_TANDEM_SOLO_MTP")) |v| v[0] == '1' else false;
            if (!solo) {
                model.config.mtp = 0;
                std.log.info("glm_ax tandem: the MTP head is on the other Mac: drafts off (GLM_AX_TANDEM_SOLO_MTP=1 drafts through it; GLM_AX_TANDEM_TAIL=0 puts it here)", .{});
            }
        }
        std.log.info("glm_ax tandem: rank {d}, blocks {d}, the tail (norm, head, MTP) on rank {d}, the peer's MTP head {s}", .{ t.rank, t.n, t.tailRank(), if (peer_mtp) "on" else "off" });
    }
    var ram: u64 = 0;
    var len: usize = @sizeOf(u64);
    if (std.c.sysctlbyname("hw.memsize", &ram, &len, null, 0) != 0) ram = 0;
    const text: ?[]const u8 = if (std.c.getenv("GLM_AX_LOAD_LIMIT_GB")) |v| std.mem.span(v) else null;
    const c = &model.config; // the decode window's and the prompt chunk's buffers, scores sized for the context
    const want: usize = @as(usize, @intCast(@max(1, @min(o.context orelse 16384, s5.config.max_context)))) + s5.state.window_rows + 2;
    const scratch: u64 = s5.state.scratchBytes(c, want, s5.state.window_rows) + s5.state.scratchBytes(c, want, s5.state.prompt_rows);
    const own_budget = s5.budget.caches(ram, model.device.maxWorkingSet(), text, model.checkpoint.residentBytes() + scratch) catch {
        model.deinit();
        problem.* = "GLM_AX_LOAD_LIMIT_GB is not a load limit: give a number of GB above 0 and at most this Mac's RAM, or unset it for 75% of RAM";
        return null;
    };
    if (std.c.getenv("GLM_AX_TP_SETTINGS") != null) s5.state.caches_resident = std.c.getenv("GLM_AX_NO_RESIDENT_CACHES") == null;
    // GLM_AX_TP_CACHE_GB (two-Mac serving, rank 0): the caches' budget is the smaller Mac's, since every cache made
    // here is made there too
    const budget = if (std.c.getenv("GLM_AX_TP_SETTINGS") != null) blk: {
        const v = std.c.getenv("GLM_AX_TP_CACHE_GB") orelse break :blk own_budget;
        const g = std.fmt.parseFloat(f64, std.mem.span(v)) catch break :blk own_budget;
        if (!(g > 0)) break :blk own_budget;
        break :blk @min(own_budget, @as(u64, @intFromFloat(g * (1 << 30))));
    } else own_budget;
    const fits = s5.budget.longest(&model.config, budget, s5.config.max_context);
    const window: i64 = o.context orelse @intCast(@min(fits, 16384));
    if (window < 1 or window > fits) {
        problem.* = try std.fmt.allocPrint(a, "--context {d}: this Mac's GLM-5.3 caches fit {d} tokens under its load limit (75% of RAM, or GLM_AX_LOAD_LIMIT_GB)", .{ window, fits });
        model.deinit(); // after the message, so a failed allocation leaves the model to the errdefer
        return null;
    }
    std.log.info("glm_ax: GLM-5.3 (MLX 4-bit) loaded in {d:.1} s, {d:.1} GiB of weights, {d:.1} GiB for caches, context up to {d} tokens, MTP head {s}", .{ model.load_seconds, @as(f64, @floatFromInt(model.checkpoint.residentBytes())) / (1 << 30), @as(f64, @floatFromInt(budget)) / (1 << 30), window, if (model.config.mtp > 0) "on" else "off" });
    const h = try gpa.create(Host);
    errdefer gpa.destroy(h);
    h.gpa = gpa;
    h.io = io;
    h.model = model;
    h.resident = null;
    h.limit = if (text != null) (s5.budget.limit(ram, model.device.maxWorkingSet(), text) catch null) else null;
    h.metal = try s5.backend.Metal.init(gpa, model, .{ .capacity = want, .streams = @max(o.lanes, 1), .budget = budget });
    errdefer h.metal.deinit();
    h.link = link;
    h.follower = null;
    h.stub = .{};
    h.tp_pair = null;
    h.tp_work = null;
    h.tp_driver = null;
    h.tp_follower = null;
    if (tp_path) |sp| {
        const rows = s5.state.prompt_rows;
        const work = try s5.tp.Work.init(gpa, model.device, model.tp.rank, rows, c.hidden, c.heads, c.kv_lora, s5.state.attn_blocks, s5.state.window_rows, false);
        h.tp_work = work;
        std.log.info("glm_ax tp: rank {d} of 2 loaded; waiting for the other Mac over {s}", .{ model.tp.rank, sp });
        const mc = s5.tp_mcdma.McdmaPair.init(gpa, io, model.device, sp, model.tp.rank, rows * c.hidden * 4) catch |err| {
            problem.* = try std.fmt.allocPrint(a, "GLM_AX_TP_SETTINGS={s}: the link to the other Mac did not come up ({s})", .{ sp, @errorName(err) });
            work.deinit();
            h.metal.deinit();
            gpa.destroy(h);
            model.deinit();
            return null;
        };
        mc.patient = true;
        h.tp_pair = mc;
        h.tp_link = mc.pair();
        model.tpw = work;
        model.pair = &h.tp_link;
        if (model.tp.rank == 0) {
            const d = try s5.tp_serve.Driver.init(gpa, &h.tp_link, work, &h.metal.scratch, &h.metal.prompt);
            h.tp_driver = d;
            s5.tp_serve.driver = d;
            s5.state.cache_hook = s5.tp_serve.hook(d);
        }
    }
    const tp_follows = tp_path != null and model.tp.rank == 1;
    if (link) |k| {
        if (k.rank == 0) {
            // every cache rank 0 makes is made on rank 1 too (by id)
            s5.state.cache_hook = s5.tandem.hook(k);
        } else h.follower = try std.Thread.spawn(.{ .stack_size = 64 << 20 }, follow, .{h});
    }
    if ((link == null or link.?.rank == 0) and !tp_follows) try h.metal.warm();
    {
        const fullb = s5.state.cacheBytes(&model.config, want);
        const r = s5.backend.Metal.reclaimableBytes();
        std.log.info("glm_ax: allocation: a whole-context stream cache is {d:.1} GiB; reclaimable now {d:.1} GiB: streams get {s}", .{ @as(f64, @floatFromInt(fullb)) / (1 << 30), if (r) |x| @as(f64, @floatFromInt(x)) / (1 << 30) else -1.0, if (r) |x| (if (x >= fullb + (48 << 30)) "whole-context caches (live reuse in place)" else "prompt + reply caches (whole-context would leave under 48 GiB reclaimable)") else "prompt + reply caches" });
    }
    h.drafter = null;
    h.wrap = null;
    if (!tp_follows) if (std.c.getenv("GLM_AX_DFLASH2")) |dir| if (o.drafts) {
        try h.metal.measureWindows();
        h.drafter = s5.dflash2.Drafter.init(gpa, io, model, std.mem.span(dir)) catch |err| {
            problem.* = try std.fmt.allocPrint(a, "GLM_AX_DFLASH2={s}: the DFlash2 drafter cannot load ({s})", .{ std.mem.span(dir), @errorName(err) });
            h.metal.deinit();
            gpa.destroy(h);
            model.deinit();
            return null;
        };
        h.wrap = try lanes.drafted.Drafted.init(gpa, h.metal.backend(), h.drafter.?.drafter());
    };
    h.dspark = null;
    if (h.wrap == null and !tp_follows) if (std.c.getenv("GLM_AX_DSPARK")) |dir| if (o.drafts) {
        try h.metal.measureWindows();
        h.dspark = s5.dspark.Drafter.init(gpa, io, model, std.mem.span(dir)) catch |err| {
            problem.* = try std.fmt.allocPrint(a, "GLM_AX_DSPARK={s}: the DSpark drafter cannot load ({s})", .{ std.mem.span(dir), @errorName(err) });
            h.metal.deinit();
            gpa.destroy(h);
            model.deinit();
            return null;
        };
        if (std.c.getenv("GLM_AX_DUAL")) |v| if (v[0] == '1') {
            h.dspark.?.mtp = h.metal;
            std.log.info("glm_ax: GLM_AX_DUAL=1: each stream's rounds drafted by DSpark or the MTP head, whichever measures more tokens a ms", .{});
        };
        h.wrap = try lanes.drafted.Drafted.init(gpa, h.metal.backend(), h.dspark.?.drafter());
    };
    errdefer if (h.wrap) |*w| w.deinit();
    errdefer if (h.drafter) |d| d.deinit();
    errdefer if (h.dspark) |d| d.deinit();
    const target_facts = h.metal.facts();
    h.config = try lanes.Config.init(gpa, if (h.wrap) |*w| w.facts(target_facts) else target_facts, s5.state.window_rows, s5.state.window_rows - 1);
    errdefer h.config.deinit(gpa);
    h.clock = .{ .io = io };
    h.core = lanes.Engine.init(gpa, &h.config, if (h.wrap) |*w| w.backend() else if ((link != null and link.?.rank == 1) or tp_follows) h.stub.backend() else h.metal.backend(), h.clock.clock());
    errdefer h.core.deinit();
    h.host = api.LaneHost.init(gpa, io, &h.core, .{ .lanes = o.lanes, .context_window = @intCast(window), .prefill_step = @intCast(s5.state.prompt_rows), .decode_share = o.decode_share, .structures = true, .logprobs = true });
    // shortest-remaining-first among prompt passes and replies (GLM-5.3-Flash's default on one Mac), now that the
    // backend steps prompts a chunk a call (GLM_AX_STEPS); TENSORFOLD_PREFILL_ORDER still overrides
    // ...except with layer slices (GLM_AX_STEPS=1, GLM_AX_STEP_MS > 0): there the host alternates one slice and one
    // decode round; SRPT's reply-first share (its floor gives a long prompt 10% of the time) let decode take ~90% of the
    // wall time and tripled a 26k prompt's first token (bCM: 130.5 s vs 44.3 s)
    if (std.c.getenv("TENSORFOLD_PREFILL_ORDER") == null and o.decode_share == null and std.c.getenv("TENSORFOLD_PREFILL_SHARE") == null and h.host.share.p >= 1 and !slicesOn())
        h.host.srpt = @TypeOf(h.host.srpt).withDefault(true);
    // GLM_AX_STEPS=1 runs a prompt chunk in layer slices over several calls (GLM_AX_STEP_MS): SRPT's fill rate counts
    // the calls that add no rows toward the chunk's rows
    if (std.c.getenv("GLM_AX_STEPS")) |v| if (v[0] == '1') {
        h.host.srpt.carry = true;
    };
    h.cache = null;
    h.cache_cap = if (o.prompt_cache_gib) |g| @intFromFloat(g * (1 << 30)) else budget;
    if (link != null or tp_path != null) h.cache_cap = 0; // kept prompt states copy whole caches: one Mac only for now
    if (h.cache_cap > 0) {
        const M = s5.backend.Metal;
        // the MTP head keys row at-1 with token at; prompt chunks change arithmetic with their rows
        const rules: api.prompt_cache.Rules = .{ .lookahead = @intFromBool(model.config.mtp > 0), .planned = true, .grid = @intCast(s5.state.prompt_rows), .min_prompt = 0 };
        h.cache = api.prompt_cache.Store.init(gpa, .{ .ptr = h.metal, .vtable = &.{ .bytes = M.snapBytes, .save = M.snapSave, .restore = M.snapRestore, .drop = M.snapDrop } }, rules, @min(h.cache_cap, budget));
        h.host.cache = &h.cache.?;
        h.host.info_.prompt_cache = true;
        h.metal.room = .{ .ctx = h, .fit = fitCache };
    }
    errdefer if (h.cache) |*store| store.deinit();
    try s5.residency.hold(h);
    errdefer s5.residency.drop(h);
    // tensor parallel: the pair's window and the rank's exchange buffers stay wired with the rest
    if (h.tp_pair) |mc| if (h.resident) |*r| {
        const w = h.tp_work.?;
        if (!r.tryAddNow(&.{ mc.wbuf, w.part, w.part_in, w.olocal, w.fence })) std.log.warn("glm_ax tp: the pair's buffers did not join the residency set", .{});
    };
    // rank 1 follows from here (its caches join the set as they are made)
    if (tp_follows) h.tp_follower = try std.Thread.spawn(.{ .stack_size = 64 << 20 }, followTp, .{h});
    // tandem rank 1: the caches its follower makes join the set too
    if (link) |k| if (h.resident) |*r| {
        k.resident = r.follow();
    };
    // GLM_AX_NO_KEEPALIVE=1: no idle keepalive ticker (its probes are command buffers of their own on the GPU)
    if (std.c.getenv("GLM_AX_NO_KEEPALIVE") == null) h.host.keepalive_target = .{ .ctx = &h.warm, .tick = mtl.keepalive.Target.tick };
    try h.host.start();
    opened = true;
    return .{ .engine = h.host.engine(), .close = Host.close, .ctx = h };
}

/// Metal.room's fit: the kept states' budget is what the streams leave, at most the cap; the least valuable go first.
fn fitCache(ctx: *anyopaque, bytes: u64, restoring: ?*anyopaque, prompt: []const u32) void {
    const h: *Host = @ptrCast(@alignCast(ctx));
    const store = if (h.cache) |*owned| owned else return;
    store.budget = @min(h.cache_cap, bytes);
    const Left = struct {
        s: *const api.prompt_cache.Store,
        pub fn fits(l: @This()) bool {
            return l.s.held <= l.s.budget;
        }
    };
    _ = store.giveBack(restoring, prompt, Left{ .s = store });
}

/// GLM_AX_STEPS=1 with a slice budget (GLM_AX_STEP_MS unset or above 0): prompt chunks run in layer slices.
fn slicesOn() bool {
    const v = std.c.getenv("GLM_AX_STEPS") orelse return false;
    if (v[0] != '1') return false;
    const ms = std.c.getenv("GLM_AX_STEP_MS") orelse return true;
    return !(ms[0] == '0' and ms[1] == 0);
}

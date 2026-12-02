//! GLM-5.3 on MLX affine weights in tandem (layer-pipeline) over two ranks in one process: each rank a Model holding
//! its blocks' layers (GLM_AX_TANDEM_BLOCKS), rank 1 following on a thread, the rows handed across through the
//! in-process link (glm_ax/tandem.zig: the same messages and pipeline code as two Macs). A prompt's chunks and a
//! greedy reply as tf-glm-ax-run does them: the ids, GLM_DUMP and GLM_TOPDUMP must equal tf-glm-ax-run's bit for bit.
const std = @import("std");
pub const tf_metal4 = true;
const platform = @import("sys");
const tf = @import("tensorfold");
const tok = @import("tokenizer");
const mtl = @import("metal");
const g = tf.glm_ax;
const a = std.heap.page_allocator;

const usage =
    \\tf-glm-ax-tandem MODEL_DIR PROMPT (a .txt file: a user message in GLM's chat format; else token ids)
    \\GLM_AX_TANDEM_BLOCKS (default 0-11:0,12-26:1,27-41:0,42-56:1,57-71:0,72-77:1), GLM_MAX (64), GLM_CONTEXT (8192),
    \\GLM_CHUNK (prompt rows a forward), GLM_DUMP=FILE (the last chunk's fp32 residual after the last layer, as
    \\tf-glm-ax-run writes it), GLM_FORCED=1 (rows 16 at a time, each row's pick against the next token),
    \\GLM_TOPDUMP=FILE (with GLM_FORCED), GLM_EFFORT, GLM_AX_TANDEM_LOG=1 (a line a forward),
    \\GLM_AX_TANDEM_OVERLAP=0 (prompt chunks one at a time), GLM_AX_TANDEM_PRE=0 (no block encoded ahead),
    \\GLM_AX_TANDEM_LAZY=1 (decode blocks committed ahead behind a shared event), GLM_AX_NO_RESIDENCY=1,
    \\GLM_LAYERS=N with GLM_AX_TANDEM_BLOCKS over 0..N-1 (no head: GLM_MAX one-row forwards timed),
    \\GLM_AX_TANDEM_ONEQUEUE=1 (both ranks on one command queue; not with LAZY), GLM_AX_TANDEM_TAIL (0|1, the
    \\head's rank, default 0), GLM_STREAMS=k (k streams, shared greedy rounds through runMany, as GLM_AX_BATCH serves
    \\them), GLM_AX_TANDEM_SINGLE=1 (the same streams on one Mac, the whole model: the reference)
;

fn env(name: [:0]const u8, default: u64) u64 {
    const v = platform.c.getenv(name) orelse return default;
    return std.fmt.parseInt(u64, std.mem.span(v), 10) catch default;
}

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn since(t0: u64) f64 {
    return @as(f64, @floatFromInt(nowNs() - t0)) / 1e9;
}

fn logit(word: u16) f32 {
    return @bitCast(@as(u32, word) << 16);
}

fn argmax(l: []const u16) u32 {
    var best: usize = 0;
    for (l, 0..) |w, i| if (logit(w) > logit(l[best])) {
        best = i;
    };
    return @intCast(best);
}

fn readPrompt(io: std.Io, file: []const u8, t: anytype) ![]const u32 {
    const text = try std.Io.Dir.cwd().readFileAlloc(io, file, a, .limited(64 << 20));
    var prompt: std.ArrayList(u32) = .empty;
    if (std.mem.endsWith(u8, file, ".txt")) {
        const effort: []const u8 = if (platform.c.getenv("GLM_EFFORT")) |v| std.mem.span(v) else "Low";
        const chat = try std.fmt.allocPrint(a, "[gMASK]<sop><|system|>Reasoning Effort: {s}<|user|>{s}<|assistant|><think>", .{ effort, std.mem.trim(u8, text, " \n") });
        try prompt.appendSlice(a, try t.encode(a, chat));
    } else {
        var it = std.mem.tokenizeAny(u8, text, " \n\r\t,[]");
        while (it.next()) |w| try prompt.append(a, try std.fmt.parseInt(u32, w, 10));
    }
    if (prompt.items.len == 0) return error.EmptyPrompt;
    return prompt.items;
}

const Follower = struct {
    m: *g.Model,
    small: g.state.Scratch,
    big: g.state.Scratch,
    k: *g.tandem.Link,
    err: ?anyerror = null,

    fn main(f: *Follower) void {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        g.tandem.follow(f.m, &f.small, &f.big, f.k) catch |e| {
            f.err = e;
            f.k.failed.store(true, .release);
        };
    }
};

/// GLM_STREAMS=k (or GLM_AX_TANDEM_SINGLE=1): k streams of the same prompt, each prefilled in chunks, then greedy
/// rounds of one row a stream through forward.runMany (the backend's shared rounds, GLM_AX_BATCH) or run (one): the
/// same calls on one Mac and on the pipeline, so the two runs' ids compare token for token.
fn runStreams(m: *g.Model, io: std.Io, s: *g.state.Scratch, big: *g.state.Scratch, prompt: []const u32, k: usize, max: usize, chunk: usize, context: usize, follow: ?mtl.ResidencySet.Follow, t: anytype) !void {
    _ = io;
    const c = &m.config;
    const caches = try a.alloc(g.state.Cache, k);
    defer a.free(caches);
    for (caches) |*cc| {
        cc.* = try g.state.Cache.init(m.device, c, context);
        if (follow) |f| cc.setResident(f);
    }
    defer for (caches) |*cc| cc.deinit();
    const next = try a.alloc(u32, k);
    defer a.free(next);
    const done = try a.alloc(bool, k);
    defer a.free(done);
    var replies = try a.alloc(std.ArrayList(u32), k);
    defer a.free(replies);
    const t0 = nowNs();
    for (caches, 0..) |*cache, i| {
        var at: usize = 0;
        while (at < prompt.len) {
            const n = @min(chunk, prompt.len - at);
            const sc = if (n > g.state.window_rows) big else s;
            try g.forward.run(m, sc, cache, prompt[at .. at + n], .{ .hidden = .{ .buf = sc.hid } });
            cache.len += n;
            at += n;
        }
        next[i] = argmax(cache.logits.slice(u16, c.vocab));
        replies[i] = .empty;
        try replies[i].append(a, next[i]);
        done[i] = false;
    }
    const t_prompt = since(t0);
    var segs: [g.state.window_rows]g.forward.Seg = undefined;
    var ids: [g.state.window_rows]u32 = undefined;
    var who: [g.state.window_rows]usize = undefined;
    const t1 = nowNs();
    var rounds: usize = 0;
    while (true) {
        var n: usize = 0;
        for (caches, 0..) |*cache, i| {
            if (done[i] or replies[i].items.len >= max) continue;
            var eos = false;
            for (c.eos[0..c.eos_n]) |e| eos = eos or e == next[i];
            if (eos) {
                done[i] = true;
                continue;
            }
            if (n == g.state.window_rows) break;
            segs[n] = .{ .cache = cache, .start = cache.len, .n = 1 };
            ids[n] = next[i];
            who[n] = i;
            n += 1;
        }
        if (n == 0) break;
        if (n == 1) {
            try g.forward.run(m, s, segs[0].cache, ids[0..1], .{ .all = true, .hidden = .{ .buf = segs[0].cache.hidden } });
        } else try g.forward.runMany(m, s, segs[0..n], ids[0..n], .{ .all = true, .hidden = .{ .buf = segs[0].cache.hidden } });
        for (0..n) |r| {
            const i = who[r];
            caches[i].len += 1;
            next[i] = argmax(s.logits_all.slice(u16, n * c.vocab)[r * c.vocab ..][0..c.vocab]);
            try replies[i].append(a, next[i]);
        }
        rounds += 1;
    }
    const t_decode = since(t1);
    var tokens: usize = 0;
    for (replies) |r| tokens += r.items.len - 1;
    std.debug.print("{d} streams: prompts {d:.3} s; {d} rounds, {d} tokens in {d:.3} s = {d:.2} tok/s\n", .{ k, t_prompt, rounds, tokens, t_decode, @as(f64, @floatFromInt(tokens)) / t_decode });
    for (replies, 0..) |*r, i| {
        std.debug.print("stream {d} ids:", .{i});
        for (r.items) |id| std.debug.print(" {d}", .{id});
        std.debug.print("\nstream {d} text: {s}\n", .{ i, try t.decode(a, r.items, false) });
        r.deinit(a);
    }
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const argv = try init.minimal.args.toSlice(init.arena.allocator());
    if (argv.len < 3) {
        std.debug.print("{s}\n", .{usage});
        return error.Usage;
    }
    const text_blocks: []const u8 = if (platform.c.getenv("GLM_AX_TANDEM_BLOCKS")) |v| std.mem.span(v) else "0-11:0,12-26:1,27-41:0,42-56:1,57-71:0,72-77:1";
    const c0 = try g.config.read(a, io, argv[1]);
    const nstreams: usize = @intCast(@max(1, env("GLM_STREAMS", 1)));
    if (platform.c.getenv("GLM_AX_TANDEM_SINGLE") != null) {
        // the reference: the whole model on this Mac, the same streams and rounds (GLM_AX_K8 and the rest as set)
        const m1 = try g.Model.load(a, io, argv[1], .{ .mtp = false });
        defer m1.deinit();
        var tk = try tok.loadTokenizer(io, a, try std.fmt.allocPrint(a, "{s}/tokenizer.json", .{argv[1]}));
        const pr = try readPrompt(io, argv[2], &tk);
        const mx: usize = @intCast(env("GLM_MAX", 64));
        const ctx: usize = @max(@as(usize, @intCast(env("GLM_CONTEXT", 8192))), pr.len + mx + 2);
        var s1 = try g.state.Scratch.init(m1.device, &m1.config, ctx, g.state.window_rows);
        defer s1.deinit();
        var b1 = try g.state.Scratch.init(m1.device, &m1.config, ctx, g.state.prompt_rows);
        defer b1.deinit();
        var res = try g.residency.holdModel(a, io, m1, .{ &s1, &b1 }, &.{}, "glm_ax single");
        defer if (res) |*r| r.deinit();
        std.debug.print("single Mac: {d} streams, residency set {s}\n", .{ nstreams, if (res != null) "on" else "off" });
        try runStreams(m1, io, &s1, &b1, pr, nstreams, mx, @intCast(@max(1, env("GLM_CHUNK", g.state.prompt_rows))), ctx, if (res) |*r| r.follow() else null, &tk);
        return;
    }
    // GLM_LAYERS=N: the first N layers only (the blocks cover 0..N-1), no head: the forwards are timed, not decoded
    const layers: ?u32 = if (platform.c.getenv("GLM_LAYERS") != null) @intCast(env("GLM_LAYERS", c0.layers)) else null;
    if (layers != null and platform.c.getenv("GLM_AX_TANDEM_BLOCKS") == null) {
        std.debug.print("GLM_LAYERS needs GLM_AX_TANDEM_BLOCKS covering layers 0 to N-1 (e.g. 0-7:0,8-15:1 for 16)\n", .{});
        return error.Usage;
    }
    var models: [2]*g.Model = undefined;
    for (&models, 0..) |*m, r| {
        const t = try g.config.parseBlocks(text_blocks, layers orelse c0.layers, @intCast(r));
        const t0 = nowNs();
        m.* = try g.Model.load(a, io, argv[1], .{ .mtp = false, .tandem = t, .layers = layers });
        std.debug.print("rank {d} loaded in {d:.1} s: {d:.2} GiB of weights, Metal allocated {d:.2} GiB, tail {}\n", .{ r, since(t0), @as(f64, @floatFromInt(m.*.checkpoint.residentBytes())) / (1 << 30), @as(f64, @floatFromInt(m.*.device.allocated())) / (1 << 30), m.*.tail });
    }
    // GLM_AX_TANDEM_ONEQUEUE=1: both ranks commit to rank 0's queue (one queue on the GPU); rank 1's own is put back
    // before its model goes
    const own_q1 = models[1].queue;
    const one_queue = platform.c.getenv("GLM_AX_TANDEM_ONEQUEUE") != null;
    if (one_queue) {
        if (g.tandem.lazyOn()) {
            // a block committed ahead waits on its event at the head of the queue: the peer's blocks would queue behind it
            std.debug.print("GLM_AX_TANDEM_ONEQUEUE and GLM_AX_TANDEM_LAZY do not go together (the waiting block holds the one queue)\n", .{});
            return error.Usage;
        }
        models[1].queue = models[0].queue;
    }
    defer for (models, 0..) |mm, r| {
        if (r == 1) mm.queue = own_q1;
        mm.deinit();
    };
    const m = models[0];
    const c = &m.config;
    const has_head = models[1].weights.head != null or models[0].weights.head != null;
    // rank 0's caches are made from here on (the follower makes its own with its layer set)
    g.state.owned = m.weights.owned;
    var t = try tok.loadTokenizer(io, a, try std.fmt.allocPrint(a, "{s}/tokenizer.json", .{argv[1]}));
    const max: usize = @intCast(env("GLM_MAX", 64));
    const file = argv[2];
    const text = try std.Io.Dir.cwd().readFileAlloc(io, file, a, .limited(64 << 20));
    var prompt: std.ArrayList(u32) = .empty;
    if (std.mem.endsWith(u8, file, ".txt")) {
        const effort: []const u8 = if (platform.c.getenv("GLM_EFFORT")) |v| std.mem.span(v) else "Low";
        const chat = try std.fmt.allocPrint(a, "[gMASK]<sop><|system|>Reasoning Effort: {s}<|user|>{s}<|assistant|><think>", .{ effort, std.mem.trim(u8, text, " \n") });
        try prompt.appendSlice(a, try t.encode(a, chat));
    } else {
        var it = std.mem.tokenizeAny(u8, text, " \n\r\t,[]");
        while (it.next()) |w| try prompt.append(a, try std.fmt.parseInt(u32, w, 10));
    }
    if (prompt.items.len == 0) return error.EmptyPrompt;
    const forced = platform.c.getenv("GLM_FORCED") != null;
    const chunk: usize = if (forced) g.state.window_rows else @intCast(@max(1, env("GLM_CHUNK", g.state.prompt_rows)));
    const context: usize = @max(@as(usize, @intCast(env("GLM_CONTEXT", 8192))), prompt.items.len + max + 2);

    const links = try g.tandem.Link.initLocalPair(a, g.tandem.Link.bytesFor(c, g.state.prompt_rows));
    defer for (links) |k| k.deinit();
    for (models, links) |mm, k| mm.link = k;
    _ = try links[0].send(.{ .op = @intFromEnum(g.tandem.Op.hello), .a = models[0].tandem.?.digest(), .b = (@as(u64, c.layers) << 8), .stream = 0 }, &.{});
    _ = try links[1].hello(&models[1].tandem.?, models[1].config.layers, false);
    {
        const msg = try links[0].recv(true);
        if (msg.head.op != @intFromEnum(g.tandem.Op.hello) or msg.head.a != models[0].tandem.?.digest()) return error.GlmTandemPeerMismatch;
        try links[0].done();
    }
    var fol: Follower = .{ .m = models[1], .small = try g.state.Scratch.init(models[1].device, &models[1].config, context, g.state.window_rows), .big = try g.state.Scratch.init(models[1].device, &models[1].config, context, g.state.prompt_rows), .k = links[1] };
    defer {
        fol.small.deinit();
        fol.big.deinit();
    }
    // each rank's weights and scratch in a residency set on its queue, as the server keeps them (GLM_AX_NO_RESIDENCY=1:
    // none); rank 1's caches join its set as it makes them
    var res1 = try g.residency.holdModel(a, io, models[1], .{ &fol.small, &fol.big }, &.{}, "glm_ax tandem rank 1");
    defer if (res1) |*r| r.deinit();
    if (res1) |*r| links[1].resident = r.follow();
    const th = try std.Thread.spawn(.{ .stack_size = 64 << 20 }, Follower.main, .{&fol});
    g.state.cache_hook = g.tandem.hook(links[0]);
    defer g.state.cache_hook = null;

    var scratch = try g.state.Scratch.init(m.device, c, context, g.state.window_rows);
    defer scratch.deinit();
    var big = try g.state.Scratch.init(m.device, c, context, g.state.prompt_rows);
    defer big.deinit();
    var cache = try g.state.Cache.init(m.device, c, context);
    var res0 = try g.residency.holdModel(a, io, m, .{ &scratch, &big }, &.{}, "glm_ax tandem rank 0");
    defer if (res0) |*r| r.deinit();
    if (res0) |*r| cache.setResident(r.follow());
    std.debug.print("residency sets: rank 0 {s}, rank 1 {s} (GLM_AX_NO_RESIDENCY=1: none)\n", .{ if (res0 != null) "on" else "off", if (res1 != null) "on" else "off" });
    if (nstreams > 1) {
        cache.deinit();
        const r = runStreams(m, io, &scratch, &big, prompt.items, nstreams, max, chunk, context, if (res0) |*x| x.follow() else null, &t);
        g.tandem.stop(links[0]);
        th.join();
        if (fol.err) |e| std.debug.print("follower ended: {s}\n", .{@errorName(e)});
        for (links, 0..) |k, rr| std.debug.print("rank {d}: {d} hops out, {d} in, GPU {d:.3} s, waiting {d:.3} s\n", .{ rr, k.stats.hops_out, k.stats.hops_in, k.stats.gpu_s, @as(f64, @floatFromInt(k.stats.wait_ns)) / 1e9 });
        return r;
    }
    std.debug.print("== {s}: {d} prompt tokens, chunks of {d}, blocks {s}, caches {d:.2} GiB on rank 0\n", .{ file, prompt.items.len, chunk, text_blocks, @as(f64, @floatFromInt(g.state.cacheBytes(c, context))) / (1 << 30) });

    var top: std.ArrayList(u32) = .empty;
    var agree: usize = 0;
    var last_n: usize = 0;
    const t0 = nowNs();
    var at: usize = 0;
    const res = blk: {
        if (!forced and g.tandem.overlapOn()) {
            // the chunks pipelined (GLM_AX_TANDEM_OVERLAP): chunk k + 1 on rank 0 while chunk k runs on rank 1
            var ends: std.ArrayList(usize) = .empty;
            while (at < prompt.items.len) {
                at = @min(at + chunk, prompt.items.len);
                try ends.append(a, at);
            }
            g.tandem.feed(m, &big, &scratch, &cache, prompt.items, ends.items, false, has_head) catch |e| break :blk e;
            cache.len += prompt.items.len;
            last_n = prompt.items.len - (if (ends.items.len > 1) ends.items[ends.items.len - 2] else 0);
            break :blk {};
        }
        while (at < prompt.items.len) {
            const n = @min(chunk, prompt.items.len - at);
            const s = if (n > g.state.window_rows) &big else &scratch;
            g.forward.run(m, s, &cache, prompt.items[at .. at + n], if (has_head) .{ .all = forced, .hidden = .{ .buf = s.hid } } else .{ .head = false }) catch |e| break :blk e;
            if (forced) for (0..n) |r| {
                const pick = argmax(s.logits_all.slice(u16, n * c.vocab)[r * c.vocab ..][0..c.vocab]);
                try top.append(a, pick);
                if (at + r + 1 < prompt.items.len and pick == prompt.items[at + r + 1]) agree += 1;
                if (r + 1 == n) @memcpy(cache.logits.slice(u16, c.vocab), s.logits_all.slice(u16, n * c.vocab)[r * c.vocab ..][0..c.vocab]);
            };
            cache.len += n;
            at += n;
            last_n = n;
        }
        break :blk {};
    };
    const t_prompt = since(t0);
    res catch |e| {
        std.debug.print("prompt failed: {s} (follower: {s})\n", .{ @errorName(e), if (fol.err) |x| @errorName(x) else "ok" });
        g.tandem.stop(links[0]);
        th.join();
        return e;
    };
    std.debug.print("prompt: {d} tokens in {d:.3} s = {d:.1} tok/s", .{ prompt.items.len, t_prompt, @as(f64, @floatFromInt(prompt.items.len)) / t_prompt });
    if (forced) std.debug.print(", next-token agreement {d}/{d}", .{ agree, prompt.items.len - 1 });
    std.debug.print("\n", .{});
    // the residual after the last layer is on the tail's rank (rank 1 in the default blocks): read it there
    const tail_s = if (models[1].tail) (if (last_n > g.state.window_rows) &fol.big else &fol.small) else (if (last_n > g.state.window_rows) &big else &scratch);
    const resid_dump = try a.dupe(u8, tail_s.resid.contents()[0 .. last_n * c.hidden * 4]);
    var reply: std.ArrayList(u32) = .empty;
    // without a head: one-row forwards of the prompt's last token, timed (no logits to pick from)
    var next = if (has_head) argmax(cache.logits.slice(u16, c.vocab)) else prompt.items[prompt.items.len - 1];
    try reply.append(a, next);
    const t1 = nowNs();
    while (reply.items.len < max) {
        var done = false;
        if (has_head) for (c.eos[0..c.eos_n]) |e| {
            done = done or e == next;
        };
        if (done) break;
        g.forward.run(m, &scratch, &cache, &.{next}, if (has_head) .{} else .{ .head = false }) catch |e| {
            std.debug.print("decode failed: {s} (follower: {s})\n", .{ @errorName(e), if (fol.err) |x| @errorName(x) else "ok" });
            break;
        };
        cache.len += 1;
        if (has_head) next = argmax(cache.logits.slice(u16, c.vocab));
        try reply.append(a, next);
    }
    const t_decode = since(t1);
    cache.deinit();
    g.tandem.stop(links[0]);
    th.join();
    if (fol.err) |e| std.debug.print("follower ended: {s}\n", .{@errorName(e)});
    const steps = reply.items.len - 1;
    std.debug.print("decode: {d} tokens in {d:.3} s = {d:.2} tok/s ({d:.2} ms a token)\n", .{ steps, t_decode, @as(f64, @floatFromInt(steps)) / t_decode, 1000.0 * t_decode / @as(f64, @floatFromInt(@max(steps, 1))) });
    for (links, 0..) |k, r| {
        const x = k.stats;
        std.debug.print("rank {d}: {d} hops out, {d} in, {d:.1} MiB sent, GPU {d:.3} s, waiting {d:.3} s, posting {d:.3} s\n", .{ r, x.hops_out, x.hops_in, @as(f64, @floatFromInt(x.bytes_out)) / (1 << 20), x.gpu_s, @as(f64, @floatFromInt(x.wait_ns)) / 1e9, @as(f64, @floatFromInt(x.send_ns)) / 1e9 });
    }
    if (platform.c.getenv("GLM_TOPDUMP")) |path| {
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = std.mem.span(path), .data = std.mem.sliceAsBytes(top.items) });
        std.debug.print("dumped {d} rows' top-1 to {s}\n", .{ top.items.len, std.mem.span(path) });
    }
    if (platform.c.getenv("GLM_DUMP")) |path| {
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = std.mem.span(path), .data = resid_dump });
        std.debug.print("dumped {d} rows of fp32 residual to {s}\n", .{ last_n, std.mem.span(path) });
    }
    std.debug.print("ids:", .{});
    for (reply.items) |id| std.debug.print(" {d}", .{id});
    std.debug.print("\ntext: {s}\n", .{try t.decode(a, reply.items, false)});
}

//! GLM-5.3 on MLX affine weights, tensor parallel over two ranks (glm_ax/tp.zig): the FFN split by channel, the
//! caches split by token (GLM_AX_TP_KV=sharded, the default; =replicated keeps them whole on both), the indexer's
//! top-k merged, attention merged per head, and from unembed on each rank's 32 heads.
//! Fake mode (GLM_AX_TP_SETTINGS unset): both ranks in one process, a thread and a Model each, through the in-process
//! pair. Two-process mode (GLM_AX_TP_SETTINGS=<file>, GLM_AX_TP_RANK=r): this process is rank r, the peer Mac the
//! other, over MCDMA (start rank 1 first; keep both attached to a terminal). A prompt's chunks, then a greedy reply
//! one row a step (no drafts), as tf-glm-ax-run does; both ranks must hold the same bits.
const std = @import("std");
/// The Metal wrapper compiles Metal 4 in (GLM_AX_METAL4=1 takes it at run time).
pub const tf_metal4 = true;
const platform = @import("sys");
const tf = @import("tensorfold");
const tok = @import("tokenizer");
const mtl = @import("metal");
const g = tf.glm_ax;
const a = std.heap.page_allocator;

const usage =
    \\tf-glm-ax-tp MODEL_DIR PROMPT (a .txt file: a user message in GLM's chat format; else token ids)
    \\Fake mode: both ranks of GLM_AX_TP_RANKS=2 in one process (about 400 GiB of weights: the 512 GB Mac only).
    \\Two Macs: GLM_AX_TP_SETTINGS=<settings.json> GLM_AX_TP_RANK=<r> on each (rank 1 first, attached to a terminal).
    \\GLM_AX_TP_KV (sharded | replicated), GLM_AX_TP_CHANNELS (rank 0's channels of each expert's 2048, 1024),
    \\GLM_LAYERS (the first N layers, no head), GLM_SHARDS, GLM_MAX (reply tokens, 64), GLM_CONTEXT (8192), GLM_CHUNK
    \\(prompt rows a forward), GLM_DUMP=FILE (rank 0's last chunk's fp32 residual rows, as tf-glm-ax-run writes it),
    \\GLM_FORCED=1 (prompt rows 16 at a time, each row's pick against the next token), GLM_TOPDUMP=FILE (with
    \\GLM_FORCED: every row's top-1 as u32), GLM_AX_SEL_DUMP=FILE (rank 0: every indexer layer's merged selection a
    \\row; tf-glm-ax-run with the same variable, GLM_CHUNK and prompt writes the single Mac's: the files must be equal),
    \\GLM_EFFORT (the system line's reasoning effort, Low)
;

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;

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

const Job = struct {
    prompt: []const u32,
    max: usize,
    forced: bool,
    /// GLM_MTP=1: the MTP layer loaded, a greedy draft a step verified with the next token's row (depth 1).
    mtp: bool = false,
    chunk: usize,
};

const Rank = struct {
    r: u32,
    m: *g.Model,
    scratch: g.state.Scratch = undefined,
    big: g.state.Scratch = undefined,
    cache: g.state.Cache = undefined,
    work: *g.tp.Work = undefined,
    pair: g.tp.Pair = undefined,
    reply: std.ArrayList(u32) = .empty,
    picks: std.ArrayList(u32) = .empty,
    agree: usize = 0,
    /// Reply tokens where the peer's pick differed from rank 0's (rank 1 counts them).
    differ: usize = 0,
    last_n: usize = 0,
    last_big: bool = false,
    t_prompt: f64 = 0,
    t_decode: f64 = 0,
    drafted: usize = 0,
    accepted: usize = 0,
    steps: usize = 0,
    /// The exchanges over the decode steps (the stats before the first step and after the last).
    decode_stats: [2]g.tp.Stats = .{ .{}, .{} },
    err: ?anyerror = null,
    /// Its weights, scratch, caches and TP buffers in a residency set on its queue (GLM_AX_NO_RESIDENCY=1: none).
    res: ?mtl.resident.Resident = null,

    fn lastResid(rk: *Rank) []const u8 {
        const s = if (rk.last_big) &rk.big else &rk.scratch;
        return s.resid.contents()[0 .. rk.last_n * rk.m.config.hidden * 4];
    }

    /// Both ranks' greedy pick: rank 0's (a difference counted on rank 1).
    fn agreeOn(rk: *Rank, id: u32) !u32 {
        var mine = [1]u32{id};
        var theirs = [1]u32{0};
        try rk.work.swap(&rk.pair, .other, std.mem.sliceAsBytes(&mine), std.mem.sliceAsBytes(&theirs));
        if (rk.r == 0) return id;
        if (theirs[0] != id) rk.differ += 1;
        return theirs[0];
    }

    fn main(rk: *Rank, job: *const Job) void {
        rk.drive(job) catch |e| {
            rk.err = e;
            rk.pair.abort();
        };
    }

    fn drive(rk: *Rank, job: *const Job) !void {
        const m = rk.m;
        const c = &m.config;
        const head = m.weights.head != null;
        const prompt = job.prompt;
        rk.cache.len = 0;
        const t0 = nowNs();
        var at: usize = 0;
        while (at < prompt.len) {
            const n = @min(job.chunk, prompt.len - at);
            const big = n > g.state.window_rows;
            const s = if (big) &rk.big else &rk.scratch;
            try g.forward.run(m, s, &rk.cache, prompt[at .. at + n], .{ .all = job.forced, .head = head, .hidden = if (head) .{ .buf = s.hid } else null });
            if (job.forced) for (0..n) |r| {
                const pick = argmax(s.logits_all.slice(u16, n * c.vocab)[r * c.vocab ..][0..c.vocab]);
                try rk.picks.append(a, pick);
                if (at + r + 1 < prompt.len and pick == prompt[at + r + 1]) rk.agree += 1;
                if (r + 1 == n) @memcpy(rk.cache.logits.slice(u16, c.vocab), s.logits_all.slice(u16, n * c.vocab)[r * c.vocab ..][0..c.vocab]);
            };
            rk.cache.len += n;
            if (job.mtp and head) {
                // the MTP layer's keys for the chunk (its rows: each position's hidden with the token after it)
                @memcpy(rk.cache.hidden.contents()[0 .. c.hidden * 2], (s.hid.contents() + (n - 1) * c.hidden * 2)[0 .. c.hidden * 2]);
                const known = if (at + n < prompt.len) n else n - 1;
                if (known > 0) try g.forward.mtp(m, s, &rk.cache, .{ .buf = s.hid }, prompt[at + 1 .. at + 1 + known], at);
            }
            at += n;
            rk.last_n = n;
            rk.last_big = big;
        }
        rk.t_prompt = since(t0);
        if (job.max == 0) return;
        var next = try rk.agreeOn(argmax(rk.cache.logits.slice(u16, c.vocab)));
        try rk.reply.append(a, next);
        rk.decode_stats[0] = rk.work.stats;
        // the per-exchange timings from here on: decode steps only
        rk.work.idle.v.clearRetainingCapacity();
        rk.work.cb_wall.v.clearRetainingCapacity();
        rk.work.cb_gpu.v.clearRetainingCapacity();
        rk.work.swap_ns.v.clearRetainingCapacity();
        const t1 = nowNs();
        if (job.mtp) {
            // greedy with one MTP draft: [pending, draft] verified in one forward; the draft is kept when it is the
            // pending row's own pick, and the kept rows go through the MTP layer for the next draft
            const s = &rk.scratch;
            var pending = next;
            try g.forward.mtp(m, s, &rk.cache, .{ .buf = rk.cache.hidden }, &.{pending}, rk.cache.len - 1);
            var draft: u32 = argmax(s.logits_all.slice(u16, c.vocab));
            while (rk.reply.items.len < job.max) {
                var done = false;
                for (c.eos[0..c.eos_n]) |e| done = done or e == pending;
                if (done) break;
                const ids = [2]u32{ pending, draft };
                try g.forward.run(m, s, &rk.cache, &ids, .{ .all = true, .hidden = .{ .buf = rk.cache.hidden } });
                const all = s.logits_all.slice(u16, 2 * c.vocab);
                const t_a = try rk.agreeOn(argmax(all[0..c.vocab]));
                var follow = [2]u32{ t_a, 0 };
                var kept: usize = 1;
                rk.drafted += 1;
                rk.steps += 1;
                try rk.reply.append(a, t_a);
                if (t_a == draft) {
                    var stop = false;
                    for (c.eos[0..c.eos_n]) |e| stop = stop or e == t_a;
                    if (!stop and rk.reply.items.len < job.max) {
                        follow[1] = try rk.agreeOn(argmax(all[c.vocab..][0..c.vocab]));
                        kept = 2;
                        rk.accepted += 1;
                        try rk.reply.append(a, follow[1]);
                    }
                }
                rk.cache.len += kept;
                pending = follow[kept - 1];
                try g.forward.mtp(m, s, &rk.cache, .{ .buf = rk.cache.hidden }, follow[0..kept], rk.cache.len - kept);
                draft = argmax(s.logits_all.slice(u16, c.vocab));
            }
        } else while (rk.reply.items.len < job.max) {
            var done = false;
            for (c.eos[0..c.eos_n]) |e| done = done or e == next;
            if (done) break;
            try g.forward.run(m, &rk.scratch, &rk.cache, &.{next}, .{});
            rk.cache.len += 1;
            next = try rk.agreeOn(argmax(rk.cache.logits.slice(u16, c.vocab)));
            try rk.reply.append(a, next);
        }
        rk.t_decode = since(t1);
        rk.decode_stats[1] = rk.work.stats;
    }

    /// Scratch, caches and the TP buffers for `context` positions and prompt chunks of `rows`.
    fn setup(rk: *Rank, init_io: std.Io, context: usize, rows: usize) !void {
        const m = rk.m;
        const c = &m.config;
        rk.scratch = try g.state.Scratch.init(m.device, c, context, g.state.window_rows);
        rk.big = try g.state.Scratch.init(m.device, c, context, g.state.prompt_rows);
        rk.cache = try g.state.Cache.init(m.device, c, context);
        rk.work = try g.tp.Work.init(a, m.device, rk.r, rows, c.hidden, c.heads, c.kv_lora, g.state.attn_blocks, g.state.window_rows, m.tp.kv_sharded);
        m.tpw = rk.work;
        var extra: std.ArrayList(mtl.Buffer) = .empty;
        defer extra.deinit(a);
        try extra.appendSlice(a, &.{ rk.work.part, rk.work.part_in, rk.work.olocal });
        inline for (.{ "rec", "rec_in", "ao", "am", "al", "mine", "theirs", "peer" }) |f| if (@field(rk.work, f)) |x| try extra.append(a, x);
        rk.res = try g.residency.holdModel(a, init_io, m, .{ &rk.scratch, &rk.big }, extra.items, "glm_ax tp");
        if (rk.res) |*r| rk.cache.setResident(r.follow());
        std.debug.print("rank {d}: residency set {s}; context {d}, caches {d:.2} GiB ({s}), Metal allocated {d:.2} GiB\n", .{ rk.r, if (rk.res != null) "on" else "off (GLM_AX_NO_RESIDENCY=1, or too large)", context, @as(f64, @floatFromInt(g.state.cacheBytes(c, context))) / (1 << 30), if (m.tp.kv_sharded) "this rank's tokens" else "every token", @as(f64, @floatFromInt(m.device.allocated())) / (1 << 30) });
    }

    fn teardown(rk: *Rank) void {
        rk.m.pair = null;
        rk.m.tpw = null;
        rk.cache.deinit();
        if (rk.res) |*r| r.deinit();
        rk.work.deinit();
        rk.big.deinit();
        rk.scratch.deinit();
    }
};

fn load(io: std.Io, dir: []const u8, r: u32) !*g.Model {
    const layers: ?u32 = if (platform.c.getenv("GLM_LAYERS") != null) @intCast(env("GLM_LAYERS", 78)) else null;
    const shards: ?usize = if (platform.c.getenv("GLM_SHARDS") != null) @intCast(env("GLM_SHARDS", 91)) else null;
    const t0 = nowNs();
    const m = try g.Model.load(a, io, dir, .{ .layers = layers, .mtp = env("GLM_MTP", 0) != 0, .shards = shards, .tp_rank = r });
    std.debug.print("rank {d} loaded in {d:.1} s: {d} layers, expert channels [{d}, {d}), dense [{d}, {d}), heads [{d}, {d}), {d:.2} GiB of weights, Metal allocated {d:.2} GiB\n", .{ r, since(t0), m.weights.main, m.tp.c0, m.tp.c1, m.tp.d0, m.tp.d1, m.tp.h0, m.tp.h0 + m.tp.lheads, @as(f64, @floatFromInt(m.checkpoint.residentBytes())) / (1 << 30), @as(f64, @floatFromInt(m.device.allocated())) / (1 << 30) });
    return m;
}

/// A u64 digest of bytes (the two-process residual check).
fn digest(bytes: []const u8) u64 {
    return std.hash.Wyhash.hash(0, bytes);
}

fn report(rk: *Rank, prompt_len: usize, forced: bool) void {
    std.debug.print("rank {d} prompt: {d} tokens in {d:.3} s = {d:.1} tok/s", .{ rk.r, prompt_len, rk.t_prompt, @as(f64, @floatFromInt(prompt_len)) / rk.t_prompt });
    if (forced) std.debug.print(", next-token agreement {d}/{d}", .{ rk.agree, prompt_len - 1 });
    std.debug.print("\n", .{});
    const st = rk.work.stats;
    std.debug.print("rank {d} exchanges (whole run): sums {d} ({d:.1} MiB), candidates {d} ({d:.1} MiB), attention {d} ({d:.1} MiB), other {d}; {d:.3} s in them\n", .{ rk.r, st.n[0], mib(st.bytes[0]), st.n[1], mib(st.bytes[1]), st.n[2], mib(st.bytes[2]), st.n[3], @as(f64, @floatFromInt(st.wait_ns)) / 1e9 });
    {
        const iq = rk.work.idle.quantiles();
        const sq = rk.work.swap_ns.quantiles();
        std.debug.print("rank {d} per exchange (decode steps, or the whole run without a reply): GPU idle {d:.1} us median, {d:.1} us p99 (command buffer end to the next commit); the swap alone {d:.1} us median, {d:.1} us p99\n", .{ rk.r, iq[0], iq[1], sq[0], sq[1] });
        const steps_n: f64 = @floatFromInt(@max(rk.reply.items.len, 2) - 1);
        const wt = rk.work.cb_wall.totalMs();
        const gt = rk.work.cb_gpu.totalMs();
        const it = rk.work.idle.totalMs();
        const st2 = rk.work.swap_ns.totalMs();
        const wq = rk.work.cb_wall.quantiles();
        const gq = rk.work.cb_gpu.quantiles();
        std.debug.print("rank {d} host steps (decode): command buffer commit-to-done {d:.1} us median, {d:.1} us p99, GPU {d:.1} us median, {d:.1} us p99; a token: commit-to-done {d:.2} ms (GPU {d:.2} ms), GPU idle {d:.2} ms (swaps {d:.2} ms)\n", .{ rk.r, wq[0], wq[1], gq[0], gq[1], wt / steps_n, gt / steps_n, it / steps_n, st2 / steps_n });
    }
    if (rk.reply.items.len > 1) {
        const steps: f64 = @floatFromInt(rk.reply.items.len - 1);
        const d0 = rk.decode_stats[0];
        const d1 = rk.decode_stats[1];
        var count: u64 = 0;
        var bytes: u64 = 0;
        for (0..3) |k| {
            count += d1.n[k] - d0.n[k];
            bytes += d1.bytes[k] - d0.bytes[k];
        }
        std.debug.print("rank {d} decode: {d:.1} exchanges a token (sums {d:.1}, candidates {d:.1}, attention {d:.1}), {d:.1} KiB sent a token, {d:.2} ms a token in exchanges\n", .{ rk.r, @as(f64, @floatFromInt(count)) / steps, @as(f64, @floatFromInt(d1.n[0] - d0.n[0])) / steps, @as(f64, @floatFromInt(d1.n[1] - d0.n[1])) / steps, @as(f64, @floatFromInt(d1.n[2] - d0.n[2])) / steps, @as(f64, @floatFromInt(bytes)) / 1024 / steps, @as(f64, @floatFromInt(d1.wait_ns - d0.wait_ns)) / 1e6 / steps });
    }
}

fn mib(x: u64) f64 {
    return @as(f64, @floatFromInt(x)) / (1 << 20);
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const argv = try init.minimal.args.toSlice(init.arena.allocator());
    if (argv.len < 3) {
        std.debug.print("{s}\n", .{usage});
        return error.Usage;
    }
    _ = setenv("GLM_AX_TP_RANKS", "2", 1);
    const settings: ?[]const u8 = if (platform.c.getenv("GLM_AX_TP_SETTINGS")) |v| std.mem.span(v) else null;
    const two = settings != null;
    const my_rank: u32 = @intCast(env("GLM_AX_TP_RANK", 0));
    if (two and my_rank > 1) return error.BadGlmTpRank;
    var ranks: [2]Rank = undefined;
    const live: []Rank = if (two) ranks[0..1] else ranks[0..2];
    for (live, 0..) |*rk, k| {
        const r: u32 = if (two) my_rank else @intCast(k);
        rk.* = .{ .r = r, .m = try load(io, argv[1], r) };
    }
    defer for (live) |*rk| rk.m.deinit();
    const c0 = &live[0].m.config;
    var t = try tok.loadTokenizer(io, a, try std.fmt.allocPrint(a, "{s}/tokenizer.json", .{argv[1]}));
    const max: usize = if (live[0].m.weights.head == null) 0 else @intCast(env("GLM_MAX", 64));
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
    const rows: usize = @max(g.state.window_rows, @min(chunk, g.state.prompt_rows));
    for (live) |*rk| try rk.setup(io, context, rows);
    defer for (live) |*rk| rk.teardown();
    // GLM_AX_SEL_DUMP: rank 0's merged selections
    var dump: ?g.tp.Dump = null;
    if (platform.c.getenv("GLM_AX_SEL_DUMP")) |path| if (live[0].r == 0) {
        dump = try g.tp.Dump.open(path);
        live[0].work.dump = &dump.?;
    };
    std.debug.print("== {s}: {d} prompt tokens, chunks of {d}, caches {s}\n", .{ file, prompt.items.len, chunk, if (live[0].m.tp.kv_sharded) "split by token" else "whole on both ranks" });
    const job = Job{ .prompt = prompt.items, .max = max, .forced = forced, .chunk = chunk, .mtp = env("GLM_MTP", 0) != 0 };
    const t0 = nowNs();
    var fake: g.tp.FakePair = .{};
    var mc: ?*g.tp_mcdma.McdmaPair = null;
    defer if (mc) |p| p.deinit();
    if (two) {
        const rk = &live[0];
        const h: usize = c0.hidden;
        const most = if (rk.m.tp.kv_sharded) @max(rows * h * 4, @max(rows * (g.tp.topk * 8 + 4), rows * (c0.heads / 2) * g.tp.rec_floats * 4)) else rows * h * 4;
        mc = try g.tp_mcdma.McdmaPair.init(a, io, rk.m.device, settings.?, rk.r, most);
        if (rk.res) |*r| {
            const ok = r.tryAddNow(&.{mc.?.wbuf});
            std.debug.print("rank {d}: wbuf+cache residency commit: {s}\n", .{ rk.r, if (ok) "ok" else "REFUSED" });
        }
        rk.pair = mc.?.pair();
        rk.m.pair = &rk.pair;
        rk.main(&job);
    } else {
        for (live) |*rk| {
            rk.pair = fake.pair(rk.r);
            rk.m.pair = &rk.pair;
        }
        const other = try std.Thread.spawn(.{}, Rank.main, .{ &ranks[1], &job });
        ranks[0].main(&job);
        other.join();
    }
    const wall = since(t0);
    for (live) |*rk| if (rk.err) |e| {
        std.debug.print("rank {d} failed: {s}\n", .{ rk.r, @errorName(e) });
        return e;
    };
    for (live) |*rk| report(rk, prompt.items.len, forced);
    std.debug.print("wall {d:.3} s\n", .{wall});
    const r0 = &live[0];
    if (two) {
        // the ranks' last residuals alike: digests across
        var mine = [1]u64{digest(r0.lastResid())};
        var theirs = [1]u64{0};
        try r0.work.swap(&r0.pair, .other, std.mem.sliceAsBytes(&mine), std.mem.sliceAsBytes(&theirs));
        std.debug.print("ranks alike: last chunk's fp32 residual {s} (digests), reply tokens differing on rank 1 {d}\n", .{ if (mine[0] == theirs[0]) "bit-identical" else "DIFFERENT", r0.differ });
    } else {
        const r1 = &ranks[1];
        const same_resid = std.mem.eql(u8, r0.lastResid(), r1.lastResid());
        const same_picks = std.mem.eql(u32, r0.picks.items, r1.picks.items);
        std.debug.print("ranks alike: last chunk's fp32 residual {s}, forced picks {s}, reply tokens differing {d}\n", .{ if (same_resid) "bit-identical" else "DIFFERENT", if (same_picks) "identical" else "DIFFERENT", r1.differ });
    }
    if (r0.r != 0) return; // two Macs: rank 0 writes the outputs
    if (platform.c.getenv("GLM_TOPDUMP")) |path| {
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = std.mem.span(path), .data = std.mem.sliceAsBytes(r0.picks.items) });
        std.debug.print("dumped {d} rows' top-1 to {s}\n", .{ r0.picks.items.len, std.mem.span(path) });
    }
    if (platform.c.getenv("GLM_DUMP")) |path| {
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = std.mem.span(path), .data = r0.lastResid() });
        std.debug.print("dumped {d} rows of fp32 residual to {s}\n", .{ r0.last_n, std.mem.span(path) });
    }
    if (max == 0) return;
    const steps = r0.reply.items.len - 1;
    if (r0.steps > 0) std.debug.print("mtp: {d} steps, {d} of {d} drafts kept ({d:.2}), {d:.2} tokens a step, {d:.2} ms a step\n", .{ r0.steps, r0.accepted, r0.drafted, @as(f64, @floatFromInt(r0.accepted)) / @as(f64, @floatFromInt(r0.drafted)), @as(f64, @floatFromInt(steps)) / @as(f64, @floatFromInt(r0.steps)), 1000.0 * r0.t_decode / @as(f64, @floatFromInt(r0.steps)) });
    std.debug.print("decode: {d} tokens in {d:.3} s = {d:.2} tok/s ({d:.2} ms a token) at context {d}\n", .{ steps, r0.t_decode, @as(f64, @floatFromInt(steps)) / r0.t_decode, 1000.0 * r0.t_decode / @as(f64, @floatFromInt(@max(steps, 1))), r0.cache.len });
    std.debug.print("ids:", .{});
    for (r0.reply.items) |id| std.debug.print(" {d}", .{id});
    std.debug.print("\ntext: {s}\n", .{try t.decode(a, r0.reply.items, false)});
}

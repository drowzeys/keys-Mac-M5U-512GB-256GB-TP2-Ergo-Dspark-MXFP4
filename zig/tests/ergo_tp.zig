//! tf-ergo-tp: Amazon Ergo (1.1T / 55B active MXFP4 MoE) 1-Mac & 2-Mac uneven EP+TP=2 runner with Ergo-dspark!
//! Usage: tf-ergo-tp MODEL_DIR PROMPT_FILE
//! Env:
//!   ERGO_TP_SETTINGS=<json> ERGO_TP_RANK=0|1   (2-Mac MCDMA uneven EP+TP=2)
//!   ERGO_TP_EXPERTS=184 ERGO_TP_KV_HEADS=6 ERGO_TP_SHARED_RANK=1
//!   ERGO_REMOTE_SHARDS=<src@dst:port,...>       (zero-SSD remote streaming for Mac B)
//!   ERGO_DSPARK=<dir> ERGO_DSPARK_DEPTH=8 ERGO_DSPARK_FLOOR=0.4
//!   ERGO_LAYERS=N (default 64), ERGO_MAX=N (default 64), ERGO_CONTEXT=N (default 8192), ERGO_CHUNK=N (default 512)
//!   ERGO_DUMP=FILE (dump last chunk fp32 residual for PyTorch parity check)
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
const tf = @import("tensorfold");
const tok = @import("tokenizer");
const ergo = tf.ergo;
const tp_mod = tf.glm_ax.tp;
const mcdma = tf.glm_ax.tp_mcdma;

const a = std.heap.page_allocator;

fn envU64(name: [*:0]const u8, def: u64) u64 {
    const v = platform.c.getenv(name) orelse return def;
    return std.fmt.parseInt(u64, std.mem.span(v), 10) catch def;
}

fn envF64(name: [*:0]const u8) ?f64 {
    const v = platform.c.getenv(name) orelse return null;
    return std.fmt.parseFloat(f64, std.mem.span(v)) catch null;
}

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn since(t0: u64) f64 {
    return @as(f64, @floatFromInt(nowNs() - t0)) / 1e9;
}

fn argmaxF32(xs: []const f32) u32 {
    const V = @Vector(8, f32);
    const VI = @Vector(8, u32);
    var bv: V = @splat(-std.math.inf(f32));
    var bi: VI = .{ 0, 1, 2, 3, 4, 5, 6, 7 };
    var cur: VI = .{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const step: VI = @splat(8);
    var i: usize = 0;
    while (i + 8 <= xs.len) : (i += 8) {
        const v: V = xs[i..][0..8].*;
        const gt = v > bv;
        bv = @select(f32, gt, v, bv);
        bi = @select(u32, gt, cur, bi);
        cur += step;
    }
    var best: f32 = -std.math.inf(f32);
    var idx: u32 = 0;
    const ba: [8]f32 = bv;
    const ia: [8]u32 = bi;
    for (0..8) |k| {
        if (ba[k] > best or (ba[k] == best and ia[k] < idx)) {
            best = ba[k];
            idx = ia[k];
        }
    }
    while (i < xs.len) : (i += 1) {
        if (xs[i] > best) {
            best = xs[i];
            idx = @intCast(i);
        }
    }
    return idx;
}

fn digest(bytes: []const u8) u64 {
    return std.hash.Wyhash.hash(0, bytes);
}


fn pickBayesDepth(confs: []const f32, max_k: usize, base_ms: f64, slope_ms: f64, is_tfq: bool, tp_on: bool, cal0: f64, cal_t: f64) usize {
    // Maximize E[tokens(k)] / cost_ms(k) over k in 0..max_k using 2-bucket martingale calibration.
    // Uses the exact measured 64L step curve for TP=2 vs single 512 GB Mac Studio.
    const tfq_tbl_2m = [9]f64{ 48.5, 56.0, 68.5, 82.0, 95.5, 109.0, 122.5, 136.0, 149.5 };
    const tfq_tbl_1m = [9]f64{ 62.3, 87.5, 106.0, 124.5, 143.0, 161.5, 180.0, 198.5, 217.0 };
    const tfq_tbl = if (tp_on) tfq_tbl_2m else tfq_tbl_1m;
    const use_tbl = is_tfq and ((tp_on and slope_ms > 13.0) or (!tp_on and slope_ms > 18.0));
    const c0: f64 = if (use_tbl) tfq_tbl[0] else base_ms;
    var best_k: usize = 0;
    var best_tps: f64 = 1.0 / c0;
    var prod: f64 = 1.0;
    var etok: f64 = 1.0;
    for (0..max_k) |j| {
        const c_j = if (j == 0) cal0 else cal_t;
        const p = std.math.clamp(@as(f64, confs[j]) * c_j, 0.0, 0.995);
        prod *= p;
        etok += prod;
        const k = j + 1;
        const cost: f64 = if (use_tbl and k <= 8)
            tfq_tbl[k]
        else if (is_tfq)
            base_ms + slope_ms * @as(f64, @floatFromInt(k)) - 0.30 * @as(f64, @floatFromInt(k * (k - 1)))
        else
            base_ms + slope_ms * @as(f64, @floatFromInt(k));
        const tps = etok / cost;
        if (tps > best_tps) {
            best_tps = tps;
            best_k = k;
        }
    }
    return best_k;
}

fn loadIdsFile(io: std.Io, path: []const u8) ![]u32 {
    const txt = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20));
    defer a.free(txt);
    var out: std.ArrayList(u32) = .empty;
    var it = std.mem.tokenizeAny(u8, txt, " \n\r\t,[]");
    while (it.next()) |w| try out.append(a, try std.fmt.parseInt(u32, w, 10));
    return out.toOwnedSlice(a);
}

const GenMode = enum { plain, dspark_fixed, dspark_floor, dspark_bayes, dspark_tree };
const GenResult = struct {
    ids: []u32,
    ttft_s: f64,
    prefill_tok: usize,
    decode_tok: usize,
    decode_s: f64,
    rounds: usize,
    drafted: usize,
    accepted: usize,
    draft_s: f64,
    verify_s: f64,
    absorb_s: f64,
};

var g_route_prune: ergo.forward.RoutePrune = .{};

fn runGen(
    m: *const ergo.Model,
    small: *ergo.state.Scratch,
    big: *ergo.state.Scratch,
    cache: *ergo.state.Cache,
    drafter: ?*ergo.dspark.Drafter,
    pr_ids: []const u32,
    chunk: usize,
    p_if: ?*const tp_mod.Pair,
    mode: GenMode,
    max_tok: usize,
    depth_cap: usize,
    floor_v: f64,
    base_ms: f64,
    slope_ms: f64,
    reset_kv: bool,
    start_tok: ?u32,
    ignore_eos: bool,
) !GenResult {
    const c = &m.config;
    const use_ds = (mode != .plain) and (drafter != null or m.tp.rank == 1);
    if (reset_kv) {
        cache.len = 0;
        if (drafter) |d| {
            d.reset();
            d.non_causal = false;
        }
    }

    const t_pre = nowNs();
    var ptok: u32 = 0;
    if (pr_ids.len > 0) {
        var p_at: usize = 0;
        var l_big = false;
        while (p_at < pr_ids.len) {
            const n = @min(chunk, pr_ids.len - p_at);
            const is_big = n > ergo.state.window_rows;
            const sc = if (is_big) big else small;
            const is_last = (p_at + n == pr_ids.len);
            try ergo.forward.run(m, sc, cache, pr_ids[p_at .. p_at + n], .{ .head = is_last, .capture_taps = (use_ds and drafter != null), .tap_shift = 1 });
            if (use_ds) if (drafter) |d| try d.absorb(sc.taps, cache.len, n);
            cache.len += n;
            p_at += n;
            l_big = is_big;
        }
        const lsc = if (l_big) big else small;
        ptok = if (m.tp.has_head) lsc.argmax.slice(u32, 1)[0] else 0;
        if (p_if) |pi| {
            var s_id = [1]u32{ptok};
            var r_id = [1]u32{0};
            try pi.swap(std.mem.sliceAsBytes(&s_id), std.mem.sliceAsBytes(&r_id));
            if (m.tp.rank == 1) ptok = r_id[0];
        }
    } else {
        ptok = start_tok orelse 2;
    }
    const ttft_s = since(t_pre);

    var rep: std.ArrayList(u32) = .empty;
    try rep.append(a, ptok);
    var rnds: usize = 0;
    var drft: usize = 0;
    var acc_tot: usize = 0;
    var t_dr: f64 = 0;
    var t_vf: f64 = 0;
    var t_ab: f64 = 0;
    const t_dec = nowNs();

    if (!use_ds) {
        while (rep.items.len < max_tok) {
            var done = false;
            if (!ignore_eos) { for (c.eos[0..c.eos_n]) |e| done = done or (e == ptok); }
            if (done) break;
            try ergo.forward.run(m, small, cache, &.{ptok}, .{ .head = true, .prune = g_route_prune });
            cache.len += 1;
            ptok = if (m.tp.has_head) small.argmax.slice(u32, 1)[0] else 0;
            if (p_if) |pi| {
                var s_id = [1]u32{ptok};
                var r_id = [1]u32{0};
                try pi.swap(std.mem.sliceAsBytes(&s_id), std.mem.sliceAsBytes(&r_id));
                if (m.tp.rank == 1) ptok = r_id[0];
            }
            try rep.append(a, ptok);
            rnds += 1;
        }
    } else {
        // 2-bucket online martingale calibration for TFQ5's concave MoE verify cost curve:
        // cal0 tracks position j=0; cal_t tracks conditional tail j>=1 (captures positive code correlation & prose decay).
        var cal0_acc: f64 = 3.0;
        var cal0_pred: f64 = 3.0;
        var calt_acc: f64 = 3.0;
        var calt_pred: f64 = 3.0;
        var skip_draft: bool = false;
        const use_cal = c.is_tfq5;
        while (true) {
            var pkt_s: [20]u32 = @splat(0);
            var pkt_r: [20]u32 = @splat(0);
            var drafts: [8]u32 = @splat(0);
            var confs: [8]f32 = @splat(0);
            var alt = ergo.dspark.Drafter.AltBranch{};
            var kd: usize = 0;
            var tree_b: u32 = 0;
            var tree_bstart: u32 = 0;
            var b_len: usize = 0;
            const tp_ds = (drafter != null and drafter.?.tp_on);
            var go_s = [2]u32{ 0, ptok };
            var go_r = [2]u32{ 0, 0 };
            var rg_done = false;
            var rg_mk: usize = 0;
            const was_skipped = skip_draft;
            if (m.tp.rank == 0) {
                rg_done = rep.items.len >= max_tok;
                if (!ignore_eos) { for (c.eos[0..c.eos_n]) |e| rg_done = rg_done or (e == ptok); }
                if (!rg_done) {
                    const rem = max_tok - rep.items.len;
                    rg_mk = @min(depth_cap, if (rem > 1) rem - 1 else 0);
                    if (rg_mk > 0 and !skip_draft) go_s[0] = 1;
                }
                skip_draft = false;
            }
            if (tp_ds) {
                if (p_if) |pi| {
                    try pi.swap(std.mem.sliceAsBytes(&go_s), std.mem.sliceAsBytes(&go_r));
                    if (m.tp.rank == 1) go_s = go_r;
                }
                if (go_s[0] != 0) {
                    const td0 = nowNs();
                    try drafter.?.draft(go_s[1], cache.len, &drafts, &confs);
                    if (m.tp.rank == 0) t_dr += since(td0);
                }
            }
            if (m.tp.rank == 0) {
                if (!rg_done) {
                    const rem = max_tok - rep.items.len;
                    const mk = rg_mk;
                    const cal0: f64 = if (use_cal) std.math.clamp(cal0_acc / @max(cal0_pred, 1e-3), 0.45, 1.20) else 1.0;
                    const cal_t: f64 = if (use_cal) std.math.clamp(calt_acc / @max(calt_pred, 1e-3), 0.35, 1.35) else 1.0;
                    if (mk > 0 and !was_skipped) {
                        if (!tp_ds) {
                            const td0 = nowNs();
                            try drafter.?.draft(ptok, cache.len, &drafts, &confs);
                            t_dr += since(td0);
                        }
                        kd = switch (mode) {
                            .dspark_fixed => mk,
                            .dspark_floor => blk: {
                                var prod: f64 = 1.0;
                                var k: usize = 0;
                                while (k < mk) : (k += 1) {
                                    const c_j = if (k == 0) cal0 else cal_t;
                                    const p = std.math.clamp(@as(f64, confs[k]) * c_j, 0.0, 0.995);
                                    prod *= p;
                                    if (prod < floor_v) break;
                                }
                                break :blk k;
                            },
                            .dspark_bayes, .dspark_tree => pickBayesDepth(confs[0..mk], mk, base_ms, slope_ms, use_cal, m.tp.on(), cal0, cal_t),
                            .plain => 0,
                        };
                        if (use_cal and mode == .dspark_bayes and kd == 0) {
                            skip_draft = true;
                        }
                        if (mode == .dspark_tree) {
                            alt = drafter.?.lastAlt();
                            if (alt.slot < 4 and alt.slot < kd and alt.len > 0) {
                                const max_b = @min(alt.len, @min(ergo.state.window_rows - (1 + kd), if (rem > alt.slot + 1) rem - 1 - alt.slot else 0));
                                if (max_b > 0 and cache.len + 1 + kd + max_b <= cache.capacity) {
                                    tree_b = alt.slot;
                                    tree_bstart = @intCast(1 + kd);
                                    b_len = max_b;
                                }
                            }
                        }
                    }
                    const nv_loc: usize = 1 + kd + b_len;
                    pkt_s[0] = @intCast(nv_loc);
                    pkt_s[1] = tree_b;
                    pkt_s[2] = tree_bstart;
                    pkt_s[3] = ptok;
                    for (0..kd) |j| pkt_s[4 + j] = drafts[j];
                    for (0..b_len) |j| pkt_s[4 + kd + j] = alt.toks[j];
                }
            }
            if (p_if) |pi| {
                try pi.swap(std.mem.sliceAsBytes(&pkt_s), std.mem.sliceAsBytes(&pkt_r));
                if (m.tp.rank == 1) pkt_s = pkt_r;
            }
            const nv: usize = pkt_s[0];
            if (nv == 0) break;
            const tv0 = nowNs();
            try ergo.forward.run(m, small, cache, pkt_s[3 .. 3 + nv], .{
                .head = true,
                .all_logits = true,
                .capture_taps = (drafter != null),
                .tap_shift = 1,
                .tree_b = pkt_s[1],
                .tree_bstart = pkt_s[2],
                .prune = g_route_prune,
            });
            t_vf += since(tv0);
            var adv_s = [5]u32{ 0, 0, 0, 0, 0 }; // kept, ptok, dst_off, src_off, copy_cnt
            var adv_r = [5]u32{ 0, 0, 0, 0, 0 };
            if (m.tp.rank == 0) {
                const picks = small.argmax.slice(u32, nv);
                var acc: usize = 0;
                var ntok: u32 = 0;
                var b_win = false;
                var b_acc: usize = 0;
                while (acc < kd) : (acc += 1) {
                    const pick = picks[acc];
                    if (pick != drafts[acc]) {
                        if (tree_bstart > 0 and acc == tree_b and pick == alt.toks[0]) {
                            b_win = true;
                        } else {
                            ntok = pick;
                        }
                        break;
                    }
                    try rep.append(a, pick);
                    var hit_eos = false;
                    if (!ignore_eos) { for (c.eos[0..c.eos_n]) |e| hit_eos = hit_eos or (e == pick); }
                    if (hit_eos or rep.items.len >= max_tok) { acc += 1; ntok = pick; break; }
                }
                if (b_win) {
                    try rep.append(a, alt.toks[0]);
                    b_acc = 1;
                    var hit_eos = false;
                    for (c.eos[0..c.eos_n]) |e| hit_eos = hit_eos or (e == alt.toks[0]);
                    if (hit_eos or rep.items.len >= max_tok) {
                        ntok = alt.toks[0];
                    } else {
                        var j: usize = 0;
                        while (j < b_len) : (j += 1) {
                            const pb = picks[tree_bstart + j];
                            if (j + 1 < b_len and pb == alt.toks[j + 1]) {
                                try rep.append(a, pb);
                                b_acc += 1;
                                for (c.eos[0..c.eos_n]) |e| hit_eos = hit_eos or (e == pb);
                                if (hit_eos or rep.items.len >= max_tok) { ntok = pb; break; }
                            } else {
                                ntok = pb;
                                if (rep.items.len < max_tok) try rep.append(a, pb);
                                break;
                            }
                        }
                    }
                    const kept: usize = tree_b + 1 + b_acc;
                    adv_s[0] = @intCast(kept);
                    adv_s[1] = ntok;
                    adv_s[2] = tree_b + 1;
                    adv_s[3] = tree_bstart;
                    adv_s[4] = @intCast(b_acc);
                    rnds += 1;
                    drft += kd + b_len;
                    acc_tot += tree_b + b_acc;
                } else {
                    if (acc == kd) {
                        const bonus = picks[kd];
                        ntok = bonus;
                        if (rep.items.len < max_tok) try rep.append(a, bonus);
                    } else if (rep.items.len < max_tok) {
                        try rep.append(a, ntok);
                    }
                    const kept: usize = @min(1 + kd, acc + 1);
                    adv_s[0] = @intCast(kept);
                    adv_s[1] = ntok;
                    rnds += 1;
                    drft += kd + b_len;
                    acc_tot += acc;
                    if (use_cal and kd > 0) {
                        cal0_acc = cal0_acc * 0.88 + (if (acc >= 1) @as(f64, 1.0) else 0.0);
                        cal0_pred = cal0_pred * 0.88 + @as(f64, confs[0]);
                        if (acc >= 1 and kd > 1) {
                            const obs_end = @min(acc + 1, kd);
                            var pred_t: f64 = 0;
                            for (1..obs_end) |j| pred_t += @as(f64, confs[j]);
                            calt_acc = calt_acc * 0.88 + @as(f64, @floatFromInt(acc - 1));
                            calt_pred = calt_pred * 0.88 + pred_t;
                        }
                    }
                }
                ptok = ntok;
            }
            if (p_if) |pi| {
                try pi.swap(std.mem.sliceAsBytes(&adv_s), std.mem.sliceAsBytes(&adv_r));
                if (m.tp.rank == 1) adv_s = adv_r;
            }
            if (adv_s[4] > 0) {
                try ergo.forward.compactTree(m, cache, small, cache.len, adv_s[2], adv_s[3], adv_s[4]);
            }
            if (drafter) |d| {
                const ta0 = nowNs();
                try d.absorb(small.taps, cache.len, adv_s[0]);
                if (m.tp.rank == 0) t_ab += since(ta0);
            }
            cache.len += adv_s[0];
            ptok = adv_s[1];
        }
    }
    const dt_d = since(t_dec);
    const stp = if (rep.items.len > 1) rep.items.len - 1 else 0;
    return .{
        .ids = try rep.toOwnedSlice(a),
        .ttft_s = ttft_s,
        .prefill_tok = pr_ids.len,
        .decode_tok = stp,
        .decode_s = dt_d,
        .rounds = rnds,
        .drafted = drft,
        .accepted = acc_tot,
        .draft_s = t_dr,
        .verify_s = t_vf,
        .absorb_s = t_ab,
    };
}


const ConcPolicy = enum { plain, flat8, taper };

/// Keys DFlash2 / DSpark Spec-Width Taper: keeps C1 at full depth=8, tapers smoothly with active concurrency C
/// so MoE verify width C*(1+k) stays inside the 16-row gpu_spin sweet spot and avoids expert explosion!
fn specWidthForConc(active_c: usize, policy: ConcPolicy) usize {
    return switch (policy) {
        .plain => 0,
        .flat8 => 8,
        .taper => if (active_c <= 1) 8 else if (active_c == 2) 4 else 0,
    };
}

const ConcResult = struct {
    total_tok: usize,
    wall_s: f64,
    steps: usize,
    drafted: usize,
    accepted: usize,
    draft_s: f64,
    verify_s: f64,
    absorb_s: f64,
    stream_toks: [8][]u32,
};

fn runConc(
    m: *const ergo.Model,
    small: *ergo.state.Scratch,
    cache: *ergo.state.Cache,
    drafter: ?*ergo.dspark.Drafter,
    prompts: []const []const u32,
    targets: []const usize,
    arrivals: []const usize,
    p_if: ?*const tp_mod.Pair,
    policy: ConcPolicy,
) !ConcResult {
    const num_s = prompts.len;
    std.debug.assert(num_s >= 1 and num_s <= 8 and num_s <= cache.max_slots);
    var reps: [8]std.ArrayList(u32) = @splat(.empty);
    var seq_len: [8]usize = @splat(0);
    var last_tok: [8]u32 = @splat(2);
    var started: [8]bool = @splat(false);
    var finished: [8]bool = @splat(false);

    const prefillOne = struct {
        fn go(
            mod: *const ergo.Model,
            sc: *ergo.state.Scratch,
            ca: *ergo.state.Cache,
            dr: ?*ergo.dspark.Drafter,
            pair: ?*const tp_mod.Pair,
            sid: usize,
            pids: []const u32,
            use_dr: bool,
        ) !u32 {
            var pos_buf: [80]u32 = undefined;
            var slot_buf: [80]u32 = undefined;
            var at: usize = 0;
            while (at < pids.len) {
                const n = @min(@as(usize, 64), pids.len - at);
                for (0..n) |i| {
                    slot_buf[i] = @intCast(sid);
                    pos_buf[i] = @intCast(at + i);
                }
                const is_last = (at + n == pids.len);
                try ergo.forward.run(mod, sc, ca, pids[at .. at + n], .{
                    .head = is_last,
                    .all_logits = false,
                    .capture_taps = (use_dr and dr != null),
                    .tap_shift = 1,
                    .batch = .{ .slots = slot_buf[0..n], .pos = pos_buf[0..n] },
                });
                if (use_dr) if (dr) |d| try d.absorbSlot(sid, sc.taps, 0, at, n);
                at += n;
            }
            var tok_s = [1]u32{ if (mod.tp.has_head) sc.argmax.slice(u32, 1)[0] else 0 };
            var tok_r = [1]u32{0};
            if (pair) |pi| {
                try pi.swap(std.mem.sliceAsBytes(&tok_s), std.mem.sliceAsBytes(&tok_r));
                if (mod.tp.rank == 1) tok_s = tok_r;
            }
            return tok_s[0];
        }
    }.go;

    const use_ds = (policy != .plain) and (drafter != null or m.tp.rank == 1);
    if (drafter) |d| d.non_causal = false;

    for (0..num_s) |sid| {
        if (arrivals[sid] == 0) {
            last_tok[sid] = try prefillOne(m, small, cache, drafter, p_if, sid, prompts[sid], use_ds);
            seq_len[sid] = prompts[sid].len;
            started[sid] = true;
            if (m.tp.rank == 0) try reps[sid].append(a, last_tok[sid]);
        }
    }

    var steps: usize = 0;
    var drafted: usize = 0;
    var accepted: usize = 0;
    var t_dr: f64 = 0;
    var t_vf: f64 = 0;
    var t_ab: f64 = 0;
    const t0 = nowNs();

    while (true) {
        for (0..num_s) |sid| {
            if (!started[sid] and steps >= arrivals[sid]) {
                last_tok[sid] = try prefillOne(m, small, cache, drafter, p_if, sid, prompts[sid], use_ds);
                seq_len[sid] = prompts[sid].len;
                started[sid] = true;
                if (m.tp.rank == 0) try reps[sid].append(a, last_tok[sid]);
            }
        }

        var active_sids: [8]usize = undefined;
        var active_n: usize = 0;
        var all_done = true;
        for (0..num_s) |sid| {
            if (!finished[sid]) all_done = false;
            if (started[sid] and !finished[sid]) {
                active_sids[active_n] = sid;
                active_n += 1;
            }
        }
        if (all_done or active_n == 0) break;

        var pkt_s: [244]u32 = @splat(0);
        var pkt_r: [244]u32 = @splat(0);
        var row_off: [8]usize = @splat(0);
        var k_per: [8]usize = @splat(0);
        var drafts_all: [8][8]u32 = @splat(@splat(0));

        if (m.tp.rank == 0) {
            const cap_k = specWidthForConc(active_n, policy);
            var nv: usize = 0;
            for (0..active_n) |ai| {
                const sid = active_sids[ai];
                const rem = targets[sid] - reps[sid].items.len;
                const mk = @min(cap_k, if (rem > 1) rem - 1 else 0);
                var kd: usize = 0;
                if (mk > 0 and drafter != null and nv + 1 + mk <= 80) {
                    var cf: [8]f32 = @splat(0);
                    const td0 = nowNs();
                    try drafter.?.draftSlot(sid, last_tok[sid], seq_len[sid], &drafts_all[ai], &cf);
                    t_dr += since(td0);
                    kd = if (policy == .flat8) mk else pickBayesDepth(cf[0..mk], mk, if (m.tp.on()) 51.6 else 70.0, if (m.config.is_tfq5) (if (m.tp.on()) 14.0 else 21.5) else 8.5, m.config.is_tfq5, m.tp.on(), 1.0, 1.0);
                }
                row_off[ai] = nv;
                k_per[ai] = kd;
                pkt_s[1 + nv] = last_tok[sid];
                pkt_s[81 + nv] = @intCast(sid);
                pkt_s[161 + nv] = @intCast(seq_len[sid]);
                nv += 1;
                for (0..kd) |j| {
                    pkt_s[1 + nv] = drafts_all[ai][j];
                    pkt_s[81 + nv] = @intCast(sid);
                    pkt_s[161 + nv] = @intCast(seq_len[sid] + 1 + j);
                    nv += 1;
                }
            }
            pkt_s[0] = @intCast(nv);
        }
        if (p_if) |pi| {
            try pi.swap(std.mem.sliceAsBytes(&pkt_s), std.mem.sliceAsBytes(&pkt_r));
            if (m.tp.rank == 1) pkt_s = pkt_r;
        }
        const nv: usize = pkt_s[0];
        if (nv == 0) break;

        const tv0 = nowNs();
        try ergo.forward.run(m, small, cache, pkt_s[1 .. 1 + nv], .{
            .head = true,
            .all_logits = true,
            .capture_taps = (use_ds and drafter != null and specWidthForConc(active_n, policy) > 0),
            .tap_shift = 1,
            .batch = .{ .slots = pkt_s[81 .. 81 + nv], .pos = pkt_s[161 .. 161 + nv] },
        });
        t_vf += since(tv0);

        var adv_s: [24]u32 = @splat(0);
        var adv_r: [24]u32 = @splat(0);
        if (m.tp.rank == 0) {
            const picks = small.argmax.slice(u32, nv);
            for (0..active_n) |ai| {
                const sid = active_sids[ai];
                const r0 = row_off[ai];
                const kd = k_per[ai];
                var acc: usize = 0;
                var ntok: u32 = 0;
                while (acc < kd) : (acc += 1) {
                    const pick = picks[r0 + acc];
                    if (pick != drafts_all[ai][acc]) { ntok = pick; break; }
                    try reps[sid].append(a, pick);
                    if (reps[sid].items.len >= targets[sid]) { acc += 1; ntok = pick; break; }
                }
                if (acc == kd) {
                    const bonus = picks[r0 + kd];
                    ntok = bonus;
                    if (reps[sid].items.len < targets[sid]) try reps[sid].append(a, bonus);
                } else if (reps[sid].items.len < targets[sid]) {
                    try reps[sid].append(a, ntok);
                }
                const kept: usize = @min(1 + kd, acc + 1);
                if (use_ds and drafter != null and specWidthForConc(active_n, policy) > 0) {
                    const ta0 = nowNs();
                    try drafter.?.absorbSlot(sid, small.taps, r0, seq_len[sid], kept);
                    t_ab += since(ta0);
                }
                drafted += kd;
                accepted += acc;
                adv_s[3 * sid] = @intCast(kept);
                adv_s[3 * sid + 1] = ntok;
                adv_s[3 * sid + 2] = if (reps[sid].items.len >= targets[sid]) 1 else 0;
            }
        }
        if (p_if) |pi| {
            try pi.swap(std.mem.sliceAsBytes(&adv_s), std.mem.sliceAsBytes(&adv_r));
            if (m.tp.rank == 1) adv_s = adv_r;
        }
        for (0..active_n) |ai| {
            const sid = active_sids[ai];
            seq_len[sid] += adv_s[3 * sid];
            last_tok[sid] = adv_s[3 * sid + 1];
            if (adv_s[3 * sid + 2] != 0) finished[sid] = true;
        }
        steps += 1;
    }

    const wall_s = since(t0);
    var total_tok: usize = 0;
    var out_toks: [8][]u32 = @splat(&.{});
    for (0..num_s) |sid| {
        if (reps[sid].items.len > 1) total_tok += reps[sid].items.len - 1;
        out_toks[sid] = try reps[sid].toOwnedSlice(a);
    }
    return .{
        .total_tok = total_tok,
        .wall_s = wall_s,
        .steps = steps,
        .drafted = drafted,
        .accepted = accepted,
        .draft_s = t_dr,
        .verify_s = t_vf,
        .absorb_s = t_ab,
        .stream_toks = out_toks,
    };
}

fn printGenResult(tag: []const u8, r: GenResult, is_ds: bool) void {
    const pre_tps = if (r.ttft_s > 0 and r.prefill_tok > 0) @as(f64, @floatFromInt(r.prefill_tok)) / r.ttft_s else 0;
    const dec_tps = @as(f64, @floatFromInt(r.decode_tok)) / @max(r.decode_s, 1e-6);
    const ms_tok = 1e3 * r.decode_s / @as(f64, @floatFromInt(@max(r.decode_tok, 1)));
    if (!is_ds) {
        std.debug.print("[BENCH] {s}: TTFT={d:.3}s ({d} tok @ {d:.1} tok/s) | decode {d} tok in {d:.3}s = {d:.2} tok/s ({d:.2} ms/tok)\n", .{
            tag, r.ttft_s, r.prefill_tok, pre_tps, r.decode_tok, r.decode_s, dec_tps, ms_tok,
        });
    } else {
        const rf: f64 = @floatFromInt(@max(r.rounds, 1));
        const pct: f64 = if (r.drafted > 0) 100.0 * @as(f64, @floatFromInt(r.accepted)) / @as(f64, @floatFromInt(r.drafted)) else 0;
        std.debug.print("[BENCH] {s}: TTFT={d:.3}s ({d} tok @ {d:.1} tok/s) | decode {d} tok in {d:.3}s = {d:.2} tok/s ({d:.2} ms/tok) | acc {d}/{d} ({d:.1}%, {d:.2} tok/rnd) | dr={d:.1}ms vf={d:.1}ms ab={d:.1}ms\n", .{
            tag, r.ttft_s, r.prefill_tok, pre_tps, r.decode_tok, r.decode_s, dec_tps, ms_tok,
            r.accepted, r.drafted, pct, @as(f64, @floatFromInt(r.decode_tok)) / rf, 1e3 * r.draft_s / rf, 1e3 * r.verify_s / rf, 1e3 * r.absorb_s / rf,
        });
    }
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const argv = try init.minimal.args.toSlice(a);
    if (argv.len < 3) {
        std.debug.print("usage: tf-ergo-tp MODEL_DIR PROMPT_FILE\n", .{});
        return;
    }
    const model_dir = argv[1];
    const prompt_file = argv[2];
    const settings_path: ?[]const u8 = if (platform.c.getenv("ERGO_TP_SETTINGS")) |v| std.mem.span(v) else null;
    const two = settings_path != null;
    const my_rank: u32 = if (two) @intCast(envU64("ERGO_TP_RANK", 0)) else 0;
    const tp_ranks: u32 = if (two) 2 else 1;
    const req_layers: ?u32 = if (platform.c.getenv("ERGO_LAYERS") != null) @intCast(envU64("ERGO_LAYERS", 64)) else null;
    const dspark_dir: ?[]const u8 = if (platform.c.getenv("ERGO_DSPARK")) |v| std.mem.span(v) else null;

    const t_load = nowNs();
    const m = try ergo.Model.load(a, io, model_dir, .{ .layers = req_layers, .tp_ranks = tp_ranks, .tp_rank = my_rank });
    defer m.deinit();
    const c = &m.config;
    std.debug.print("ergo rank {d}/{d} loaded in {d:.1} s: {d} layers, experts [{d},{d}), shared={s}, kv [{d},{d}), q [{d},{d}), {d:.2} GiB weights, Metal {d:.2} GiB\n", .{
        m.tp.rank,
        m.tp.ranks,
        since(t_load),
        m.weights.layers.len,
        m.tp.e0,
        m.tp.e1,
        if (m.tp.has_shared) "yes" else "no",
        m.tp.kv0,
        m.tp.kv1,
        m.tp.q0,
        m.tp.q1,
        @as(f64, @floatFromInt(m.weights.resident_bytes)) / (1 << 30),
        @as(f64, @floatFromInt(m.device.allocated())) / (1 << 30),
    });

    // Optional Ergo-dspark drafter (Rank 0 only!)
    var drafter: ?*ergo.dspark.Drafter = null;
    defer if (drafter) |d| d.deinit();
    const tap_shift: u32 = @intCast(envU64("ERGO_DSPARK_TAP_SHIFT", 1));
    const ds_noncausal: bool = envU64("ERGO_DSPARK_NONCAUSAL", 0) != 0;
    const want_tp_ds = two and (m.weights.head_q8_w != null) and (platform.c.getenv("ERGO_NO_TP_DSPARK") == null);
    if (dspark_dir) |ddir| if (m.tp.rank == 0 or want_tp_ds) {
        drafter = try ergo.dspark.Drafter.init(a, io, m, ddir);
        drafter.?.non_causal = ds_noncausal;
    };

    // Read prompt ids (or tokenize .txt)
    const text = try std.Io.Dir.cwd().readFileAlloc(io, prompt_file, a, .limited(64 << 20));
    var prompt: std.ArrayList(u32) = .empty;
    var tokenizer: ?tok.Tokenizer = null;
    if (std.mem.endsWith(u8, prompt_file, ".txt")) {
        tokenizer = try tok.loadTokenizer(io, a, try std.fmt.allocPrint(a, "{s}/tokenizer.json", .{model_dir}));
        try prompt.appendSlice(a, try tokenizer.?.encode(a, std.mem.trim(u8, text, " \n")));
    } else {
        var it = std.mem.tokenizeAny(u8, text, " \n\r\t,[]");
        while (it.next()) |w| try prompt.append(a, try std.fmt.parseInt(u32, w, 10));
    }
    if (prompt.items.len == 0) return error.EmptyPrompt;

    const max_gen: usize = if (m.weights.layers.len < c.layers) 0 else @intCast(envU64("ERGO_MAX", 64));
    const chunk: usize = @intCast(@max(1, @min(envU64("ERGO_CHUNK", 1024), ergo.state.prompt_rows)));
    const context: usize = @max(@as(usize, @intCast(envU64("ERGO_CONTEXT", 8192))), prompt.items.len + max_gen + 16);

    const conc_mode = platform.c.getenv("ERGO_CONC_BENCH") != null;
    const max_slots: usize = if (conc_mode) @intCast(@max(1, @min(envU64("ERGO_CONC_SLOTS", 8), 16))) else 1;
    var small = try ergo.state.Scratch.init(m.device, c, m.tp, if (conc_mode) 80 else ergo.state.window_rows);
    defer small.deinit();
    var big = try ergo.state.Scratch.init(m.device, c, m.tp, chunk);
    defer big.deinit();
    var cache = try ergo.state.Cache.initSlots(a, m.device, c, m.tp, m.weights.layers.len, context, chunk, max_slots);
    defer cache.deinit();

    // Connect 2-Mac MCDMA pair if enabled
    var mc: ?*mcdma.McdmaPair = null;
    defer if (mc) |p| p.deinit();
    var pair_iface: tp_mod.Pair = undefined;
    if (two) {
        const slot_bytes = @min(chunk, 1024) * @as(usize, c.hidden) * 4;
        mc = try mcdma.McdmaPair.init(a, io, m.device, settings_path.?, m.tp.rank, slot_bytes);
        pair_iface = mc.?.pair();
        m.pair = &pair_iface;
    }

    // Wire residency set (respecting ERGO_LOAD_LIMIT_GB or totalRam - 42 GiB)
    var res: ?mtl.resident.Resident = null;
    defer if (res) |*r| r.deinit();
    if (platform.c.getenv("ERGO_NO_RESIDENCY") == null) {
        var bufs: std.ArrayList(mtl.Buffer) = .empty;
        defer bufs.deinit(a);
        try m.weights.appendBuffers(a, &bufs);
        try small.appendBuffers(a, &bufs);
        try big.appendBuffers(a, &bufs);
        try cache.appendBuffers(a, &bufs);
        if (drafter) |d| try d.appendBuffers(a, &bufs);
        if (mc) |p| try bufs.append(a, p.wbuf);
        const limit: ?u64 = blk: {
            if (platform.c.getenv("ERGO_LOAD_LIMIT_GB")) |v| {
                if (std.fmt.parseInt(u64, std.mem.span(v), 10)) |gb| break :blk gb * (1 << 30) else |_| {}
            }
            if (mtl.ResidencySet.totalRam()) |ram| {
                const guard: u64 = 42 * (1 << 30);
                if (ram > guard) break :blk ram - guard;
            }
            break :blk null;
        };
        res = try mtl.resident.Resident.holdUnder(a, io, m.device, m.queue, bufs.items, "ergo tp", limit);
    }

    // Optional standalone DSpark microbenchmark (works even with ERGO_LAYERS=1 if head is loaded or skipped)
    if (platform.c.getenv("ERGO_DSPARK_BENCH") != null) {
        if (drafter) |d| {
            // Load output.weight if not loaded yet (partial layers)
            const t0 = nowNs();
            try d.absorb(small.taps, 0, 8);
            const t_abs = since(t0) * 1e3;
            if (m.tp.rank == 0) std.debug.print("ergo dspark bench: absorb 8 rows = {d:.2} ms\n", .{t_abs});
            var dummy_head: ?mtl.Buffer = null;
            defer if (dummy_head) |b| b.deinit();
            if (m.weights.head == null and m.weights.head_q8_w == null) {
                dummy_head = try m.device.buffer(@as(usize, c.vocab) * c.hidden * 2, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
                @memset(dummy_head.?.contents()[0 .. @as(usize, c.vocab) * c.hidden * 2], 0);
                @constCast(&m.weights).head = dummy_head;
            }
            // Test at short ctx (8) and wrapped 35K ctx (35000 > 32768 window)!
            var dt: [8]u32 = undefined;
            var cf: [8]f32 = undefined;
            for ([_]usize{ 8, 35000 }) |apos| {
                if (apos > 8) {
                    var filled_d: usize = 8;
                    while (filled_d < apos) {
                        const step_n = @min(@as(usize, 512), apos - filled_d);
                        try d.absorb(small.taps, filled_d, step_n);
                        filled_d += step_n;
                    }
                }
                for (0..4) |rep| {
                    const td = nowNs();
                    try d.draft(2, apos, &dt, &cf);
                    if (m.tp.rank == 0) std.debug.print("ergo dspark bench[ctx={d} rep={d}]: 8-tok draft = {d:.2} ms, toks={any}, conf=[{d:.2},{d:.2},{d:.2},{d:.2}]\n", .{ apos, rep, since(td) * 1e3, dt, cf[0], cf[1], cf[2], cf[3] });
                }
            }
        }
        return;
    }

    // Warm up Metal residency set page tables BEFORE any 2-Mac GPU exchange, then CPU-sync both ranks!
    // (Wiring 397 GiB on Mac A takes ~10-15s on first CB submit; doing it before RDMA prevents 10s GPU timeout on Rank 1.)
    {
        const t_w = nowNs();
        const wcb = m.queue.commandBuffer();
        const we = wcb.compute(.serial);
        we.setPipeline(m.pipe(.embed_f32));
        we.setBuffer(small.ids, 0, 0);
        we.setBuffer(if (m.weights.embed) |eb| eb else small.resid, 0, 1);
        we.setBuffer(small.resid, 0, 2);
        we.setValue(extern struct { rows: u32, width: u32 }{ .rows = 0, .width = 0 }, 3);
        we.dispatchThreads(mtl.Size.of(1, 1, 1), mtl.Size.of(1, 1, 1));
        we.end();
        wcb.commit();
        wcb.wait();
        std.debug.print("ergo rank {d}: GPU residency warmup done in {d:.2} s\n", .{ m.tp.rank, since(t_w) });
        if (two) {
            var s_ok = [1]u64{1};
            var r_ok = [1]u64{0};
            try pair_iface.swap(std.mem.sliceAsBytes(&s_ok), std.mem.sliceAsBytes(&r_ok));
        }
    }



    // Mode A0: ERGO_PRUNE_SWEEP=1 -> benchmark Stock k=8 + Dynamic Router Tail Pruning configs in ONE 64L load!
    if (platform.c.getenv("ERGO_PRUNE_SWEEP") != null and max_gen > 0) {
        const p_ptr: ?*const tp_mod.Pair = if (two) &pair_iface else null;
        const base_dir = std.fs.path.dirname(prompt_file) orelse ".";
        const cases = [_]struct { name: []const u8, file: []const u8 }{
            .{ .name = "code_nothink(rust)", .file = "code_nothink.ids" },
            .{ .name = "code_chat(think)", .file = "code_chat.ids" },
            .{ .name = "prose_chat(essay)", .file = "prose_chat.ids" },
        };
        const cfgs = [_]struct { label: []const u8, p: ergo.forward.RoutePrune, base_ms: f64, slope_ms: f64 }{
            .{ .label = "STOCK_K8", .p = .{ .min_k = 8, .max_k = 8, .tau = 0.0, .cum_p = 1.0 }, .base_ms = 48.0, .slope_ms = 7.0 },
            .{ .label = "PRUNE_5_7(t0.65,p0.82)", .p = .{ .min_k = 5, .max_k = 7, .tau = 0.65, .cum_p = 0.82 }, .base_ms = 40.0, .slope_ms = 5.5 },
            .{ .label = "PRUNE_4_6(t0.60,p0.78)", .p = .{ .min_k = 4, .max_k = 6, .tau = 0.60, .cum_p = 0.78 }, .base_ms = 35.0, .slope_ms = 4.8 },
            .{ .label = "PRUNE_K5", .p = .{ .min_k = 5, .max_k = 5, .tau = 0.0, .cum_p = 1.0 }, .base_ms = 36.0, .slope_ms = 5.0 },
        };
        const w_ids = [_]u32{ 2, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700 };
        g_route_prune = .{};
        _ = try runGen(m, &small, &big, &cache, drafter, &w_ids, chunk, p_ptr, .plain, 2, 8, 0.5, 48.0, 7.0, true, null, false);
        if (m.tp.rank == 0) std.debug.print("[PRUNE_SWEEP] Warmup complete\n", .{});
        for (cases) |cs| {
            const fpath = try std.fmt.allocPrint(a, "{s}/{s}", .{ base_dir, cs.file });
            const pids = try loadIdsFile(io, fpath);
            defer a.free(pids);
            for (cfgs) |cf| {
                g_route_prune = cf.p;
                const r_pl = try runGen(m, &small, &big, &cache, drafter, pids, chunk, p_ptr, .plain, max_gen, 8, 0.5, cf.base_ms, cf.slope_ms, true, null, false);
                if (m.tp.rank == 0) {
                    printGenResult(try std.fmt.allocPrint(a, "{s} {s} PLAIN", .{ cs.name, cf.label }), r_pl, false);
                }
                if (dspark_dir != null) {
                    const r_by = try runGen(m, &small, &big, &cache, drafter, pids, chunk, p_ptr, .dspark_bayes, max_gen, 8, 0.5, cf.base_ms, cf.slope_ms, true, null, false);
                    if (m.tp.rank == 0) {
                        printGenResult(try std.fmt.allocPrint(a, "{s} {s} DSPARK", .{ cs.name, cf.label }), r_by, true);
                        if (tokenizer == null) tokenizer = tok.loadTokenizer(io, a, try std.fmt.allocPrint(a, "{s}/tokenizer.json", .{model_dir})) catch null;
                        if (tokenizer) |*t| {
                            const dec = t.decode(a, r_by.ids[0..@min(r_by.ids.len, 96)], false) catch "";
                            std.debug.print("  sample({s} {s}): {s}\n", .{ cs.name, cf.label, dec });
                        }
                    }
                }
            }
        }
        g_route_prune = .{};
        return;
    }

    // Mode A: ERGO_BENCH_PACK=1 -> full decode/prose/code/reasoning/TTFT benchmark in ONE load!
    if (platform.c.getenv("ERGO_BENCH_PACK") != null and max_gen > 0) {
        const p_ptr: ?*const tp_mod.Pair = if (two) &pair_iface else null;
        const base_dir = std.fs.path.dirname(prompt_file) orelse "."; // the other prompts sit beside the one named
        const cases = [_]struct { name: []const u8, file: []const u8 }{
            .{ .name = "code_chat(think)", .file = "code_chat.ids" },
            .{ .name = "code_nothink(rust)", .file = "code_nothink.ids" },
            .{ .name = "prose_chat(essay)", .file = "prose_chat.ids" },
        };
        const w_ids = [_]u32{ 2, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700 };
        _ = try runGen(m, &small, &big, &cache, drafter, &w_ids, chunk, p_ptr, .plain, 2, 8, 0.5, 62.0, 9.7, true, null, false);
        if (m.tp.rank == 0) std.debug.print("[BENCH] Warmup complete (cold JIT excluded from all TTFT below)\n", .{});

        for (cases) |cs| {
            const fpath = try std.fmt.allocPrint(a, "{s}/{s}", .{ base_dir, cs.file });
            const pids = try loadIdsFile(io, fpath);
            defer a.free(pids);
            const r_pl = try runGen(m, &small, &big, &cache, drafter, pids, chunk, p_ptr, .plain, max_gen, 8, 0.5, 62.0, 9.7, true, null, false);
            if (m.tp.rank == 0) {
                printGenResult(try std.fmt.allocPrint(a, "{s} PLAIN", .{cs.name}), r_pl, false);
                if (tokenizer == null) tokenizer = tok.loadTokenizer(io, a, try std.fmt.allocPrint(a, "{s}/tokenizer.json", .{model_dir})) catch null;
                if (tokenizer) |*t| {
                    const dec = t.decode(a, r_pl.ids[0..@min(r_pl.ids.len, 80)], false) catch "";
                    std.debug.print("  sample({s}): {s}\n", .{ cs.name, dec });
                }
            }
            if (dspark_dir != null) {
                const is_tfq = m.config.is_tfq5;
                const tp_on = m.tp.on();
                const b_base: f64 = if (is_tfq) (if (tp_on) 51.6 else 70.0) else 52.0;
                const b_slope: f64 = if (is_tfq) (if (tp_on) 14.0 else 21.5) else 7.5;
                const fl_val: f64 = if (is_tfq) 0.52 else 0.50;
                const ag_base: f64 = if (is_tfq) (if (tp_on) 51.6 else 70.0) else 55.0;
                const ag_slope: f64 = if (is_tfq) (if (tp_on) 11.0 else 17.5) else 6.5;
                const r_by = try runGen(m, &small, &big, &cache, drafter, pids, chunk, p_ptr, .dspark_bayes, max_gen, 8, fl_val, b_base, b_slope, true, null, false);
                if (m.tp.rank == 0) {
                    printGenResult(try std.fmt.allocPrint(a, "{s} DSPARK_BAYES", .{cs.name}), r_by, true);
                    std.debug.print("  parity({s} BAYES vs PLAIN): {s}\n", .{ cs.name, if (std.mem.eql(u32, r_pl.ids, r_by.ids)) "100% BIT-IDENTICAL" else "MISMATCH" });
                }
                const r_fl = try runGen(m, &small, &big, &cache, drafter, pids, chunk, p_ptr, .dspark_floor, max_gen, 8, fl_val, b_base, b_slope, true, null, false);
                if (m.tp.rank == 0) printGenResult(try std.fmt.allocPrint(a, "{s} DSPARK_FL{d:.2}", .{ cs.name, fl_val }), r_fl, true);
                const r_ag = try runGen(m, &small, &big, &cache, drafter, pids, chunk, p_ptr, .dspark_bayes, max_gen, 8, fl_val, ag_base, ag_slope, true, null, false);
                if (m.tp.rank == 0) {
                    printGenResult(try std.fmt.allocPrint(a, "{s} DSPARK_BAYES_AGG", .{cs.name}), r_ag, true);
                    std.debug.print("  parity({s} BAYES_AGG vs PLAIN): {s}\n", .{ cs.name, if (std.mem.eql(u32, r_pl.ids, r_ag.ids)) "100% BIT-IDENTICAL" else "MISMATCH" });
                }
            }
        }
        return;
    }


    // Mode C: ERGO_CONC_BENCH=1 -> Keys-Concurrency-Patch (stable KV slots + ragged batching + condense correctness) + DFlash2 Spec-Width Taper (C=1,2,4,8)!
    if (conc_mode and max_gen > 0) {
        const p_ptr: ?*const tp_mod.Pair = if (two) &pair_iface else null;
        const base_dir = std.fs.path.dirname(prompt_file) orelse ".";
        const p_rust = try loadIdsFile(io, try std.fmt.allocPrint(a, "{s}/code_nothink.ids", .{base_dir}));
        const p_cot = try loadIdsFile(io, try std.fmt.allocPrint(a, "{s}/code_chat.ids", .{base_dir}));
        const p_prose = try loadIdsFile(io, try std.fmt.allocPrint(a, "{s}/prose_chat.ids", .{base_dir}));
        defer a.free(p_rust);
        defer a.free(p_cot);
        defer a.free(p_prose);

        // Warmup
        const w_ids = [_]u32{ 2, 100, 200, 300, 400, 500, 600, 700 };
        _ = try runConc(m, &small, &cache, drafter, &.{&w_ids}, &.{4}, &.{0}, p_ptr, .plain);

        // 1. Staggered-arrival + batch-condense byte-identical correctness test (port of Keys-Concurrency-Patch correctness_test.py!)
        const ref_c1 = try runConc(m, &small, &cache, drafter, &.{p_rust}, &.{96}, &.{0}, p_ptr, .taper);
        const stag_p = [_][]const u32{ p_cot, p_rust, p_prose, p_cot };
        const stag_t = [_]usize{ 24, 96, 48, 64 };
        const stag_a = [_]usize{ 0, 0, 3, 6 };
        const stag_res = try runConc(m, &small, &cache, drafter, &stag_p, &stag_t, &stag_a, p_ptr, .taper);
        if (m.tp.rank == 0) {
            const match = std.mem.eql(u32, ref_c1.stream_toks[0], stag_res.stream_toks[1]);
            var first_diff: usize = 0;
            const lim = @min(ref_c1.stream_toks[0].len, stag_res.stream_toks[1].len);
            while (first_diff < lim and ref_c1.stream_toks[0][first_diff] == stag_res.stream_toks[1][first_diff]) : (first_diff += 1) {}
            const agg = @as(f64, @floatFromInt(stag_res.total_tok)) / @max(stag_res.wall_s, 1e-6);
            const acc_pct: f64 = if (stag_res.drafted > 0) 100.0 * @as(f64, @floatFromInt(stag_res.accepted)) / @as(f64, @floatFromInt(stag_res.drafted)) else 0;
            std.debug.print("[CONC-CORRECTNESS] Staggered C=4 (condense + mid-flight arrivals) canary vs C=1: {s} (matched={d}/{d}) | agg={d:.2} tok/s | acc={d:.1}%\n", .{
                if (match) "100% BYTE-IDENTICAL" else "DIFF", first_diff, ref_c1.stream_toks[0].len, agg, acc_pct,
            });
        }

        // 2. Full C=1, 2, 4, 8 sweep: PLAIN vs FLAT_K8 vs TAPER (Keys DFlash2 spec-width taper!)
        const conc_levels = [_]usize{ 1, 2, 4, 8 };
        const pool = [_][]const u32{ p_rust, p_cot, p_prose, p_rust, p_cot, p_prose, p_rust, p_cot };
        for (conc_levels) |cl| {
            if (cl > cache.max_slots) break;
            var ps: [8][]const u32 = undefined;
            var ts: [8]usize = undefined;
            var ar: [8]usize = @splat(0);
            for (0..cl) |i| { ps[i] = pool[i]; ts[i] = max_gen; }

            const r_pl = try runConc(m, &small, &cache, drafter, ps[0..cl], ts[0..cl], ar[0..cl], p_ptr, .plain);
            if (m.tp.rank == 0) {
                const agg = @as(f64, @floatFromInt(r_pl.total_tok)) / @max(r_pl.wall_s, 1e-6);
                std.debug.print("[CONC C={d} PLAIN]  agg={d:6.2} tok/s ({d:5.2}/req) | {d} tok in {d:.2}s ({d} steps, {d:.1}ms/step)\n", .{
                    cl, agg, agg / @as(f64, @floatFromInt(cl)), r_pl.total_tok, r_pl.wall_s, r_pl.steps, 1e3 * r_pl.wall_s / @as(f64, @floatFromInt(@max(r_pl.steps, 1))),
                });
            }
            if (dspark_dir != null) {
                const r_fl = try runConc(m, &small, &cache, drafter, ps[0..cl], ts[0..cl], ar[0..cl], p_ptr, .flat8);
                if (m.tp.rank == 0) {
                    const agg = @as(f64, @floatFromInt(r_fl.total_tok)) / @max(r_fl.wall_s, 1e-6);
                    const pct: f64 = if (r_fl.drafted > 0) 100.0 * @as(f64, @floatFromInt(r_fl.accepted)) / @as(f64, @floatFromInt(r_fl.drafted)) else 0;
                    const sf: f64 = @floatFromInt(@max(r_fl.steps, 1));
                    std.debug.print("[CONC C={d} FLAT8]  agg={d:6.2} tok/s ({d:5.2}/req) | acc={d:4.1}% | dr={d:.1}ms vf={d:.1}ms ab={d:.1}ms\n", .{
                        cl, agg, agg / @as(f64, @floatFromInt(cl)), pct, 1e3 * r_fl.draft_s / sf, 1e3 * r_fl.verify_s / sf, 1e3 * r_fl.absorb_s / sf,
                    });
                }
                const r_tp = try runConc(m, &small, &cache, drafter, ps[0..cl], ts[0..cl], ar[0..cl], p_ptr, .taper);
                if (m.tp.rank == 0) {
                    const agg = @as(f64, @floatFromInt(r_tp.total_tok)) / @max(r_tp.wall_s, 1e-6);
                    const pct: f64 = if (r_tp.drafted > 0) 100.0 * @as(f64, @floatFromInt(r_tp.accepted)) / @as(f64, @floatFromInt(r_tp.drafted)) else 0;
                    const sf: f64 = @floatFromInt(@max(r_tp.steps, 1));
                    std.debug.print("[CONC C={d} TAPER]  agg={d:6.2} tok/s ({d:5.2}/req) | acc={d:4.1}% | dr={d:.1}ms vf={d:.1}ms ab={d:.1}ms\n", .{
                        cl, agg, agg / @as(f64, @floatFromInt(cl)), pct, 1e3 * r_tp.draft_s / sf, 1e3 * r_tp.verify_s / sf, 1e3 * r_tp.absorb_s / sf,
                    });
                }
            }
        }
        return;
    }

    // Mode B: ERGO_CTX_SWEEP=1 -> incremental 8K -> 32K -> 64K -> 128K -> 250K TTFT, prefill tok/s, plain & DSpark decode!
    if (platform.c.getenv("ERGO_CTX_SWEEP") != null) {
        const p_ptr: ?*const tp_mod.Pair = if (two) &pair_iface else null;
        const base_dir = std.fs.path.dirname(prompt_file) orelse "."; // the other prompts sit beside the one named
        const seed = try loadIdsFile(io, try std.fmt.allocPrint(a, "{s}/prose_chat.ids", .{base_dir}));
        defer a.free(seed);
        const targets = [_]usize{ 8192, 32768, 65536, 131072, 250000 };
        const dec_n: usize = @intCast(envU64("ERGO_SWEEP_DEC", 64));

        const w_ids = [_]u32{ 2, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700 };
        _ = try runGen(m, &small, &big, &cache, drafter, &w_ids, chunk, p_ptr, .plain, 2, 8, 0.5, 62.0, 9.7, true, null, false);
        cache.len = 0;
        if (drafter) |d| { d.reset(); d.non_causal = false; }

        var cbuf = try a.alloc(u32, chunk);
        defer a.free(cbuf);
        var cum_pre_s: f64 = 0.0;
        var filled: usize = 0;

        for (targets) |tgt| {
            if (tgt + dec_n + 16 > cache.capacity) break;
            const seg_start_tok = filled;
            const t_seg = nowNs();
            var last_chunk_s: f64 = 0;
            var last_tok: u32 = 2;
            while (filled < tgt) {
                const n = @min(chunk, tgt - filled);
                for (0..n) |i| cbuf[i] = seed[(filled + i) % seed.len];
                const is_last = (filled + n == tgt);
                const tc = nowNs();
                const need_taps = (dspark_dir != null) and (filled + n + 32768 >= tgt);
                const sc = if (n > ergo.state.window_rows) &big else &small;
                try ergo.forward.run(m, sc, &cache, cbuf[0..n], .{ .head = is_last, .capture_taps = (need_taps and drafter != null), .tap_shift = 1 });
                if (need_taps) if (drafter) |d| try d.absorb(sc.taps, cache.len, n);
                cache.len += n;
                filled += n;
                last_chunk_s = since(tc);
                if (is_last) {
                    last_tok = if (m.tp.has_head) sc.argmax.slice(u32, 1)[0] else 0;
                    if (p_ptr) |pi| {
                        var s_id = [1]u32{last_tok};
                        var r_id = [1]u32{0};
                        try pi.swap(std.mem.sliceAsBytes(&s_id), std.mem.sliceAsBytes(&r_id));
                        if (m.tp.rank == 1) last_tok = r_id[0];
                    }
                }
            }
            const seg_s = since(t_seg);
            cum_pre_s += seg_s;
            const seg_tok = filled - seg_start_tok;
            const local_tps = @as(f64, @floatFromInt(@min(chunk, seg_tok))) / @max(last_chunk_s, 1e-6);

            const r_pl = try runGen(m, &small, &big, &cache, drafter, &.{}, chunk, p_ptr, .plain, dec_n, 8, 0.5, 62.0, 9.7, false, last_tok, true);
            cache.len = filled;

            if (dspark_dir != null) {
                const sw_slope: f64 = if (m.config.is_tfq5) 14.5 else 8.5;
                const r_ds = try runGen(m, &small, &big, &cache, drafter, &.{}, chunk, p_ptr, .dspark_bayes, dec_n, 8, if (m.config.is_tfq5) 0.62 else 0.5, 55.0, sw_slope, false, last_tok, true);
                cache.len = filled;
                if (m.tp.rank == 0) {
                    const pl_tps = @as(f64, @floatFromInt(r_pl.decode_tok)) / @max(r_pl.decode_s, 1e-6);
                    const ds_tps = @as(f64, @floatFromInt(r_ds.decode_tok)) / @max(r_ds.decode_s, 1e-6);
                    const rf: f64 = @floatFromInt(@max(r_ds.rounds, 1));
                    const pct: f64 = if (r_ds.drafted > 0) 100.0 * @as(f64, @floatFromInt(r_ds.accepted)) / @as(f64, @floatFromInt(r_ds.drafted)) else 0;
                    std.debug.print("[SWEEP ctx={d:6}] TTFT={d:6.2}s | avg_pre={d:6.1} tok/s | local_chunk={d:6.1} tok/s | plain={d:5.2} tok/s | dspark_bayes={d:5.2} tok/s (acc {d:.1}%, {d:.2} tok/rnd | dr={d:.1}ms vf={d:.1}ms ab={d:.1}ms)\n", .{
                        tgt, cum_pre_s, @as(f64, @floatFromInt(filled)) / cum_pre_s, local_tps, pl_tps, ds_tps, pct, @as(f64, @floatFromInt(r_ds.decode_tok)) / rf, 1e3 * r_ds.draft_s / rf, 1e3 * r_ds.verify_s / rf, 1e3 * r_ds.absorb_s / rf,
                    });
                }
            } else if (m.tp.rank == 0) {
                const pl_tps = @as(f64, @floatFromInt(r_pl.decode_tok)) / @max(r_pl.decode_s, 1e-6);
                std.debug.print("[SWEEP ctx={d:6}] TTFT={d:6.2}s | avg_pre={d:6.1} tok/s | local_chunk={d:6.1} tok/s | plain={d:5.2} tok/s\n", .{
                    tgt, cum_pre_s, @as(f64, @floatFromInt(filled)) / cum_pre_s, local_tps, pl_tps,
                });
            }
        }
        return;
    }

    // Optional full-suite single-load mode (ERGO_SUITE=1): runs plain greedy, calibrates DSpark (causal/noncausal x tap_shift 0/1),
    // asserts 100% BIT-IDENTICAL greedy tokens vs plain, and sweeps DSpark depth/floor — all without reloading 590 GiB!
    if (platform.c.getenv("ERGO_SUITE") != null and max_gen > 0) {
        const RunCfg = struct {
            name: []const u8,
            use_ds: bool,
            max_tok: usize,
            depth: usize = 8,
            floor: ?f64 = null,
            non_causal: bool = true,
            tshift: u32 = 0,
            print_text: bool = false,
        };
        const runOne = struct {
            fn f(
                mod: *const ergo.Model,
                sm: *ergo.state.Scratch,
                bg: *ergo.state.Scratch,
                kv: *ergo.state.Cache,
                dr: ?*ergo.dspark.Drafter,
                pr_ids: []const u32,
                ch: usize,
                p_if: ?*const tp_mod.Pair,
                cfg_r: RunCfg,
            ) ![]u32 {
                kv.len = 0;
                if (dr) |d| {
                    d.reset();
                    d.non_causal = cfg_r.non_causal;
                }
                const use_ds = cfg_r.use_ds and (dr != null or mod.tp.rank == 1);
                const t_p = nowNs();
                var p_at: usize = 0;
                var l_big = false;
                while (p_at < pr_ids.len) {
                    const n = @min(ch, pr_ids.len - p_at);
                    const is_big = n > ergo.state.window_rows;
                    const sc = if (is_big) bg else sm;
                    const is_last = (p_at + n == pr_ids.len);
                    try ergo.forward.run(mod, sc, kv, pr_ids[p_at .. p_at + n], .{ .head = is_last, .capture_taps = (use_ds and dr != null), .tap_shift = cfg_r.tshift });
                    if (use_ds) if (dr) |d| try d.absorb(sc.taps, p_at, n);
                    kv.len += n;
                    p_at += n;
                    l_big = is_big;
                }
                const dt_p = since(t_p);
                const lsc = if (l_big) bg else sm;
                var rep: std.ArrayList(u32) = .empty;
                var ptok: u32 = if (mod.tp.has_head) argmaxF32(lsc.logits.slice(f32, mod.config.vocab)) else 0;
                if (p_if) |pi| {
                    var s_id = [1]u32{ptok};
                    var r_id = [1]u32{0};
                    try pi.swap(std.mem.sliceAsBytes(&s_id), std.mem.sliceAsBytes(&r_id));
                    if (mod.tp.rank == 1) ptok = r_id[0];
                }
                try rep.append(a, ptok);

                var rnds: usize = 0;
                var drft: usize = 0;
                var acc_tot: usize = 0;
                var t_dr: f64 = 0;
                var t_vf: f64 = 0;
                var t_ab: f64 = 0;
                const t_d = nowNs();
                if (!use_ds) {
                    while (rep.items.len < cfg_r.max_tok) {
                        var done = false;
                        for (mod.config.eos[0..mod.config.eos_n]) |e| done = done or (e == ptok);
                        if (done) break;
                        try ergo.forward.run(mod, sm, kv, &.{ptok}, .{ .head = true });
                        kv.len += 1;
                        ptok = if (mod.tp.has_head) argmaxF32(sm.logits.slice(f32, mod.config.vocab)) else 0;
                        if (p_if) |pi| {
                            var s_id = [1]u32{ptok};
                            var r_id = [1]u32{0};
                            try pi.swap(std.mem.sliceAsBytes(&s_id), std.mem.sliceAsBytes(&r_id));
                            if (mod.tp.rank == 1) ptok = r_id[0];
                        }
                        try rep.append(a, ptok);
                        rnds += 1;
                    }
                } else {
                    while (true) {
                        var pkt_s: [12]u32 = @splat(0);
                        var pkt_r: [12]u32 = @splat(0);
                        var drafts: [8]u32 = @splat(0);
                        var confs: [8]f32 = @splat(0);
                        var kd: usize = 0;
                        if (mod.tp.rank == 0) {
                            var done = rep.items.len >= cfg_r.max_tok;
                            for (mod.config.eos[0..mod.config.eos_n]) |e| done = done or (e == ptok);
                            if (!done) {
                                const td0 = nowNs();
                                try dr.?.draft(ptok, kv.len, &drafts, &confs);
                                t_dr += since(td0);
                                const rem = cfg_r.max_tok - rep.items.len;
                                const mk = @min(cfg_r.depth, if (rem > 1) rem - 1 else 0);
                                if (cfg_r.floor) |fl| {
                                    var prod: f64 = 1.0;
                                    var k: usize = 0;
                                    while (k < mk) : (k += 1) {
                                        prod *= @as(f64, confs[k]);
                                        if (prod < fl and k > 0) break;
                                    }
                                    kd = @max(@min(1, mk), k);
                                } else kd = mk;
                                pkt_s[0] = @intCast(1 + kd);
                                pkt_s[1] = ptok;
                                for (0..kd) |j| pkt_s[2 + j] = drafts[j];
                            }
                        }
                        if (p_if) |pi| {
                            try pi.swap(std.mem.sliceAsBytes(&pkt_s), std.mem.sliceAsBytes(&pkt_r));
                            if (mod.tp.rank == 1) pkt_s = pkt_r;
                        }
                        const nv: usize = pkt_s[0];
                        if (nv == 0) break;
                        const tv0 = nowNs();
                        try ergo.forward.run(mod, sm, kv, pkt_s[1 .. 1 + nv], .{ .head = true, .all_logits = true, .capture_taps = (dr != null), .tap_shift = cfg_r.tshift });
                        t_vf += since(tv0);
                        var adv_s = [2]u32{ 0, 0 };
                        var adv_r = [2]u32{ 0, 0 };
                        if (mod.tp.rank == 0) {
                            const all_log = sm.logits.slice(f32, nv * mod.config.vocab);
                            var acc: usize = 0;
                            var ntok: u32 = 0;
                            while (acc < kd) : (acc += 1) {
                                const pick = argmaxF32(all_log[acc * mod.config.vocab ..][0..mod.config.vocab]);
                                if (pick != drafts[acc]) { ntok = pick; break; }
                                try rep.append(a, pick);
                                var hit_eos = false;
                                for (mod.config.eos[0..mod.config.eos_n]) |e| hit_eos = hit_eos or (e == pick);
                                if (hit_eos or rep.items.len >= cfg_r.max_tok) { acc += 1; ntok = pick; break; }
                            }
                            if (acc == kd) {
                                const bonus = argmaxF32(all_log[kd * mod.config.vocab ..][0..mod.config.vocab]);
                                ntok = bonus;
                                if (rep.items.len < cfg_r.max_tok) try rep.append(a, bonus);
                            } else if (rep.items.len < cfg_r.max_tok) {
                                try rep.append(a, ntok);
                            }
                            const kept: usize = @min(nv, acc + 1);
                            const ta0 = nowNs();
                            try dr.?.absorb(sm.taps, kv.len, kept);
                            t_ab += since(ta0);
                            ptok = ntok;
                            rnds += 1;
                            drft += kd;
                            acc_tot += acc;
                            adv_s[0] = @intCast(kept);
                            adv_s[1] = ptok;
                        }
                        if (p_if) |pi| {
                            try pi.swap(std.mem.sliceAsBytes(&adv_s), std.mem.sliceAsBytes(&adv_r));
                            if (mod.tp.rank == 1) adv_s = adv_r;
                        }
                        kv.len += adv_s[0];
                        ptok = adv_s[1];
                    }
                }
                const dt_d = since(t_d);
                const stp = if (rep.items.len > 1) rep.items.len - 1 else 0;
                if (mod.tp.rank == 0) {
                    if (!use_ds) {
                        std.debug.print("[SUITE] {s}: prefill {d:.1} tok/s | decode {d} tok in {d:.3}s = {d:.2} tok/s ({d:.2} ms/tok)\n", .{
                            cfg_r.name, @as(f64, @floatFromInt(pr_ids.len)) / dt_p, stp, dt_d, @as(f64, @floatFromInt(stp)) / @max(dt_d, 1e-6), 1e3 * dt_d / @as(f64, @floatFromInt(@max(stp, 1))),
                        });
                    } else {
                        const rf: f64 = @floatFromInt(@max(rnds, 1));
                        const pct: f64 = if (drft > 0) 100.0 * @as(f64, @floatFromInt(acc_tot)) / @as(f64, @floatFromInt(drft)) else 0;
                        std.debug.print("[SUITE] {s}: prefill {d:.1} tok/s | decode {d} tok in {d:.3}s = {d:.2} tok/s ({d:.2} ms/tok) | acc {d}/{d} ({d:.1}%, {d:.2} tok/rnd) | dr={d:.1}ms vf={d:.1}ms ab={d:.1}ms\n", .{
                            cfg_r.name, @as(f64, @floatFromInt(pr_ids.len)) / dt_p, stp, dt_d, @as(f64, @floatFromInt(stp)) / @max(dt_d, 1e-6), 1e3 * dt_d / @as(f64, @floatFromInt(@max(stp, 1))),
                            acc_tot, drft, pct, @as(f64, @floatFromInt(stp)) / rf, 1e3 * t_dr / rf, 1e3 * t_vf / rf, 1e3 * t_ab / rf,
                        });
                    }
                }
                return rep.toOwnedSlice(a);
            }
        }.f;

        const p_ptr: ?*const tp_mod.Pair = if (two) &pair_iface else null;
        // 1. Plain greedy baseline
        const plain_ids = try runOne(m, &small, &big, &cache, drafter, prompt.items, chunk, p_ptr, .{ .name = "plain_greedy", .use_ds = false, .max_tok = max_gen });
        if (m.tp.rank == 0) {
            if (tokenizer == null) tokenizer = tok.loadTokenizer(io, a, try std.fmt.allocPrint(a, "{s}/tokenizer.json", .{model_dir})) catch null;
            if (tokenizer) |*t| {
                const decoded = t.decode(a, plain_ids, false) catch "";
                std.debug.print("--- PLAIN OUTPUT ({d} tok) ---\n{s}\n--- END ---\n", .{ plain_ids.len, decoded });
            }
        }
        // 2. If DSpark enabled: test 4 calibration combos (32 tok each) to lock exact mask+tap convention, then full max_gen sweeps!
        if (dspark_dir != null) {
            const cal_n: usize = @min(max_gen, 32);
            const cals = [_]RunCfg{
                .{ .name = "cal_noncausal_sh0(1,16..)", .use_ds = true, .max_tok = cal_n, .depth = 8, .non_causal = true, .tshift = 0 },
                .{ .name = "cal_noncausal_sh1(0,15..)", .use_ds = true, .max_tok = cal_n, .depth = 8, .non_causal = true, .tshift = 1 },
                .{ .name = "cal_causal_sh0(1,16..)", .use_ds = true, .max_tok = cal_n, .depth = 8, .non_causal = false, .tshift = 0 },
                .{ .name = "cal_causal_sh1(0,15..)", .use_ds = true, .max_tok = cal_n, .depth = 8, .non_causal = false, .tshift = 1 },
            };
            var best_nc = ds_noncausal;
            var best_sh = tap_shift;
            var best_s: f64 = 1e9;
            for (cals) |cc| {
                const t0 = nowNs();
                const ids_c = try runOne(m, &small, &big, &cache, drafter, prompt.items, chunk, p_ptr, cc);
                const dt = since(t0);
                if (m.tp.rank == 0) {
                    const exact = std.mem.eql(u32, plain_ids[0..@min(plain_ids.len, ids_c.len)], ids_c[0..@min(plain_ids.len, ids_c.len)]);
                    std.debug.print("[SUITE] {s} exact_match_vs_plain={s}\n", .{ cc.name, if (exact) "YES (100% BIT-IDENTICAL)" else "MISMATCH!" });
                    if (dt < best_s) { best_s = dt; best_nc = cc.non_causal; best_sh = cc.tshift; }
                }
            }
            // Broadcast winning config to rank 1
            var w_s = [2]u32{ if (best_nc) 1 else 0, best_sh };
            var w_r = [2]u32{ 0, 0 };
            if (p_ptr) |pi| {
                try pi.swap(std.mem.sliceAsBytes(&w_s), std.mem.sliceAsBytes(&w_r));
                if (m.tp.rank == 1) w_s = w_r;
            }
            best_nc = w_s[0] != 0;
            best_sh = w_s[1];
            if (m.tp.rank == 0) std.debug.print("[SUITE] WINNER CONFIG: non_causal={any}, tap_shift={d}\n", .{ best_nc, best_sh });

            // Full max_gen sweeps with winner config!
            const sweeps = [_]RunCfg{
                .{ .name = "dspark_k8_full", .use_ds = true, .max_tok = max_gen, .depth = 8, .floor = null, .non_causal = best_nc, .tshift = best_sh },
                .{ .name = "dspark_k8_fl0.3", .use_ds = true, .max_tok = max_gen, .depth = 8, .floor = 0.3, .non_causal = best_nc, .tshift = best_sh },
                .{ .name = "dspark_k8_fl0.5", .use_ds = true, .max_tok = max_gen, .depth = 8, .floor = 0.5, .non_causal = best_nc, .tshift = best_sh },
                .{ .name = "dspark_k6_full", .use_ds = true, .max_tok = max_gen, .depth = 6, .floor = null, .non_causal = best_nc, .tshift = best_sh },
            };
            for (sweeps) |sw| {
                const ids_sw = try runOne(m, &small, &big, &cache, drafter, prompt.items, chunk, p_ptr, sw);
                if (m.tp.rank == 0) {
                    const exact = std.mem.eql(u32, plain_ids, ids_sw);
                    std.debug.print("[SUITE] {s} exact_match_vs_plain={s} ({d}/{d} tokens)\n", .{ sw.name, if (exact) "YES (100% BIT-IDENTICAL)" else "MISMATCH!", ids_sw.len, plain_ids.len });
                }
            }
        }
        return;
    }

    std.debug.print("== {s}: {d} prompt tokens, chunk={d}, context={d}, kv_cache={d:.2} GiB, dspark={s}\n", .{
        prompt_file, prompt.items.len, chunk, context, @as(f64, @floatFromInt(cache.bytes)) / (1 << 30), if (dspark_dir != null) "on" else "off",
    });

    // Prefill (+ absorb taps into Ergo-dspark on Rank 0)
    const t_pre = nowNs();
    var at: usize = 0;
    var last_n: usize = 0;
    var last_big = false;
    while (at < prompt.items.len) {
        const n = @min(chunk, prompt.items.len - at);
        const is_big = n > ergo.state.window_rows;
        const sc = if (is_big) &big else &small;
        const is_last = (at + n == prompt.items.len);
        try ergo.forward.run(m, sc, &cache, prompt.items[at .. at + n], .{ .head = is_last, .capture_taps = (drafter != null), .tap_shift = tap_shift });
        if (drafter) |d| try d.absorb(sc.taps, at, n);
        cache.len += n;
        at += n;
        last_n = n;
        last_big = is_big;
    }
    const dt_pre = since(t_pre);
    std.debug.print("ergo rank {d} prefill: {d} tokens in {d:.3} s = {d:.1} tok/s\n", .{
        m.tp.rank, prompt.items.len, dt_pre, @as(f64, @floatFromInt(prompt.items.len)) / dt_pre,
    });

    // Optional residual dump (for exact PyTorch parity check!)
    const last_sc = if (last_big) &big else &small;
    const last_resid = last_sc.resid.contents()[0 .. last_n * @as(usize, c.hidden) * 4];
    if (platform.c.getenv("ERGO_DUMP")) |path| {
        const dp = if (m.tp.rank == 0) std.mem.span(path) else try std.fmt.allocPrint(a, "{s}.r1", .{std.mem.span(path)});
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = dp, .data = last_resid });
        std.debug.print("dumped {d} rows of fp32 residual to {s}\n", .{ last_n, dp });
    }

    // Verify bit-identical residuals across ranks in TP=2
    if (two) {
        var mine = [1]u64{digest(last_resid)};
        var theirs = [1]u64{0};
        try pair_iface.swap(std.mem.sliceAsBytes(&mine), std.mem.sliceAsBytes(&theirs));
        std.debug.print("ergo rank {d}: residual digest check: {s} (mine=0x{x}, peer=0x{x})\n", .{
            m.tp.rank, if (mine[0] == theirs[0]) "BIT-IDENTICAL" else "DIFFERENT", mine[0], theirs[0],
        });
    }

    if (platform.c.getenv("ERGO_BENCH_STEP") != null) {
        const reps: usize = @intCast(envU64("ERGO_BENCH_REPS", 10));
        const b1 = [_]u32{2};
        const b9 = [_]u32{ 2, 100, 200, 300, 400, 500, 600, 700, 800 };
        const saved = cache.len;
        // Warmup
        try ergo.forward.run(m, &small, &cache, &b1, .{ .head = false });
        try ergo.forward.run(m, &small, &cache, b9[0..2], .{ .head = false });
        try ergo.forward.run(m, &small, &cache, b9[0..3], .{ .head = false });
        try ergo.forward.run(m, &small, &cache, &b9, .{ .head = false });
        const t1 = nowNs();
        for (0..reps) |_| try ergo.forward.run(m, &small, &cache, &b1, .{ .head = false });
        const dt1 = since(t1) * 1e3 / @as(f64, @floatFromInt(reps));
        const t2 = nowNs();
        for (0..reps) |_| try ergo.forward.run(m, &small, &cache, b9[0..2], .{ .head = false });
        const dt2 = since(t2) * 1e3 / @as(f64, @floatFromInt(reps));
        const t3 = nowNs();
        for (0..reps) |_| try ergo.forward.run(m, &small, &cache, b9[0..3], .{ .head = false });
        const dt3 = since(t3) * 1e3 / @as(f64, @floatFromInt(reps));
        const t9 = nowNs();
        for (0..reps) |_| try ergo.forward.run(m, &small, &cache, &b9, .{ .head = false });
        const dt9 = since(t9) * 1e3 / @as(f64, @floatFromInt(reps));
        cache.len = saved;
        std.debug.print("ergo rank {d} step bench ({d} layers): n=1 {d:.2} ms, n=2 {d:.2} ms, n=3 {d:.2} ms, n=9 {d:.2} ms ({d:.2} ms/L, ratio {d:.2}x)\n", .{
            m.tp.rank, m.weights.layers.len, dt1, dt2, dt3,
            dt9, dt9 / @as(f64, @floatFromInt(m.weights.layers.len)), dt9 / @max(dt1, 1e-6),
        });
    }
    if (max_gen == 0) return;

    // First generated token from prefill logits
    var reply: std.ArrayList(u32) = .empty;
    var pending_tok: u32 = if (m.tp.has_head) argmaxF32(last_sc.logits.slice(f32, c.vocab)) else 0;
    if (two) {
        var s_id = [1]u32{pending_tok};
        var r_id = [1]u32{0};
        try pair_iface.swap(std.mem.sliceAsBytes(&s_id), std.mem.sliceAsBytes(&r_id));
        if (m.tp.rank == 1) pending_tok = r_id[0];
    }
    try reply.append(a, pending_tok);

    const use_dspark = dspark_dir != null;
    const depth_cap: usize = @intCast(@max(1, @min(envU64("ERGO_DSPARK_DEPTH", 8), 8)));
    const conf_floor: ?f64 = envF64("ERGO_DSPARK_FLOOR");

    var total_rounds: usize = 0;
    var total_drafted: usize = 0;
    var total_accepted: usize = 0;
    var total_draft_s: f64 = 0;
    var total_verify_s: f64 = 0;
    var total_absorb_s: f64 = 0;

    const t_dec = nowNs();
    if (!use_dspark) {
        // Plain greedy decode
        while (reply.items.len < max_gen) {
            var done = false;
            for (c.eos[0..c.eos_n]) |e| done = done or (e == pending_tok);
            if (done) break;
            try ergo.forward.run(m, &small, &cache, &.{pending_tok}, .{ .head = true });
            cache.len += 1;
            pending_tok = if (m.tp.has_head) argmaxF32(small.logits.slice(f32, c.vocab)) else 0;
            if (two) {
                var s_id = [1]u32{pending_tok};
                var r_id = [1]u32{0};
                try pair_iface.swap(std.mem.sliceAsBytes(&s_id), std.mem.sliceAsBytes(&r_id));
                if (m.tp.rank == 1) pending_tok = r_id[0];
            }
            try reply.append(a, pending_tok);
            total_rounds += 1;
        }
    } else {
        // Lossless Ergo-dspark block speculative decode!
        // Control word packet [12]u32: [0]=n_verify (0=stop), [1..10]=verify_ids, [10]=reserved, [11]=reserved
        while (true) {
            var pkt_send: [12]u32 = @splat(0);
            var pkt_recv: [12]u32 = @splat(0);
            var drafts: [8]u32 = @splat(0);
            var confs: [8]f32 = @splat(0);
            var k_draft: usize = 0;

            const tp_ds_m = (drafter != null and drafter.?.tp_on);
            var mgo_s = [2]u32{ 0, pending_tok };
            var mgo_r = [2]u32{ 0, 0 };
            var m_done = false;
            if (m.tp.rank == 0) {
                m_done = reply.items.len >= max_gen;
                for (c.eos[0..c.eos_n]) |e| m_done = m_done or (e == pending_tok);
                if (!m_done) mgo_s[0] = 1;
            }
            if (tp_ds_m) {
                if (two) {
                    try pair_iface.swap(std.mem.sliceAsBytes(&mgo_s), std.mem.sliceAsBytes(&mgo_r));
                    if (m.tp.rank == 1) mgo_s = mgo_r;
                }
                if (mgo_s[0] != 0) {
                    const td0 = nowNs();
                    try drafter.?.draft(mgo_s[1], cache.len, &drafts, &confs);
                    if (m.tp.rank == 0) total_draft_s += since(td0);
                }
            }
            if (m.tp.rank == 0) {
                if (!m_done) {
                    if (!tp_ds_m) {
                        const td0 = nowNs();
                        try drafter.?.draft(pending_tok, cache.len, &drafts, &confs);
                        total_draft_s += since(td0);
                    }
                    const rem = max_gen - reply.items.len;
                    const max_k = @min(depth_cap, if (rem > 1) rem - 1 else 0);
                    if (conf_floor) |fl| {
                        var prod: f64 = 1.0;
                        var k: usize = 0;
                        while (k < max_k) : (k += 1) {
                            prod *= @as(f64, confs[k]);
                            if (prod < fl and k > 0) break;
                        }
                        k_draft = @max(@min(1, max_k), k);
                    } else {
                        k_draft = max_k;
                    }
                    pkt_send[0] = @intCast(1 + k_draft);
                    pkt_send[1] = pending_tok;
                    for (0..k_draft) |j| pkt_send[2 + j] = drafts[j];
                }
            }
            if (two) {
                try pair_iface.swap(std.mem.sliceAsBytes(&pkt_send), std.mem.sliceAsBytes(&pkt_recv));
                if (m.tp.rank == 1) pkt_send = pkt_recv;
            }
            const n_ver: usize = pkt_send[0];
            if (n_ver == 0) break;
            const verify_ids = pkt_send[1 .. 1 + n_ver];

            const tv0 = nowNs();
            try ergo.forward.run(m, &small, &cache, verify_ids, .{ .head = true, .all_logits = true, .capture_taps = (drafter != null), .tap_shift = tap_shift });
            total_verify_s += since(tv0);

            var advance_send = [2]u32{ 0, 0 };
            var advance_recv = [2]u32{ 0, 0 };
            if (m.tp.rank == 0) {
                const picks_m = small.argmax.slice(u32, n_ver);
                var acc: usize = 0;
                var next_tok: u32 = 0;
                while (acc < k_draft) : (acc += 1) {
                    const pick = picks_m[acc];
                    if (pick != drafts[acc]) {
                        next_tok = pick;
                        break;
                    }
                    try reply.append(a, pick);
                    var hit_eos = false;
                    for (c.eos[0..c.eos_n]) |e| hit_eos = hit_eos or (e == pick);
                    if (hit_eos or reply.items.len >= max_gen) {
                        acc += 1;
                        next_tok = pick;
                        break;
                    }
                }
                if (acc == k_draft) {
                    const bonus = picks_m[k_draft];
                    next_tok = bonus;
                    if (reply.items.len < max_gen) try reply.append(a, bonus);
                } else if (reply.items.len < max_gen) {
                    try reply.append(a, next_tok);
                }
                const kept: usize = @min(n_ver, acc + 1);
                pending_tok = next_tok;
                total_rounds += 1;
                total_drafted += k_draft;
                total_accepted += acc;
                advance_send[0] = @intCast(kept);
                advance_send[1] = pending_tok;
            }
            if (two) {
                try pair_iface.swap(std.mem.sliceAsBytes(&advance_send), std.mem.sliceAsBytes(&advance_recv));
                if (m.tp.rank == 1) advance_send = advance_recv;
            }
            if (drafter) |d| {
                const ta0 = nowNs();
                try d.absorb(small.taps, cache.len, advance_send[0]);
                if (m.tp.rank == 0) total_absorb_s += since(ta0);
            }
            cache.len += advance_send[0];
            pending_tok = advance_send[1];
        }
    }

    const dt_dec = since(t_dec);
    const steps = reply.items.len - 1;
    if (m.tp.rank == 0) {
        std.debug.print("ergo decode: {d} tokens in {d:.3} s = {d:.2} tok/s ({d:.2} ms/tok) at ctx {d}\n", .{
            steps, dt_dec, @as(f64, @floatFromInt(steps)) / @max(dt_dec, 1e-6), 1000.0 * dt_dec / @as(f64, @floatFromInt(@max(steps, 1))), cache.len,
        });
        if (use_dspark and total_rounds > 0) {
            const r_f: f64 = @floatFromInt(total_rounds);
            const acc_pct: f64 = if (total_drafted > 0) 100.0 * @as(f64, @floatFromInt(total_accepted)) / @as(f64, @floatFromInt(total_drafted)) else 0.0;
            std.debug.print("ergo dspark stats: {d} rounds, accepted {d}/{d} ({d:.1}%), avg {d:.2} tok/round; draft {d:.2} ms + verify {d:.2} ms + absorb {d:.2} ms / round\n", .{
                total_rounds, total_accepted, total_drafted, acc_pct, @as(f64, @floatFromInt(steps)) / r_f,
                1e3 * total_draft_s / r_f, 1e3 * total_verify_s / r_f, 1e3 * total_absorb_s / r_f,
            });
        }
        std.debug.print("ids:", .{});
        for (reply.items) |id| std.debug.print(" {d}", .{id});
        std.debug.print("\n", .{});
        if (tokenizer == null) {
            tokenizer = tok.loadTokenizer(io, a, try std.fmt.allocPrint(a, "{s}/tokenizer.json", .{model_dir})) catch null;
        }
        if (tokenizer) |*tk| {
            std.debug.print("text: {s}\n", .{try tk.decode(a, reply.items, false)});
        }
    }
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;

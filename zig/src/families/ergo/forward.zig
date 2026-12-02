//! Forward pass for Amazon Ergo MXFP4 (1-Mac and 2-Mac uneven EP+TP=2 in one Metal command buffer).
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
const cfg = @import("config.zig");
const st = @import("state.zig");
const wts = @import("weights.zig");
const mdl = @import("model.zig");
const Model = mdl.Model;
const K = mdl.Kernel;

const EmbedArgs = extern struct { rows: u32, width: u32 };
const NormArgs = extern struct { rows: u32, width: u32, eps: f32, pad0: f32 = 0 };
const MvArgs = extern struct { rows: u32, n: u32, k: u32, ldy: u32 };
const QkRopeArgs = extern struct { rows: u32, q_heads: u32, kv_heads: u32, head_dim: u32, start: u32, ring: u32, use_rope: u32, qkv_stride: u32, eps: f32, qk_scale: f32, pad0: f32 = 0, pad1: f32 = 0 };
const AttnArgs = extern struct { rows: u32, q_heads: u32, kv_heads: u32, head_dim: u32, start: u32, ring: u32, swa_window: u32, splits: u32, scale: f32, non_causal: u32 = 0, pad1: u32 = 0, pad2: u32 = 0 };
const RouteArgs = extern struct { rows: u32, experts: u32, topk: u32, scale: f32 };
const PlanArgs = extern struct { pairs: u32, experts: u32, first: u32, last: u32 };
const XpArgs = extern struct { K: u32, N: u32, topk: u32, first: u32 };
const ExpNormArgs = extern struct { width: u32, topk: u32, first: u32, has_shared: u32, eps: f32, pad0: f32 = 0, pad1: f32 = 0, pad2: f32 = 0 };
const CombineArgs = extern struct { rows: u32, width: u32, topk: u32, has_shared: u32 };
const GateArgs = extern struct { rows: u32, width: u32, x: u32, has_next: u32, eps: f32, pad0: f32 = 0, pad1: f32 = 0, pad2: f32 = 0 };

pub const Out = struct {
    head: bool = true,
    all_logits: bool = false,
    capture_taps: bool = false,
    tap_shift: u32 = 0,
};

pub fn dispatchBf16Proj(m: *const Model, e: mtl.ComputeEncoder, x: mtl.Buffer, x_off: usize, w: mtl.Buffer, y: mtl.Buffer, y_off: usize, rows: usize, n: usize, k: usize, mode: enum { bf16, relu2, f32 }) void {
    const a = MvArgs{ .rows = @intCast(rows), .n = @intCast(n), .k = @intCast(k), .ldy = @intCast(n) };
    if (rows > 16 and mode != .f32 and m.new_mm and k % 256 == 0 and n % 8 == 0) {
        // tfp::gemm_nax on the tensor units: 64x128 tiles, K in blocks of 256
        const tn = (n + 127) / 128;
        const tm = (rows + 63) / 64;
        e.setPipeline(m.gemm);
        e.setBuffer(x, x_off, 0);
        e.setBuffer(w, 0, 1);
        var p: [16]i32 = @splat(0);
        const vals = [_]usize{ rows, n, k, k, k, n, tn, tm, 2, k / 256, 0, 0, 0, 0, 0 };
        for (vals, 0..) |v, i| p[i] = @intCast(v);
        e.setBytes(std.mem.asBytes(&p), 2);
        e.setBuffer(y, y_off, 3);
        e.dispatchThreads(mtl.Size.of(@as(usize, tn << 2) * 32, (tm + 3) / 4 * 4, 2), mtl.Size.of(32, 4, 2));
        if (mode == .relu2) {
            e.barrier();
            e.setPipeline(m.relu2);
            e.setBuffer(y, y_off, 0);
            e.setValue([2]u32{ @intCast(n), @intCast(rows) }, 1);
            e.dispatchThreads(mtl.Size.of(n / 8, rows, 1), mtl.Size.of(64, 4, 1));
        }
    } else if (rows > 16) {
        const pk: K = switch (mode) {
            .bf16 => .mma,
            .relu2 => .mma_relu2,
            .f32 => .mma_f32,
        };
        e.setPipeline(m.pipe(pk));
        e.setBuffer(x, x_off, 0);
        e.setBuffer(w, 0, 1);
        e.setValue(a, 2);
        e.setBuffer(y, y_off, 3);
        e.dispatchGroups(mtl.Size.of((n + 63) / 64, (rows + 31) / 32, 1), mtl.Size.of(128, 1, 1));
    } else {
        const pk: K = switch (mode) {
            .bf16 => if (rows <= 1) .mv_r1 else if (rows <= 4) .mv_r4 else if (rows <= 8) .mv_r8 else if (rows == 9) .mv_r9 else .mv_r16,
            .relu2 => if (rows <= 1) .mv_relu2_r1 else if (rows <= 4) .mv_relu2_r4 else if (rows <= 8) .mv_relu2_r8 else if (rows == 9) .mv_relu2_r9 else .mv_relu2_r16,
            .f32 => if (rows <= 1) .mv_f32_r1 else if (rows <= 4) .mv_f32_r4 else if (rows <= 8) .mv_f32_r8 else if (rows == 9) .mv_f32_r9 else .mv_f32_r16,
        };
        e.setPipeline(m.pipe(pk));
        e.setBuffer(x, x_off, 0);
        e.setBuffer(w, 0, 1);
        e.setValue(a, 2);
        e.setBuffer(y, y_off, 3);
        e.dispatchGroups(mtl.Size.of((n + 7) / 8, 1, 1), mtl.Size.of(256, 1, 1));
    }
}

fn fillCosSin(m: *const Model, s: *st.Scratch, start: usize, n: usize) void {
    const half: usize = m.config.head_dim / 2;
    const cos_p = s.cos_tab.slice(f32, n * half);
    const sin_p = s.sin_tab.slice(f32, n * half);
    for (0..n) |r| {
        const pos: f64 = @floatFromInt(start + r);
        for (0..half) |j| {
            const ang = pos * m.inv_freq[j];
            cos_p[r * half + j] = @floatCast(@cos(ang));
            sin_p[r * half + j] = @floatCast(@sin(ang));
        }
    }
}

fn dispatchPairGateNorm(
    m: *const Model,
    cb: mtl.CommandBuffer,
    ep: *mtl.ComputeEncoder,
    slot: anytype,
    post_w: mtl.Buffer,
    gates: mtl.Buffer,
    resid: mtl.Buffer,
    next_w: mtl.Buffer,
    next_x: mtl.Buffer,
    n: usize,
    has_next: u32,
    use_bf16_tp: bool,
    want_spin: bool,
) void {
    const c = &m.config;
    const ga = GateArgs{ .rows = @intCast(n), .width = c.hidden, .x = @truncate(slot.x), .has_next = has_next, .eps = c.eps };
    if (want_spin) {
        ep.setPipeline(m.pipe(if (use_bf16_tp) .pair_gate_norm_spin_bf16 else .pair_gate_norm_spin));
        ep.setBuffer(slot.wbuf, slot.sync_off, 0);
        ep.setBuffer(slot.wbuf, slot.flag_off, 1);
        ep.setBuffer(slot.wbuf, slot.send_off, 2);
        ep.setBuffer(slot.wbuf, slot.recv_off, 3);
        ep.setBuffer(post_w, 0, 4);
        ep.setBuffer(gates, 0, 5);
        ep.setBuffer(resid, 0, 6);
        ep.setBuffer(next_w, 0, 7);
        ep.setBuffer(next_x, 0, 8);
        ep.setValue(ga, 9);
        ep.dispatchGroups(mtl.Size.of(n, 1, 1), mtl.Size.of(1024, 1, 1));
        ep.barrier();
    } else {
        ep.end();
        cb.signal(slot.posted, slot.x);
        cb.waitFor(slot.landed, slot.x);
        ep.* = cb.compute(.serial);
        ep.setPipeline(m.pipe(if (use_bf16_tp) .pair_gate_norm_ev_bf16 else .pair_gate_norm_ev));
        ep.setBuffer(slot.wbuf, slot.send_off, 0);
        ep.setBuffer(slot.wbuf, slot.recv_off, 1);
        ep.setBuffer(post_w, 0, 2);
        ep.setBuffer(gates, 0, 3);
        ep.setBuffer(resid, 0, 4);
        ep.setBuffer(next_w, 0, 5);
        ep.setBuffer(next_x, 0, 6);
        ep.setValue(ga, 7);
        ep.dispatchGroups(mtl.Size.of(n, 1, 1), mtl.Size.of(1024, 1, 1));
        ep.barrier();
    }
}

/// ERGO_PROF=1: each stage of a prompt chunk in its own command buffer, timed (ms a chunk, summed over layers).
const Prof = struct {
    on: bool,
    t: [10]f64 = @splat(0),
    last: u64 = 0,
    fn now() u64 {
        var ts: std.c.timespec = undefined;
        _ = std.c.clock_gettime(.MONOTONIC, &ts);
        return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
    }
    fn mark(pr: *Prof, m: *const Model, cb: *mtl.CommandBuffer, e: *mtl.ComputeEncoder, i: usize) void {
        if (!pr.on) return;
        e.end();
        cb.commit();
        cb.wait();
        const t = now();
        pr.t[i] += @as(f64, @floatFromInt(t - pr.last)) / 1e6;
        pr.last = t;
        cb.* = m.queue.commandBuffer();
        e.* = cb.compute(.serial);
    }
};

pub fn run(m: *const Model, s: *st.Scratch, cache: *st.Cache, ids: []const u32, out: Out) !void {
    const c = &m.config;
    const tp = m.tp;
    const n = ids.len;
    if (n == 0 or n > s.rows) return error.ErgoRowsExceeded;
    const start = cache.len;
    if (start + n > cache.capacity) return error.ErgoContextFull;

    const h: usize = c.hidden;
    const hd: usize = c.head_dim;
    const ql: usize = tp.localQ();
    const kvl: usize = tp.localKv();
    const qkv_w: usize = (ql + 2 * kvl) * hd;
    const use_bf16_tp = n > st.window_rows and platform.c.getenv("ERGO_TP_FP32") == null;
    const elem_bytes: usize = if (use_bf16_tp) 2 else 4;

    @memcpy(s.ids.slice(u32, n), ids);
    fillCosSin(m, s, start, n);

    var cb = m.queue.commandBuffer();
    const want_spin = n <= st.window_rows;
    var e = cb.compute(.serial);

    // 1. Embeddings + Layer 0 Pre-Norm
    if (tp.on()) {
        const pair = m.pair orelse return error.ErgoTpNeedsPair;
        const slot = (try pair.gpuBegin(n * h * 4, want_spin)) orelse return error.ErgoTpNeedsGpu;
        if (tp.has_embed) {
            e.setPipeline(m.pipe(.embed_f32));
            e.setBuffer(s.ids, 0, 0);
            e.setBuffer(m.weights.embed.?, 0, 1);
            e.setBuffer(slot.wbuf, slot.send_off, 2);
            e.setValue(EmbedArgs{ .rows = @intCast(n), .width = c.hidden }, 3);
            e.dispatchThreads(mtl.Size.of(h, n, 1), mtl.Size.of(256, 1, 1));
            e.barrier();
        }
        if (want_spin) {
            e.setPipeline(m.pipe(.pair_bcast_embed));
            e.setBuffer(slot.wbuf, slot.sync_off, 0);
            e.setBuffer(slot.wbuf, slot.flag_off, 1);
            e.setBuffer(slot.wbuf, slot.send_off, 2);
            e.setBuffer(slot.wbuf, slot.recv_off, 3);
            e.setBuffer(s.resid, 0, 4);
            e.setBuffer(m.weights.layers[0].attn_norm, 0, 5);
            e.setBuffer(s.x, 0, 6);
            e.setValue(GateArgs{ .rows = @intCast(n), .width = c.hidden, .x = @truncate(slot.x), .has_next = 1, .eps = c.eps }, 7);
            e.dispatchGroups(mtl.Size.of(n, 1, 1), mtl.Size.of(1024, 1, 1));
            e.barrier();
        } else {
            e.end();
            cb.signal(slot.posted, slot.x);
            cb.waitFor(slot.landed, slot.x);
            e = cb.compute(.serial);
            e.setPipeline(m.pipe(.pair_bcast_embed_ev));
            e.setBuffer(slot.wbuf, slot.send_off, 0);
            e.setBuffer(slot.wbuf, slot.recv_off, 1);
            e.setBuffer(s.resid, 0, 2);
            e.setBuffer(m.weights.layers[0].attn_norm, 0, 3);
            e.setBuffer(s.x, 0, 4);
            e.setValue(GateArgs{ .rows = @intCast(n), .width = c.hidden, .x = @truncate(slot.x), .has_next = 1, .eps = c.eps }, 5);
            e.dispatchGroups(mtl.Size.of(n, 1, 1), mtl.Size.of(1024, 1, 1));
            e.barrier();
        }
    } else {
        e.setPipeline(m.pipe(.embed_f32));
        e.setBuffer(s.ids, 0, 0);
        e.setBuffer(m.weights.embed.?, 0, 1);
        e.setBuffer(s.resid, 0, 2);
        e.setValue(EmbedArgs{ .rows = @intCast(n), .width = c.hidden }, 3);
        e.dispatchThreads(mtl.Size.of(h, n, 1), mtl.Size.of(256, 1, 1));
        e.barrier();

        e.setPipeline(m.pipe(.rms_norm_bf16));
        e.setBuffer(s.resid, 0, 0);
        e.setBuffer(m.weights.layers[0].attn_norm, 0, 1);
        e.setBuffer(s.x, 0, 2);
        e.setValue(NormArgs{ .rows = @intCast(n), .width = c.hidden, .eps = c.eps }, 3);
        e.dispatchGroups(mtl.Size.of(n, 1, 1), mtl.Size.of(1024, 1, 1));
        e.barrier();
    }

    var prof = Prof{ .on = (!want_spin or !tp.on()) and platform.c.getenv("ERGO_PROF") != null, .last = Prof.now() };
    prof.mark(m, &cb, &e, 9);
    // 2. Transformer Layers
    const n_layers = m.weights.layers.len;
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    for (m.weights.layers, 0..) |*L, li| {
        const is_global = c.isGlobal(li);
        const lk = &cache.layers[li];

        // 2a. wqkv projection
        dispatchBf16Proj(m, e, s.x, 0, L.wqkv, s.qkv, 0, n, qkv_w, h, .bf16);
        e.barrier();

        prof.mark(m, &cb, &e, 0);
        // 2b. QK-Norm + optional interleaved RoPE + KV Cache write
        const qk_sc: f32 = if (is_global) (if (c.global_attn_scale) |gs| @sqrt(gs) else 1.0) else 1.0;
        e.setPipeline(m.pipe(.qk_rope_cache));
        e.setBuffer(s.qkv, 0, 0);
        e.setBuffer(L.q_norm, 0, 1);
        e.setBuffer(L.k_norm, 0, 2);
        e.setBuffer(s.cos_tab, 0, 3);
        e.setBuffer(s.sin_tab, 0, 4);
        e.setBuffer(s.q, 0, 5);
        e.setBuffer(lk.k, 0, 6);
        e.setBuffer(lk.v, 0, 7);
        e.setValue(QkRopeArgs{
            .rows = @intCast(n),
            .q_heads = @intCast(ql),
            .kv_heads = @intCast(kvl),
            .head_dim = c.head_dim,
            .start = @intCast(start),
            .ring = lk.ring,
            .use_rope = if (is_global) 0 else 1,
            .qkv_stride = @intCast(qkv_w),
            .eps = c.eps,
            .qk_scale = qk_sc,
        }, 8);
        e.dispatchGroups(mtl.Size.of(ql + 2 * kvl, n, 1), mtl.Size.of(32, 1, 1));
        e.barrier();

        prof.mark(m, &cb, &e, 1);
        // 2c. GQA Attention (SWA-512 ring or Global linear)
        const swa_win: u32 = if (is_global) 0 else c.swa_window;
        const max_k: usize = if (is_global) (start + n) else @min(start + n, @as(usize, c.swa_window));
        const splits: usize = if (n <= st.window_rows and max_k >= 2048) @min(st.max_splits, (max_k + 255) / 256) else 1;
        const aa = AttnArgs{
            .rows = @intCast(n),
            .q_heads = @intCast(ql),
            .kv_heads = @intCast(kvl),
            .head_dim = c.head_dim,
            .start = @intCast(start),
            .ring = lk.ring,
            .swa_window = swa_win,
            .splits = @intCast(splits),
            .scale = attn_scale,
        };
        if (n > st.window_rows and is_global and m.new_mm and platform.c.getenv("ERGO_OLD_ATTN") == null) {
            // the full-context layers on tfp::attention_nax (64 query rows x 32 keys a step on the tensor units)
            const kl = start + n;
            var p: [32]i32 = @splat(0);
            const hs: usize = hd;
            const vals = [_]usize{ 1, ql, n, kl, ql / kvl, (n + 63) / 64, (kl + 31) / 32, n / 64, kl / 32, n % 64, kl % 32, start, 0, hs, ql * hs, 0, hs, kvl * hs, 0, hs, kvl * hs, 0, hs, ql * hs };
            for (vals, 0..) |v, i| p[i] = @intCast(v);
            var f: [16]f32 = @splat(0);
            f[0] = attn_scale;
            e.setPipeline(m.attn[@intFromBool(n % 64 == 0)][@intFromBool(kl % 32 == 0)]);
            e.setBuffer(s.q, 0, 0);
            e.setBuffer(lk.k, 0, 1);
            e.setBuffer(lk.v, 0, 2);
            e.setBytes(std.mem.asBytes(&p), 3);
            e.setBytes(std.mem.asBytes(&f), 4);
            e.setBuffer(s.attn_o, 0, 5);
            e.dispatchThreads(mtl.Size.of((n + 63) / 64 * 32, ql * 4, 1), mtl.Size.of(32, 4, 1));
            e.barrier();
        } else if (n <= st.window_rows and is_global and m.new_mm and m.vattn_min > 0 and start + n >= m.vattn_min) {
            // 1-16 rows against a long context: all rows a pass on the tensor units, the keys in parallel splits
            const blocks = (start + n + 31) / 32;
            const vs: usize = @min(st.max_splits, @max(1, (blocks + 7) / 8));
            const per = (blocks + vs - 1) / vs;
            const VaArgs = extern struct { rows: u32, q_heads: u32, kv_heads: u32, start: u32, splits: u32, per: u32, scale: f32, pad: u32 = 0 };
            e.setPipeline(m.vattn);
            e.setBuffer(s.q, 0, 0);
            e.setBuffer(lk.k, 0, 1);
            e.setBuffer(lk.v, 0, 2);
            e.setBuffer(s.po, 0, 3);
            e.setBuffer(s.pm, 0, 4);
            e.setBuffer(s.pl, 0, 5);
            e.setValue(VaArgs{ .rows = @intCast(n), .q_heads = @intCast(ql), .kv_heads = @intCast(kvl), .start = @intCast(start), .splits = @intCast(vs), .per = @intCast(per), .scale = attn_scale }, 6);
            e.dispatchGroups(mtl.Size.of(vs, ql, 1), mtl.Size.of(32, 1, 1));
            e.barrier();
            var am = aa;
            am.splits = @intCast(vs);
            e.setPipeline(m.pipe(.gqa_merge));
            e.setBuffer(s.po, 0, 0);
            e.setBuffer(s.pm, 0, 1);
            e.setBuffer(s.pl, 0, 2);
            e.setBuffer(s.attn_o, 0, 3);
            e.setValue(am, 4);
            e.dispatchGroups(mtl.Size.of(ql, n, 1), mtl.Size.of(32, 1, 1));
            e.barrier();
        } else if (n > st.window_rows and platform.c.getenv("ERGO_NO_FLASH") == null) {
            e.setPipeline(m.pipe(.flash_prefill));
            e.setBuffer(s.q, 0, 0);
            e.setBuffer(lk.k, 0, 1);
            e.setBuffer(lk.v, 0, 2);
            e.setBuffer(s.attn_o, 0, 3);
            e.setValue(aa, 4);
            e.dispatchGroups(mtl.Size.of(kvl, (n + 3) / 4, 1), mtl.Size.of(128, 1, 1));
            e.barrier();
        } else {
            e.setPipeline(m.pipe(.gqa_split));
            e.setBuffer(s.q, 0, 0);
            e.setBuffer(lk.k, 0, 1);
            e.setBuffer(lk.v, 0, 2);
            e.setBuffer(s.po, 0, 3);
            e.setBuffer(s.pm, 0, 4);
            e.setBuffer(s.pl, 0, 5);
            e.setBuffer(s.attn_o, 0, 6);
            e.setValue(aa, 7);
            e.dispatchGroups(mtl.Size.of(ql, n, splits), mtl.Size.of(128, 1, 1));
            e.barrier();
            if (splits > 1) {
                e.setPipeline(m.pipe(.gqa_merge));
                e.setBuffer(s.po, 0, 0);
                e.setBuffer(s.pm, 0, 1);
                e.setBuffer(s.pl, 0, 2);
                e.setBuffer(s.attn_o, 0, 3);
                e.setValue(aa, 4);
                e.dispatchGroups(mtl.Size.of(ql, n, 1), mtl.Size.of(32, 1, 1));
                e.barrier();
            }
        }

        prof.mark(m, &cb, &e, 2);
        // 2d. wo projection + fused all-reduce + post_attn_norm + residual gate + ffn_norm
        if (tp.on()) {
            const pair = m.pair.?;
            const slot = (try pair.gpuBegin(n * h * elem_bytes, want_spin)) orelse return error.ErgoTpNeedsGpu;
            dispatchBf16Proj(m, e, s.attn_o, 0, L.wo, slot.wbuf, slot.send_off, n, h, ql * hd, if (use_bf16_tp) .bf16 else .f32);
            e.barrier();
            dispatchPairGateNorm(m, cb, &e, slot, L.post_attn_norm, L.attn_gates, s.resid, L.ffn_norm, s.x, n, 1, use_bf16_tp, want_spin);
        } else {
            dispatchBf16Proj(m, e, s.attn_o, 0, L.wo, s.branch, 0, n, h, ql * hd, .f32);
            e.barrier();
            e.setPipeline(m.pipe(.local_gate_norm));
            e.setBuffer(s.branch, 0, 0);
            e.setBuffer(L.post_attn_norm, 0, 1);
            e.setBuffer(L.attn_gates, 0, 2);
            e.setBuffer(s.resid, 0, 3);
            e.setBuffer(L.ffn_norm, 0, 4);
            e.setBuffer(s.x, 0, 5);
            e.setValue(GateArgs{ .rows = @intCast(n), .width = c.hidden, .x = 0, .has_next = 1, .eps = c.eps }, 6);
            e.dispatchGroups(mtl.Size.of(n, 1, 1), mtl.Size.of(1024, 1, 1));
            e.barrier();
        }

        prof.mark(m, &cb, &e, 3);
        // 2e. FFN (Dense on L0, Sparse MXFP4 MoE + Shared on L1..L63)
        const next_norm: ?mtl.Buffer = if (li + 1 < n_layers) m.weights.layers[li + 1].attn_norm else (if (out.head and m.weights.head != null) m.weights.norm else null);
        const has_next: u32 = if (next_norm != null) 1 else 0;
        const next_w_buf: mtl.Buffer = next_norm orelse L.post_ffn_norm;

        switch (L.ffn) {
            .dense => |d| {
                const dl: usize = tp.localDense();
                dispatchBf16Proj(m, e, s.x, 0, d.up, s.dense_act, 0, n, dl, h, .relu2);
                e.barrier();
                if (tp.on()) {
                    const pair = m.pair.?;
                    const slot = (try pair.gpuBegin(n * h * elem_bytes, want_spin)) orelse return error.ErgoTpNeedsGpu;
                    dispatchBf16Proj(m, e, s.dense_act, 0, d.down, slot.wbuf, slot.send_off, n, h, dl, if (use_bf16_tp) .bf16 else .f32);
                    e.barrier();
                    dispatchPairGateNorm(m, cb, &e, slot, L.post_ffn_norm, L.ffn_gates, s.resid, next_w_buf, s.x, n, has_next, use_bf16_tp, want_spin);
                } else {
                    dispatchBf16Proj(m, e, s.dense_act, 0, d.down, s.branch, 0, n, h, dl, .f32);
                    e.barrier();
                    e.setPipeline(m.pipe(.local_gate_norm));
                    e.setBuffer(s.branch, 0, 0);
                    e.setBuffer(L.post_ffn_norm, 0, 1);
                    e.setBuffer(L.ffn_gates, 0, 2);
                    e.setBuffer(s.resid, 0, 3);
                    e.setBuffer(next_w_buf, 0, 4);
                    e.setBuffer(s.x, 0, 5);
                    e.setValue(GateArgs{ .rows = @intCast(n), .width = c.hidden, .x = 0, .has_next = has_next, .eps = c.eps }, 6);
                    e.dispatchGroups(mtl.Size.of(n, 1, 1), mtl.Size.of(1024, 1, 1));
                    e.barrier();
                }
            },
            .moe => |moe| {
                // Router logits (FP32) + sigmoid_topk
                dispatchBf16Proj(m, e, s.x, 0, moe.router, s.router_out, 0, n, c.experts, h, .f32);
                e.barrier();
                e.setPipeline(m.pipe(.route_sigmoid));
                e.setBuffer(s.router_out, 0, 0);
                e.setBuffer(moe.router_bias, 0, 1);
                e.setBuffer(s.tids, 0, 2);
                e.setBuffer(s.tw, 0, 3);
                e.setValue(RouteArgs{ .rows = @intCast(n), .experts = c.experts, .topk = c.topk, .scale = c.routed_scale }, 4);
                e.dispatchGroups(mtl.Size.of(n, 1, 1), mtl.Size.of(256, 1, 1));
                e.barrier();

                // Route plan for local experts [e0, e1)
                const total_pairs = n * c.topk;
                e.setPipeline(m.pipe(.route_plan));
                e.setBuffer(s.tids, 0, 0);
                e.setBuffer(s.slots, 0, 1);
                e.setBuffer(s.nslots, 0, 2);
                e.setBuffer(s.pairs, 0, 3);
                e.setBuffer(s.where, 0, 4);
                e.setValue(PlanArgs{ .pairs = @intCast(total_pairs), .experts = c.experts, .first = tp.e0, .last = tp.e1 }, 5);
                e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
                e.barrier();

                prof.mark(m, &cb, &e, 4);
                // Routed MXFP4 up + ReLU^2 (n > 16: hardware MMA 32x64; n == 1: r1; n <= 4: r4; n <= 16: r8)
                const max_slots = @min(@as(usize, tp.localExperts()), total_pairs);
                const use_xp_mma = n > 192 and platform.c.getenv("ERGO_NO_MXFP4_MMA") == null;
                if (use_xp_mma) {
                    e.setPipeline(if (m.new_mm) m.xp_up else m.pipe(.mxfp4_up_mma));
                    e.setBuffer(s.x, 0, 0);
                    e.setBuffer(moe.up_p, 0, 1);
                    e.setBuffer(moe.up_s, 0, 2);
                    e.setBuffer(s.slots, 0, 3);
                    e.setBuffer(s.nslots, 0, 4);
                    e.setBuffer(s.pairs, 0, 5);
                    e.setBuffer(s.xp_act, 0, 6);
                    e.setValue(XpArgs{ .K = c.hidden, .N = c.moe_inter, .topk = c.topk, .first = tp.e0 }, 7);
                    e.dispatchGroups(mtl.Size.of((c.moe_inter + 63) / 64, max_slots, 1), if (m.new_mm) mtl.Size.of(32, 4, 1) else mtl.Size.of(128, 1, 1));
                    e.barrier();

                    e.setPipeline(if (m.new_mm) m.xp_down else m.pipe(.mxfp4_down_mma));
                    e.setBuffer(s.xp_act, 0, 0);
                    e.setBuffer(moe.down_p, 0, 1);
                    e.setBuffer(moe.down_s, 0, 2);
                    e.setBuffer(s.slots, 0, 3);
                    e.setBuffer(s.nslots, 0, 4);
                    e.setBuffer(s.pairs, 0, 5);
                    e.setBuffer(s.xp_out, 0, 6);
                    e.setValue(XpArgs{ .K = c.moe_inter, .N = c.hidden, .topk = c.topk, .first = tp.e0 }, 7);
                    e.dispatchGroups(mtl.Size.of((c.hidden + 63) / 64, max_slots, 1), if (m.new_mm) mtl.Size.of(32, 4, 1) else mtl.Size.of(128, 1, 1));
                    e.barrier();
                } else {
                    const up_k: K = if (n == 1) .mxfp4_up_r1 else if (n <= 4) .mxfp4_up_r4 else .mxfp4_up_r8;
                    const dn_k: K = if (n == 1) .mxfp4_down_r1 else if (n <= 4) .mxfp4_down_r4 else .mxfp4_down_r8;
                    e.setPipeline(m.pipe(up_k));
                    e.setBuffer(s.x, 0, 0);
                    e.setBuffer(moe.up_p, 0, 1);
                    e.setBuffer(moe.up_s, 0, 2);
                    e.setBuffer(s.slots, 0, 3);
                    e.setBuffer(s.nslots, 0, 4);
                    e.setBuffer(s.pairs, 0, 5);
                    e.setBuffer(s.xp_act, 0, 6);
                    e.setValue(XpArgs{ .K = c.hidden, .N = c.moe_inter, .topk = c.topk, .first = tp.e0 }, 7);
                    e.dispatchGroups(mtl.Size.of((c.moe_inter + 31) / 32, max_slots, 1), mtl.Size.of(256, 1, 1));
                    e.barrier();

                    e.setPipeline(m.pipe(dn_k));
                    e.setBuffer(s.xp_act, 0, 0);
                    e.setBuffer(moe.down_p, 0, 1);
                    e.setBuffer(moe.down_s, 0, 2);
                    e.setBuffer(s.slots, 0, 3);
                    e.setBuffer(s.nslots, 0, 4);
                    e.setBuffer(s.pairs, 0, 5);
                    e.setBuffer(s.xp_out, 0, 6);
                    e.setValue(XpArgs{ .K = c.moe_inter, .N = c.hidden, .topk = c.topk, .first = tp.e0 }, 7);
                    e.dispatchGroups(mtl.Size.of((c.hidden + 31) / 32, max_slots, 1), mtl.Size.of(256, 1, 1));
                    e.barrier();
                }

                prof.mark(m, &cb, &e, 5);
                // Per-expert output RMSNorm
                e.setPipeline(m.pipe(.expert_rms));
                e.setBuffer(s.xp_out, 0, 0);
                e.setBuffer(s.slots, 0, 1);
                e.setBuffer(s.nslots, 0, 2);
                e.setBuffer(s.pairs, 0, 3);
                e.setBuffer(s.tids, 0, 4);
                e.setBuffer(moe.exp_norm, 0, 5);
                e.setValue(ExpNormArgs{ .width = c.hidden, .topk = c.topk, .first = tp.e0, .has_shared = if (moe.shared != null) 1 else 0, .eps = c.eps }, 6);
                e.dispatchGroups(mtl.Size.of(total_pairs, 1, 1), mtl.Size.of(1024, 1, 1));
                e.barrier();

                prof.mark(m, &cb, &e, 6);
                // Shared BF16 expert (only on shared_rank, e.g., Mac B!)
                if (moe.shared) |sh| {
                    dispatchBf16Proj(m, e, s.x, 0, sh.up, s.dense_act, 0, n, c.shared_inter, h, .relu2);
                    e.barrier();
                    dispatchBf16Proj(m, e, s.dense_act, 0, sh.down, s.shared_out, 0, n, h, c.shared_inter, .bf16);
                    e.barrier();
                    e.setPipeline(m.pipe(.shared_rms));
                    e.setBuffer(s.shared_out, 0, 0);
                    e.setBuffer(sh.norm, 0, 1);
                    e.setValue(NormArgs{ .rows = @intCast(n), .width = c.hidden, .eps = c.eps }, 2);
                    e.dispatchGroups(mtl.Size.of(n, 1, 1), mtl.Size.of(1024, 1, 1));
                    e.barrier();
                }

                prof.mark(m, &cb, &e, 7);
                // Weighted combine + fused all-reduce + post_ffn_norm + residual gate + next pre-norm
                const ca = CombineArgs{ .rows = @intCast(n), .width = c.hidden, .topk = c.topk, .has_shared = if (moe.shared != null) 1 else 0 };
                if (tp.on()) {
                    const pair = m.pair.?;
                    const slot = (try pair.gpuBegin(n * h * elem_bytes, want_spin)) orelse return error.ErgoTpNeedsGpu;
                    e.setPipeline(m.pipe(if (use_bf16_tp) .moe_partial_bf16 else .moe_partial_f32));
                    e.setBuffer(slot.wbuf, slot.send_off, 0);
                    e.setBuffer(s.xp_out, 0, 1);
                    e.setBuffer(s.where, 0, 2);
                    e.setBuffer(s.tw, 0, 3);
                    e.setBuffer(s.shared_out, 0, 4);
                    e.setValue(ca, 5);
                    e.dispatchThreads(mtl.Size.of(h, n, 1), mtl.Size.of(256, 1, 1));
                    e.barrier();

                    dispatchPairGateNorm(m, cb, &e, slot, L.post_ffn_norm, L.ffn_gates, s.resid, next_w_buf, s.x, n, has_next, use_bf16_tp, want_spin);
                } else {
                    e.setPipeline(m.pipe(.moe_partial_f32));
                    e.setBuffer(s.branch, 0, 0);
                    e.setBuffer(s.xp_out, 0, 1);
                    e.setBuffer(s.where, 0, 2);
                    e.setBuffer(s.tw, 0, 3);
                    e.setBuffer(s.shared_out, 0, 4);
                    e.setValue(ca, 5);
                    e.dispatchThreads(mtl.Size.of(h, n, 1), mtl.Size.of(256, 1, 1));
                    e.barrier();

                    e.setPipeline(m.pipe(.local_gate_norm));
                    e.setBuffer(s.branch, 0, 0);
                    e.setBuffer(L.post_ffn_norm, 0, 1);
                    e.setBuffer(L.ffn_gates, 0, 2);
                    e.setBuffer(s.resid, 0, 3);
                    e.setBuffer(next_w_buf, 0, 4);
                    e.setBuffer(s.x, 0, 5);
                    e.setValue(GateArgs{ .rows = @intCast(n), .width = c.hidden, .x = 0, .has_next = has_next, .eps = c.eps }, 6);
                    e.dispatchGroups(mtl.Size.of(n, 1, 1), mtl.Size.of(1024, 1, 1));
                    e.barrier();
                }
            },
        }
        prof.mark(m, &cb, &e, 8);
        // Capture target tap for Ergo-dspark (target_layer_ids = [1, 16, 31, 46, 61]; tap_shift=0 -> 1,16,31,46,61; tap_shift=1 -> 0,15,30,45,60)
        if (out.capture_taps and tp.rank == 0) {
            const li_adj = li + out.tap_shift;
            const tap_slot: ?u32 = switch (li_adj) {
                1 => 0,
                16 => 1,
                31 => 2,
                46 => 3,
                61 => 4,
                else => null,
            };
            if (tap_slot) |ts| {
                const TapArgs = extern struct { rows: u32, width: u32, slot: u32, ntaps: u32 };
                e.setPipeline(m.tap_pipe);
                e.setBuffer(s.resid, 0, 0);
                e.setBuffer(s.taps, 0, 1);
                e.setValue(TapArgs{ .rows = @intCast(n), .width = c.hidden, .slot = ts, .ntaps = 5 }, 2);
                e.dispatchThreads(mtl.Size.of(h, n, 1), mtl.Size.of(256, 1, 1));
                e.barrier();
            }
        }
        // For prefill (n > 16, SharedEvent), flush CB every 16 layers so cold 397+193 GiB page-table wiring never hits macOS 10s CB watchdog!
        if (!want_spin and (li < 4 or (li + 1) % 8 == 0) and li + 1 < n_layers) {
            e.end();
            cb.commit();
            cb.wait();
            if (cb.failure()) |msg| {
                std.log.err("ergo forward GPU failed at layer {d}: {s}", .{ li, msg });
                return error.GpuFailed;
            }
            cb = m.queue.commandBuffer();
            e = cb.compute(.serial);
        }
    }

    if (prof.on) std.debug.print("ergo prof rank {d} rows {d} ms: qkv {d:.2} qk_rope {d:.2} attn {d:.2} wo+x {d:.2} route {d:.2} experts {d:.2} xp_norm {d:.2} shared {d:.2} combine+x {d:.2} embed {d:.2}\n", .{ tp.rank, n, prof.t[0], prof.t[1], prof.t[2], prof.t[3], prof.t[4], prof.t[5], prof.t[6], prof.t[7], prof.t[8], prof.t[9] });
    // 3. Final LM Head (Rank 0 only; s.x already holds final RMSNorm(resid) in BF16!)
    if (out.head) if (m.weights.head) |head_w| {
        const lrows = if (out.all_logits and n <= s.logits_rows) n else 1;
        const x_off = if (lrows == 1) (n - 1) * h * 2 else 0;
        dispatchBf16Proj(m, e, s.x, x_off, head_w, s.logits, 0, lrows, c.vocab, h, .f32);
        e.barrier();
        e.setPipeline(m.pipe(.argmax_f32));
        e.setBuffer(s.logits, 0, 0);
        e.setBuffer(s.argmax, 0, 1);
        e.setValue(extern struct { rows: u32, vocab: u32 }{ .rows = @intCast(lrows), .vocab = c.vocab }, 2);
        e.dispatchGroups(mtl.Size.of(lrows, 1, 1), mtl.Size.of(1024, 1, 1));
        e.barrier();
    };

    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("ergo forward GPU failed: {s}", .{msg});
        return error.GpuFailed;
    }
}

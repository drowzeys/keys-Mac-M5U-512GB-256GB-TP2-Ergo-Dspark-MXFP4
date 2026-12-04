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
const AttnArgs = extern struct { rows: u32, q_heads: u32, kv_heads: u32, head_dim: u32, start: u32, ring: u32, swa_window: u32, splits: u32, scale: f32, non_causal: u32 = 0, tree_b: u32 = 0, tree_bstart: u32 = 0 };
const KvCopyArgs = extern struct { start: u32, dst_off: u32, src_off: u32, count: u32, ring: u32, stride: u32 };
const RouteArgs = extern struct { rows: u32, experts: u32, topk: u32, min_k: u32, scale: f32, tau: f32, cum_p: f32, max_k: u32 };
pub const RoutePrune = struct { min_k: u32 = 8, max_k: u32 = 8, tau: f32 = 0.0, cum_p: f32 = 1.0 };
const PlanArgs = extern struct { pairs: u32, experts: u32, first: u32, last: u32 };
const XpArgs = extern struct { K: u32, N: u32, topk: u32, first: u32 };
const ExpNormArgs = extern struct { width: u32, topk: u32, first: u32, has_shared: u32, eps: f32, pad0: f32 = 0, pad1: f32 = 0, pad2: f32 = 0 };
const CombineArgs = extern struct { rows: u32, width: u32, topk: u32, has_shared: u32 };
const GateArgs = extern struct { rows: u32, width: u32, x: u32, has_next: u32, eps: f32, pad0: f32 = 0, pad1: f32 = 0, pad2: f32 = 0 };
const Q8PackArgs = extern struct { rows: u32, width: u32, row_bytes: u32, pad: u32 = 0 };

pub const BatchMeta = struct {
    slots: []const u32,
    pos: []const u32,
};

pub const Out = struct {
    head: bool = true,
    all_logits: bool = false,
    capture_taps: bool = false,
    tap_shift: u32 = 0,
    tree_b: u32 = 0,
    tree_bstart: u32 = 0,
    batch: ?BatchMeta = null,
    prune: RoutePrune = .{},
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


fn dispatchProjMaybeQ8(m: *const Model, e: mtl.ComputeEncoder, x: mtl.Buffer, x_off: usize, w: mtl.Buffer, s_off: usize, is_q4: bool, y: mtl.Buffer, y_off: usize, rows: usize, n: usize, k: usize, mode: enum { bf16, relu2, f32 }) void {
    if (s_off > 0) {
        const qa = extern struct { rows: u32, n: u32, k: u32, pad: u32 }{ .rows = @intCast(rows), .n = @intCast(n), .k = @intCast(k), .pad = 0 };
        if (is_q4) {
            const q4_nax_min: usize = if (platform.c.getenv("ERGO_Q4_NAX_MIN")) |v| (std.fmt.parseInt(usize, std.mem.span(v), 10) catch 17) else 17;
            if (rows >= q4_nax_min and m.new_mm and platform.c.getenv("ERGO_NO_Q4_NAX") == null) {
                if (rows <= 16) {
                    const p = switch (mode) { .bf16 => m.q4_nax_r16_bf16, .relu2 => m.q4_nax_r16_relu2, .f32 => m.q4_nax_r16_f32 };
                    e.setPipeline(p);
                    e.setBuffer(x, x_off, 0);
                    e.setBuffer(w, 0, 1);
                    e.setBuffer(w, s_off, 2);
                    e.setBuffer(y, y_off, 3);
                    e.setValue(qa, 4);
                    e.dispatchGroups(mtl.Size.of((n + 127) / 128, 1, 1), mtl.Size.of(128, 1, 1));
                } else {
                    const p = switch (mode) { .bf16 => m.q4_nax_bf16, .relu2 => m.q4_nax_relu2, .f32 => m.q4_nax_f32 };
                    e.setPipeline(p);
                    e.setBuffer(x, x_off, 0);
                    e.setBuffer(w, 0, 1);
                    e.setBuffer(w, s_off, 2);
                    e.setBuffer(y, y_off, 3);
                    e.setValue(qa, 4);
                    e.dispatchGroups(mtl.Size.of((n + 63) / 64, (rows + 63) / 64, 1), mtl.Size.of(128, 1, 1));
                }
            } else if (rows > 16) {
                const pk: K = switch (mode) { .bf16 => .q4_mma_bf16, .relu2 => .q4_mma_relu2, .f32 => .q4_mma_f32 };
                e.setPipeline(m.pipe(pk));
                e.setBuffer(x, x_off, 0);
                e.setBuffer(w, 0, 1);
                e.setBuffer(w, s_off, 2);
                e.setBuffer(y, y_off, 3);
                e.setValue(qa, 4);
                e.dispatchGroups(mtl.Size.of((n + 63) / 64, (rows + 31) / 32, 1), mtl.Size.of(128, 1, 1));
            } else {
                const pk: K = if (rows > 9)
                    switch (mode) { .bf16 => .q4_mv_bf16, .relu2 => .q4_mv_relu2, .f32 => .q4_mv_f32 }
                else switch (mode) {
                    .bf16 => if (rows == 1) .q4_mv_bf16_r1 else if (rows == 2) .q4_mv_bf16_r2 else if (rows == 3) .q4_mv_bf16_r3 else if (rows == 4) .q4_mv_bf16_r4 else .q4_mv_bf16_r9,
                    .relu2 => if (rows == 1) .q4_mv_relu2_r1 else if (rows == 2) .q4_mv_relu2_r2 else if (rows == 3) .q4_mv_relu2_r3 else if (rows == 4) .q4_mv_relu2_r4 else .q4_mv_relu2_r9,
                    .f32 => if (rows == 1) .q4_mv_f32_r1 else if (rows == 2) .q4_mv_f32_r2 else if (rows == 3) .q4_mv_f32_r3 else if (rows == 4) .q4_mv_f32_r4 else .q4_mv_f32_r9,
                };
                e.setPipeline(m.pipe(pk));
                e.setBuffer(x, x_off, 0);
                e.setBuffer(w, 0, 1);
                e.setBuffer(w, s_off, 2);
                e.setBuffer(y, y_off, 3);
                e.setValue(qa, 4);
                const q4_sg: usize = if (platform.c.getenv("ERGO_Q4_SG")) |v| @min(@as(usize, 8), @max(@as(usize, 1), std.fmt.parseInt(usize, std.mem.span(v), 10) catch 4)) else 4;
                const rows_per_tg = q4_sg * 2;
                e.dispatchGroups(mtl.Size.of((n + rows_per_tg - 1) / rows_per_tg, 1, 1), mtl.Size.of(q4_sg * 32, 1, 1));
            }
            return;
        }
        const q8_nax_min: usize = if (platform.c.getenv("ERGO_Q8_NAX_MIN")) |v| (std.fmt.parseInt(usize, std.mem.span(v), 10) catch 17) else 17;
        if (rows >= q8_nax_min and m.new_mm and platform.c.getenv("ERGO_NO_Q8_NAX") == null) {
            const p = switch (mode) { .bf16 => m.q8_nax_bf16, .relu2 => m.q8_nax_relu2, .f32 => m.q8_nax_f32 };
            e.setPipeline(p);
            e.setBuffer(x, x_off, 0);
            e.setBuffer(w, 0, 1);
            e.setBuffer(w, s_off, 2);
            e.setBuffer(y, y_off, 3);
            e.setValue(qa, 4);
            e.dispatchGroups(mtl.Size.of((n + 63) / 64, (rows + 63) / 64, 1), mtl.Size.of(128, 1, 1));
        } else if (rows > 16) {
            const pk: K = switch (mode) { .bf16 => .q8_mma_bf16, .relu2 => .q8_mma_relu2, .f32 => .q8_mma_f32 };
            e.setPipeline(m.pipe(pk));
            e.setBuffer(x, x_off, 0);
            e.setBuffer(w, 0, 1);
            e.setBuffer(w, s_off, 2);
            e.setBuffer(y, y_off, 3);
            e.setValue(qa, 4);
            e.dispatchGroups(mtl.Size.of((n + 63) / 64, (rows + 31) / 32, 1), mtl.Size.of(128, 1, 1));
        } else {
            const use_old_q8 = platform.c.getenv("ERGO_OLD_Q8_MV") != null;
            const use_fast_q8 = (!use_old_q8) and (rows <= 9);
            const pk: K = if (!use_fast_q8)
                switch (mode) { .bf16 => .q8_mv_bf16, .relu2 => .q8_mv_relu2, .f32 => .q8_mv_f32 }
            else switch (mode) {
                .bf16 => if (rows == 1) .q8_mv_bf16_r1 else if (rows == 2) .q8_mv_bf16_r2 else if (rows == 3) .q8_mv_bf16_r3 else if (rows == 4) .q8_mv_bf16_r4 else .q8_mv_bf16_r9,
                .relu2 => if (rows == 1) .q8_mv_relu2_r1 else if (rows == 2) .q8_mv_relu2_r2 else if (rows == 3) .q8_mv_relu2_r3 else if (rows == 4) .q8_mv_relu2_r4 else .q8_mv_relu2_r9,
                .f32 => if (rows == 1) .q8_mv_f32_r1 else if (rows == 2) .q8_mv_f32_r2 else if (rows == 3) .q8_mv_f32_r3 else if (rows == 4) .q8_mv_f32_r4 else .q8_mv_f32_r9,
            };
            e.setPipeline(m.pipe(pk));
            e.setBuffer(x, x_off, 0);
            e.setBuffer(w, 0, 1);
            e.setBuffer(w, s_off, 2);
            e.setBuffer(y, y_off, 3);
            e.setValue(qa, 4);
            if (use_fast_q8) {
                const q8_sg: usize = if (platform.c.getenv("ERGO_Q8_SG")) |v| @min(@as(usize, 8), @max(@as(usize, 1), std.fmt.parseInt(usize, std.mem.span(v), 10) catch 4)) else 4;
                e.dispatchGroups(mtl.Size.of((n + q8_sg - 1) / q8_sg, 1, 1), mtl.Size.of(q8_sg * 32, 1, 1));
            } else {
                e.dispatchGroups(mtl.Size.of((n + 31) / 32, 1, 1), mtl.Size.of(256, 1, 1));
            }
        }
    } else {
        dispatchBf16Proj(m, e, x, x_off, w, y, y_off, rows, n, k, switch (mode) { .bf16 => .bf16, .relu2 => .relu2, .f32 => .f32 });
    }
}

fn fillCosSin(m: *const Model, s: *st.Scratch, start: usize, n: usize, tree_b: u32, tree_bstart: u32, batch: ?BatchMeta) void {
    const half: usize = m.config.head_dim / 2;
    const cos_p = s.cos_tab.slice(f32, n * half);
    const sin_p = s.sin_tab.slice(f32, n * half);
    for (0..n) |r| {
        const log_p: usize = if (batch) |bm| @as(usize, bm.pos[r]) else if (tree_bstart > 0 and r >= tree_bstart) (start + tree_b + 1 + (r - tree_bstart)) else (start + r);
        const pos: f64 = @floatFromInt(log_p);
        for (0..half) |j| {
            const ang = pos * m.inv_freq[j];
            cos_p[r * half + j] = @floatCast(@cos(ang));
            sin_p[r * half + j] = @floatCast(@sin(ang));
        }
    }
}

fn dispatchPairGateNorm(
    m: *const Model,
    cb: *mtl.CommandBuffer,
    ep: *mtl.ComputeEncoder,
    slot: anytype,
    post_w: mtl.Buffer,
    gates: mtl.Buffer,
    resid: mtl.Buffer,
    next_w: mtl.Buffer,
    next_x: mtl.Buffer,
    row_off: usize,
    n: usize,
    has_next: u32,
    tp_mode: u8,
    want_spin: bool,
) void {
    const c = &m.config;
    const ga = GateArgs{ .rows = @intCast(n), .width = c.hidden, .x = @truncate(slot.x), .has_next = has_next, .eps = c.eps };
    if (want_spin) {
        ep.setPipeline(m.pipe(if (tp_mode == 1) .pair_gate_norm_spin_bf16 else .pair_gate_norm_spin));
        ep.setBuffer(slot.wbuf, slot.sync_off, 0);
        ep.setBuffer(slot.wbuf, slot.flag_off, 1);
        ep.setBuffer(slot.wbuf, slot.send_off, 2);
        ep.setBuffer(slot.wbuf, slot.recv_off, 3);
        ep.setBuffer(post_w, 0, 4);
        ep.setBuffer(gates, 0, 5);
        ep.setBuffer(resid, row_off * @as(usize, c.hidden) * 4, 6);
        ep.setBuffer(next_w, 0, 7);
        ep.setBuffer(next_x, row_off * @as(usize, c.hidden) * 2, 8);
        ep.setValue(ga, 9);
        ep.dispatchGroups(mtl.Size.of(n, 1, 1), mtl.Size.of(1024, 1, 1));
        ep.barrier();
    } else {
        ep.end();
        cb.signal(slot.posted, slot.x);
        cb.waitFor(slot.landed, slot.x);
        ep.* = cb.compute(.serial);
        ep.setPipeline(m.pipe(if (tp_mode == 2) .pair_gate_norm_ev_q8 else if (tp_mode == 1) .pair_gate_norm_ev_bf16 else .pair_gate_norm_ev));
        ep.setBuffer(slot.wbuf, slot.send_off, 0);
        ep.setBuffer(slot.wbuf, slot.recv_off, 1);
        ep.setBuffer(post_w, 0, 2);
        ep.setBuffer(gates, 0, 3);
        ep.setBuffer(resid, row_off * @as(usize, c.hidden) * 4, 4);
        ep.setBuffer(next_w, 0, 5);
        ep.setBuffer(next_x, row_off * @as(usize, c.hidden) * 2, 6);
        ep.setValue(ga, 7);
        ep.dispatchGroups(mtl.Size.of(n, 1, 1), mtl.Size.of(1024, 1, 1));
        if (n > 1024) {
            ep.end();
            cb.commit();
            cb.wait();
            cb.* = m.queue.commandBuffer();
            ep.* = cb.compute(.serial);
        } else {
            ep.barrier();
        }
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
    var max_batch_pos: usize = start + n;
    if (out.batch) |bm| {
        if (bm.slots.len != n or bm.pos.len != n) return error.ErgoRowsExceeded;
        max_batch_pos = 0;
        for (0..n) |ri| {
            if (bm.slots[ri] >= cache.max_slots or bm.pos[ri] >= cache.capacity) return error.ErgoContextFull;
            if (bm.pos[ri] + 1 > max_batch_pos) max_batch_pos = bm.pos[ri] + 1;
        }
        @memcpy(s.row_slot.slice(u32, n), bm.slots);
        @memcpy(s.row_pos.slice(u32, n), bm.pos);
    } else if (start + n > cache.capacity) return error.ErgoContextFull;

    const h: usize = c.hidden;
    const hd: usize = c.head_dim;
    const ql: usize = tp.localQ();
    const kvl: usize = tp.localKv();
    const qkv_w: usize = (ql + 2 * kvl) * hd;
    const tp_mode: u8 = if (n <= st.window_rows or platform.c.getenv("ERGO_TP_FP32") != null) 0 else if (platform.c.getenv("ERGO_TP_BF16") != null) 1 else 2;
    const q8_row_bytes: usize = h + (h >> 5) * 2;
    const row_rd_bytes: usize = if (tp_mode == 2) q8_row_bytes else if (tp_mode == 1) (h * 2) else (h * 4);
    const rd_step_pre: usize = if (tp_mode == 2) 2048 else 1024;

    @memcpy(s.ids.slice(u32, n), ids);
    fillCosSin(m, s, start, n, out.tree_b, out.tree_bstart, out.batch);

    var cb = m.queue.commandBuffer();
    const want_spin = n <= st.window_rows;
    var e = cb.compute(.serial);

    // 1. Embeddings + Layer 0 Pre-Norm (sub-sliced to <= max_emb_rows so RDMA slot only needs BF16 size for chunk > 1024)
    if (tp.on()) {
        const pair = m.pair orelse return error.ErgoTpNeedsPair;
        const max_emb_rows: usize = 1024;
        var eoff: usize = 0;
        while (eoff < n) {
            const en = @min(n - eoff, max_emb_rows);
            const slot = (try pair.gpuBegin(en * h * 4, want_spin)) orelse return error.ErgoTpNeedsGpu;
            if (tp.has_embed) {
                e.setPipeline(m.pipe(.embed_f32));
                e.setBuffer(s.ids, eoff * 4, 0);
                e.setBuffer(m.weights.embed.?, 0, 1);
                e.setBuffer(slot.wbuf, slot.send_off, 2);
                e.setValue(EmbedArgs{ .rows = @intCast(en), .width = c.hidden }, 3);
                e.dispatchThreads(mtl.Size.of(h, en, 1), mtl.Size.of(256, 1, 1));
                e.barrier();
            }
            if (want_spin) {
                e.setPipeline(m.pipe(.pair_bcast_embed));
                e.setBuffer(slot.wbuf, slot.sync_off, 0);
                e.setBuffer(slot.wbuf, slot.flag_off, 1);
                e.setBuffer(slot.wbuf, slot.send_off, 2);
                e.setBuffer(slot.wbuf, slot.recv_off, 3);
                e.setBuffer(s.resid, eoff * h * 4, 4);
                e.setBuffer(m.weights.layers[0].attn_norm, 0, 5);
                e.setBuffer(s.x, eoff * h * 2, 6);
                e.setValue(GateArgs{ .rows = @intCast(en), .width = c.hidden, .x = @truncate(slot.x), .has_next = 1, .eps = c.eps }, 7);
                e.dispatchGroups(mtl.Size.of(en, 1, 1), mtl.Size.of(1024, 1, 1));
                e.barrier();
            } else {
                e.end();
                cb.signal(slot.posted, slot.x);
                cb.waitFor(slot.landed, slot.x);
                e = cb.compute(.serial);
                e.setPipeline(m.pipe(.pair_bcast_embed_ev));
                e.setBuffer(slot.wbuf, slot.send_off, 0);
                e.setBuffer(slot.wbuf, slot.recv_off, 1);
                e.setBuffer(s.resid, eoff * h * 4, 2);
                e.setBuffer(m.weights.layers[0].attn_norm, 0, 3);
                e.setBuffer(s.x, eoff * h * 2, 4);
                e.setValue(GateArgs{ .rows = @intCast(en), .width = c.hidden, .x = @truncate(slot.x), .has_next = 1, .eps = c.eps }, 5);
                e.dispatchGroups(mtl.Size.of(en, 1, 1), mtl.Size.of(1024, 1, 1));
                e.end();
                cb.commit();
                cb.wait();
                cb = m.queue.commandBuffer();
                e = cb.compute(.serial);
            }
            eoff += en;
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
        dispatchProjMaybeQ8(m, e, s.x, 0, L.wqkv, L.wqkv_s_off, L.wqkv_q4, s.qkv, 0, n, qkv_w, h, .bf16);
        e.barrier();

        prof.mark(m, &cb, &e, 0);
        // 2b. QK-Norm + optional interleaved RoPE + KV Cache write
        const qk_sc: f32 = if (is_global) (if (c.global_attn_scale) |gs| @sqrt(gs) else 1.0) else 1.0;
        e.setPipeline(m.pipe(if (out.batch != null) .qk_rope_batch else .qk_rope_cache));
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
        if (out.batch != null) {
            e.setBuffer(s.row_slot, 0, 9);
            e.setBuffer(s.row_pos, 0, 10);
        }
        e.dispatchGroups(mtl.Size.of(ql + 2 * kvl, n, 1), mtl.Size.of(32, 1, 1));
        e.barrier();

        prof.mark(m, &cb, &e, 1);
        // 2c. GQA Attention (SWA-512 ring or Global linear, or ragged multi-stream batch!)
        const swa_win: u32 = if (is_global) 0 else c.swa_window;
        const max_k: usize = if (is_global) max_batch_pos else @min(max_batch_pos, @as(usize, c.swa_window));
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
            .tree_b = out.tree_b,
            .tree_bstart = out.tree_bstart,
        };
        if (out.batch != null) {
            e.setPipeline(m.pipe(.gqa_batch));
            e.setBuffer(s.q, 0, 0);
            e.setBuffer(lk.k, 0, 1);
            e.setBuffer(lk.v, 0, 2);
            e.setBuffer(s.po, 0, 3);
            e.setBuffer(s.pm, 0, 4);
            e.setBuffer(s.pl, 0, 5);
            e.setBuffer(s.attn_o, 0, 6);
            e.setValue(aa, 7);
            e.setBuffer(s.row_slot, 0, 8);
            e.setBuffer(s.row_pos, 0, 9);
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
        } else if (n > st.window_rows and is_global and m.new_mm and platform.c.getenv("ERGO_OLD_ATTN") == null) {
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
            e.setValue(VaArgs{ .rows = @intCast(n), .q_heads = @intCast(ql), .kv_heads = @intCast(kvl), .start = @intCast(start), .splits = @intCast(vs), .per = @intCast(per), .scale = attn_scale, .pad = (out.tree_bstart << 16) | (out.tree_b & 0xFFFF) }, 6);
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
        // 2d. wo projection + fused all-reduce + post_attn_norm + residual gate + ffn_norm (16 MiB / 1024-row RDMA slices for 28 GB/s 4xTB5!)
        if (tp.on()) {
            if (!want_spin and n > 1024) { e.end(); cb.commit(); cb.wait(); cb = m.queue.commandBuffer(); e = cb.compute(.serial); }
            const pair = m.pair.?;
            const rd_step: usize = if (want_spin) n else rd_step_pre;
            var roff: usize = 0;
            while (roff < n) {
                const rn = @min(n - roff, rd_step);
                const slot = (try pair.gpuBegin(rn * row_rd_bytes, want_spin)) orelse return error.ErgoTpNeedsGpu;
                if (tp_mode == 2) {
                    dispatchProjMaybeQ8(m, e, s.attn_o, roff * ql * hd * 2, L.wo, L.wo_s_off, L.wo_q4, s.branch, 0, rn, h, ql * hd, .bf16);
                    e.barrier();
                    e.setPipeline(m.pipe(.bf16_to_q8_row));
                    e.setBuffer(s.branch, 0, 0);
                    e.setBuffer(slot.wbuf, slot.send_off, 1);
                    e.setValue(Q8PackArgs{ .rows = @intCast(rn), .width = c.hidden, .row_bytes = @intCast(q8_row_bytes) }, 2);
                    e.dispatchGroups(mtl.Size.of(rn, 1, 1), mtl.Size.of(1024, 1, 1));
                } else {
                    dispatchProjMaybeQ8(m, e, s.attn_o, roff * ql * hd * 2, L.wo, L.wo_s_off, L.wo_q4, slot.wbuf, slot.send_off, rn, h, ql * hd, if (tp_mode == 1) .bf16 else .f32);
                }
                e.barrier();
                dispatchPairGateNorm(m, &cb, &e, slot, L.post_attn_norm, L.attn_gates, s.resid, L.ffn_norm, s.x, roff, rn, 1, tp_mode, want_spin);
                roff += rn;
            }
        } else {
            dispatchProjMaybeQ8(m, e, s.attn_o, 0, L.wo, L.wo_s_off, L.wo_q4, s.branch, 0, n, h, ql * hd, .f32);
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
        const next_norm: ?mtl.Buffer = if (li + 1 < n_layers) m.weights.layers[li + 1].attn_norm else (if (out.head and (m.weights.head != null or m.weights.head_q8_w != null)) m.weights.norm else null);
        const has_next: u32 = if (next_norm != null) 1 else 0;
        const next_w_buf: mtl.Buffer = next_norm orelse L.post_ffn_norm;

        switch (L.ffn) {
            .dense => |d| {
                const dl: usize = tp.localDense();
                dispatchProjMaybeQ8(m, e, s.x, 0, d.up, d.up_s_off, d.is_q4, s.dense_act, 0, n, dl, h, .relu2);
                e.barrier();
                if (tp.on()) {
                    if (!want_spin and n > 1024) { e.end(); cb.commit(); cb.wait(); cb = m.queue.commandBuffer(); e = cb.compute(.serial); }
                    const pair = m.pair.?;
                    const rd_step: usize = if (want_spin) n else rd_step_pre;
                    var roff: usize = 0;
                    while (roff < n) {
                        const rn = @min(n - roff, rd_step);
                        const slot = (try pair.gpuBegin(rn * row_rd_bytes, want_spin)) orelse return error.ErgoTpNeedsGpu;
                        if (tp_mode == 2) {
                            dispatchProjMaybeQ8(m, e, s.dense_act, roff * dl * 2, d.down, d.down_s_off, d.is_q4, s.branch, 0, rn, h, dl, .bf16);
                            e.barrier();
                            e.setPipeline(m.pipe(.bf16_to_q8_row));
                            e.setBuffer(s.branch, 0, 0);
                            e.setBuffer(slot.wbuf, slot.send_off, 1);
                            e.setValue(Q8PackArgs{ .rows = @intCast(rn), .width = c.hidden, .row_bytes = @intCast(q8_row_bytes) }, 2);
                            e.dispatchGroups(mtl.Size.of(rn, 1, 1), mtl.Size.of(1024, 1, 1));
                        } else {
                            dispatchProjMaybeQ8(m, e, s.dense_act, roff * dl * 2, d.down, d.down_s_off, d.is_q4, slot.wbuf, slot.send_off, rn, h, dl, if (tp_mode == 1) .bf16 else .f32);
                        }
                        e.barrier();
                        dispatchPairGateNorm(m, &cb, &e, slot, L.post_ffn_norm, L.ffn_gates, s.resid, next_w_buf, s.x, roff, rn, has_next, tp_mode, want_spin);
                        roff += rn;
                    }
                } else {
                    dispatchProjMaybeQ8(m, e, s.dense_act, 0, d.down, d.down_s_off, d.is_q4, s.branch, 0, n, h, dl, .f32);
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
                const prune_active = (n <= 16) or (platform.c.getenv("ERGO_PRUNE_PREFILL") != null);
                var rp = out.prune;
                if (rp.min_k == 8 and rp.max_k == 8) {
                    if (platform.c.getenv("ERGO_ROUTE_MIN_K")) |rv| rp.min_k = @min(c.topk, @max(@as(u32, 1), std.fmt.parseInt(u32, std.mem.span(rv), 10) catch c.topk));
                    if (platform.c.getenv("ERGO_ROUTE_MAX_K")) |rv| rp.max_k = @min(c.topk, @max(rp.min_k, std.fmt.parseInt(u32, std.mem.span(rv), 10) catch c.topk));
                    if (platform.c.getenv("ERGO_ROUTE_TAU")) |rv| rp.tau = std.fmt.parseFloat(f32, std.mem.span(rv)) catch 0.0;
                    if (platform.c.getenv("ERGO_ROUTE_P")) |rv| rp.cum_p = std.fmt.parseFloat(f32, std.mem.span(rv)) catch 1.0;
                }
                const r_min_k: u32 = if (prune_active) @min(c.topk, rp.min_k) else c.topk;
                const r_max_k: u32 = if (prune_active) @min(c.topk, @max(r_min_k, rp.max_k)) else c.topk;
                e.setValue(RouteArgs{ .rows = @intCast(n), .experts = c.experts, .topk = c.topk, .min_k = r_min_k, .scale = c.routed_scale, .tau = if (prune_active) rp.tau else 0.0, .cum_p = if (prune_active) rp.cum_p else 1.0, .max_k = r_max_k }, 4);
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
                // Routed experts: TFQ5 (Ergo-TFQ-Balanced .tffp5) OR MXFP4 (Amazon-FMR/Ergo)
                const max_slots = @min(@as(usize, tp.localExperts()), total_pairs);
                var fused_exp_rms = false;
                if (moe.tfq5) |tq| {
                    const lut = m.weights.tfq5_lut.?;
                    const up_args = XpArgs{ .K = c.hidden, .N = c.moe_inter, .topk = c.topk, .first = tp.e0 };
                    const dn_args = XpArgs{ .K = c.moe_inter, .N = c.hidden, .topk = c.topk, .first = tp.e0 };
                    const gemm_min: usize = if (platform.c.getenv("ERGO_TFQ5_GEMM_MIN")) |v| (std.fmt.parseInt(usize, std.mem.span(v), 10) catch 32) else 32;
                    const use_tfq_gemm = (n >= gemm_min) and (platform.c.getenv("ERGO_NO_TFQ5_GEMM") == null);
                    const use_r6 = tq.uniform_r6 and (platform.c.getenv("ERGO_TFQ5_GENERIC") == null);
                    const use_splitk = (!use_tfq_gemm) and use_r6 and (s.rows <= 80) and (platform.c.getenv("ERGO_TFQ5_OLD_SLOT") == null);
                    if (use_splitk) {
                        const TfqSplitArgs = extern struct { K: u32, N: u32, topk: u32, first: u32, ksplit: u32, total_pairs: u32, pad0: u32 = 0, pad1: u32 = 0 };
                        const ks1: u32 = if (platform.c.getenv("ERGO_TFQ5_KSPLIT_1")) |v| @min(@as(u32, 16), @max(@as(u32, 1), std.fmt.parseInt(u32, std.mem.span(v), 10) catch 4)) else 4;
                        const ksn: u32 = if (platform.c.getenv("ERGO_TFQ5_KSPLIT_N")) |v| @min(@as(u32, 16), @max(@as(u32, 1), std.fmt.parseInt(u32, std.mem.span(v), 10) catch 4)) else 4;
                        const ksplit: u32 = if (n == 1) ks1 else ksn;
                        const use_h32 = platform.c.getenv("ERGO_TFQ5_F128") == null;
                        const sk_pipe = if (!use_h32) m.tfq5_splitk_r6 else if (n == 1) m.tfq5_splitk_r6_h32_b1 else m.tfq5_splitk_r6_h32;
                        const sa_up = TfqSplitArgs{ .K = c.hidden, .N = c.moe_inter, .topk = c.topk, .first = tp.e0, .ksplit = ksplit, .total_pairs = @intCast(total_pairs) };
                        const sa_dn = TfqSplitArgs{ .K = c.moe_inter, .N = c.hidden, .topk = c.topk, .first = tp.e0, .ksplit = ksplit, .total_pairs = @intCast(total_pairs) };

                        // UP: pre-FWHT once -> zero-barrier split-K r6 -> fused (reduce + inv-FWHT + sv_up + ReLU^2 + su_down + FWHT) -> DOWN X_rot!
                        e.setPipeline(m.tfq5_fwht_x_up);
                        e.setBuffer(s.x, 0, 0);
                        e.setBuffer(tq.su_sv, 0, 1);
                        e.setBuffer(tq.up_descs, 0, 2);
                        e.setBuffer(s.slots, 0, 3);
                        e.setBuffer(s.nslots, 0, 4);
                        e.setBuffer(s.pairs, 0, 5);
                        e.setBuffer(s.tids, 0, 6);
                        e.setBuffer(s.tfq_xrot, 0, 7);
                        e.setValue(sa_up, 8);
                        e.dispatchGroups(mtl.Size.of(c.hidden / 128, total_pairs, 1), mtl.Size.of(32, 1, 1));
                        e.barrier();

                        e.setPipeline(sk_pipe);
                        e.setBuffer(s.tfq_xrot, 0, 0);
                        e.setBuffer(tq.weights, 0, 1);
                        e.setBuffer(tq.scales, 0, 2);
                        e.setBuffer(lut, if (use_h32) 0 else 4096, 3);
                        e.setBuffer(tq.up_descs, 0, 4);
                        e.setBuffer(s.slots, 0, 5);
                        e.setBuffer(s.nslots, 0, 6);
                        e.setBuffer(s.tfq_part, 0, 7);
                        e.setValue(sa_up, 8);
                        const tfq_sg: usize = if (platform.c.getenv("ERGO_TFQ5_SG")) |v| @min(@as(usize, 8), @max(@as(usize, 1), std.fmt.parseInt(usize, std.mem.span(v), 10) catch 4)) else 4;
                        if (use_h32) {
                            e.dispatchGroups(mtl.Size.of((c.moe_inter / 16 + tfq_sg - 1) / tfq_sg, max_slots, ksplit), mtl.Size.of(tfq_sg * 32, 1, 1));
                        } else {
                            e.dispatchGroups(mtl.Size.of(c.moe_inter / 64, max_slots, ksplit), mtl.Size.of(128, 1, 1));
                        }
                        e.barrier();

                        // Fused UP-reduce -> ReLU^2 -> DOWN-FWHT directly into tfq_xrot (saves 1 dispatch + 1 barrier + xp_act round-trip!)
                        e.setPipeline(m.tfq5_up_to_down_xrot);
                        e.setBuffer(s.tfq_part, 0, 0);
                        e.setBuffer(tq.su_sv, 0, 1);
                        e.setBuffer(tq.up_descs, 0, 2);
                        e.setBuffer(tq.down_descs, 0, 3);
                        e.setBuffer(s.slots, 0, 4);
                        e.setBuffer(s.nslots, 0, 5);
                        e.setBuffer(s.pairs, 0, 6);
                        e.setBuffer(s.tids, 0, 7);
                        e.setBuffer(s.tfq_xrot, 0, 8);
                        e.setValue(sa_up, 9);
                        e.dispatchGroups(mtl.Size.of(c.moe_inter / 128, total_pairs, 1), mtl.Size.of(32, 1, 1));
                        e.barrier();

                        // DOWN: zero-barrier split-K r6 -> reduce + inv-FWHT + sv
                        e.setPipeline(sk_pipe);
                        e.setBuffer(s.tfq_xrot, 0, 0);
                        e.setBuffer(tq.weights, 0, 1);
                        e.setBuffer(tq.scales, 0, 2);
                        e.setBuffer(lut, if (use_h32) 0 else 4096, 3);
                        e.setBuffer(tq.down_descs, 0, 4);
                        e.setBuffer(s.slots, 0, 5);
                        e.setBuffer(s.nslots, 0, 6);
                        e.setBuffer(s.tfq_part, 0, 7);
                        e.setValue(sa_dn, 8);
                        if (use_h32) {
                            e.dispatchGroups(mtl.Size.of((c.hidden / 16 + tfq_sg - 1) / tfq_sg, max_slots, ksplit), mtl.Size.of(tfq_sg * 32, 1, 1));
                        } else {
                            e.dispatchGroups(mtl.Size.of(c.hidden / 64, max_slots, ksplit), mtl.Size.of(128, 1, 1));
                        }
                        e.barrier();

                        if (c.hidden == 8192 and platform.c.getenv("ERGO_NO_FUSE_RMS") == null) {
                            const TfqReduceRmsArgs = extern struct { K: u32, N: u32, topk: u32, first: u32, ksplit: u32, total_pairs: u32, eps: f32, pad0: u32 = 0 };
                            const rma = TfqReduceRmsArgs{ .K = c.moe_inter, .N = c.hidden, .topk = c.topk, .first = tp.e0, .ksplit = ksplit, .total_pairs = @intCast(total_pairs), .eps = c.eps };
                            e.setPipeline(m.tfq5_reduce_y_down_rms);
                            e.setBuffer(s.tfq_part, 0, 0);
                            e.setBuffer(tq.su_sv, 0, 1);
                            e.setBuffer(tq.down_descs, 0, 2);
                            e.setBuffer(s.slots, 0, 3);
                            e.setBuffer(s.nslots, 0, 4);
                            e.setBuffer(s.pairs, 0, 5);
                            e.setBuffer(s.tids, 0, 6);
                            e.setBuffer(moe.exp_norm, 0, 7);
                            e.setBuffer(s.xp_out, 0, 8);
                            e.setValue(rma, 9);
                            e.dispatchGroups(mtl.Size.of(total_pairs, 1, 1), mtl.Size.of(512, 1, 1));
                            e.barrier();
                            fused_exp_rms = true;
                        } else {
                            e.setPipeline(m.tfq5_reduce_y_down);
                            e.setBuffer(s.tfq_part, 0, 0);
                            e.setBuffer(tq.su_sv, 0, 1);
                            e.setBuffer(tq.down_descs, 0, 2);
                            e.setBuffer(s.slots, 0, 3);
                            e.setBuffer(s.nslots, 0, 4);
                            e.setBuffer(s.pairs, 0, 5);
                            e.setBuffer(s.tids, 0, 6);
                            e.setBuffer(s.xp_out, 0, 7);
                            e.setValue(sa_dn, 8);
                            e.dispatchGroups(mtl.Size.of(c.hidden / 128, total_pairs, 1), mtl.Size.of(32, 1, 1));
                            e.barrier();
                        }
                    } else {
                        const y_grid = if (use_tfq_gemm) ((total_pairs + 63) / 64 + max_slots) else max_slots;
                        const up_pipe = if (use_tfq_gemm) (if (use_r6) m.tfq5_up_gemm_r6 else m.tfq5_up_gemm) else (if (use_r6) m.tfq5_up_slot_r6 else m.tfq5_up_slot);
                        const dn_pipe = if (use_tfq_gemm) (if (use_r6) m.tfq5_down_gemm_r6 else m.tfq5_down_gemm) else (if (use_r6) m.tfq5_down_slot_r6 else m.tfq5_down_slot);
                        e.setPipeline(up_pipe);
                        e.setBuffer(s.x, 0, 0);
                        e.setBuffer(tq.weights, 0, 1);
                        e.setBuffer(tq.scales, 0, 2);
                        e.setBuffer(tq.su_sv, 0, 3);
                        e.setBuffer(lut, 0, 4);
                        e.setBuffer(tq.up_descs, 0, 5);
                        e.setBuffer(s.slots, 0, 6);
                        e.setBuffer(s.nslots, 0, 7);
                        e.setBuffer(s.pairs, 0, 8);
                        e.setBuffer(s.xp_act, 0, 9);
                        e.setValue(up_args, 10);
                        e.dispatchGroups(mtl.Size.of((c.moe_inter + 127) / 128, y_grid, 1), mtl.Size.of(256, 1, 1));
                        e.barrier();

                        e.setPipeline(dn_pipe);
                        e.setBuffer(s.xp_act, 0, 0);
                        e.setBuffer(tq.weights, 0, 1);
                        e.setBuffer(tq.scales, 0, 2);
                        e.setBuffer(tq.su_sv, 0, 3);
                        e.setBuffer(lut, 0, 4);
                        e.setBuffer(tq.down_descs, 0, 5);
                        e.setBuffer(s.slots, 0, 6);
                        e.setBuffer(s.nslots, 0, 7);
                        e.setBuffer(s.pairs, 0, 8);
                        e.setBuffer(s.xp_out, 0, 9);
                        e.setValue(dn_args, 10);
                        e.dispatchGroups(mtl.Size.of((c.hidden + 127) / 128, y_grid, 1), mtl.Size.of(256, 1, 1));
                        e.barrier();
                    }
                } else {
                const use_xp_mma = n > 192 and platform.c.getenv("ERGO_NO_MXFP4_MMA") == null;
                const use_xp32 = (!use_xp_mma) and m.new_mm and n >= 48 and platform.c.getenv("ERGO_NO_XP32") == null;
                if (use_xp32) {
                    e.setPipeline(m.xp_up32);
                    e.setBuffer(s.x, 0, 0);
                    e.setBuffer(moe.up_p.?, 0, 1);
                    e.setBuffer(moe.up_s.?, 0, 2);
                    e.setBuffer(s.slots, 0, 3);
                    e.setBuffer(s.nslots, 0, 4);
                    e.setBuffer(s.pairs, 0, 5);
                    e.setBuffer(s.xp_act, 0, 6);
                    e.setValue(XpArgs{ .K = c.hidden, .N = c.moe_inter, .topk = c.topk, .first = tp.e0 }, 7);
                    e.dispatchGroups(mtl.Size.of((c.moe_inter + 63) / 64, max_slots, 1), mtl.Size.of(32, 4, 1));
                    e.barrier();

                    e.setPipeline(m.xp_down32);
                    e.setBuffer(s.xp_act, 0, 0);
                    e.setBuffer(moe.down_p.?, 0, 1);
                    e.setBuffer(moe.down_s.?, 0, 2);
                    e.setBuffer(s.slots, 0, 3);
                    e.setBuffer(s.nslots, 0, 4);
                    e.setBuffer(s.pairs, 0, 5);
                    e.setBuffer(s.xp_out, 0, 6);
                    e.setValue(XpArgs{ .K = c.moe_inter, .N = c.hidden, .topk = c.topk, .first = tp.e0 }, 7);
                    e.dispatchGroups(mtl.Size.of((c.hidden + 63) / 64, max_slots, 1), mtl.Size.of(32, 4, 1));
                    e.barrier();
                } else if (use_xp_mma) {
                    const y_tiles = if (m.new_mm) ((total_pairs + 63) / 64 + max_slots) else max_slots;
                    e.setPipeline(if (m.new_mm) m.xp_up else m.pipe(.mxfp4_up_mma));
                    e.setBuffer(s.x, 0, 0);
                    e.setBuffer(moe.up_p.?, 0, 1);
                    e.setBuffer(moe.up_s.?, 0, 2);
                    e.setBuffer(s.slots, 0, 3);
                    e.setBuffer(s.nslots, 0, 4);
                    e.setBuffer(s.pairs, 0, 5);
                    e.setBuffer(s.xp_act, 0, 6);
                    e.setValue(XpArgs{ .K = c.hidden, .N = c.moe_inter, .topk = c.topk, .first = tp.e0 }, 7);
                    e.dispatchGroups(mtl.Size.of((c.moe_inter + 63) / 64, y_tiles, 1), if (m.new_mm) mtl.Size.of(32, 4, 1) else mtl.Size.of(128, 1, 1));
                    e.barrier();

                    e.setPipeline(if (m.new_mm) m.xp_down else m.pipe(.mxfp4_down_mma));
                    e.setBuffer(s.xp_act, 0, 0);
                    e.setBuffer(moe.down_p.?, 0, 1);
                    e.setBuffer(moe.down_s.?, 0, 2);
                    e.setBuffer(s.slots, 0, 3);
                    e.setBuffer(s.nslots, 0, 4);
                    e.setBuffer(s.pairs, 0, 5);
                    e.setBuffer(s.xp_out, 0, 6);
                    e.setValue(XpArgs{ .K = c.moe_inter, .N = c.hidden, .topk = c.topk, .first = tp.e0 }, 7);
                    e.dispatchGroups(mtl.Size.of((c.hidden + 63) / 64, y_tiles, 1), if (m.new_mm) mtl.Size.of(32, 4, 1) else mtl.Size.of(128, 1, 1));
                    e.barrier();
                } else if (n <= st.window_rows and platform.c.getenv("ERGO_USE_VXP") != null) {
                    const up_args = XpArgs{ .K = c.hidden, .N = c.moe_inter, .topk = c.topk, .first = tp.e0 };
                    const dn_args = XpArgs{ .K = c.moe_inter, .N = c.hidden, .topk = c.topk, .first = tp.e0 };
                    e.setPipeline(m.pipe(.mxfp4_up_v1));
                    e.setBuffer(s.x, 0, 0);
                    e.setBuffer(moe.up_p.?, 0, 1);
                    e.setBuffer(moe.up_s.?, 0, 2);
                    e.setBuffer(s.slots, 0, 3);
                    e.setBuffer(s.nslots, 0, 4);
                    e.setBuffer(s.pairs, 0, 5);
                    e.setBuffer(s.xp_act, 0, 6);
                    e.setValue(up_args, 7);
                    e.dispatchGroups(mtl.Size.of((c.moe_inter + 31) / 32, max_slots, 1), mtl.Size.of(256, 1, 1));
                    if (n > 1) {
                        e.setPipeline(m.pipe(.mxfp4_up_vm));
                        e.setBuffer(s.x, 0, 0);
                        e.setBuffer(moe.up_p.?, 0, 1);
                        e.setBuffer(moe.up_s.?, 0, 2);
                        e.setBuffer(s.slots, 0, 3);
                        e.setBuffer(s.nslots, 0, 4);
                        e.setBuffer(s.pairs, 0, 5);
                        e.setBuffer(s.xp_act, 0, 6);
                        e.setValue(up_args, 7);
                        e.dispatchGroups(mtl.Size.of((c.moe_inter + 31) / 32, max_slots, 1), mtl.Size.of(256, 1, 1));
                    }
                    e.barrier();

                    e.setPipeline(m.pipe(.mxfp4_down_v1));
                    e.setBuffer(s.xp_act, 0, 0);
                    e.setBuffer(moe.down_p.?, 0, 1);
                    e.setBuffer(moe.down_s.?, 0, 2);
                    e.setBuffer(s.slots, 0, 3);
                    e.setBuffer(s.nslots, 0, 4);
                    e.setBuffer(s.pairs, 0, 5);
                    e.setBuffer(s.xp_out, 0, 6);
                    e.setValue(dn_args, 7);
                    e.dispatchGroups(mtl.Size.of((c.hidden + 31) / 32, max_slots, 1), mtl.Size.of(256, 1, 1));
                    if (n > 1) {
                        e.setPipeline(m.pipe(.mxfp4_down_vm));
                        e.setBuffer(s.xp_act, 0, 0);
                        e.setBuffer(moe.down_p.?, 0, 1);
                        e.setBuffer(moe.down_s.?, 0, 2);
                        e.setBuffer(s.slots, 0, 3);
                        e.setBuffer(s.nslots, 0, 4);
                        e.setBuffer(s.pairs, 0, 5);
                        e.setBuffer(s.xp_out, 0, 6);
                        e.setValue(dn_args, 7);
                        e.dispatchGroups(mtl.Size.of((c.hidden + 31) / 32, max_slots, 1), mtl.Size.of(256, 1, 1));
                    }
                    e.barrier();
                } else {
                    const up_k: K = if (n == 1) .mxfp4_up_r1 else if (n <= 4) .mxfp4_up_r4 else .mxfp4_up_r8;
                    const dn_k: K = if (n == 1) .mxfp4_down_r1 else if (n <= 4) .mxfp4_down_r4 else .mxfp4_down_r8;
                    e.setPipeline(m.pipe(up_k));
                    e.setBuffer(s.x, 0, 0);
                    e.setBuffer(moe.up_p.?, 0, 1);
                    e.setBuffer(moe.up_s.?, 0, 2);
                    e.setBuffer(s.slots, 0, 3);
                    e.setBuffer(s.nslots, 0, 4);
                    e.setBuffer(s.pairs, 0, 5);
                    e.setBuffer(s.xp_act, 0, 6);
                    e.setValue(XpArgs{ .K = c.hidden, .N = c.moe_inter, .topk = c.topk, .first = tp.e0 }, 7);
                    e.dispatchGroups(mtl.Size.of((c.moe_inter + 31) / 32, max_slots, 1), mtl.Size.of(256, 1, 1));
                    e.barrier();

                    e.setPipeline(m.pipe(dn_k));
                    e.setBuffer(s.xp_act, 0, 0);
                    e.setBuffer(moe.down_p.?, 0, 1);
                    e.setBuffer(moe.down_s.?, 0, 2);
                    e.setBuffer(s.slots, 0, 3);
                    e.setBuffer(s.nslots, 0, 4);
                    e.setBuffer(s.pairs, 0, 5);
                    e.setBuffer(s.xp_out, 0, 6);
                    e.setValue(XpArgs{ .K = c.moe_inter, .N = c.hidden, .topk = c.topk, .first = tp.e0 }, 7);
                    e.dispatchGroups(mtl.Size.of((c.hidden + 31) / 32, max_slots, 1), mtl.Size.of(256, 1, 1));
                    e.barrier();
                }
                }

                prof.mark(m, &cb, &e, 5);
                // Per-expert output RMSNorm (skipped when fused into ergo_tfq5_reduce_y_down_rms!)
                if (!fused_exp_rms) {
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
                }

                prof.mark(m, &cb, &e, 6);
                // Shared expert (sharded 50/50 across both Macs when tp.shared_tp == true, else owned by 1 rank)
                if (moe.shared) |sh| {
                    const sl: usize = tp.localShared();
                    dispatchProjMaybeQ8(m, e, s.x, 0, sh.up, sh.up_s_off, sh.is_q4, s.dense_act, 0, n, sl, h, .relu2);
                    e.barrier();
                    if (tp.shared_tp and tp.on()) {
                        const pair = m.pair.?;
                        if (want_spin) {
                            const slot = (try pair.gpuBegin(n * h * 2, true)) orelse return error.ErgoTpNeedsGpu;
                            dispatchProjMaybeQ8(m, e, s.dense_act, 0, sh.down, sh.down_s_off, sh.is_q4, slot.wbuf, slot.send_off, n, h, sl, .bf16);
                            e.barrier();
                            const ga = GateArgs{ .rows = @intCast(n), .width = c.hidden, .x = @truncate(slot.x), .has_next = 0, .eps = c.eps };
                            e.setPipeline(m.pipe(.pair_shared_rms_spin));
                            e.setBuffer(slot.wbuf, slot.sync_off, 0);
                            e.setBuffer(slot.wbuf, slot.flag_off, 1);
                            e.setBuffer(slot.wbuf, slot.send_off, 2);
                            e.setBuffer(slot.wbuf, slot.recv_off, 3);
                            e.setBuffer(sh.norm, 0, 4);
                            e.setBuffer(s.shared_out, 0, 5);
                            e.setValue(ga, 6);
                            e.dispatchGroups(mtl.Size.of(n, 1, 1), mtl.Size.of(1024, 1, 1));
                            e.barrier();
                        } else {
                            if (n > 1024) { e.end(); cb.commit(); cb.wait(); cb = m.queue.commandBuffer(); e = cb.compute(.serial); }
                            const use_q8_sh = (tp_mode == 2);
                            const sh_step: usize = if (use_q8_sh) 2048 else 1024;
                            const sh_row_b: usize = if (use_q8_sh) q8_row_bytes else (h * 2);
                            var roff: usize = 0;
                            while (roff < n) {
                                const rn = @min(n - roff, sh_step);
                                const slot = (try pair.gpuBegin(rn * sh_row_b, false)) orelse return error.ErgoTpNeedsGpu;
                                if (use_q8_sh) {
                                    dispatchProjMaybeQ8(m, e, s.dense_act, roff * sl * 2, sh.down, sh.down_s_off, sh.is_q4, s.branch, 0, rn, h, sl, .bf16);
                                    e.barrier();
                                    e.setPipeline(m.pipe(.bf16_to_q8_row));
                                    e.setBuffer(s.branch, 0, 0);
                                    e.setBuffer(slot.wbuf, slot.send_off, 1);
                                    e.setValue(Q8PackArgs{ .rows = @intCast(rn), .width = c.hidden, .row_bytes = @intCast(q8_row_bytes) }, 2);
                                    e.dispatchGroups(mtl.Size.of(rn, 1, 1), mtl.Size.of(1024, 1, 1));
                                } else {
                                    dispatchProjMaybeQ8(m, e, s.dense_act, roff * sl * 2, sh.down, sh.down_s_off, sh.is_q4, slot.wbuf, slot.send_off, rn, h, sl, .bf16);
                                }
                                e.barrier();
                                e.end();
                                cb.signal(slot.posted, slot.x);
                                cb.waitFor(slot.landed, slot.x);
                                e = cb.compute(.serial);
                                if (tp.rank == 0) {
                                    const ga = GateArgs{ .rows = @intCast(rn), .width = c.hidden, .x = @truncate(slot.x), .has_next = 0, .eps = c.eps };
                                    e.setPipeline(m.pipe(if (use_q8_sh) .pair_shared_rms_ev_q8 else .pair_shared_rms_ev));
                                    e.setBuffer(slot.wbuf, slot.send_off, 0);
                                    e.setBuffer(slot.wbuf, slot.recv_off, 1);
                                    e.setBuffer(sh.norm, 0, 2);
                                    e.setBuffer(s.shared_out, roff * h * 2, 3);
                                    e.setValue(ga, 4);
                                    e.dispatchGroups(mtl.Size.of(rn, 1, 1), mtl.Size.of(1024, 1, 1));
                                }
                                if (roff + rn < n) {
                                    e.end();
                                    cb.commit();
                                    cb.wait();
                                    cb = m.queue.commandBuffer();
                                    e = cb.compute(.serial);
                                } else {
                                    e.barrier();
                                }
                                roff += rn;
                            }
                        }
                    } else {
                        dispatchProjMaybeQ8(m, e, s.dense_act, 0, sh.down, sh.down_s_off, sh.is_q4, s.shared_out, 0, n, h, sl, .bf16);
                        e.barrier();
                        e.setPipeline(m.pipe(.shared_rms));
                        e.setBuffer(s.shared_out, 0, 0);
                        e.setBuffer(sh.norm, 0, 1);
                        e.setValue(NormArgs{ .rows = @intCast(n), .width = c.hidden, .eps = c.eps }, 2);
                        e.dispatchGroups(mtl.Size.of(n, 1, 1), mtl.Size.of(1024, 1, 1));
                        e.barrier();
                    }
                }

                prof.mark(m, &cb, &e, 7);
                // Weighted combine + fused all-reduce + post_ffn_norm + residual gate + next pre-norm (16 MiB / 1024-row RDMA slices!)
                const ca = CombineArgs{ .rows = @intCast(n), .width = c.hidden, .topk = c.topk, .has_shared = if (moe.shared != null and (!tp.shared_tp or tp.rank == 0)) 1 else 0 };
                if (tp.on()) {
                    if (!want_spin and n > 1024) { e.end(); cb.commit(); cb.wait(); cb = m.queue.commandBuffer(); e = cb.compute(.serial); }
                    const pair = m.pair.?;
                    const rd_step: usize = if (want_spin) n else rd_step_pre;
                    var roff: usize = 0;
                    while (roff < n) {
                        const rn = @min(n - roff, rd_step);
                        const ca_s = CombineArgs{ .rows = @intCast(rn), .width = c.hidden, .topk = c.topk, .has_shared = ca.has_shared };
                        const slot = (try pair.gpuBegin(rn * row_rd_bytes, want_spin)) orelse return error.ErgoTpNeedsGpu;
                        if (tp_mode == 2) {
                            e.setPipeline(m.pipe(.moe_partial_q8_row));
                            e.setBuffer(slot.wbuf, slot.send_off, 0);
                            e.setBuffer(s.xp_out, 0, 1);
                            e.setBuffer(s.where, roff * @as(usize, c.topk) * 4, 2);
                            e.setBuffer(s.tw, roff * @as(usize, c.topk) * 4, 3);
                            e.setBuffer(s.shared_out, roff * h * 2, 4);
                            e.setValue(ca_s, 5);
                            e.dispatchGroups(mtl.Size.of(rn, 1, 1), mtl.Size.of(1024, 1, 1));
                        } else {
                            e.setPipeline(m.pipe(if (tp_mode == 1) .moe_partial_bf16 else .moe_partial_f32));
                            e.setBuffer(slot.wbuf, slot.send_off, 0);
                            e.setBuffer(s.xp_out, 0, 1);
                            e.setBuffer(s.where, roff * @as(usize, c.topk) * 4, 2);
                            e.setBuffer(s.tw, roff * @as(usize, c.topk) * 4, 3);
                            e.setBuffer(s.shared_out, roff * h * 2, 4);
                            e.setValue(ca_s, 5);
                            e.dispatchThreads(mtl.Size.of(h, rn, 1), mtl.Size.of(256, 1, 1));
                        }
                        e.barrier();

                        dispatchPairGateNorm(m, &cb, &e, slot, L.post_ffn_norm, L.ffn_gates, s.resid, next_w_buf, s.x, roff, rn, has_next, tp_mode, want_spin);
                        roff += rn;
                    }
                } else {
                    if (c.hidden <= 8192 and platform.c.getenv("ERGO_NO_FUSE_COMBINE") == null) {
                        const CombineGateArgs = extern struct { rows: u32, width: u32, topk: u32, has_shared: u32, has_next: u32, pad0: u32 = 0, eps: f32, pad1: f32 = 0 };
                        e.setPipeline(m.pipe(.moe_combine_local_gate_norm));
                        e.setBuffer(s.xp_out, 0, 0);
                        e.setBuffer(s.where, 0, 1);
                        e.setBuffer(s.tw, 0, 2);
                        e.setBuffer(s.shared_out, 0, 3);
                        e.setBuffer(L.post_ffn_norm, 0, 4);
                        e.setBuffer(L.ffn_gates, 0, 5);
                        e.setBuffer(s.resid, 0, 6);
                        e.setBuffer(next_w_buf, 0, 7);
                        e.setBuffer(s.x, 0, 8);
                        e.setValue(CombineGateArgs{ .rows = @intCast(n), .width = c.hidden, .topk = c.topk, .has_shared = ca.has_shared, .has_next = has_next, .eps = c.eps }, 9);
                        e.dispatchGroups(mtl.Size.of(n, 1, 1), mtl.Size.of(1024, 1, 1));
                        e.barrier();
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
                }
            },
        }
        prof.mark(m, &cb, &e, 8);
        // Capture target tap for Ergo-dspark (target_layer_ids = [1, 16, 31, 46, 61]; tap_shift=0 -> 1,16,31,46,61; tap_shift=1 -> 0,15,30,45,60)
        if (out.capture_taps) {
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
        if (!want_spin and !m.warmed and li < 4 and li + 1 < n_layers) {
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
    // 3. Final LM Head (TP-sharded Q8_0 across BOTH Macs -> 1.4ms, or Rank-0 BF16 fallback!)
    var sharded_lrows: usize = 0;
    if (out.head) {
        if (m.weights.head_q8_w) |hqw| {
            const lrows = if (out.all_logits and n <= s.logits_rows) n else 1;
            const x_off = if (lrows == 1) (n - 1) * h * 2 else 0;
            const lv: u32 = m.weights.head_v1 - m.weights.head_v0;
            const use_fast_head = (platform.c.getenv("ERGO_OLD_Q8_MV") == null) and (lrows <= 9);
            const hpk: K = if (!use_fast_head)
                .q8_mv_f32
            else if (lrows == 1)
                .q8_mv_f32_r1
            else if (lrows == 2)
                .q8_mv_f32_r2
            else if (lrows == 3)
                .q8_mv_f32_r3
            else if (lrows == 4)
                .q8_mv_f32_r4
            else
                .q8_mv_f32_r9;
            e.setPipeline(m.pipe(hpk));
            e.setBuffer(s.x, x_off, 0);
            e.setBuffer(hqw, 0, 1);
            e.setBuffer(m.weights.head_q8_s.?, 0, 2);
            e.setBuffer(s.logits, 0, 3);
            e.setValue(extern struct { rows: u32, n: u32, k: u32, pad: u32 }{ .rows = @intCast(lrows), .n = lv, .k = c.hidden, .pad = 0 }, 4);
            if (use_fast_head) {
                const q8_sg: usize = if (platform.c.getenv("ERGO_Q8_SG")) |v| @min(@as(usize, 8), @max(@as(usize, 1), std.fmt.parseInt(usize, std.mem.span(v), 10) catch 4)) else 4;
                e.dispatchGroups(mtl.Size.of((lv + q8_sg - 1) / q8_sg, 1, 1), mtl.Size.of(q8_sg * 32, 1, 1));
            } else {
                e.dispatchGroups(mtl.Size.of((lv + 31) / 32, 1, 1), mtl.Size.of(256, 1, 1));
            }
            e.barrier();
            e.setPipeline(m.pipe(.argmax_val_f32));
            e.setBuffer(s.logits, 0, 0);
            e.setBuffer(s.argmax, 0, 1);
            e.setBuffer(s.argmax_val, 0, 2);
            e.setValue(extern struct { rows: u32, vocab: u32, v0: u32, pad: u32 }{ .rows = @intCast(lrows), .vocab = lv, .v0 = m.weights.head_v0, .pad = 0 }, 3);
            e.dispatchGroups(mtl.Size.of(lrows, 1, 1), mtl.Size.of(1024, 1, 1));
            e.barrier();
            sharded_lrows = lrows;
        } else if (m.weights.head) |head_w| {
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
        }
    }

    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("ergo forward GPU failed: {s}", .{msg});
        return error.GpuFailed;
    }
    if (sharded_lrows > 0) if (m.pair) |pair| {
        const PairMax = extern struct { val: f32, id: u32 };
        var mine: [80]PairMax = undefined;
        var peer: [80]PairMax = undefined;
        const ids_s = s.argmax.slice(u32, sharded_lrows);
        const vals_s = s.argmax_val.slice(f32, sharded_lrows);
        for (0..sharded_lrows) |ri| mine[ri] = .{ .val = vals_s[ri], .id = ids_s[ri] };
        try pair.swap(std.mem.sliceAsBytes(mine[0..sharded_lrows]), std.mem.sliceAsBytes(peer[0..sharded_lrows]));
        for (0..sharded_lrows) |ri| {
            if (peer[ri].val > mine[ri].val or (peer[ri].val == mine[ri].val and peer[ri].id < mine[ri].id)) {
                ids_s[ri] = peer[ri].id;
            }
        }
    };
    @constCast(m).warmed = true;
}

/// Compact Branch-B KV rows (and optional Rank-0 DSpark taps) after a tree-verification Branch-B win.
pub fn compactTree(m: *const Model, cache: *st.Cache, s: ?*st.Scratch, start: usize, dst_off: u32, src_off: u32, count: u32) !void {
    if (count == 0) return;
    const c = &m.config;
    const kv_stride: u32 = @intCast(@as(usize, m.tp.localKv()) * c.head_dim);
    const cb = m.queue.commandBuffer();
    const e = cb.compute(.serial);
    e.setPipeline(m.pipe(.kv_copy_rows));
    for (cache.layers) |lk| {
        e.setBuffer(lk.k, 0, 0);
        e.setBuffer(lk.v, 0, 1);
        e.setValue(KvCopyArgs{ .start = @intCast(start), .dst_off = dst_off, .src_off = src_off, .count = count, .ring = @intCast(lk.ring), .stride = kv_stride }, 2);
        e.dispatchThreads(mtl.Size.of(kv_stride, count, 1), mtl.Size.of(256, 1, 1));
    }
    if (s) |sc| if (m.tp.rank == 0) {
        const tap_stride: u32 = 5 * c.hidden;
        e.setPipeline(m.pipe(.tap_copy_rows));
        e.setBuffer(sc.taps, 0, 0);
        e.setValue(KvCopyArgs{ .start = 0, .dst_off = dst_off, .src_off = src_off, .count = count, .ring = 1, .stride = tap_stride }, 1);
        e.dispatchThreads(mtl.Size.of(tap_stride, count, 1), mtl.Size.of(256, 1, 1));
    };
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("ergo compactTree GPU failed: {s}", .{msg});
        return error.GpuFailed;
    }
}

//! Rows through every layer in one command buffer: row kernels to 16 rows, tensor-unit matmuls for prompt chunks.
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("config.zig");
const st = @import("state.zig");
const wts = @import("weights.zig");
const rows = @import("../../core/row_projection.zig");
const route = @import("../../core/moe_route.zig");
const affine_mm = @import("../../core/affine_mm.zig");
const Model = @import("model.zig").Model;
const Glue = @import("model.zig").Glue;
const Own = @import("model.zig").Own;
const tp = @import("tp.zig");
const tandem = @import("tandem.zig");
const tp_serve = @import("tp_serve.zig");

/// step5's glue kernels' constants (step5/glue.metal's s5_args).
const Args = extern struct { rows: u32 = 0, width: u32 = 0, heads: u32 = 0, dim: u32 = 0, span: u32 = 0, pos: u32 = 0, stride: u32 = 0, bits: u32 = 0, group: u32 = 0, eps: f32 = 0, theta: f32 = 0, limit: f32 = 0, ring: u32 = 0 };
/// This family's kernels' constants (glm_ax.metal's gx_args).
/// GLM_AX_SPLIT_ROWS, read at the first forward
var split_rows: bool = false;
/// GLM_AX_MM_FROM: decode windows of this many rows or more take the tensor-unit products (not the one-row
/// kernel's bits: off by default).
var mm_from: usize = 99;
/// GLM_AX_MR_FROM: decode windows of this many rows or more take gx_rows_mr (off by default: the narrow row kernels
/// measured faster at 3-6 rows, 59/73/102 vs 64/77/106 ms a step).
var mr_from: usize = 99;
/// GLM_AX_K4=1: decode projections with K split inside a threadgroup (gx_proj_k4).
var k4: bool = false;
/// GLM_AX_C1=1: decode projections a simdgroup an output column (gx_proj_c1).
var c1: bool = false;
/// GLM_AX_C8=1 (with GLM_AX_C1): the column kernel with the inputs staged in threadgroup memory (gx_proj_c8).
var c8: bool = false;
/// GLM_AX_K4_ROWS=1: gx_proj_k4 a row a pass (gx_proj_k4_1), the quarter read again from cache for the next row.
var k4_rows: bool = false;
/// GLM_AX_SPIN_WAIT=1: a host step waits for its command buffer by spinning on its status (no blocking
/// waitUntilCompleted: a woken waiter thread can sit far longer than the GPU work)
var spin_wait: ?bool = null;
/// GLM_AX_TP_FAST_SYNC=1 (tensor parallel, host exchanges): a host step ends with gx_fence and the host spins on its
/// word instead of waiting for the command buffer's completion.
var fast_sync: ?bool = null;
var tp_heads: ?bool = null;
fn tpHeads() bool {
    if (tp_heads == null) tp_heads = std.c.getenv("GLM_AX_TP_HEADS") != null;
    return tp_heads.?;
}
const FenceArgs = extern struct { seq: u32, pad0: u32 = 0, pad1: u32 = 0, pad2: u32 = 0 };
pub fn hostWait(cb: anytype) void {
    if (spin_wait == null) spin_wait = std.c.getenv("GLM_AX_SPIN_WAIT") != null;
    if (spin_wait.?) {
        while (true) {
            const cs = cb.status();
            if (cs == .completed or cs == .@"error") return;
            std.atomic.spinLoopHint();
        }
    }
    cb.wait();
}

/// GLM_AX_DECODE_NAX=1: decode rows' index scores on the tensor units too (gx_index_nax, a simdgroup a threadgroup)
var decode_nax: bool = false;
var nax_sgs_prompt: usize = 4;
var split_read: bool = false;
/// GLM_AX_SEL_DUMP=<file> (one Mac): every indexer layer's selection a row (count, positions), to compare with a
/// tensor-parallel run's (tp.Dump's format; the forward ends its command buffer after each indexer to read it).
var sel_dump: ?tp.Dump = null;

pub const GArgs = extern struct { rows: u32 = 0, heads: u32 = 0, width: u32 = 0, stride: u32 = 0, score_stride: u32 = 0, in_stride: u32 = 0, pad0: u32 = 0, pad1: u32 = 0, eps: f32 = 0, scale: f32 = 0, key_scale: f32 = 0, head_scale: f32 = 0 };

/// SwiGLU has no clamp in GLM-5.3: the shared kernel's limit past every bf16 value.
const no_limit: f32 = 3.0e38;
/// A row's norm kernels run 1024 threads: a row is 6144 wide and one threadgroup takes it (a 256-thread group was
/// latency-bound on the MoE sum, 9 loads an element).
const norm_threads = 1024;
/// glm_ax_sparse.metal's gx_score_args.
/// glm_ax_moe.metal's gx_moe_set_args.
const SetArgs = extern struct { rows: u32, topk: u32, cap: u32, pad0: u32 = 0 };
const ScoreArgs = extern struct { p0: u32, q_stride: u32, w_stride: u32, s_stride: u32, rows: u32, wscale: f32, pad0: u32 = 0, pad1: u32 = 0 };
/// The MLA and indexer norms' epsilon (the layer norms take the config's).
const mla_eps: f32 = 1e-6;

pub const B = struct { buf: mtl.Buffer = undefined, off: usize = 0, args: bool = false };
fn b(buf: mtl.Buffer) B {
    return .{ .buf = buf };
}
fn bo(buf: mtl.Buffer, off: usize) B {
    return .{ .buf = buf, .off = off };
}
fn t(x: wts.Tensor) B {
    return .{ .buf = x.buffer, .off = x.offset };
}
const A = B{ .args = true };

/// A matrix as affine_mm takes it.
fn mat(w: wts.Linear) struct { w: B, s: B, b: B, n: u32, k: u32 } {
    return .{ .w = bo(w.w, w.w_off), .s = bo(w.scales, w.s_off), .b = bo(w.biases, w.b_off), .n = @intCast(w.n), .k = @intCast(w.k) };
}

/// Stage timing: with a profile, each stage runs in its own command buffer and its GPU time is added to its slot.
pub const Stage = enum { embed, norm, proj_x, prep, proj_q, index, topk, absorb, attend, unembed, o_proj, route, experts, shared, dense, moe_add, head };
/// GLM_AX_SKIP_STAGES=a,b (timing only: the output is wrong): these stages' dispatches are not encoded, so a run's
/// time against a whole run's is what the stages cost.
var skip_mask: ?u32 = null;
fn skipMask() u32 {
    if (skip_mask) |v| return v;
    var mask: u32 = 0;
    if (std.c.getenv("GLM_AX_SKIP_STAGES")) |v| {
        var it = std.mem.splitScalar(u8, std.mem.span(v), ',');
        while (it.next()) |name| if (std.meta.stringToEnum(Stage, name)) |stg| {
            mask |= @as(u32, 1) << @intFromEnum(stg);
        };
    }
    skip_mask = mask;
    return mask;
}
pub const Profile = struct {
    gpu: [@typeInfo(Stage).@"enum".field_names.len]f64 = @splat(0),
    wall: f64 = 0,
    runs: usize = 0,
    // decode rows: distinct routed experts summed over MoE layers, and the layers counted (read once a stage's
    // command buffer has finished, so profile runs only)
    distinct: usize = 0,
    moe_layers: usize = 0,
};

const Enc = struct {
    e: mtl.ComputeEncoder,
    cb: mtl.CommandBuffer,
    m: *const Model,
    s: *st.Scratch,
    prof: ?*Profile = null,
    /// The stage the next dispatches belong to; with `only`, the others are not encoded (the kernel bench).
    cur: Stage = .embed,
    only: ?Stage = null,
    dispatches: *usize,
    /// The encoder is concurrent: a dispatch waits for every earlier one (a barrier) unless `join` is set, which
    /// lets the next dispatch run beside the last (it reads and writes nothing the last writes).
    join: *bool,
    /// GPU seconds of the command buffers ended before the current one (tensor parallel's exchanges).
    before: f64 = 0,
    /// When the last host step's command buffer finished (ns; 0: none yet): the GPU is idle until the next commit.
    idle_from: u64 = 0,

    /// Tensor parallel: the GPU's idle since the last host step, at this commit.
    fn idleEnds(x: *const Enc) void {
        if (x.idle_from == 0) return;
        if (x.m.tpw) |w| w.idle.add(w.gpa, tp.FakePair.nowNs() - x.idle_from);
    }

    fn on(x: *const Enc) bool {
        if (x.only) |o| if (o != x.cur) return false;
        if (skipMask() & (@as(u32, 1) << @intFromEnum(x.cur)) != 0) return false;
        x.dispatches.* += 1;
        if (x.join.*) x.join.* = false else x.e.barrier();
        return true;
    }

    /// The next dispatch may run beside the last one.
    fn beside(x: *const Enc) void {
        if (x.only == null) x.join.* = true;
    }

    /// The dispatches from here on are stage `next`'s; with a profile, the stage before ends its own command buffer.
    fn mark(x: *Enc, next: Stage) !void {
        defer x.cur = next;
        const p = x.prof orelse return;
        x.e.end();
        x.cb.commit();
        x.cb.wait();
        if (x.cb.failure()) |msg| {
            std.log.err("glm_ax forward ({s}): {s}", .{ @tagName(x.cur), msg });
            return error.GpuFailed;
        }
        p.gpu[@intFromEnum(x.cur)] += x.cb.gpuSeconds();
        x.cb = x.m.queue.commandBuffer();
        x.e = x.cb.compute(.concurrent);
    }

    /// Tensor parallel: the exchange point after an FFN. The encoder ends and its command buffer runs; this rank's
    /// fp32 partial (m.pair's part, `n` rows, written by gx_tp_partial) goes to the pair, which sums the ranks'
    /// partials into it in rank order; the sum is added into the fp32 residual here (both ranks alike), and a new
    /// command buffer continues.
    fn exchange(x: *Enc, n: usize) !void {
        const p = x.m.pair orelse return error.GlmTpNeedsPair;
        const w = x.m.tpw orelse return error.GlmTpNeedsPair;
        try x.flush();
        const total = try w.sum(p, n);
        for (x.s.resid.slice(f32, n * x.m.config.hidden), total) |*r, v| r.* += v;
        x.reopen();
    }

    /// The encoder ends and its command buffer runs to completion (an exchange point, or a dump's read).
    fn flush(x: *Enc) !void {
        if (fast_sync == null) fast_sync = std.c.getenv("GLM_AX_TP_FAST_SYNC") != null;
        if (fast_sync.? and x.prof == null and x.only == null) if (x.m.tpw) |w| {
            // the step's last dispatch stores its number in a shared word; the host spins on the word
            w.fence_seq +%= 1;
            const seq = w.fence_seq;
            x.e.barrier();
            x.e.setPipeline(x.m.tpk[12]);
            x.e.setBuffer(w.fence, 0, 0);
            x.e.setValue(FenceArgs{ .seq = seq }, 1);
            x.e.dispatchThreads(mtl.Size.of(1, 1, 1), mtl.Size.of(1, 1, 1));
            x.e.end();
            x.idleEnds();
            const c0 = tp.FakePair.nowNs();
            x.cb.commit();
            const word: *const u32 = &w.fence.slice(u32, 4)[0];
            var spins: u64 = 0;
            while (@atomicLoad(u32, word, .acquire) != seq) {
                spins += 1;
                if (spins % (1 << 18) == 0) {
                    const cs = x.cb.status();
                    if (cs == .@"error" or (cs == .completed and @atomicLoad(u32, word, .acquire) != seq)) {
                        std.log.err("glm_ax forward ({s}, at a fast host step): {s}", .{ @tagName(x.cur), x.cb.failure() orelse "no fence word" });
                        if (x.m.pair) |p| p.abort();
                        return error.GpuFailed;
                    }
                }
                std.atomic.spinLoopHint();
            }
            x.idle_from = tp.FakePair.nowNs();
            w.cb_wall.add(w.gpa, x.idle_from - c0);
            return;
        };
        x.e.end();
        x.idleEnds();
        const c0 = tp.FakePair.nowNs();
        x.cb.commit();
        hostWait(x.cb);
        x.idle_from = tp.FakePair.nowNs();
        if (x.m.tpw) |w| {
            w.cb_wall.add(w.gpa, x.idle_from - c0);
            w.cb_gpu.add(w.gpa, @intFromFloat(x.cb.gpuSeconds() * 1e9));
        }
        if (x.cb.failure()) |msg| {
            std.log.err("glm_ax forward ({s}, at a host step): {s}", .{ @tagName(x.cur), msg });
            if (x.m.pair) |p| p.abort();
            return error.GpuFailed;
        }
        const gpu = x.cb.gpuSeconds();
        x.before += gpu;
        if (x.prof) |pr| pr.gpu[@intFromEnum(x.cur)] += gpu;
    }

    /// A new command buffer and encoder after `flush`.
    fn reopen(x: *Enc) void {
        x.cb = x.m.queue.commandBuffer();
        x.e = x.cb.compute(.concurrent);
        x.join.* = false;
    }

    /// Tensor parallel: this rank's FFN partial into the pair's buffer (fp32: the routed picks weighted by the
    /// router, `picks` of them a row, plus `shared`; a dense layer: picks 0, its MLP's rows in `shared`), the
    /// exchange, then the next layer's input norm of the summed residual into s.x (none after the last layer).
    const PairArgs = extern struct { rows: u32, width: u32, x: u32, picks: u32, eps: f32, pad0: f32 = 0, pad1: f32 = 0, pad2: f32 = 0 };

    fn tpCombine(x: *Enc, n: usize, picks: u32, shared: mtl.Buffer, next: ?wts.Tensor) !void {
        const tw = x.m.tpw orelse return error.GlmTpNeedsPair;
        const pair_p = x.m.pair orelse return error.GlmTpNeedsPair;
        const s = x.s;
        const c = &x.m.config;
        const use_bf16 = n > st.window_rows and std.c.getenv("GLM_AX_TP_FP32") == null;
        // prompt chunks spin in the encoder too (bf16 payload): a chunk stays one command buffer. Measured at 32k with
        // no residency set: 776 tok/s with an encoder break an exchange. GLM_AX_TP_EVENT=1: the SharedEvent hand-off;
        // GLM_AX_TP_CHUNK_EVENT=1: for prompt chunks only
        const want_spin = std.c.getenv("GLM_AX_TP_EVENT") == null and (!use_bf16 or std.c.getenv("GLM_AX_TP_CHUNK_EVENT") == null);
        const elem_bytes: usize = if (use_bf16) 2 else 4;
        const xbytes = n * c.hidden * elem_bytes;
        if (try pair_p.gpuBegin(xbytes, want_spin)) |slot| {
            tw.stats.n[0] += 1;
            tw.stats.bytes[0] += xbytes;
            const pa = PairArgs{ .rows = @intCast(n), .width = c.hidden, .x = @truncate(slot.x), .picks = picks, .eps = c.eps };
            // 1. Write partial directly into RDMA send slot (zero memcpy)
            if (use_bf16) {
                if (x.on()) {
                    x.e.setPipeline(x.m.tpk[7]); // gx_tp_partial_bf16
                    x.e.setBuffer(slot.wbuf, slot.send_off, 0);
                    x.e.setBuffer(s.ey, 0, 1);
                    x.e.setBuffer(s.wts, 0, 2);
                    x.e.setBuffer(shared, 0, 3);
                    x.e.setValue(pa, 4);
                    x.e.dispatchThreads(mtl.Size.of(c.hidden, n, 1), mtl.Size.of(256, 1, 1));
                }
            } else {
                x.own(.tp_partial, .{ .rows = @intCast(n), .width = c.hidden, .heads = picks }, &.{ bo(slot.wbuf, slot.send_off), b(s.ey), b(s.wts), b(shared), A }, .{ c.hidden, n, 1 }, .{ 256, 1, 1 }, false);
            }
            if (slot.spin) {
                // 2a. In-encoder 32-bit atomic_uint spin-wait (core/pair.metal style: zero encoder breaks, zero GPU yield)
                if (next) |w| {
                    if (x.on()) {
                        x.e.setPipeline(x.m.tpk[if (use_bf16) 13 else 10]); // gx_pair_add_rms_spin(_bf16)
                        x.e.setBuffer(slot.wbuf, slot.sync_off, 0);
                        x.e.setBuffer(slot.wbuf, slot.flag_off, 1);
                        x.e.setBuffer(slot.wbuf, slot.send_off, 2);
                        x.e.setBuffer(slot.wbuf, slot.recv_off, 3);
                        x.e.setBuffer(s.resid, 0, 4);
                        x.e.setBuffer(w.buffer, w.offset, 5);
                        x.e.setBuffer(s.x, 0, 6);
                        x.e.setValue(pa, 7);
                        x.e.dispatchGroups(mtl.Size.of(n, 1, 1), mtl.Size.of(256, 1, 1));
                    }
                } else {
                    if (x.on()) {
                        x.e.setPipeline(x.m.tpk[if (use_bf16) 14 else 11]); // gx_pair_add_spin(_bf16)
                        x.e.setBuffer(slot.wbuf, slot.sync_off, 0);
                        x.e.setBuffer(slot.wbuf, slot.flag_off, 1);
                        x.e.setBuffer(slot.wbuf, slot.send_off, 2);
                        x.e.setBuffer(slot.wbuf, slot.recv_off, 3);
                        x.e.setBuffer(s.resid, 0, 4);
                        x.e.setValue(pa, 5);
                        x.e.dispatchGroups(mtl.Size.of(n, 1, 1), mtl.Size.of(256, 1, 1));
                    }
                }
                return;
            }
            // 2b. In-CB MTLSharedEvent hand-off (prefill large payload): end encoder, signal posted(x), wait landed(x), reopen encoder
            const mode = x.e.dispatchType();
            x.e.end();
            x.cb.signal(slot.posted, slot.x);
            x.cb.waitFor(slot.landed, slot.x);
            x.e = x.cb.compute(mode);
            x.join.* = false;
            // 3. Rank-ordered sum + fused RMSNorm (or final add)
            if (next) |w| {
                if (x.on()) {
                    x.e.setPipeline(x.m.tpk[if (use_bf16) 8 else 5]); // gx_pair_add_rms(_bf16)
                    x.e.setBuffer(slot.wbuf, slot.send_off, 0);
                    x.e.setBuffer(slot.wbuf, slot.recv_off, 1);
                    x.e.setBuffer(s.resid, 0, 2);
                    x.e.setBuffer(w.buffer, w.offset, 3);
                    x.e.setBuffer(s.x, 0, 4);
                    x.e.setValue(pa, 5);
                    x.e.dispatchGroups(mtl.Size.of(n, 1, 1), mtl.Size.of(256, 1, 1));
                }
            } else {
                if (x.on()) {
                    x.e.setPipeline(x.m.tpk[if (use_bf16) 9 else 6]); // gx_pair_add(_bf16)
                    x.e.setBuffer(slot.wbuf, slot.send_off, 0);
                    x.e.setBuffer(slot.wbuf, slot.recv_off, 1);
                    x.e.setBuffer(s.resid, 0, 2);
                    x.e.setValue(pa, 3);
                    x.e.dispatchThreads(mtl.Size.of(c.hidden, n, 1), mtl.Size.of(256, 1, 1));
                }
            }
            return;
        }
        x.own(.tp_partial, .{ .rows = @intCast(n), .width = c.hidden, .heads = picks }, &.{ b(tw.part), b(s.ey), b(s.wts), b(shared), A }, .{ c.hidden, n, 1 }, .{ 256, 1, 1 }, false);
        try x.exchange(n);
        if (next) |w| x.norm(b(s.resid), w, b(s.x), n, 0, 0);
    }

    fn bindAll(x: Enc, args: anytype, bufs: []const B) void {
        var slot: usize = 0;
        for (bufs) |r| {
            if (r.args) x.e.setValue(args, slot) else x.e.setBuffer(r.buf, r.off, slot);
            slot += 1;
        }
    }

    fn glue(x: Enc, g: Glue, args: Args, bufs: []const B, grid: [3]usize, group: [3]usize, groups: bool) void {
        if (!x.on()) return;
        x.e.setPipeline(x.m.pipe(g));
        x.bindAll(args, bufs);
        const g3 = mtl.Size.of(grid[0], grid[1], grid[2]);
        const t3 = mtl.Size.of(group[0], group[1], group[2]);
        if (groups) x.e.dispatchGroups(g3, t3) else x.e.dispatchThreads(g3, t3);
    }

    fn own(x: Enc, g: Own, args: GArgs, bufs: []const B, grid: [3]usize, group: [3]usize, groups: bool) void {
        if (!x.on()) return;
        x.e.setPipeline(x.m.kernel(g));
        x.bindAll(args, bufs);
        const g3 = mtl.Size.of(grid[0], grid[1], grid[2]);
        const t3 = mtl.Size.of(group[0], group[1], group[2]);
        if (groups) x.e.dispatchGroups(g3, t3) else x.e.dispatchThreads(g3, t3);
    }

    fn project(x: Enc, w: wts.Linear, in: mtl.Buffer, in_off: usize, out: mtl.Buffer, out_off: usize, n_rows: usize) !void {
        if (!x.on()) return;
        if (n_rows > st.window_rows or n_rows >= mm_from) {
            // a prompt chunk, or a verify window of mm_from rows or more: each group's row sums, then the tensor-unit
            // product (each weight read once for every row; the row kernels re-read it a pair of rows at a time)
            affine_mm.rowSums(x.e, x.m.mm, @intCast(w.group), bo(in, in_off), b(x.s.sums), @intCast(n_rows), @intCast(w.k));
            x.e.barrier();
            const mg = @import("model.zig").mm_groups;
            if (x.m.mmg != null and w.k >= mg.dense_from and w.bits == 4 and w.group == 64 and n_rows > st.window_rows) {
                mg.dense(x.e, x.m.mmg.?, bo(in, in_off), b(x.s.sums), mat(w), bo(out, out_off), @intCast(n_rows), .{ .x_row = @intCast(w.k), .y_row = @intCast(std.mem.alignForward(usize, w.n, 64)) });
            } else affine_mm.dense(x.e, x.m.mm, bo(in, in_off), b(x.s.sums), mat(w), bo(out, out_off), @intCast(n_rows));
            return;
        }
        // GLM_AX_SPLIT_ROWS=1: a 2-4 row window as one-row launches side by side (the one-row kernel's occupancy)
        if (n_rows > 1 and n_rows <= 4 and split_rows) {
            const one = try rows.call(&x.m.rows, w, 1, false);
            for (0..n_rows) |r| {
                if (r > 0) {
                    x.dispatches.* += 1;
                }
                x.e.setPipeline(one.pipeline);
                x.e.setBuffer(in, in_off + r * w.k * 2, 0);
                x.e.setBuffer(w.w, w.w_off, 1);
                x.e.setBuffer(w.scales, w.s_off, 2);
                x.e.setBuffer(w.biases, w.b_off, 3);
                x.e.setValue(one.dims, 4);
                x.e.setBuffer(out, out_off + r * w.n * 2, 5);
                x.e.dispatchGroups(mtl.Size.of(one.groups, 1, 1), mtl.Size.of(one.threads, 1, 1));
            }
            return;
        }
        const call = try rows.call(&x.m.rows, w, n_rows, false);
        // GLM_AX_C1=1: every decode window through gx_proj_c1 (a simdgroup a column, one arithmetic for every width)
        if (c1 and w.bits == 4 and w.group == 64 and w.k % 1024 == 0 and w.n % 4 == 0) {
            x.e.setPipeline(x.m.moe_rows[if (c8) 8 else 7]);
            x.e.setBuffer(in, in_off, 0);
            x.e.setBuffer(w.w, w.w_off, 1);
            x.e.setBuffer(w.scales, w.s_off, 2);
            x.e.setBuffer(w.biases, w.b_off, 3);
            x.e.setValue(call.dims, 4);
            x.e.setBuffer(out, out_off, 5);
            if (c8) x.e.dispatchGroups(mtl.Size.of((w.n + 7) / 8, 1, 1), mtl.Size.of(256, 1, 1)) else x.e.dispatchGroups(mtl.Size.of(w.n / 4, 1, 1), mtl.Size.of(128, 1, 1));
            return;
        }
        // GLM_AX_K4=1: every decode window through gx_proj_k4 (K split four ways a threadgroup, one arithmetic for
        // every width)
        if (k4 and w.bits == 4 and w.group == 64 and w.k % 2048 == 0 and w.n % 4 == 0) {
            x.e.setPipeline(x.m.moe_rows[if (k4_rows) 6 else 5]);
            x.e.setBuffer(in, in_off, 0);
            x.e.setBuffer(w.w, w.w_off, 1);
            x.e.setBuffer(w.scales, w.s_off, 2);
            x.e.setBuffer(w.biases, w.b_off, 3);
            x.e.setValue(call.dims, 4);
            x.e.setBuffer(out, out_off, 5);
            x.e.dispatchGroups(mtl.Size.of(w.n / 4, 1, 1), mtl.Size.of(128, 1, 1));
            return;
        }
        // verify windows of mr_from rows or more: gx_rows_mr, every weight read once for up to 8 rows (the one-row
        // kernel's bits); the core's row kernels read the weights again for every pair of rows
        if (n_rows >= mr_from and w.bits == 4 and w.group == 64) {
            x.e.setPipeline(x.m.moe_rows[4]);
            x.e.setBuffer(in, in_off, 0);
            x.e.setBuffer(w.w, w.w_off, 1);
            x.e.setBuffer(w.scales, w.s_off, 2);
            x.e.setBuffer(w.biases, w.b_off, 3);
            x.e.setValue(call.dims, 4);
            x.e.setBuffer(out, out_off, 5);
            x.e.dispatchGroups(mtl.Size.of((w.n + 7) / 8, 1, 1), mtl.Size.of(64, 1, 1));
            return;
        }
        x.e.setPipeline(call.pipeline);
        x.e.setBuffer(in, in_off, 0);
        x.e.setBuffer(w.w, w.w_off, 1);
        x.e.setBuffer(w.scales, w.s_off, 2);
        x.e.setBuffer(w.biases, w.b_off, 3);
        x.e.setValue(call.dims, 4);
        x.e.setBuffer(out, out_off, 5);
        x.e.dispatchGroups(mtl.Size.of(call.groups, 1, 1), mtl.Size.of(call.threads, 1, 1));
    }

    fn experts(x: Enc, w: rows.Experts, in: mtl.Buffer, out: mtl.Buffer, ids: mtl.Buffer, slots: usize) !void {
        if (!x.on()) return;
        const call = try rows.callIndexed(&x.m.rows, w, slots, false);
        x.e.setPipeline(call.pipeline);
        x.e.setBuffer(in, 0, 0);
        x.e.setBuffer(w.one.w, w.one.w_off, 1);
        x.e.setBuffer(w.one.scales, w.one.s_off, 2);
        x.e.setBuffer(w.one.biases, w.one.b_off, 3);
        x.e.setValue(call.dims, 4);
        x.e.setBuffer(out, 0, 5);
        x.e.setBuffer(ids, 0, 6);
        x.e.dispatchGroups(mtl.Size.of(call.groups, slots, 1), mtl.Size.of(call.threads, 1, 1));
    }

    /// `batch` matrices [n, k] back to back in w, one a head: y[r, head] = x[r, head, :k] W_head^T on the tensor units.
    fn heads(x: Enc, w: wts.Linear, in: mtl.Buffer, in_stride: usize, out: mtl.Buffer, out_stride: usize, n_rows: usize, batch: usize) void {
        if (!x.on()) return;
        if (n_rows <= st.window_rows and n_rows < mm_from) {
            // decode rows: each head's weights read once for every row, one launch (gx_heads_gemv)
            x.e.setPipeline(x.m.kernel(.heads_gemv));
            x.e.setBuffer(in, 0, 0);
            x.e.setBuffer(w.w, w.w_off, 1);
            x.e.setBuffer(w.scales, w.s_off, 2);
            x.e.setBuffer(w.biases, w.b_off, 3);
            x.e.setValue(GArgs{ .rows = @intCast(n_rows), .heads = @intCast(batch), .width = @intCast(w.k), .stride = @intCast(w.n), .in_stride = @intCast(in_stride), .score_stride = @intCast(out_stride) }, 4);
            x.e.setBuffer(out, 0, 5);
            x.e.dispatchGroups(mtl.Size.of(w.n / 4, batch, 1), mtl.Size.of(128, 1, 1));
            return;
        }
        const rows_: u32 = @intCast(n_rows);
        const bt: u32 = @intCast(batch);
        affine_mm.rowSumsAt(x.e, x.m.mm, @intCast(w.group), b(in), b(x.s.sums), rows_ * bt, @intCast(w.k), @intCast(in_stride));
        x.e.barrier();
        affine_mm.denseBatch(x.e, x.m.mm, b(in), b(x.s.sums), mat(w), b(out), rows_, bt, .{
            .x_row = @intCast(batch * in_stride),
            .y_row = @intCast(batch * out_stride),
            .sums_row = @intCast(batch),
            .x_batch = @intCast(in_stride),
            .y_batch = @intCast(out_stride),
            .sums_batch = 1,
            .w_batch = @intCast(w.n),
        });
    }

    fn norm(x: Enc, resid: B, w: wts.Tensor, out: B, n: usize, in_stride: usize, out_stride: usize) void {
        const c = &x.m.config;
        x.own(.norm, .{ .rows = @intCast(n), .width = c.hidden, .stride = @intCast(out_stride), .in_stride = @intCast(in_stride), .eps = c.eps }, &.{ resid, t(w), A, out }, .{ n, 1, 1 }, .{ norm_threads, 1, 1 }, true);
    }

    fn add(x: Enc, y: mtl.Buffer, n: usize) void {
        const c = &x.m.config;
        x.own(.add, .{ .rows = @intCast(n), .width = c.hidden }, &.{ b(x.s.resid), b(y), A }, .{ c.hidden, n, 1 }, .{ 256, 1, 1 }, false);
    }
};

/// Beyond the cache: every row's logits (s.logits_all) or the last's, the rows after the final norm (`hidden`, bf16).
pub const Out = struct {
    all: bool = false,
    hidden: ?B = null,
    head: bool = true,
    profile: ?*Profile = null,
    only: ?Stage = null,
    dispatches: ?*usize = null,
    gpu: ?*f64 = null,
    /// Encode only: the step's command buffer, retained and not committed, into `pending`; its ids are written by
    /// `Pending.commit` (positions from `start`).
    pending: ?*Pending = null,
    start: ?usize = null,
    /// A drafter's features: after each tapped layer, every row's residual (bf16) at row r's taps slot of `taps`.
    taps: ?B = null,
};

/// A decode step encoded ahead: its command buffer (retained) and the ids buffer its embed reads.
pub const Pending = struct {
    cb: mtl.CommandBuffer = undefined,
    ids: mtl.Buffer = undefined,
    start: usize = 0,
    n: usize = 0,
    /// Encoded with every row's logits (a verify window's) rather than the last row's into the cache.
    all: bool = false,
    /// The GPU seconds once waited.
    gpu: f64 = 0,
    live: bool = false,
    /// Tandem: nothing encoded; the step runs through the pipeline at commit (its outcome returned by wait).
    deferred: ?Deferred = null,
    failed: ?anyerror = null,

    pub const Deferred = struct { m: *const Model, s: *st.Scratch, cache: *st.Cache, out: Out };

    /// Write the step's tokens and commit it.
    pub fn commit(p: *Pending, tokens: []const u32) void {
        std.debug.assert(p.live and tokens.len == p.n);
        if (p.deferred) |d| {
            var o = d.out;
            o.pending = null;
            o.start = p.start;
            p.failed = null;
            (if (d.m.link != null) tandem.run(d.m, d.s, d.cache, tokens, o) else run(d.m, d.s, d.cache, tokens, o)) catch |err| {
                p.failed = err;
            };
            p.gpu = d.s.last_gpu;
            return;
        }
        @memcpy(p.ids.slice(u32, p.n), tokens);
        p.cb.commit();
    }

    /// Wait for a committed step; the buffer is released.
    pub fn wait(p: *Pending) !void {
        if (p.deferred != null) {
            defer p.drop();
            if (p.failed) |err| return err;
            return;
        }
        defer p.drop();
        p.cb.wait();
        p.gpu = p.cb.gpuSeconds();
        if (p.cb.failure()) |msg| {
            std.log.err("glm_ax forward: {s}", .{msg});
            return error.GpuFailed;
        }
    }

    /// Give up an encoded step (never committed, or done).
    pub fn drop(p: *Pending) void {
        if (p.live and p.deferred == null) p.cb.release();
        p.live = false;
        p.deferred = null;
    }
};

fn rowTable(s: *st.Scratch, c: *const cfg.Config, start: usize, n: usize) void {
    for (s.rowtab.slice(st.Row, n), 0..) |*r, i| r.* = .{ .pos = @intCast(start + i), .list = @intCast(i * c.i_topk) };
}

/// One stream's rows of a batched forward: `n` rows at positions `start`.. of its own caches.
pub const Seg = struct { cache: *st.Cache, start: usize, n: usize };

/// `ids` at positions cache.len.. through the model: keys into the cache (len unmoved), logits out.
pub fn run(m: *const Model, s: *st.Scratch, cache: *st.Cache, ids: []const u32, out: Out) !void {
    const seg = [1]Seg{.{ .cache = cache, .start = out.start orelse cache.len, .n = ids.len }};
    return runSegs(m, s, &seg, ids, out);
}

/// Several streams' decode windows in one forward (GLM_AX_BATCH): their rows concatenated in `ids`, each segment's
/// keys into its own caches; every row's logits into s.logits_all (out.all), each segment's normed rows into its
/// cache's `hidden` (out.hidden set, any buffer). Row-wise work (projections, experts) runs over all rows at once.
pub fn runMany(m: *const Model, s: *st.Scratch, segs: []const Seg, ids: []const u32, out: Out) !void {
    return runSegs(m, s, segs, ids, out);
}

/// The forward's env switches, read at the first forward.
fn readFlags(m: *const Model) void {
    if (!split_read) {
        split_rows = std.c.getenv("GLM_AX_SPLIT_ROWS") != null;
        if (std.c.getenv("GLM_AX_MM_FROM")) |v| mm_from = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 99;
        k4 = std.c.getenv("GLM_AX_K4") != null;
        c1 = std.c.getenv("GLM_AX_C1") != null;
        c8 = std.c.getenv("GLM_AX_C8") != null;
        k4_rows = std.c.getenv("GLM_AX_K4_ROWS") != null;
        if (std.c.getenv("GLM_AX_MR_FROM")) |v| mr_from = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 99;
        decode_nax = std.c.getenv("GLM_AX_DECODE_NAX") != null;
        if (std.c.getenv("GLM_AX_NAX_SGS")) |v| {
            const g = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 4;
            if ((g == 2 or g == 4 or g == 8) and 32 * g <= m.index_nax.maxThreads()) nax_sgs_prompt = g;
        }
        if (!m.tp.on()) if (std.c.getenv("GLM_AX_SEL_DUMP")) |path| {
            sel_dump = tp.Dump.open(path) catch null;
        };
        split_read = true;
    }
}

/// A prompt chunk's MTP pass committed and not yet waited for (mtpAsync): the first token is drawn while it runs.
/// Every forward waits for it (settle) before it writes a scratch's host-side rows (ids, rows table) or reads results
/// back; the GPU runs command buffers of the one queue in commit order, so the kernels' data is unchanged.
var inflight: ?mtl.CommandBuffer = null;

/// Wait for the MTP pass left in flight (none: nothing to do); its failure is this call's.
pub fn settle() !void {
    const cb = inflight orelse return;
    inflight = null;
    defer cb.release();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("glm_ax forward (a prompt's MTP pass, waited late): {s}", .{msg});
        return error.GpuFailed;
    }
}

/// Whether a command buffer encoded ahead and not yet committed can no longer be committed: Metal 4 hands its slot
/// to a later command buffer once the ring of slots has gone round.
pub fn stale(cb: mtl.CommandBuffer) bool {
    const sl = cb.m4 orelse return false;
    return sl.use != cb.use or !sl.open;
}

fn runSegs(m: *const Model, s: *st.Scratch, segs: []const Seg, ids: []const u32, out: Out) !void {
    const cache = segs[0].cache;
    readFlags(m);
    try settle();
    const c = &m.config;
    const n = ids.len;
    const start = segs[0].start;
    if (n == 0 or n > s.rows or (out.all and n > st.window_rows)) return error.GlmRowsExceeded;
    if (segs.len > 1 and (n > st.window_rows or out.taps != null or out.pending != null)) return error.UnsupportedGlmBatch;
    var total: usize = 0;
    for (segs) |g| {
        if (g.start + g.n > g.cache.capacity or g.cache.capacity > s.capacity) return error.GlmContextFull;
        total += g.n;
    }
    if (total != n) return error.InvalidGlmBatch;
    if (m.tp.on()) {
        // tensor parallel: exchanges inside every layer (no step encoded ahead, one stream a forward; the rank's
        // buffers hold the rows)
        _ = m.pair orelse return error.GlmTpNeedsPair;
        const w = m.tpw orelse return error.GlmTpNeedsPair;
        if (n > w.rows) return error.GlmRowsExceeded;
        if (tp_serve.driver) |d| {
            // behind the server: a step encoded ahead runs at its commit (as tandem's), and rank 1 is told of
            // every forward before it is encoded here
            if (out.pending) |p| {
                if (segs.len > 1) return error.UnsupportedGlmTp;
                p.* = .{ .start = start, .n = n, .all = out.all, .live = true, .deferred = .{ .m = m, .s = s, .cache = cache, .out = out } };
                return;
            }
            if (segs.len > 1 and m.tp.kv_sharded) return error.UnsupportedGlmTp;
            try d.sendRun(s, segs, ids, out);
        } else if (out.pending != null or (segs.len > 1 and m.tp.kv_sharded)) return error.UnsupportedGlmTp;
    }
    for (ids) |id| if (id >= c.vocab) return error.InvalidGlmToken;
    if (m.link != null) {
        // tandem: this rank's blocks here, the others on the peer (several streams: micro-batches in turn)
        if (out.taps != null) return error.UnsupportedGlmTandem;
        if (segs.len > 1) return tandem.runMany(m, s, segs, ids, out);
        if (out.pending) |p| {
            // encoded ahead: nothing to encode here; the pipeline runs at commit
            p.* = .{ .start = start, .n = n, .all = out.all, .live = true, .deferred = .{ .m = m, .s = s, .cache = cache, .out = out } };
            return;
        }
        var o = out;
        o.start = start;
        return tandem.run(m, s, cache, ids, o);
    }
    if (out.pending == null) @memcpy(s.ids.slice(u32, n), ids);
    if (segs.len == 1) rowTable(s, c, start, n) else {
        var r0: usize = 0;
        for (segs) |g| {
            for (s.rowtab.slice(st.Row, n)[r0..][0..g.n], 0..) |*r, i| r.* = .{ .pos = @intCast(g.start + i), .list = @intCast((r0 + i) * c.i_topk) };
            r0 += g.n;
        }
    }
    run_start = nowNs();
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = m.queue.commandBuffer();
    var count: usize = 0;
    var join = false;
    var x = Enc{ .e = cb.compute(.concurrent), .cb = cb, .m = m, .s = s, .prof = out.profile, .only = out.only, .dispatches = out.dispatches orelse &count, .join = &join };
    embed(x, n);
    try encodeLayers(&x, segs, 0, m.weights.main, n, out.taps);
    try x.mark(.head);
    try encodeTail(&x, segs, n, out);
    try x.mark(.embed);
    if (out.pending) |p| {
        x.e.end();
        p.* = .{ .cb = x.cb.retain(), .ids = s.ids, .start = start, .n = n, .all = out.all, .live = true };
        return;
    }
    try finish(x);
    if (out.gpu) |g| g.* += x.before + x.cb.gpuSeconds();
    if (out.profile) |p| p.runs += 1;
}

/// Main layers [l0, l1) over the rows (s.ids's embeddings or the residual already in s.resid), each one's add fused
/// with the next layer's input norm (whether the next runs in this command buffer or a later one), a drafter's tapped
/// rows after each tapped layer.
fn encodeLayers(x: *Enc, segs: []const Seg, l0: usize, l1: usize, n: usize, taps: ?B) !void {
    const m = x.m;
    const s = x.s;
    const c = &m.config;
    const W = m.weights;
    for (W.layers[l0..l1], l0..) |l, i| {
        try layer(x, segs, l, i, n, i > 0, if (i + 1 < W.main) W.layers[i + 1].input_norm else null);
        if (taps) |tb| if (m.tap_at[i] >= 0 and x.on()) {
            x.e.setPipeline(m.df[@intFromEnum(@import("dflash2.zig").Kernel.tap)]);
            x.e.setBuffer(s.resid, 0, 0);
            x.e.setValue([4]u32{ @intCast(n), c.hidden, m.taps, @intCast(m.tap_at[i]) }, 1);
            x.e.setBuffer(tb.buf, tb.off, 2);
            x.e.dispatchThreads(mtl.Size.of(c.hidden, n, 1), mtl.Size.of(256, 1, 1));
        };
    }
}

/// After the last layer: the rows after the final norm (the head's input, and the draft head's, kept in `hidden` when
/// asked for) and the head's logits.
fn encodeTail(x: *Enc, segs: []const Seg, n: usize, out: Out) !void {
    const s = x.s;
    const W = x.m.weights;
    const h: usize = x.m.config.hidden;
    const cache = segs[0].cache;
    const normed = if (segs.len > 1) b(s.hid) else out.hidden orelse b(s.hid);
    if (out.head or out.hidden != null) {
        const w = W.norm orelse return error.GlmHasNoHead;
        if (segs.len > 1) {
            // every row into s.hid (the head's input), and each segment's rows into its cache's hidden beside it
            x.norm(b(s.resid), w, b(s.hid), n, 0, 0);
            var r0: usize = 0;
            for (segs) |g| {
                x.beside();
                x.norm(bo(s.resid, r0 * h * 4), w, b(g.cache.hidden), g.n, 0, 0);
                r0 += g.n;
            }
        } else if (out.all or out.hidden != null) x.norm(b(s.resid), w, normed, n, 0, 0) else x.norm(bo(s.resid, (n - 1) * h * 4), w, bo(normed.buf, normed.off + (n - 1) * h * 2), 1, 0, 0);
    }
    if (out.head) {
        const head = W.head orelse return error.GlmHasNoHead;
        if (out.all) try x.project(head, normed.buf, normed.off, s.logits_all, 0, n) else try x.project(head, normed.buf, normed.off + (n - 1) * h * 2, cache.logits, 0, 1);
    }
}

/// One Mac, a prompt chunk in layer slices: `ids` at positions `start`.. through main layers [l0, l1) only, in one
/// command buffer run to completion. The first slice (l0 == 0) writes s.ids and s.rowtab and embeds; a later one
/// continues from what the slice before left in `s` (s.resid, s.x normed for layer l0, s.rowtab, s.keys), so nothing
/// else may run a forward on `s` between a chunk's slices. The slice ending at the last layer does `run`'s tail
/// (`out`'s all, head and hidden). The kernels, their order and their data are `run`'s; only the commits differ, so
/// the rows are bit-identical to an unsliced pass's.
pub fn runSlice(m: *const Model, s: *st.Scratch, cache: *st.Cache, ids: []const u32, start: usize, l0: usize, l1: usize, out: Out) !void {
    const cb = try encodeSlice(m, s, cache, ids, start, l0, l1, out);
    cb.commit();
    try waitSlice(s, cb, out.gpu);
}

/// A committed slice (encodeSlice's) run to completion: its GPU seconds in s.last_gpu (and added to `gpu`), the
/// command buffer released.
pub fn waitSlice(s: *st.Scratch, cb: mtl.CommandBuffer, gpu: ?*f64) !void {
    defer cb.release();
    cb.wait();
    s.last_gpu = cb.gpuSeconds();
    if (gpu) |g| g.* += s.last_gpu;
    if (cb.failure()) |msg| {
        std.log.err("glm_ax forward (a prompt slice): {s}", .{msg});
        return error.GpuFailed;
    }
}

/// runSlice's command buffer, encoded only: retained, its encoder ended, not committed (the caller commits it, then
/// waitSlice). A slice from l0 > 0 writes nothing on the host, so it may be encoded while the slice before it runs
/// (the serve's encode-ahead); one from layer 0 writes s.ids and s.rowtab, so nothing may be running on `s` then.
pub fn encodeSlice(m: *const Model, s: *st.Scratch, cache: *st.Cache, ids: []const u32, start: usize, l0: usize, l1: usize, out: Out) !mtl.CommandBuffer {
    readFlags(m);
    try settle();
    const c = &m.config;
    const W = m.weights;
    const n = ids.len;
    if (m.link != null or m.tp.on() or out.pending != null or out.profile != null or out.only != null) return error.UnsupportedGlmSlice;
    if (l0 >= l1 or l1 > W.main) return error.InvalidGlmSlice;
    if (n == 0 or n > s.rows or (out.all and n > st.window_rows)) return error.GlmRowsExceeded;
    if (start + n > cache.capacity or cache.capacity > s.capacity) return error.GlmContextFull;
    if (l0 == 0) {
        for (ids) |id| if (id >= c.vocab) return error.InvalidGlmToken;
        @memcpy(s.ids.slice(u32, n), ids);
        rowTable(s, c, start, n);
    }
    const seg = [1]Seg{.{ .cache = cache, .start = start, .n = n }};
    run_start = nowNs();
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = m.queue.commandBuffer();
    var count: usize = 0;
    var join = false;
    var x = Enc{ .e = cb.compute(.concurrent), .cb = cb, .m = m, .s = s, .dispatches = out.dispatches orelse &count, .join = &join };
    if (l0 == 0) embed(x, n);
    try encodeLayers(&x, &seg, l0, l1, n, out.taps);
    if (l1 == W.main) try encodeTail(&x, &seg, n, out);
    x.e.end();
    return x.cb.retain();
}

/// GLM_AX_STEP_MS: how many layers a prompt chunk's next slice takes to last about `budget_ms`, from the measured ms a
/// layer a row (a running mean of the slices' and whole chunks' wall times, so it follows the context's growth).
pub const Slicer = struct {
    budget_ms: f64,
    /// ms a layer a row; seeded at 11 s for 8192 rows through 78 layers (GLM-5.3 on the M3 Ultra), a little over
    per_layer_row: f64 = 0.02,
    measured: bool = false,

    /// Layers for the next slice of `rows` rows, `left` layers to go (the MTP layer counted as one): at least 1; all
    /// of them when the rest would be a sliver past the budget's count.
    pub fn layers(z: *const Slicer, n_rows: usize, left: usize) usize {
        const per = z.per_layer_row * @as(f64, @floatFromInt(@max(n_rows, 1)));
        const fit: usize = @intFromFloat(@max(1, @round(z.budget_ms / @max(per, 1e-6)))); // nearest: floor ran 400 ms budgets at ~270 ms
        if (left <= fit + fit / 4) return left;
        return @max(1, @min(fit, left));
    }

    /// A pass of `rows` rows through `layers` layers took `ms` of wall time.
    pub fn observe(z: *Slicer, n_rows: usize, layers_run: usize, ms: f64) void {
        if (n_rows == 0 or layers_run == 0 or !(ms > 0)) return;
        const v = ms / (@as(f64, @floatFromInt(n_rows)) * @as(f64, @floatFromInt(layers_run)));
        z.per_layer_row = if (z.measured) 0.5 * z.per_layer_row + 0.5 * v else v;
        z.measured = true;
    }
};

/// The MTP layer on `tokens` and the normed bf16 `hidden` rows before them: its rows after the shared head norm into
/// s.hid (the next draft's hidden), the last row's logits in s.logits_all.
pub fn mtp(m: *const Model, s: *st.Scratch, cache: *st.Cache, hidden: B, tokens: []const u32, start: usize) !void {
    return mtpPass(m, s, cache, hidden, tokens, start, true);
}

/// `mtp` committed and left in flight (one Mac, no tensor parallel; else run to completion as mtp): a prompt chunk's
/// MTP pass, whose rows only the stream's next draft reads, so the first token is drawn while it runs. The next
/// forward (or settle) waits for it; the kernels and their data are mtp's.
pub fn mtpAsync(m: *const Model, s: *st.Scratch, cache: *st.Cache, hidden: B, tokens: []const u32, start: usize) !void {
    return mtpPass(m, s, cache, hidden, tokens, start, m.link != null or m.tp.on());
}

fn mtpPass(m: *const Model, s: *st.Scratch, cache: *st.Cache, hidden: B, tokens: []const u32, start: usize, wait: bool) !void {
    try settle();
    // tandem: the MTP layer runs on the tail's rank
    if (m.link != null and !m.tail) return tandem.mtp(m, s, cache, hidden, tokens, start);
    const c = &m.config;
    const n = tokens.len;
    const head = m.weights.mtp orelse return error.GlmHasNoMtp;
    if (n == 0 or n > s.rows) return error.GlmRowsExceeded;
    if (start + n > cache.capacity) return error.GlmContextFull;
    if (m.tp.on()) {
        _ = m.pair orelse return error.GlmTpNeedsPair;
        const w = m.tpw orelse return error.GlmTpNeedsPair;
        if (n > w.rows) return error.GlmRowsExceeded;
        if (tp_serve.driver) |d| try d.sendMtp(s, cache, hidden, tokens, start);
    }
    @memcpy(s.ids.slice(u32, n), tokens);
    rowTable(s, c, start, n);
    const h: usize = c.hidden;
    const nr: u32 = @intCast(n);
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    run_start = nowNs();
    const cb = m.queue.commandBuffer();
    var count: usize = 0;
    var join = false;
    var x = Enc{ .e = cb.compute(.concurrent), .cb = cb, .m = m, .s = s, .dispatches = &count, .join = &join };
    embed(x, n);
    x.norm(b(s.resid), head.enorm, b(s.cat), n, 0, 2 * h);
    x.own(.norm16, .{ .rows = nr, .width = c.hidden, .stride = @intCast(2 * h), .eps = c.eps }, &.{ hidden, t(head.hnorm), A, bo(s.cat, h * 2) }, .{ n, 1, 1 }, .{ 256, 1, 1 }, true);
    try x.project(head.eh, s.cat, 0, s.y, 0, n);
    x.glue(.widen, Args{ .rows = nr, .width = c.hidden }, &.{ b(s.resid), b(s.y), A }, .{ h, n, 1 }, .{ 256, 1, 1 }, false);
    const i = m.weights.main;
    const seg = [1]Seg{.{ .cache = cache, .start = start, .n = n }};
    try layer(&x, &seg, m.weights.layers[i], c.layers, n, false, null);
    x.norm(b(s.resid), head.norm, b(s.hid), n, 0, 0);
    try x.project(m.weights.head orelse return error.GlmHasNoHead, s.hid, (n - 1) * h * 2, s.logits_all, 0, 1);
    if (wait) return finish(x);
    x.e.end();
    const held = x.cb.retain();
    held.commit();
    inflight = held;
}

/// Embeddings of s.ids's first n into the fp32 residual.
fn embed(x: Enc, n: usize) void {
    const c = &x.m.config;
    const E = x.m.weights.embed;
    const args = Args{ .rows = @intCast(n), .width = c.hidden, .bits = E.bits, .group = @intCast(E.group) };
    x.glue(.embed, args, &.{ b(x.s.ids), bo(E.w, E.w_off), bo(E.scales, E.s_off), bo(E.biases, E.b_off), A, b(x.s.resid) }, .{ c.hidden, n, 1 }, .{ 256, 1, 1 }, false);
}

/// Where finish's wall time goes (ns, summed since the last read): encoding before the commit, the wait for the
/// GPU, the GPU times' read and the failure check (Metal 4 waits for the commit's feedback in the last two).
pub var split: struct { runs: u64 = 0, encode: u64 = 0, wait: u64 = 0, times: u64 = 0, failure: u64 = 0 } = .{};
pub var run_start: i128 = 0;

fn nowNs() i128 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i128, ts.sec) * 1_000_000_000 + ts.nsec;
}

fn finish(x: Enc) !void {
    x.e.end();
    x.idleEnds();
    const t0 = nowNs();
    x.cb.commit();
    x.cb.wait();
    const t1 = nowNs();
    x.s.last_gpu = x.before + x.cb.gpuSeconds();
    const t2 = nowNs();
    defer {
        const t3 = nowNs();
        split.runs += 1;
        if (run_start != 0) split.encode += @intCast(@max(0, t0 - run_start));
        split.wait += @intCast(t1 - t0);
        split.times += @intCast(t2 - t1);
        split.failure += @intCast(t3 - t2);
    }
    if (x.cb.failure()) |msg| {
        std.log.err("glm_ax forward: {s}", .{msg});
        return error.GpuFailed;
    }
}

/// Decoder layer `l` with cache slot `i` over rows at positions start..: attention, then the MLP or the experts.
/// `normed`: s.x already holds the rows after this layer's input norm (the layer before fused it); `next`: the
/// following layer's input norm, fused into this layer's last residual add (null: a plain add).
fn layer(x: *Enc, segs: []const Seg, l: wts.Layer, i: usize, n: usize, normed: bool, next: ?wts.Tensor) !void {
    const m = x.m;
    const s = x.s;
    const c = &m.config;
    const h: usize = c.hidden;
    const nr: u32 = @intCast(n);
    try x.mark(.norm);
    if (!normed) x.norm(b(s.resid), l.input_norm, b(s.x), n, 0, 0);
    try attention(x, segs, l.attn, i, n);
    try x.mark(.norm);
    // tensor parallel: o_proj's partial over this rank's heads, summed at an exchange, then the post-attention norm
    if (m.tp.on()) try x.tpCombine(n, 0, s.y, l.post_norm) else x.own(.add_norm, .{ .rows = nr, .width = c.hidden, .eps = c.eps }, &.{ b(s.resid), b(s.y), t(l.post_norm), A, b(s.x) }, .{ n, 1, 1 }, .{ norm_threads, 1, 1 }, true);
    switch (l.ffn) {
        .dense => |d| {
            try x.mark(.dense);
            try mlp(x.*, d, s, s.y, n, c.dense_inter);
            if (m.tp.on()) try x.tpCombine(n, 0, s.y, next) else if (next) |w| x.own(.add_norm, .{ .rows = nr, .width = c.hidden, .eps = c.eps }, &.{ b(s.resid), b(s.y), t(w), A, b(s.x) }, .{ n, 1, 1 }, .{ norm_threads, 1, 1 }, true) else x.add(s.y, n);
        },
        .moe => |e| {
            try x.mark(.route);
            if (n > st.window_rows and x.on()) {
                // a prompt chunk: every row's logits in one bf16 tensor-unit GEMM, then every row's top-k at once
                x.dispatches.* += 1;
                const E: usize = c.experts;
                const H: usize = c.hidden;
                const tn = (E + 127) / 128;
                const tm = (n + 63) / 64;
                x.e.setPipeline(m.gemm[@as(usize, @intFromBool(n % 64 == 0)) * 2 + @intFromBool(E % 128 == 0)]);
                x.e.setBuffer(s.x, 0, 0);
                x.e.setBuffer(e.gate_w.buffer, e.gate_w.offset, 1);
                var p: [16]i32 = @splat(0);
                for ([_]usize{ n, E, H, H, H, E, tn, tm, 2, H / 256 }, 0..) |v, j| p[j] = @intCast(v);
                x.e.setBytes(std.mem.asBytes(&p), 2);
                x.e.setBuffer(s.logits16, 0, 3);
                x.e.dispatchThreads(mtl.Size.of(tn * 4 * 32, (tm + 3) / 4 * 4, 2), mtl.Size.of(32, 4, 2));
                x.own(.route_rows, .{ .width = c.experts, .heads = c.topk, .scale = c.routed_scale }, &.{ b(s.logits16), b(e.bias), A, b(s.pick), b(s.wts) }, .{ n, 1, 1 }, .{ c.experts, 1, 1 }, true);
            }
            // GLM_AX_MOE_FUSED=1, decode: the nine experts' gate/up/SwiGLU in one launch and their down in another
            // (its kernels read an expert's channels 512 at a time: a tensor-parallel share that is no multiple of 512
            // takes the unfused path)
            const fused = n <= st.window_rows and std.c.getenv("GLM_AX_MOE_FUSED") != null and c.moe_inter % 512 == 0;
            // decode with no stage filter: the shared expert's three launches run beside the routed path's
            const interleave = n <= st.window_rows and x.only == null and !fused;
            // GLM_AX_SKIP_SHARED=1 (timing only, wrong output): no shared expert, its marginal cost in a whole step
            const skip_shared = std.c.getenv("GLM_AX_SKIP_SHARED") != null;
            var r0: usize = 0;
            while (n <= st.window_rows and r0 < n and x.on()) : (r0 += st.window_rows) { // decode: 16-row launches
                x.dispatches.* += 1;
                const blk: u32 = @intCast(@min(st.window_rows, n - r0));
                const at = r0 * c.topk * 4;
                route.logits(x.e, m.route[0], .{ .hidden = c.hidden, .experts = c.experts, .topk = c.topk }, bo(s.x, r0 * h * 2), b(e.router), b(s.logits32), blk);
                if (interleave and !skip_shared) {
                    // the shared expert's gate/up beside the router's logits (both read s.x only)
                    x.beside();
                    try x.project(e.shared.gate_up, s.x, 0, s.gate, 0, n);
                }
                x.e.barrier();
                route.select(x.e, m.route[1], b(s.logits32), b(e.bias), c.routed_scale, blk, .{ 0, c.experts }, .{
                    .pick = bo(s.pick, at),
                    .wts = bo(s.wts, at),
                    .ids = b(s.route[0]),
                    .members = b(s.route[1]),
                    .count = b(s.route[2]),
                    .mine = b(s.route[3]),
                    .theirs = b(s.route[4]),
                    .counts = b(s.route[5]),
                    .word = b(s.route[6]),
                });
                if (interleave and !skip_shared) {
                    // its SwiGLU beside the select (the barrier before the select saw gate/up done)
                    x.beside();
                    x.own(.swiglu, .{ .rows = @intCast(n), .width = c.moe_inter }, &.{ b(s.gate), A, b(s.act) }, .{ c.moe_inter, n, 1 }, .{ 256, 1, 1 }, false);
                }
            }
            try x.mark(.experts);
            const slots = n * c.topk;
            if (x.prof) |p| if (n <= st.window_rows) {
                var seen: [512]bool = @splat(false);
                var k: usize = 0;
                for (s.pick.slice(u32, slots)) |ex| if (ex < seen.len and !seen[ex]) {
                    seen[ex] = true;
                    k += 1;
                };
                p.distinct += k;
                p.moe_layers += 1;
            };
            if (fused) {
                // by expert: each distinct routed expert of the window (the route's list) and the shared one, its
                // weights read once for every member row (glm_ax_moe.metal, on core/row_projection's reduction)
                const cap: u32 = @intCast(@min(n * c.topk, c.experts));
                const sa = SetArgs{ .rows = nr, .topk = c.topk, .cap = cap };
                if (x.on()) {
                    x.e.setPipeline(m.moe_rows[2]);
                    x.e.setBuffer(s.x, 0, 0);
                    x.e.setBuffer(s.route[0], 0, 1);
                    x.e.setBuffer(s.route[1], 0, 2);
                    x.e.setBuffer(s.route[2], 0, 3);
                    inline for (.{ e.gate.one, e.up.one, e.shared.gate_up }, 0..) |w, j| {
                        x.e.setBuffer(w.w, w.w_off, 4 + 3 * j);
                        x.e.setBuffer(w.scales, w.s_off, 5 + 3 * j);
                        x.e.setBuffer(w.biases, w.b_off, 6 + 3 * j);
                    }
                    x.e.setValue(sa, 13);
                    x.e.setBuffer(s.ea, 0, 14);
                    x.e.dispatchGroups(mtl.Size.of(c.moe_inter / 8, cap + 1, 1), mtl.Size.of(64, 1, 1));
                }
                if (x.on()) {
                    x.e.setPipeline(m.moe_rows[3]);
                    x.e.setBuffer(s.ea, 0, 0);
                    x.e.setBuffer(s.route[0], 0, 1);
                    x.e.setBuffer(s.route[1], 0, 2);
                    x.e.setBuffer(s.route[2], 0, 3);
                    inline for (.{ e.down.one, e.shared.down }, 0..) |w, j| {
                        x.e.setBuffer(w.w, w.w_off, 4 + 3 * j);
                        x.e.setBuffer(w.scales, w.s_off, 5 + 3 * j);
                        x.e.setBuffer(w.biases, w.b_off, 6 + 3 * j);
                    }
                    x.e.setValue(sa, 10);
                    x.e.setBuffer(s.ey, 0, 11);
                    x.e.setBuffer(s.shared, 0, 12);
                    x.e.dispatchGroups(mtl.Size.of(c.hidden / 8, cap + 1, 1), mtl.Size.of(64, 1, 1));
                }
            } else if (n > st.window_rows) {
                try expertsByExpert(x.*, e, n);
            } else {
                var gate = e.gate;
                gate.repeat = c.topk;
                var up = e.up;
                up.repeat = c.topk;
                try x.experts(gate, s.x, s.eg, s.pick, slots);
                x.beside();
                try x.experts(up, s.x, s.eu, s.pick, slots);
                if (interleave and !skip_shared) {
                    // the shared expert's down beside the routed gate and up
                    x.beside();
                    try x.project(e.shared.down, s.act, 0, s.shared, 0, n);
                }
                x.glue(.swiglu, Args{ .rows = @intCast(slots), .width = c.moe_inter, .limit = no_limit }, &.{ b(s.eg), b(s.eu), A, b(s.ea) }, .{ c.moe_inter, slots, 1 }, .{ 256, 1, 1 }, false);
                try x.experts(e.down, s.ea, s.ey, s.pick, slots);
            }
            try x.mark(.shared);
            if (!interleave and !fused) try mlp(x.*, e.shared, s, s.shared, n, c.moe_inter);
            try x.mark(.moe_add);
            if (m.tp.on()) {
                try x.tpCombine(n, c.topk, s.shared, next);
            } else if (next) |w| {
                x.own(.moe_add_norm, .{ .rows = nr, .width = c.hidden, .heads = c.topk, .eps = c.eps }, &.{ b(s.resid), b(s.ey), b(s.wts), b(s.shared), t(w), A, b(s.x) }, .{ n, 1, 1 }, .{ norm_threads, 1, 1 }, true);
            } else x.glue(.moe_add, Args{ .rows = nr, .width = c.hidden, .heads = c.topk }, &.{ b(s.resid), b(s.ey), b(s.wts), b(s.shared), A }, .{ h, n, 1 }, .{ 256, 1, 1 }, false);
        },
    }
}

/// A chunk's routed experts by expert (each expert's weights read once): sorted, gate/up, SwiGLU, down back to s.ey.
fn expertsByExpert(x: Enc, e: wts.Moe, n: usize) !void {
    if (!x.on()) return;
    const c = &x.m.config;
    const s = x.s;
    const slots: u32 = @intCast(n * c.topk);
    const p = x.m.mm;
    const ex: u32 = c.experts;
    x.glue(.sort, Args{ .rows = slots, .width = ex }, &.{ b(s.pick), A, b(s.offsets), b(s.order) }, .{ 1, 1, 1 }, .{ 1024, 1, 1 }, true);
    if (std.c.getenv("GLM_AX_NO_GLU") == null) {
        // gate, up and SwiGLU in one gathered product over the unsorted rows (core affine_mm.gatherGlu, as the
        // GLM-5.3-Flash family's prompt runs them): no sorted copy of x, no gate/up round trip through memory
        x.e.barrier();
        affine_mm.rowSums(x.e, p, @intCast(e.gate.one.group), b(s.x), b(s.sums), @intCast(n), c.hidden);
        x.e.barrier();
        const mg = @import("model.zig").mm_groups;
        // GLM_AX_GROUPS=dense: the column groups for the dense projections only (the experts keep the gather kernels)
        const groups = if (x.m.mmg != null and !groupsDenseOnly() and mg.fits(e.gate.one, e.down.one)) x.m.mmg else null;
        if (groups) |gp| mg.gatherGlu(x.e, gp, b(s.x), b(s.sums), mat(e.gate.one), mat(e.up.one), b(s.offsets), b(s.order), b(s.ea), slots, ex, c.topk, no_limit) else affine_mm.gatherGlu(x.e, p, b(s.x), b(s.sums), mat(e.gate.one), mat(e.up.one), b(s.offsets), b(s.order), b(s.ea), slots, ex, c.topk, no_limit);
        x.e.barrier();
        affine_mm.rowSums(x.e, p, @intCast(e.down.one.group), b(s.ea), b(s.sums), slots, c.moe_inter);
        x.e.barrier();
        if (groups) |gp| mg.gatherTo(x.e, gp, b(s.ea), b(s.sums), mat(e.down.one), b(s.offsets), b(s.ey), b(s.order), slots, ex) else affine_mm.gatherTo(x.e, p, b(s.ea), b(s.sums), mat(e.down.one), b(s.offsets), b(s.ey), b(s.order), slots, ex);
        return;
    }
    x.glue(.rows_by_order, Args{ .rows = slots, .width = c.hidden, .heads = c.topk }, &.{ b(s.x), b(s.order), A, b(s.xs) }, .{ c.hidden, slots, 1 }, .{ 256, 1, 1 }, false);
    x.e.barrier();
    affine_mm.rowSums(x.e, p, @intCast(e.gate.one.group), b(s.xs), b(s.sums), slots, c.hidden);
    x.e.barrier();
    affine_mm.gather(x.e, p, b(s.xs), b(s.sums), mat(e.gate.one), b(s.offsets), b(s.eg), slots, ex);
    affine_mm.gather(x.e, p, b(s.xs), b(s.sums), mat(e.up.one), b(s.offsets), b(s.eu), slots, ex);
    x.glue(.swiglu, Args{ .rows = slots, .width = c.moe_inter, .limit = no_limit }, &.{ b(s.eg), b(s.eu), A, b(s.ea) }, .{ c.moe_inter, slots, 1 }, .{ 256, 1, 1 }, false);
    x.e.barrier();
    affine_mm.rowSums(x.e, p, @intCast(e.down.one.group), b(s.ea), b(s.sums), slots, c.moe_inter);
    x.e.barrier();
    affine_mm.gatherTo(x.e, p, b(s.ea), b(s.sums), mat(e.down.one), b(s.offsets), b(s.ey), b(s.order), slots, ex);
}

/// gate and up from s.x, SwiGLU, down into `out`.
fn mlp(x: Enc, w: wts.Mlp, s: *st.Scratch, out: mtl.Buffer, n: usize, inter: u32) !void {
    try x.project(w.gate_up, s.x, 0, s.gate, 0, n);
    x.own(.swiglu, .{ .rows = @intCast(n), .width = inter }, &.{ b(s.gate), A, b(s.act) }, .{ inter, n, 1 }, .{ 256, 1, 1 }, false);
    try x.project(w.down, s.act, 0, out, 0, n);
}

/// MLA of the normed rows s.x into s.y: keys into the layer's cache, a full layer's key lists, attention in latent
/// space over each row's list, the per-head output maps and o_proj.
fn attention(x: *Enc, segs: []const Seg, w: wts.Attention, i: usize, n: usize) !void {
    const m = x.m;
    const s = x.s;
    const c = &m.config;
    const nr: u32 = @intCast(n);
    // tensor parallel with the caches whole and GLM_AX_TP_HEADS=1: this rank's heads only (q_b and embed_q are their
    // views, the sparse kernels built for 32 heads); else every head, this rank's picked out before unembed
    const own_heads = m.tp.on() and !m.tp.kv_sharded and tpHeads();
    const nh: usize = if (own_heads) m.tp.lheads else c.heads;
    const qk: usize = c.qHead();
    const rt = @sizeOf(st.Row);
    // a single stream (any rows) or several streams' decode rows: the per-stream steps below loop over segments
    const cache = segs[0].cache;
    const start = segs[0].start;
    const keys = bo(cache.kv, cache.keys(i));
    const many = segs.len > 1;
    try x.mark(.proj_x);
    // q_a, kv_a and a full layer's wk and weights_proj in one product: a row of px columns
    try x.project(w.x, s.x, 0, s.qa, 0, n);
    const px: usize = std.mem.alignForward(usize, w.x.n, if (n > st.window_rows) 64 else 1);
    const ga = GArgs{ .rows = nr, .heads = @intCast(nh), .in_stride = @intCast(px), .eps = mla_eps, .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(qk))), .score_stride = @intCast(s.capacity), .key_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.i_dim))), .head_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.i_heads))) };
    try x.mark(.prep);
    if (!many) {
        x.own(.prep, ga, &.{ b(s.qa), bo(s.qa, wts.kv_col * 2), t(w.q_norm), t(w.kv_norm), b(m.inv), b(s.rowtab), A, b(s.qr), keys }, .{ n, 1, 1 }, .{ 256, 1, 1 }, true);
        if (w.indexer != null) x.beside();
        if (w.indexer) |ix| x.own(.index_key, ga, &.{ bo(s.qa, wts.wk_col * 2), t(ix.k_norm), t(ix.k_bias), b(m.inv), b(s.rowtab), A, bo(cache.index, cache.indexKeys(i)) }, .{ n, 1, 1 }, .{ 32, 1, 1 }, true);
    } else {
        var r0: usize = 0;
        for (segs, 0..) |g, k| {
            var a = ga;
            a.rows = @intCast(g.n);
            const qa0 = r0 * px * 2;
            if (k > 0) x.beside();
            x.own(.prep, a, &.{ bo(s.qa, qa0), bo(s.qa, qa0 + wts.kv_col * 2), t(w.q_norm), t(w.kv_norm), b(m.inv), bo(s.rowtab, r0 * rt), A, bo(s.qr, r0 * c.q_lora * 2), bo(g.cache.kv, g.cache.keys(i)) }, .{ g.n, 1, 1 }, .{ 256, 1, 1 }, true);
            if (w.indexer) |ix| {
                x.beside();
                x.own(.index_key, a, &.{ bo(s.qa, qa0 + wts.wk_col * 2), t(ix.k_norm), t(ix.k_bias), b(m.inv), bo(s.rowtab, r0 * rt), A, bo(g.cache.index, g.cache.indexKeys(i)) }, .{ g.n, 1, 1 }, .{ 32, 1, 1 }, true);
            }
            r0 += g.n;
        }
    }
    try x.mark(.proj_q);
    try x.project(w.q_b, s.qr, 0, s.q, 0, n);
    // decode rows only: a prompt chunk's projection is row sums then a GEMM over them, one sums buffer for both
    if (w.indexer != null and n <= st.window_rows) x.beside();
    if (w.indexer) |ix| try x.project(ix.wq_b, s.qr, 0, s.iq, 0, n);
    if (w.indexer != null) {
        try x.mark(.index);
        const iq_row: usize = @as(usize, c.i_heads) * c.i_dim * 2;
        const nax = (n > st.window_rows or (decode_nax and !many)) and start + n > c.i_topk;
        const nax_sgs: usize = if (n > st.window_rows) nax_sgs_prompt else 1;
        if (nax) x.own(.index_qrope, ga, &.{ b(s.iq), b(s.rowtab), b(m.inv), A, b(s.iqr) }, .{ c.i_heads * 64, n, 1 }, .{ 256, 1, 1 }, false);
        var r0: usize = 0;
        if (many) {
            // each segment's rows score its own index keys (score rows at the segment's rows), then its top-k
            var g0: usize = 0;
            for (segs, 0..) |g, k| {
                var a = ga;
                a.rows = @intCast(g.n);
                const last = g.start + g.n - 1;
                if (last >= c.i_topk) {
                    if (k > 0) x.beside();
                    x.own(.index_scores, a, &.{ bo(s.iq, g0 * iq_row), bo(s.qa, (g0 * px + wts.wp_col) * 2), bo(g.cache.index, g.cache.indexKeys(i)), bo(s.rowtab, g0 * rt), A, bo(s.score, g0 * s.capacity * 4), b(m.inv) }, .{ last / 256 + 1, g.n, 1 }, .{ 128, 1, 1 }, true);
                }
                g0 += g.n;
            }
            try x.mark(.topk);
            g0 = 0;
            for (segs, 0..) |g, k| {
                var a = ga;
                a.rows = @intCast(g.n);
                if (k > 0) x.beside();
                x.own(.index_topk, a, &.{ bo(s.score, g0 * s.capacity * 4), bo(s.rowtab, g0 * rt), A, b(s.keys) }, .{ g.n, 1, 1 }, .{ 1024, 1, 1 }, true);
                g0 += g.n;
            }
            try x.mark(.index);
            r0 = n;
        }
        // tensor parallel, the caches split by token: this rank scores its own keys, takes its own top-k as
        // candidates (score, position) for the merge after the block loop
        const kvs = m.tp.kv_sharded;
        const sr = s.score_rows;
        const db = s.score_bufs > 1 and !kvs;
        const ScoreBlock = struct {
            fn put(xx: *Enc, r0_: usize, off: usize, ga_: GArgs, nax_: bool, nax_sgs_: usize, iq_row_: usize, px_: usize, start_: usize, n_: usize, sr_: usize, kvs_: bool, cache_: *st.Cache, li: usize, join: bool) !bool {
                const mm = xx.m;
                const ss = xx.s;
                const blk: usize = @min(sr_, n_ - r0_);
                const last = start_ + r0_ + blk - 1;
                if (last < mm.config.i_topk) return false;
                const klast: usize = if (kvs_) @intCast(@max(@as(i64, @intCast(tp.localCount(last, mm.tp.rank))) - 1, 0)) else last;
                var a = ga_;
                a.rows = @intCast(blk);
                if (join) {
                    try xx.mark(.index);
                    xx.beside();
                }
                if (nax_) {
                    if (xx.on()) {
                        xx.e.setPipeline(mm.index_nax);
                        xx.e.setBuffer(ss.iqr, r0_ * iq_row_, 0);
                        xx.e.setBuffer(ss.qa, (r0_ * px_ + wts.wp_col) * 2, 1);
                        xx.e.setBuffer(cache_.index, cache_.indexKeys(li), 2);
                        xx.e.setBuffer(ss.score, off, 3);
                        xx.e.setValue(ScoreArgs{ .p0 = @intCast(start_ + r0_), .q_stride = mm.config.i_heads * mm.config.i_dim, .w_stride = @intCast(px_), .s_stride = @intCast(ss.capacity), .rows = @intCast(blk), .wscale = ga_.head_scale * ga_.key_scale }, 4);
                        xx.e.dispatchGroups(mtl.Size.of(klast / 64 + 1, (blk + 16 * nax_sgs_ - 1) / (16 * nax_sgs_), 1), mtl.Size.of(32 * nax_sgs_, 1, 1));
                    }
                } else xx.own(.index_scores, a, &.{ bo(ss.iq, r0_ * iq_row_), bo(ss.qa, (r0_ * px_ + wts.wp_col) * 2), bo(cache_.index, cache_.indexKeys(li)), bo(ss.rowtab, r0_ * @sizeOf(st.Row)), A, bo(ss.score, off), b(mm.inv) }, .{ klast / 256 + 1, blk, 1 }, .{ 128, 1, 1 }, true);
                return true;
            }
        };
        const half: usize = sr * s.capacity * 4;
        var bi: usize = 0;
        if (db and r0 < n) _ = try ScoreBlock.put(x, r0, 0, ga, nax, nax_sgs, iq_row, px, start, n, sr, kvs, cache, i, false);
        while (r0 < n) : ({
            r0 += sr;
            bi += 1;
        }) {
            const blk: usize = @min(sr, n - r0);
            const off: usize = if (db) (bi % 2) * half else 0;
            var a = ga;
            a.rows = @intCast(blk);
            if (!db) _ = try ScoreBlock.put(x, r0, 0, ga, nax, nax_sgs, iq_row, px, start, n, sr, kvs, cache, i, false);
            try x.mark(.topk);
            x.own(.index_topk, a, &.{ bo(s.score, off), bo(s.rowtab, r0 * rt), A, b(s.keys) }, .{ blk, 1, 1 }, .{ 1024, 1, 1 }, true);
            if (db and r0 + sr < n) _ = try ScoreBlock.put(x, r0 + sr, ((bi + 1) % 2) * half, ga, nax, nax_sgs, iq_row, px, start, n, sr, kvs, cache, i, true);
            if (kvs and x.on()) {
                // the block's candidates (its scores are overwritten by the next block's)
                const tw = m.tpw.?;
                x.e.setPipeline(m.tpk[0]);
                x.e.setBuffer(s.score, 0, 0);
                x.e.setBuffer(s.rowtab, r0 * rt, 1);
                x.e.setBuffer(s.keys, 0, 2);
                x.e.setValue([4]u32{ @intCast(blk), @intCast(r0), @intCast(s.capacity), 0 }, 3);
                x.e.setBuffer(tw.rec.?, 0, 4);
                x.e.setBuffer(tw.rec.?, n * tp.topk * 8, 5);
                x.e.dispatchThreads(mtl.Size.of(tp.topk, blk, 1), mtl.Size.of(256, 1, 1));
            }
            try x.mark(.index);
        }
        if (kvs) {
            // the exchange: both ranks' candidates, merged into the global top-k (the single Mac's), each rank's
            // own share of it as local slots in s.keys
            const tw = m.tpw.?;
            try x.flush();
            const bytes = n * (tp.topk * 8 + 4);
            try tw.swap(m.pair.?, .cands, tw.rec.?.contents()[0..bytes], tw.rec_in.?.contents()[0..bytes]);
            try tp.mergeAll(tw, s.rowtab.slice(st.Row, n), n, s.keys.slice(i32, n * c.i_topk));
            x.reopen();
        } else if (sel_dump) |*d| {
            // GLM_AX_SEL_DUMP: this forward's selection for every row (each list is min(2048, pos + 1) positions)
            try x.flush();
            const rt_rows = s.rowtab.slice(st.Row, n);
            for (0..n) |r| {
                const cnt: u32 = @intCast(@min(@as(usize, c.i_topk), rt_rows[r].pos + 1));
                d.put(&.{cnt});
                d.put(s.keys.slice(u32, n * c.i_topk)[rt_rows[r].list..][0..cnt]);
            }
            d.flush();
            x.reopen();
        }
    }
    // each head's latent query (embed_q of its 192 nope dims) and its roped 64
    try x.mark(.absorb);
    const qw: usize = c.kv_lora + c.rope; // a head's query row: its latent query, then its roped 64
    // decode rows: embed_q and the rope in one launch (gx_absorb), unless GLM_AX_UNFUSED
    const fuse = n <= st.window_rows and n < mm_from and std.c.getenv("GLM_AX_UNFUSED") == null;
    const fuse_unembed = fuse and !m.tp.on() and std.c.getenv("GLM_AX_FUSE_UNEMBED") != null;
    if (fuse) {
        const we = w.embed_q;
        if (x.on()) {
            x.e.setPipeline(m.kernel(.absorb));
            x.e.setBuffer(s.q, 0, 0);
            x.e.setBuffer(we.w, we.w_off, 1);
            x.e.setBuffer(we.scales, we.s_off, 2);
            x.e.setBuffer(we.biases, we.b_off, 3);
            x.e.setValue(GArgs{ .rows = @intCast(n), .heads = @intCast(nh), .width = @intCast(we.k), .stride = @intCast(we.n), .in_stride = @intCast(qk), .score_stride = @intCast(qw) }, 4);
            x.e.setBuffer(s.qlat, 0, 5);
            x.e.setBuffer(s.rowtab, 0, 6);
            x.e.setBuffer(m.inv, 0, 7);
            x.e.dispatchGroups(mtl.Size.of(we.n / 4 + 1, nh, 1), mtl.Size.of(128, 1, 1));
        }
    } else {
        x.heads(w.embed_q, s.q, qk, s.qlat, qw, n, nh);
        x.beside();
        x.own(.qrope, ga, &.{ b(s.q), b(s.rowtab), b(m.inv), A, b(s.qlat) }, .{ nh * c.rope / 2, n, 1 }, .{ 256, 1, 1 }, false);
    }
    try x.mark(.attend);
    if (m.tp.kv_sharded) {
        try attendSharded(x, cache, start, i, n, ga.scale);
    } else if (n > st.window_rows) {
        // a prompt chunk: each row's listed keys on the tensor units, 16 heads a threadgroup (glm_ax_sparse.metal);
        // by default 32 heads a threadgroup by cooperative tensors (glm_ax_mpp.metal; GLM_AX_NO_MPP=1 for the former)
        if (m.sparse_mpp) |mp| if (x.on()) {
            x.e.setPipeline(mp);
            x.e.setBuffer(s.qlat, 0, 0);
            x.e.setBuffer(keys.buf, keys.off, 1);
            x.e.setBuffer(s.keys, 0, 2);
            x.e.setValue(ga.scale, 3);
            x.e.setValue([4]i32{ @intCast(c.i_topk), @intCast(start + n), @intCast(start), 0 }, 4);
            x.e.setBuffer(s.olat, 0, 5);
            x.e.dispatchGroups(mtl.Size.of(nh / 32, n, 1), mtl.Size.of(256, 1, 1));
        };
        if (m.sparse_mpp == null) if (x.on()) {
            x.e.setPipeline(m.sparse_nax);
            x.e.setBuffer(s.qlat, 0, 0);
            x.e.setBuffer(keys.buf, keys.off, 1);
            x.e.setBuffer(s.keys, 0, 2);
            x.e.setValue(ga.scale, 3);
            x.e.setValue([4]i32{ @intCast(c.i_topk), @intCast(start + n), @intCast(start), 0 }, 4);
            x.e.setBuffer(s.olat, 0, 5);
            x.e.dispatchGroups(mtl.Size.of(nh / 16, n, 1), mtl.Size.of(128, 1, 1));
        };
    } else if (many) {
        // several streams' rows: each segment's split over its own keys, then its merge (blocks per segment)
        const bs: usize = st.attn_blocks * nh;
        var r0: usize = 0;
        for (segs, 0..) |g, k| {
            const width: usize = @min(c.i_topk, g.start + g.n);
            const span: usize = @max(32, std.mem.alignForward(usize, (width + st.attn_blocks - 1) / st.attn_blocks, 32));
            const blocks: usize = (width + span - 1) / span;
            if (k > 0) x.beside();
            if (x.on()) {
                x.e.setPipeline(m.sparse_split);
                x.e.setBuffer(s.qlat, r0 * nh * qw * 2, 0);
                x.e.setBuffer(g.cache.kv, g.cache.keys(i), 1);
                x.e.setBuffer(s.keys, r0 * c.i_topk * 4, 2);
                x.e.setValue(ga.scale, 3);
                x.e.setValue([4]i32{ @intCast(c.i_topk), @intCast(g.start + g.n), @intCast(span), @intCast(g.start) }, 4);
                x.e.setBuffer(s.po, r0 * bs * c.kv_lora * 4, 5);
                x.e.setBuffer(s.pm, r0 * bs * 4, 6);
                x.e.setBuffer(s.pl, r0 * bs * 4, 7);
                x.e.dispatchGroups(mtl.Size.of(nh / 16, blocks, g.n), mtl.Size.of(128, 1, 1));
            }
            r0 += g.n;
        }
        r0 = 0;
        for (segs, 0..) |g, k| {
            const width: usize = @min(c.i_topk, g.start + g.n);
            const span: usize = @max(32, std.mem.alignForward(usize, (width + st.attn_blocks - 1) / st.attn_blocks, 32));
            const blocks: usize = (width + span - 1) / span;
            if (k > 0) x.beside();
            if (x.on()) {
                x.e.setPipeline(m.sparse_combine);
                x.e.setBuffer(s.po, r0 * bs * c.kv_lora * 4, 0);
                x.e.setBuffer(s.pm, r0 * bs * 4, 1);
                x.e.setBuffer(s.pl, r0 * bs * 4, 2);
                x.e.setValue(@as(i32, @intCast(blocks)), 3);
                x.e.setBuffer(s.olat, r0 * nh * c.kv_lora * 2, 4);
                x.e.dispatchGroups(mtl.Size.of(nh, g.n, 1), mtl.Size.of(128, 1, 1));
            }
            r0 += g.n;
        }
    } else if (std.c.getenv("GLM_AX_OLD_ATTN") == null) {
        // decode rows: each row's key list in attn_blocks blocks on the tensor units, then the blocks merged
        const width: usize = @min(c.i_topk, start + n); // the longest list a row of the window has
        const span: usize = @max(32, std.mem.alignForward(usize, (width + st.attn_blocks - 1) / st.attn_blocks, 32));
        const blocks: usize = (width + span - 1) / span;
        if (x.on()) {
            x.e.setPipeline(m.sparse_split);
            x.e.setBuffer(s.qlat, 0, 0);
            x.e.setBuffer(keys.buf, keys.off, 1);
            x.e.setBuffer(s.keys, 0, 2);
            x.e.setValue(ga.scale, 3);
            x.e.setValue([4]i32{ @intCast(c.i_topk), @intCast(start + n), @intCast(span), @intCast(start) }, 4);
            x.e.setBuffer(s.po, 0, 5);
            x.e.setBuffer(s.pm, 0, 6);
            x.e.setBuffer(s.pl, 0, 7);
            x.e.dispatchGroups(mtl.Size.of(nh / 16, blocks, n), mtl.Size.of(128, 1, 1));
        }
        if (fuse_unembed) {
            // the blocks merged and each head's unembed in one launch (gx_combine_unembed): s.o directly. Opt-in
            // (GLM_AX_FUSE_UNEMBED=1): bit-identical but ~0.5 ms a step slower, 64 threadgroups a row too few
            const wu = w.unembed;
            if (x.on()) {
                x.e.setPipeline(m.combine_unembed);
                x.e.setBuffer(s.po, 0, 0);
                x.e.setBuffer(s.pm, 0, 1);
                x.e.setBuffer(s.pl, 0, 2);
                x.e.setValue([4]i32{ @intCast(blocks), @intCast(wu.n), 0, 0 }, 3);
                x.e.setBuffer(wu.w, wu.w_off, 4);
                x.e.setBuffer(wu.scales, wu.s_off, 5);
                x.e.setBuffer(wu.biases, wu.b_off, 6);
                x.e.setBuffer(s.o, 0, 7);
                x.e.dispatchGroups(mtl.Size.of(nh, n, 1), mtl.Size.of(256, 1, 1));
            }
        } else if (x.on()) {
            x.e.setPipeline(m.sparse_combine);
            x.e.setBuffer(s.po, 0, 0);
            x.e.setBuffer(s.pm, 0, 1);
            x.e.setBuffer(s.pl, 0, 2);
            x.e.setValue(@as(i32, @intCast(blocks)), 3);
            x.e.setBuffer(s.olat, 0, 4);
            x.e.dispatchGroups(mtl.Size.of(nh, n, 1), mtl.Size.of(128, 1, 1));
        }
    } else {
        var r0: usize = 0;
        while (r0 < n) : (r0 += st.attend_rows) {
            const blk: usize = @min(st.attend_rows, n - r0);
            var a = ga;
            a.rows = @intCast(blk);
            x.own(.attend, a, &.{ bo(s.qlat, r0 * nh * qw * 2), b(s.qlat), bo(s.rowtab, r0 * rt), b(s.keys), keys, A, b(s.partial) }, .{ (nh + 3) / 4, 16, blk }, .{ 128, 1, 1 }, true);
            x.own(.merge, a, &.{ b(s.partial), bo(s.rowtab, r0 * rt), A, bo(s.olat, r0 * nh * c.kv_lora * 2) }, .{ nh, blk, 1 }, .{ 256, 1, 1 }, true);
        }
    }
    try x.mark(.unembed);
    const fused_unembed = fuse_unembed and !many and std.c.getenv("GLM_AX_OLD_ATTN") == null;
    if (m.tp.on()) {
        // tensor parallel: this rank's heads only (w.unembed is their view); the caches whole: their rows of the
        // whole attention's output first
        const tw = m.tpw.?;
        if (own_heads) {
            x.heads(w.unembed, s.olat, c.kv_lora, s.o, c.v_dim, n, m.tp.lheads);
            try x.mark(.o_proj);
            try x.project(w.o, s.o, 0, s.y, 0, n);
            return;
        }
        if (!m.tp.kv_sharded and x.on()) {
            x.e.setPipeline(m.tpk[3]);
            x.e.setBuffer(s.olat, 0, 0);
            x.e.setBuffer(tw.olocal, 0, 1);
            x.e.dispatchGroups(mtl.Size.of(m.tp.lheads, n, 1), mtl.Size.of(128, 1, 1));
        }
        x.heads(w.unembed, tw.olocal, c.kv_lora, s.o, c.v_dim, n, m.tp.lheads);
    } else if (!fused_unembed) x.heads(w.unembed, s.olat, c.kv_lora, s.o, c.v_dim, n, nh);
    try x.mark(.o_proj);
    try x.project(w.o, s.o, 0, s.y, 0, n);
}

/// Tensor parallel, the caches split by token: every head's attention over this rank's selected keys (the split
/// kernel: a decode window's blocks, or a prompt chunk's rows a block each), merged into per-head records (o, max,
/// sum) for this rank's heads and the peer's; the peer's go across, theirs for this rank's heads come back, and the
/// two merge in rank order into this rank's heads' output (tpw.olocal, bf16 [rows, 32, 512]).
fn attendSharded(x: *Enc, cache: *st.Cache, start: usize, i: usize, n: usize, scale: f32) !void {
    const m = x.m;
    const s = x.s;
    const c = &m.config;
    const tw = m.tpw.?;
    const nh: usize = c.heads;
    const prompt = n > st.window_rows;
    // the longest own list a row of the window has (the merge's): each block's span covers it
    const width: usize = @max(tw.longest, 1);
    const span: usize = if (prompt) std.mem.alignForward(usize, width, 32) else @max(32, std.mem.alignForward(usize, (width + st.attn_blocks - 1) / st.attn_blocks, 32));
    const blocks: usize = if (prompt) 1 else (width + span - 1) / span;
    if (x.on()) {
        x.e.setPipeline(m.sparse_split);
        x.e.setBuffer(s.qlat, 0, 0);
        x.e.setBuffer(cache.kv, cache.keys(i), 1);
        x.e.setBuffer(s.keys, 0, 2);
        x.e.setValue(scale, 3);
        x.e.setValue([4]i32{ @intCast(c.i_topk), @intCast(start + n), @intCast(span), @intCast(start) }, 4);
        x.e.setBuffer(tw.ao.?, 0, 5);
        x.e.setBuffer(tw.am.?, 0, 6);
        x.e.setBuffer(tw.al.?, 0, 7);
        x.e.dispatchGroups(mtl.Size.of(nh / 16, blocks, n), mtl.Size.of(128, 1, 1));
    }
    if (x.on()) {
        x.e.setPipeline(m.tpk[1]);
        x.e.setBuffer(tw.ao.?, 0, 0);
        x.e.setBuffer(tw.am.?, 0, 1);
        x.e.setBuffer(tw.al.?, 0, 2);
        x.e.setValue(@as(i32, @intCast(blocks)), 3);
        x.e.setBuffer(tw.mine.?, 0, 4);
        x.e.setBuffer(tw.theirs.?, 0, 5);
        x.e.dispatchGroups(mtl.Size.of(nh, n, 1), mtl.Size.of(128, 1, 1));
    }
    try x.flush();
    const bytes = n * m.tp.lheads * tp.rec_floats * 4;
    try tw.swap(m.pair.?, .attn, tw.theirs.?.contents()[0..bytes], tw.peer.?.contents()[0..bytes]);
    x.reopen();
    if (x.on()) {
        x.e.setPipeline(m.tpk[2]);
        x.e.setBuffer(tw.mine.?, 0, 0);
        x.e.setBuffer(tw.peer.?, 0, 1);
        x.e.setBuffer(tw.olocal, 0, 2);
        x.e.dispatchGroups(mtl.Size.of(m.tp.lheads, n, 1), mtl.Size.of(128, 1, 1));
    }
}

/// Tandem: what a block's forward does besides its layers. `embed`: the rows start from their tokens (s.ids),
/// else from the residual and its normed rows already in s.resid and s.x (handed over by the peer);
/// `tail`: the final norm and head after the last layer, as `run` does them (`out`'s all, head and hidden; several
/// segments: every row's normed rows into s.hid and each segment's into its cache's hidden, every row's logits).
/// `wait`: the command buffer first waits for this shared event to reach `wait_value` (a block committed ahead of
/// its rows: the host signals once they are in place).
pub const BlockOpts = struct { embed: bool, tail: bool, out: Out = .{}, wait: ?mtl.SharedEvent = null, wait_value: u64 = 0 };

/// Tandem: rows of `segs` (s.ids, s.rowtab written by the caller, rows from 0) through main layers [a, bend) of
/// this rank, the last one's add fused with layer bend's input norm when another rank runs it (the single Mac's
/// arithmetic at every layer). Encoded only: the command buffer, retained, its encoder ended (commitBlock runs it).
pub fn encodeBlock(m: *const Model, s: *st.Scratch, segs: []const Seg, a: usize, bend: usize, o: BlockOpts) !mtl.CommandBuffer {
    const c = &m.config;
    const W = m.weights;
    var n: usize = 0;
    for (segs) |g| {
        if (g.start + g.n > g.cache.capacity) return error.GlmContextFull;
        n += g.n;
    }
    if (n == 0 or n > s.rows or (segs.len > 1 and n > st.window_rows)) return error.GlmRowsExceeded;
    const h: usize = c.hidden;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = m.queue.commandBuffer();
    if (o.wait) |ev| cb.waitFor(ev, o.wait_value);
    var count: usize = 0;
    var join = false;
    var x = Enc{ .e = cb.compute(.concurrent), .cb = cb, .m = m, .s = s, .dispatches = &count, .join = &join };
    if (o.embed) embed(x, n);
    for (a..bend) |i| {
        if (!W.has(i)) return error.GlmTandemLayerNotHere;
        const next: ?wts.Tensor = if (i + 1 >= W.main) null else if (i + 1 < bend) W.layers[i + 1].input_norm else (W.bnorm[i + 1] orelse return error.GlmTandemNoBoundaryNorm);
        try layer(&x, segs, W.layers[i], i, n, i > 0, next);
    }
    if (o.tail) {
        const out = o.out;
        if (segs.len > 1) {
            const w = W.norm orelse return error.GlmHasNoHead;
            x.norm(b(s.resid), w, b(s.hid), n, 0, 0);
            var r0: usize = 0;
            for (segs) |g| {
                x.beside();
                x.norm(bo(s.resid, r0 * h * 4), w, b(g.cache.hidden), g.n, 0, 0);
                r0 += g.n;
            }
            if (out.head) try x.project(W.head orelse return error.GlmHasNoHead, s.hid, 0, s.logits_all, 0, n);
        } else {
            const cache = segs[0].cache;
            const normed = out.hidden orelse b(s.hid);
            if (out.head or out.hidden != null) {
                const w = W.norm orelse return error.GlmHasNoHead;
                if (out.all or out.hidden != null) x.norm(b(s.resid), w, normed, n, 0, 0) else x.norm(bo(s.resid, (n - 1) * h * 4), w, bo(normed.buf, normed.off + (n - 1) * h * 2), 1, 0, 0);
            }
            if (out.head) {
                const head = W.head orelse return error.GlmHasNoHead;
                if (out.all) try x.project(head, normed.buf, normed.off, s.logits_all, 0, n) else try x.project(head, normed.buf, normed.off + (n - 1) * h * 2, cache.logits, 0, 1);
            }
        }
    }
    x.e.end();
    return x.cb.retain();
}

/// Tandem: where a block's time went (host seconds on the GPU's clock, mach absolute time): commit, the first
/// status seen scheduled, completed, the GPU's own start and end.
pub const BlockTimes = struct { commit: f64 = 0, scheduled: f64 = 0, done: f64 = 0, gpu_start: f64 = 0, gpu_end: f64 = 0 };

/// Seconds on mach absolute time (the clock Metal's GPU start and end times use).
pub fn upNow() f64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.UPTIME_RAW, &ts);
    return @as(f64, @floatFromInt(ts.sec)) + @as(f64, @floatFromInt(ts.nsec)) / 1e9;
}

/// Tandem: an encoded block committed and spun on to completion (no blocking wait); its GPU seconds.
pub fn commitBlock(cb: mtl.CommandBuffer) !f64 {
    var tm: BlockTimes = .{};
    return finishBlock(cb, &tm, true);
}

/// Tandem: spin on `cb` (committed here when `commit`, else already) to completion, recording `tm`; its GPU seconds.
/// The buffer is released.
pub fn finishBlock(cb: mtl.CommandBuffer, tm: *BlockTimes, commit: bool) !f64 {
    defer cb.release();
    if (commit) {
        tm.commit = upNow();
        cb.commit();
    }
    tm.scheduled = 0;
    while (true) {
        const cs = cb.status();
        if (cs == .completed or cs == .@"error") break;
        if (tm.scheduled == 0 and cs == .scheduled) tm.scheduled = upNow();
        std.atomic.spinLoopHint();
    }
    tm.done = upNow();
    if (tm.scheduled == 0) tm.scheduled = tm.done;
    if (cb.failure()) |msg| {
        std.log.err("glm_ax tandem block: {s}", .{msg});
        return error.GpuFailed;
    }
    tm.gpu_start = cb.gpuStart();
    tm.gpu_end = cb.gpuEnd();
    return tm.gpu_end - tm.gpu_start;
}

/// Tandem: one stream's block, encoded and run.
pub fn runBlock(m: *const Model, s: *st.Scratch, cache: *st.Cache, start: usize, n: usize, a: usize, bend: usize, o: BlockOpts) !f64 {
    const seg = [1]Seg{.{ .cache = cache, .start = start, .n = n }};
    return commitBlock(try encodeBlock(m, s, &seg, a, bend, o));
}

/// Tandem: s.ids and s.rowtab for rows at positions start.. (the block's tables).
pub fn tables(m: *const Model, s: *st.Scratch, ids: []const u32, start: usize) void {
    @memcpy(s.ids.slice(u32, ids.len), ids);
    rowTable(s, &m.config, start, ids.len);
}

/// Tandem: s.ids and s.rowtab for several segments' rows (runMany's table).
pub fn tablesSegs(m: *const Model, s: *st.Scratch, segs: []const Seg, ids: []const u32) void {
    const c = &m.config;
    @memcpy(s.ids.slice(u32, ids.len), ids);
    if (segs.len == 1) return rowTable(s, c, segs[0].start, ids.len);
    var r0: usize = 0;
    for (segs) |g| {
        for (s.rowtab.slice(st.Row, ids.len)[r0..][0..g.n], 0..) |*r, i| r.* = .{ .pos = @intCast(g.start + i), .list = @intCast((r0 + i) * c.i_topk) };
        r0 += g.n;
    }
}

fn groupsDenseOnly() bool {
    const v = std.c.getenv("GLM_AX_GROUPS") orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "dense");
}

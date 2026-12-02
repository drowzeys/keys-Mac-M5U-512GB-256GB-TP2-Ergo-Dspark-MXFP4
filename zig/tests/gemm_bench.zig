//! GLM-5.3 prefill GEMM throughput on synthetic data, no checkpoint: core affine_mm's 4-bit tensor-unit product
//! (tf_affine_mm, and its gathered gate/up SwiGLU and down) against core qwen_vision's bf16 NAX GEMM
//! (qwv_gemm_bf16_nt_*, prefill/gemm_nax.metal) at the same M, N, K. One dispatch a command buffer, timed by the
//! command buffer's GPU start/end; the median of GEMM_BENCH_REPS (20) runs after GEMM_BENCH_WARM (3) warmups.
//! GEMM_BENCH_M (rows, 8192), GEMM_BENCH_EXPERTS (the gathered kernels' expert counts, "1,32"; 0: skip them).
//! A few sampled outputs of every kernel are checked against fp64 sums on the host (a misbound launch shows up).
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const ks = tf.glm_ax.kernel_sources;
const affine_mm = tf.affine_mm;
const a = std.heap.page_allocator;

const G = 64; // the MLX affine group

fn env(name: [:0]const u8, default: u64) u64 {
    const v = std.c.getenv(name) orelse return default;
    return std.fmt.parseInt(u64, std.mem.span(v), 10) catch default;
}

fn bf16(v: f32) u16 {
    const u: u32 = @bitCast(v);
    return @intCast((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

fn f32of(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

const Rng = struct {
    s: u64,
    fn next(r: *Rng) u64 {
        r.s ^= r.s << 13;
        r.s ^= r.s >> 7;
        r.s ^= r.s << 17;
        return r.s;
    }
    /// uniform in [-1, 1)
    fn unit(r: *Rng) f32 {
        const m: u32 = @intCast(r.next() >> 41);
        return (@as(f32, @bitCast(0x3f800000 | m)) - 1.0) * 2 - 1;
    }
};

/// A buffer and an offset, as core affine_mm binds them.
const Ref = struct { buf: mtl.Buffer, off: usize = 0 };
/// One 4-bit matrix [mats * n, k]: u32 codes, bf16 scales and biases per 64 columns.
const Q = struct { w: Ref, s: Ref, b: Ref, n: u32, k: u32 };

const Affine = struct {
    q: Q,
    bufs: [3]mtl.Buffer,
    fn init(device: mtl.Device, rng: *Rng, rows_all: usize, n: usize, k: usize) !Affine {
        const opts = mtl.ResourceOptions.shared;
        const w = try device.buffer(rows_all * k / 2, opts);
        const s = try device.buffer(rows_all * k / G * 2, opts);
        const b = try device.buffer(rows_all * k / G * 2, opts);
        for (w.slice(u64, rows_all * k / 16)) |*v| v.* = rng.next();
        for (s.slice(u16, rows_all * k / G), b.slice(u16, rows_all * k / G)) |*sv, *bv| {
            const sc = (rng.unit() * 0.25 + 0.75) / 64; // ~[0.5, 1) / 64
            sv.* = bf16(sc);
            bv.* = bf16(-7.5 * sc);
        }
        return .{ .q = .{ .w = .{ .buf = w }, .s = .{ .buf = s }, .b = .{ .buf = b }, .n = @intCast(n), .k = @intCast(k) }, .bufs = .{ w, s, b } };
    }
    fn deinit(self: Affine) void {
        for (self.bufs) |b| b.deinit();
    }
    /// The dequantized weight at row `r` (over all mats), column `c`.
    fn at(self: Affine, r: usize, c: usize) f64 {
        const k = self.q.k;
        const byte = self.q.w.buf.slice(u8, (r + 1) * k / 2)[(r * k + c) / 2];
        const code: u32 = (byte >> @intCast(4 * (c % 2))) & 15;
        const g = r * (k / G) + c / G;
        const s: f64 = f32of(self.q.s.buf.slice(u16, g + 1)[g]);
        const b: f64 = f32of(self.q.b.buf.slice(u16, g + 1)[g]);
        return s * @as(f64, @floatFromInt(code)) + b;
    }
};

fn median(v: []f64) f64 {
    std.mem.sort(f64, v, {}, std.sort.asc(f64));
    return v[v.len / 2];
}

/// The median GPU seconds of `reps` command buffers, each encoded by `enc(ctx, encoder)`, after `warm` of them.
fn timeIt(queue: mtl.Queue, ctx: anytype, comptime enc: fn (@TypeOf(ctx), mtl.ComputeEncoder) void, warm: usize, reps: usize, what: []const u8) !f64 {
    const t = try a.alloc(f64, reps);
    defer a.free(t);
    for (0..warm + reps) |i| {
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        enc(ctx, e);
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.debug.print("  {s}: command buffer failed: {s}\n", .{ what, msg });
            return error.GpuFailed;
        }
        if (i >= warm) t[i - warm] = cb.gpuSeconds();
    }
    return median(t);
}

fn tflops(flops: f64, s: f64) f64 {
    return flops / s / 1e12;
}

/// |got - ref| within one bf16 rounding of the result plus fp32 summation slack.
fn close(got: f64, ref: f64, mag: f64) bool {
    return @abs(got - ref) <= @abs(ref) / 64.0 + 1e-4 * mag + 1e-6;
}

const Dense = struct {
    pipes: affine_mm.Pipes,
    gemm: mtl.Pipeline,
    x: mtl.Buffer,
    sums: mtl.Buffer,
    y: mtl.Buffer,
    wb: mtl.Buffer,
    yb: mtl.Buffer,
    p: [16]i32,
    grid: [2]usize,
    q: Q,
    m: u32,
    k: u32,

    fn rowSums(d: *const Dense, e: mtl.ComputeEncoder) void {
        affine_mm.rowSums(e, d.pipes, G, Ref{ .buf = d.x }, Ref{ .buf = d.sums }, d.m, d.k);
    }
    fn mm(d: *const Dense, e: mtl.ComputeEncoder) void {
        affine_mm.dense(e, d.pipes, Ref{ .buf = d.x }, Ref{ .buf = d.sums }, d.q, Ref{ .buf = d.y }, d.m);
    }
    fn sumsAndMm(d: *const Dense, e: mtl.ComputeEncoder) void {
        d.rowSums(e);
        e.barrier();
        d.mm(e);
    }
    fn nax(d: *const Dense, e: mtl.ComputeEncoder) void {
        e.setPipeline(d.gemm);
        e.setBuffer(d.x, 0, 0);
        e.setBuffer(d.wb, 0, 1);
        e.setBytes(std.mem.asBytes(&d.p), 2);
        e.setBuffer(d.yb, 0, 3);
        e.dispatchThreads(mtl.Size.of(d.grid[0], d.grid[1], 2), mtl.Size.of(32, 4, 2));
    }
};

const Gathered = struct {
    pipes: affine_mm.Pipes,
    x: mtl.Buffer,
    sums: mtl.Buffer,
    y: mtl.Buffer,
    offsets: mtl.Buffer,
    order: mtl.Buffer,
    gate: Q,
    up: Q,
    m: u32,
    experts: u32,

    fn glu(g: *const Gathered, e: mtl.ComputeEncoder) void {
        affine_mm.gatherGlu(e, g.pipes, Ref{ .buf = g.x }, Ref{ .buf = g.sums }, g.gate, g.up, Ref{ .buf = g.offsets }, Ref{ .buf = g.order }, Ref{ .buf = g.y }, g.m, g.experts, 1, 3.0e38);
    }
    fn down(g: *const Gathered, e: mtl.ComputeEncoder) void {
        affine_mm.gather(e, g.pipes, Ref{ .buf = g.x }, Ref{ .buf = g.sums }, g.gate, Ref{ .buf = g.offsets }, Ref{ .buf = g.y }, g.m, g.experts);
    }
};

const Shape = struct { n: usize, k: usize, name: []const u8 };

pub fn main(init: std.process.Init) !void {
    _ = init;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const M: usize = env("GEMM_BENCH_M", 8192);
    const reps: usize = @max(1, env("GEMM_BENCH_REPS", 20));
    const warm: usize = env("GEMM_BENCH_WARM", 3);
    const opts = mtl.ResourceOptions.shared;

    // core affine_mm at 4 bits, groups of 64, bf16 out (as glm_ax's model.zig builds it)
    var pipes: affine_mm.Pipes = undefined;
    {
        const text = try affine_mm.source(device, a, .{ .bits = 4, .group = 64 });
        defer a.free(text);
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        for (affine_mm.names, 0..) |n, i| pipes[i] = try mtl.Pipeline.init(device, lib, n, false);
    }
    defer for (pipes) |p| p.deinit();
    // core qwen_vision's bf16 NAX GEMM, by (M % 64 == 0, N % 128 == 0) (as glm_ax's router GEMM)
    var gemm: [4]mtl.Pipeline = undefined;
    {
        const text = try tf.frags.source(device, a, ks.core_qwen_vision);
        defer a.free(text);
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        for (&gemm, [_][:0]const u8{ "qwv_gemm_bf16_nt_00", "qwv_gemm_bf16_nt_01", "qwv_gemm_bf16_nt_10", "qwv_gemm_bf16_nt_11" }) |*p, name| p.* = try mtl.Pipeline.init(device, lib, name, false);
    }
    defer for (gemm) |p| p.deinit();
    std.debug.print("gemm_bench: M={d}, {d} timed runs (median) after {d} warmups, tensor units: {}\n", .{ M, reps, warm, device.tensorUnits() });
    std.debug.print("TFLOPS = 2*M*N*K / median GPU seconds (gate+up SwiGLU: 2*2*M*N*K)\n\n", .{});

    var rng = Rng{ .s = 0x9e3779b97f4a7c15 };
    const shapes = [_]Shape{
        .{ .n = 2048, .k = 6144, .name = "expert gate/up" },
        .{ .n = 6144, .k = 2048, .name = "expert down" },
        .{ .n = 6144, .k = 16384, .name = "o_proj" },
        .{ .n = 2816, .k = 6144, .name = "x projection" },
    };
    var summary: [shapes.len][3]f64 = undefined;
    var all_ok = true;
    for (shapes, 0..) |sh, si| {
        const N = sh.n;
        const K = sh.k;
        const flops = 2.0 * @as(f64, @floatFromInt(M)) * @as(f64, @floatFromInt(N)) * @as(f64, @floatFromInt(K));
        const x = try device.buffer(M * K * 2, opts);
        defer x.deinit();
        for (x.slice(u16, M * K)) |*v| v.* = bf16(rng.unit());
        const sums = try device.buffer(M * (K / G) * 4, opts);
        defer sums.deinit();
        const y = try device.buffer(M * N * 2, opts);
        defer y.deinit();
        const yb = try device.buffer(M * N * 2, opts);
        defer yb.deinit();
        const q = try Affine.init(device, &rng, N, N, K);
        defer q.deinit();
        // the bf16 GEMM's weights: the same matrix dequantized (rounded to bf16), [N, K]
        const wb = try device.buffer(N * K * 2, opts);
        defer wb.deinit();
        {
            const codes = q.q.w.buf.slice(u8, N * K / 2);
            const sc = q.q.s.buf.slice(u16, N * K / G);
            const bi = q.q.b.buf.slice(u16, N * K / G);
            const out = wb.slice(u16, N * K);
            for (0..N * K) |i| {
                const code: u32 = (codes[i / 2] >> @intCast(4 * (i % 2))) & 15;
                out[i] = bf16(f32of(sc[i / G]) * @as(f32, @floatFromInt(code)) + f32of(bi[i / G]));
            }
        }
        const tn = (N + 127) / 128;
        const tm = (M + 63) / 64;
        var p: [16]i32 = @splat(0);
        for ([_]usize{ M, N, K, K, K, N, tn, tm, 2, K / 256 }, 0..) |v, j| p[j] = @intCast(v);
        const d = Dense{
            .pipes = pipes,
            .gemm = gemm[@as(usize, @intFromBool(M % 64 == 0)) * 2 + @intFromBool(N % 128 == 0)],
            .x = x,
            .sums = sums,
            .y = y,
            .wb = wb,
            .yb = yb,
            .p = p,
            .grid = .{ tn * 4 * 32, (tm + 3) / 4 * 4 },
            .q = q.q,
            .m = @intCast(M),
            .k = @intCast(K),
        };
        std.debug.print("[{s}] M={d} N={d} K={d} ({d:.2} TFLOP a product)\n", .{ sh.name, M, N, K, flops / 1e12 });
        const t_sums = try timeIt(queue, &d, Dense.rowSums, warm, reps, "tf_affine_row_sums");
        const t_mm = try timeIt(queue, &d, Dense.mm, warm, reps, "tf_affine_mm");
        const t_both = try timeIt(queue, &d, Dense.sumsAndMm, warm, reps, "row sums + tf_affine_mm");
        const t_nax = try timeIt(queue, &d, Dense.nax, warm, reps, "qwv_gemm_bf16_nt");
        // sampled outputs against fp64 sums
        var ok = true;
        const xs = x.slice(u16, M * K);
        const wbs = wb.slice(u16, N * K);
        for (0..8) |si2| {
            const r = (si2 * 1031 + 7) % M;
            const c = (si2 * 389 + 3) % N;
            var ref_q: f64 = 0;
            var mag_q: f64 = 0;
            var ref_b: f64 = 0;
            var mag_b: f64 = 0;
            for (0..K) |kk| {
                const xv: f64 = f32of(xs[r * K + kk]);
                const wq = q.at(c, kk);
                const wbv: f64 = f32of(wbs[c * K + kk]);
                ref_q += xv * wq;
                mag_q += @abs(xv * wq);
                ref_b += xv * wbv;
                mag_b += @abs(xv * wbv);
            }
            const got_q: f64 = f32of(y.slice(u16, M * N)[r * N + c]);
            const got_b: f64 = f32of(yb.slice(u16, M * N)[r * N + c]);
            if (!close(got_q, ref_q, mag_q)) {
                ok = false;
                std.debug.print("  MISMATCH tf_affine_mm [{d},{d}]: {d:.5} vs host {d:.5}\n", .{ r, c, got_q, ref_q });
            }
            if (!close(got_b, ref_b, mag_b)) {
                ok = false;
                std.debug.print("  MISMATCH qwv_gemm_bf16_nt [{d},{d}]: {d:.5} vs host {d:.5}\n", .{ r, c, got_b, ref_b });
            }
        }
        all_ok = all_ok and ok;
        std.debug.print("  4-bit tf_affine_mm             {d:8.3} ms  {d:6.1} TFLOPS\n", .{ 1e3 * t_mm, tflops(flops, t_mm) });
        std.debug.print("  4-bit row sums + tf_affine_mm  {d:8.3} ms  {d:6.1} TFLOPS   (row sums alone {d:.3} ms)\n", .{ 1e3 * t_both, tflops(flops, t_both), 1e3 * t_sums });
        std.debug.print("  bf16  qwv_gemm_bf16_nt (NAX)   {d:8.3} ms  {d:6.1} TFLOPS\n", .{ 1e3 * t_nax, tflops(flops, t_nax) });
        std.debug.print("  bf16 NAX / 4-bit mm speed: {d:.2}x   sampled outputs vs host: {s}\n\n", .{ t_mm / t_nax, if (ok) "ok" else "MISMATCH" });
        summary[si] = .{ tflops(flops, t_mm), tflops(flops, t_both), tflops(flops, t_nax) };
    }

    // the gathered expert kernels prompt chunks use: M rows split evenly over E experts (1 = one dense product)
    const ex_list: []const u8 = if (std.c.getenv("GEMM_BENCH_EXPERTS")) |v| std.mem.span(v) else "1,32";
    var it = std.mem.tokenizeScalar(u8, ex_list, ',');
    var printed_head = false;
    while (it.next()) |tok| {
        const E: usize = std.fmt.parseInt(usize, tok, 10) catch continue;
        if (E == 0 or M % E != 0) continue;
        if (!printed_head) {
            std.debug.print("gathered experts (core affine_mm, rows sorted by expert, topk 1):\n", .{});
            printed_head = true;
        }
        const offsets = try device.buffer(E * 4, opts);
        defer offsets.deinit();
        for (offsets.slice(i32, E), 0..) |*o, i| o.* = @intCast(i * (M / E));
        const order = try device.buffer(M * 4, opts);
        defer order.deinit();
        for (order.slice(i32, M), 0..) |*o, i| o.* = @intCast(i);
        inline for (.{ true, false }) |is_glu| {
            const N: usize = if (is_glu) 2048 else 6144;
            const K: usize = if (is_glu) 6144 else 2048;
            const x = try device.buffer(M * K * 2, opts);
            defer x.deinit();
            for (x.slice(u16, M * K)) |*v| v.* = bf16(rng.unit());
            const sums = try device.buffer(M * (K / G) * 4, opts);
            defer sums.deinit();
            const y = try device.buffer(M * N * 2, opts);
            defer y.deinit();
            const gate = try Affine.init(device, &rng, E * N, N, K);
            defer gate.deinit();
            const up = try Affine.init(device, &rng, if (is_glu) E * N else 64, N, K);
            defer up.deinit();
            const g = Gathered{ .pipes = pipes, .x = x, .sums = sums, .y = y, .offsets = offsets, .order = order, .gate = gate.q, .up = up.q, .m = @intCast(M), .experts = @intCast(E) };
            {
                const cb = queue.commandBuffer();
                const e = cb.compute(.serial);
                affine_mm.rowSums(e, pipes, G, Ref{ .buf = x }, Ref{ .buf = sums }, @intCast(M), @intCast(K));
                e.end();
                cb.commit();
                cb.wait();
            }
            const flops = (if (is_glu) 4.0 else 2.0) * @as(f64, @floatFromInt(M)) * @as(f64, @floatFromInt(N)) * @as(f64, @floatFromInt(K));
            const t = try timeIt(queue, &g, if (is_glu) Gathered.glu else Gathered.down, warm, reps, if (is_glu) "tf_affine_gather_glu" else "tf_affine_gather");
            // sampled outputs against fp64 sums (gate and up SwiGLU'd: silu(g) * u)
            var ok = true;
            const xs = x.slice(u16, M * K);
            for (0..8) |si2| {
                const r = (si2 * 1031 + 7) % M;
                const c = (si2 * 389 + 3) % N;
                const ex = r / (M / E);
                var rg: f64 = 0;
                var ru: f64 = 0;
                var mag: f64 = 0;
                for (0..K) |kk| {
                    const xv: f64 = f32of(xs[r * K + kk]);
                    const wg = gate.at(ex * N + c, kk);
                    rg += xv * wg;
                    mag += @abs(xv * wg);
                    if (is_glu) ru += xv * up.at(ex * N + c, kk);
                }
                const ref = if (is_glu) rg / (1 + @exp(-rg)) * ru else rg;
                const got: f64 = f32of(y.slice(u16, M * N)[r * N + c]);
                const tol_mag = if (is_glu) mag * (@abs(ru) + @abs(rg)) else mag;
                // the SwiGLU rounds gate, sigmoid, silu, up and the product to bf16: about five roundings
                const fine = if (is_glu) @abs(got - ref) <= @abs(ref) / 16.0 + 1e-4 * tol_mag + 1e-6 else close(got, ref, tol_mag);
                if (!fine) {
                    ok = false;
                    std.debug.print("  MISMATCH {s} E={d} [{d},{d}]: {d:.5} vs host {d:.5}\n", .{ if (is_glu) "gather_glu" else "gather", E, r, c, got, ref });
                }
            }
            all_ok = all_ok and ok;
            std.debug.print("  {s} E={d:3} ({d} rows each) N={d} K={d}  {d:8.3} ms  {d:6.1} TFLOPS   sampled outputs: {s}\n", .{ if (is_glu) "tf_affine_gather_glu (gate+up+SwiGLU)" else "tf_affine_gather (down)            ", E, M / E, N, K, 1e3 * t, tflops(flops, t), if (ok) "ok" else "MISMATCH" });
        }
    }

    std.debug.print("\nsummary (TFLOPS)       4-bit mm   4-bit sums+mm   bf16 NAX\n", .{});
    for (shapes, summary) |sh, s| std.debug.print("  {s:<16} N={d:5} K={d:5}  {d:7.1}  {d:13.1}  {d:9.1}\n", .{ sh.name, sh.n, sh.k, s[0], s[1], s[2] });
    std.debug.print("checks: {s}\n", .{if (all_ok) "all sampled outputs match the host" else "SOME MISMATCHES (see above)"});
}

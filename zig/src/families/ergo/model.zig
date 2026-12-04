//! Amazon Ergo Metal model: pipelines, weights, uneven TP/EP config, and MCDMA pair hook.
const std = @import("std");
const mtl = @import("metal");
const ks = @import("kernel_sources");
const cfg = @import("config.zig");
const wts = @import("weights.zig");
const tp_mod = @import("../glm_ax/tp.zig");
const frags = @import("../../core/frags.zig");
const platform = @import("sys");

pub const Kernel = enum(usize) {
    embed_f32,
    rms_norm_bf16,
    mv_r1,
    mv_r4,
    mv_r8,
    mv_r9,
    mv_r16,
    mv_relu2_r1,
    mv_relu2_r4,
    mv_relu2_r8,
    mv_relu2_r9,
    mv_relu2_r16,
    mv_f32_r1,
    mv_f32_r4,
    mv_f32_r8,
    mv_f32_r9,
    mv_f32_r16,
    mma,
    mma_relu2,
    mma_f32,
    mma_r16,
    mma_relu2_r16,
    mma_f32_r16,
    qk_rope_cache,
    gqa_split,
    gqa_merge,
    flash_prefill,
    route_sigmoid,
    route_plan,
    mxfp4_up_r1,
    mxfp4_up_r4,
    mxfp4_up_r8,
    mxfp4_up_mma,
    mxfp4_down_r1,
    mxfp4_down_r4,
    mxfp4_down_r8,
    mxfp4_down_mma,
    mxfp4_up_v1,
    mxfp4_down_v1,
    mxfp4_up_vm,
    mxfp4_down_vm,
    expert_rms,
    shared_rms,
    moe_partial_f32,
    moe_partial_bf16,
    local_gate_norm,
    pair_gate_norm_spin,
    pair_gate_norm_spin_bf16,
    pair_bcast_embed,
    pair_gate_norm_ev,
    pair_gate_norm_ev_bf16,
    pair_bcast_embed_ev,
    argmax_f32,
    kv_copy_rows,
    tap_copy_rows,
    qk_rope_batch,
    gqa_batch,
    bf16_to_q8_row,
    moe_partial_q8_row,
    pair_gate_norm_ev_q8,
    q8_mv_f32,
    q8_mv_bf16,
    q8_mv_relu2,
    q8_mv_bf16_r1,
    q8_mv_bf16_r2,
    q8_mv_bf16_r3,
    q8_mv_bf16_r4,
    q8_mv_bf16_r9,
    q8_mv_relu2_r1,
    q8_mv_relu2_r2,
    q8_mv_relu2_r3,
    q8_mv_relu2_r4,
    q8_mv_relu2_r9,
    q8_mv_f32_r1,
    q8_mv_f32_r2,
    q8_mv_f32_r3,
    q8_mv_f32_r4,
    q8_mv_f32_r8,
    q8_mv_f32_r9,
    q8_mma_bf16,
    q8_mma_relu2,
    q8_mma_f32,
    argmax_val_f32,
    pair_shared_rms_spin,
    pair_shared_rms_ev,
    pair_shared_rms_ev_q8,
    moe_combine_local_gate_norm,
    q4_mv_bf16,
    q4_mv_relu2,
    q4_mv_f32,
    q4_mv_bf16_r1,
    q4_mv_bf16_r2,
    q4_mv_bf16_r3,
    q4_mv_bf16_r4,
    q4_mv_bf16_r9,
    q4_mv_relu2_r1,
    q4_mv_relu2_r2,
    q4_mv_relu2_r3,
    q4_mv_relu2_r4,
    q4_mv_relu2_r9,
    q4_mv_f32_r1,
    q4_mv_f32_r2,
    q4_mv_f32_r3,
    q4_mv_f32_r4,
    q4_mv_f32_r9,
    q4_mma_bf16,
    q4_mma_relu2,
    q4_mma_f32,
};

const kernel_names = [_][:0]const u8{
    "ergo_embed_f32",
    "ergo_rms_norm_bf16",
    "ergo_bf16_mv_r1",
    "ergo_bf16_mv_r4",
    "ergo_bf16_mv_r8",
    "ergo_bf16_mv_r9",
    "ergo_bf16_mv_r16",
    "ergo_bf16_mv_relu2_r1",
    "ergo_bf16_mv_relu2_r4",
    "ergo_bf16_mv_relu2_r8",
    "ergo_bf16_mv_relu2_r9",
    "ergo_bf16_mv_relu2_r16",
    "ergo_bf16_mv_f32_r1",
    "ergo_bf16_mv_f32_r4",
    "ergo_bf16_mv_f32_r8",
    "ergo_bf16_mv_f32_r9",
    "ergo_bf16_mv_f32_r16",
    "ergo_bf16_mma",
    "ergo_bf16_mma_relu2",
    "ergo_bf16_mma_f32",
    "ergo_bf16_mma_r16",
    "ergo_bf16_mma_relu2_r16",
    "ergo_bf16_mma_f32_r16",
    "ergo_qk_rope_cache",
    "ergo_gqa_split",
    "ergo_gqa_merge",
    "ergo_flash_prefill",
    "ergo_route_sigmoid",
    "ergo_route_plan",
    "ergo_mxfp4_up_r1",
    "ergo_mxfp4_up_r4",
    "ergo_mxfp4_up_r8",
    "ergo_mxfp4_up_mma",
    "ergo_mxfp4_down_r1",
    "ergo_mxfp4_down_r4",
    "ergo_mxfp4_down_r8",
    "ergo_mxfp4_down_mma",
    "ergo_mxfp4_up_v1",
    "ergo_mxfp4_down_v1",
    "ergo_mxfp4_up_vm",
    "ergo_mxfp4_down_vm",
    "ergo_expert_rms",
    "ergo_shared_rms",
    "ergo_moe_partial_f32",
    "ergo_moe_partial_bf16",
    "ergo_local_gate_norm",
    "ergo_pair_gate_norm_spin",
    "ergo_pair_gate_norm_spin_bf16",
    "ergo_pair_bcast_embed",
    "ergo_pair_gate_norm_ev",
    "ergo_pair_gate_norm_ev_bf16",
    "ergo_pair_bcast_embed_ev",
    "ergo_argmax_f32",
    "ergo_kv_copy_rows",
    "ergo_tap_copy_rows",
    "ergo_qk_rope_batch",
    "ergo_gqa_batch",
    "ergo_bf16_to_q8_row",
    "ergo_moe_partial_q8_row",
    "ergo_pair_gate_norm_ev_q8",
    "ergo_q8_mv_f32",
    "ergo_q8_mv_bf16",
    "ergo_q8_mv_relu2",
    "ergo_q8_mv_bf16_r1",
    "ergo_q8_mv_bf16_r2",
    "ergo_q8_mv_bf16_r3",
    "ergo_q8_mv_bf16_r4",
    "ergo_q8_mv_bf16_r9",
    "ergo_q8_mv_relu2_r1",
    "ergo_q8_mv_relu2_r2",
    "ergo_q8_mv_relu2_r3",
    "ergo_q8_mv_relu2_r4",
    "ergo_q8_mv_relu2_r9",
    "ergo_q8_mv_f32_r1",
    "ergo_q8_mv_f32_r2",
    "ergo_q8_mv_f32_r3",
    "ergo_q8_mv_f32_r4",
    "ergo_q8_mv_f32_r8",
    "ergo_q8_mv_f32_r9",
    "ergo_q8_mma_bf16",
    "ergo_q8_mma_relu2",
    "ergo_q8_mma_f32",
    "ergo_argmax_val_f32",
    "ergo_pair_shared_rms_spin",
    "ergo_pair_shared_rms_ev",
    "ergo_pair_shared_rms_ev_q8",
    "ergo_moe_combine_local_gate_norm",
    "ergo_q4_mv_bf16",
    "ergo_q4_mv_relu2",
    "ergo_q4_mv_f32",
    "ergo_q4_mv_bf16_r1",
    "ergo_q4_mv_bf16_r2",
    "ergo_q4_mv_bf16_r3",
    "ergo_q4_mv_bf16_r4",
    "ergo_q4_mv_bf16_r9",
    "ergo_q4_mv_relu2_r1",
    "ergo_q4_mv_relu2_r2",
    "ergo_q4_mv_relu2_r3",
    "ergo_q4_mv_relu2_r4",
    "ergo_q4_mv_relu2_r9",
    "ergo_q4_mv_f32_r1",
    "ergo_q4_mv_f32_r2",
    "ergo_q4_mv_f32_r3",
    "ergo_q4_mv_f32_r4",
    "ergo_q4_mv_f32_r9",
    "ergo_q4_mma_bf16",
    "ergo_q4_mma_relu2",
    "ergo_q4_mma_f32",
};

pub const LoadOptions = struct {
    layers: ?u32 = null,
    tp_ranks: u32 = 1,
    tp_rank: u32 = 0,
};

pub const Model = struct {
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    config: cfg.Config,
    tp: cfg.Tp,
    weights: wts.Weights,
    pipes: [kernel_names.len]mtl.Pipeline,
    tap_pipe: mtl.Pipeline,
    xp_up: mtl.Pipeline,
    xp_down: mtl.Pipeline,
    xp_up128: mtl.Pipeline,
    xp_down128: mtl.Pipeline,
    xp_up32: mtl.Pipeline,
    xp_down32: mtl.Pipeline,
    tfq5_up_slot: mtl.Pipeline,
    tfq5_down_slot: mtl.Pipeline,
    tfq5_up_gemm: mtl.Pipeline,
    tfq5_down_gemm: mtl.Pipeline,
    tfq5_up_slot_r6: mtl.Pipeline,
    tfq5_down_slot_r6: mtl.Pipeline,
    tfq5_up_gemm_r6: mtl.Pipeline,
    tfq5_down_gemm_r6: mtl.Pipeline,
    tfq5_fwht_x_up: mtl.Pipeline,
    tfq5_fwht_x_down: mtl.Pipeline,
    tfq5_splitk_r6: mtl.Pipeline,
    tfq5_splitk_r6_h32: mtl.Pipeline,
    tfq5_splitk_r6_h32_b1: mtl.Pipeline,
    tfq5_up_to_down_xrot: mtl.Pipeline,
    tfq5_reduce_y_up: mtl.Pipeline,
    tfq5_reduce_y_down: mtl.Pipeline,
    tfq5_reduce_y_down_rms: mtl.Pipeline,
    warmed: bool = false,
    gemm: mtl.Pipeline,
    relu2: mtl.Pipeline,
    q8_nax_bf16: mtl.Pipeline,
    q8_nax_relu2: mtl.Pipeline,
    q8_nax_f32: mtl.Pipeline,
    q4_nax_bf16: mtl.Pipeline,
    q4_nax_relu2: mtl.Pipeline,
    q4_nax_f32: mtl.Pipeline,
    q4_nax_r16_bf16: mtl.Pipeline,
    q4_nax_r16_relu2: mtl.Pipeline,
    q4_nax_r16_f32: mtl.Pipeline,
    q8_nax_r16_f32: mtl.Pipeline,
    attn: [2][2]mtl.Pipeline, // [query rows % 64 == 0][keys % 32 == 0]
    vattn: mtl.Pipeline,
    ring_vattn: mtl.Pipeline,
    vattn_min: usize,
    new_mm: bool,
    inv_freq: [64]f64,
    pair: ?*const tp_mod.Pair = null,

    pub fn load(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, opt: LoadOptions) !*Model {
        const c = try cfg.read(gpa, io, dir);
        const tp = try c.split(opt.tp_ranks, opt.tp_rank);
        const device = try mtl.Device.init();
        errdefer device.deinit();
        const queue = try device.queue();
        errdefer queue.deinit();

        var rb: [64]u8 = undefined;
        const src = try std.mem.concat(gpa, u8, &.{ try std.fmt.bufPrint(&rb, "#define ERGO_TP_RANK {d}u\n", .{tp.rank}), ks.ergo });
        defer gpa.free(src);
        const lib = try mtl.Library.fromSource(device, src, .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise });
        defer lib.deinit();

        var pipes: [kernel_names.len]mtl.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (pipes[0..made]) |p| p.deinit();
        for (kernel_names, 0..) |name, idx| {
            pipes[idx] = try mtl.Pipeline.init(device, lib, name, false);
            made += 1;
        }

        const ds_lib = try mtl.Library.fromSource(device, ks.ergo_dspark, .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise });
        defer ds_lib.deinit();
        const tap_pipe = try mtl.Pipeline.init(device, ds_lib, "ds_capture_tap", false);
        errdefer tap_pipe.deinit();
        const xp_txt = try std.mem.replaceOwned(u8, gpa, ks.ergo_xp, "#include \"affine_mm_nonfinite.h\"", ks.core_affine_nonfinite);
        defer gpa.free(xp_txt);
        const xp_src = try frags.source(device, gpa, xp_txt);
        defer gpa.free(xp_src);
        const xp_lib = try mtl.Library.fromSource(device, xp_src, mtl.CompileOptions.mlx());
        defer xp_lib.deinit();
        const xp_up = try mtl.Pipeline.init(device, xp_lib, "ergo_xp_up_mm", false);
        const xp_down = try mtl.Pipeline.init(device, xp_lib, "ergo_xp_down_mm", false);
        const xp_up128 = try mtl.Pipeline.init(device, xp_lib, "ergo_xp_up_mm128", false);
        const xp_down128 = try mtl.Pipeline.init(device, xp_lib, "ergo_xp_down_mm128", false);
        const xp_up32 = try mtl.Pipeline.init(device, xp_lib, "ergo_xp_up_mm32", false);
        const xp_down32 = try mtl.Pipeline.init(device, xp_lib, "ergo_xp_down_mm32", false);
        const tfq_src = try frags.source(device, gpa, ks.ergo_tfq5);
        defer gpa.free(tfq_src);
        const tfq_lib = try mtl.Library.fromSource(device, tfq_src, mtl.CompileOptions.mlx());
        defer tfq_lib.deinit();
        const tfq5_up_slot = try mtl.Pipeline.init(device, tfq_lib, "ergo_tfq5_up_slot", false);
        const tfq5_down_slot = try mtl.Pipeline.init(device, tfq_lib, "ergo_tfq5_down_slot", false);
        const tfq5_up_gemm = try mtl.Pipeline.init(device, tfq_lib, "ergo_tfq5_up_gemm", false);
        const tfq5_down_gemm = try mtl.Pipeline.init(device, tfq_lib, "ergo_tfq5_down_gemm", false);
        const tfq5_up_slot_r6 = try mtl.Pipeline.init(device, tfq_lib, "ergo_tfq5_up_slot_r6", false);
        const tfq5_down_slot_r6 = try mtl.Pipeline.init(device, tfq_lib, "ergo_tfq5_down_slot_r6", false);
        const tfq5_up_gemm_r6 = try mtl.Pipeline.init(device, tfq_lib, "ergo_tfq5_up_gemm_r6", false);
        const tfq5_down_gemm_r6 = try mtl.Pipeline.init(device, tfq_lib, "ergo_tfq5_down_gemm_r6", false);
        const tfq5_fwht_x_up = try mtl.Pipeline.init(device, tfq_lib, "ergo_tfq5_fwht_x_up", false);
        const tfq5_fwht_x_down = try mtl.Pipeline.init(device, tfq_lib, "ergo_tfq5_fwht_x_down", false);
        const tfq5_splitk_r6 = try mtl.Pipeline.init(device, tfq_lib, "ergo_tfq5_splitk_r6", false);
        const tfq5_splitk_r6_h32 = try mtl.Pipeline.init(device, tfq_lib, "ergo_tfq5_splitk_r6_h32", false);
        const tfq5_splitk_r6_h32_b1 = try mtl.Pipeline.init(device, tfq_lib, "ergo_tfq5_splitk_r6_h32_b1", false);
        const tfq5_up_to_down_xrot = try mtl.Pipeline.init(device, tfq_lib, "ergo_tfq5_up_to_down_xrot", false);
        const tfq5_reduce_y_up = try mtl.Pipeline.init(device, tfq_lib, "ergo_tfq5_reduce_y_up", false);
        const tfq5_reduce_y_down = try mtl.Pipeline.init(device, tfq_lib, "ergo_tfq5_reduce_y_down", false);
        const tfq5_reduce_y_down_rms = try mtl.Pipeline.init(device, tfq_lib, "ergo_tfq5_reduce_y_down_rms", false);
        const gm_src = try frags.source(device, gpa, ks.ergo_gemm);
        defer gpa.free(gm_src);
        const gm_lib = try mtl.Library.fromSource(device, gm_src, mtl.CompileOptions.mlx());
        defer gm_lib.deinit();
        const gemm = try mtl.Pipeline.init(device, gm_lib, "ergo_gemm_bf16", false);
        const relu2 = try mtl.Pipeline.init(device, gm_lib, "ergo_relu2_bf16", false);
        const q8_nax_bf16 = try mtl.Pipeline.init(device, gm_lib, "ergo_q8_nax_bf16", false);
        const q8_nax_relu2 = try mtl.Pipeline.init(device, gm_lib, "ergo_q8_nax_relu2", false);
        const q8_nax_f32 = try mtl.Pipeline.init(device, gm_lib, "ergo_q8_nax_f32", false);
        const q4_nax_bf16 = try mtl.Pipeline.init(device, gm_lib, "ergo_q4_nax_bf16", false);
        const q4_nax_relu2 = try mtl.Pipeline.init(device, gm_lib, "ergo_q4_nax_relu2", false);
        const q4_nax_f32 = try mtl.Pipeline.init(device, gm_lib, "ergo_q4_nax_f32", false);
        const q4_nax_r16_bf16 = try mtl.Pipeline.init(device, gm_lib, "ergo_q4_nax_r16_bf16", false);
        const q4_nax_r16_relu2 = try mtl.Pipeline.init(device, gm_lib, "ergo_q4_nax_r16_relu2", false);
        const q4_nax_r16_f32 = try mtl.Pipeline.init(device, gm_lib, "ergo_q4_nax_r16_f32", false);
        const q8_nax_r16_f32 = try mtl.Pipeline.init(device, gm_lib, "ergo_q8_nax_r16_f32", false);
        const at_src = try frags.source(device, gpa, ks.ergo_attn);
        defer gpa.free(at_src);
        const at_lib = try mtl.Library.fromSource(device, at_src, mtl.CompileOptions.mlx());
        defer at_lib.deinit();
        var attn: [2][2]mtl.Pipeline = undefined;
        for (0..2) |aq| for (0..2) |ak| {
            var nb: [160]u8 = undefined;
            const nm = try std.fmt.bufPrintSentinel(&nb, "custom_kernel_tf_attention_nax_bf16_{s}_{s}_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_float_bfloat16_t", .{ if (aq == 1) "t" else "n", if (ak == 1) "t" else "n" }, 0);
            attn[aq][ak] = try mtl.Pipeline.init(device, at_lib, nm, false);
        };
        const vattn = try mtl.Pipeline.init(device, at_lib, "ergo_verify_attn", false);
        const ring_vattn = try mtl.Pipeline.init(device, at_lib, "ergo_ring_vattn", false);
        var weights = try wts.load(gpa, io, device, dir, &c, tp, opt.layers);
        errdefer weights.deinit();

        var inv_freq: [64]f64 = undefined;
        const hd: f64 = @floatFromInt(c.head_dim);
        for (0..64) |j| {
            inv_freq[j] = 1.0 / std.math.pow(f64, c.rope_theta, @as(f64, @floatFromInt(2 * j)) / hd);
        }

        const m = try gpa.create(Model);
        m.* = .{
            .gpa = gpa,
            .device = device,
            .queue = queue,
            .config = c,
            .tp = tp,
            .weights = weights,
            .pipes = pipes,
            .tap_pipe = tap_pipe,
            .xp_up = xp_up,
            .xp_down = xp_down,
            .xp_up128 = xp_up128,
            .xp_down128 = xp_down128,
            .xp_up32 = xp_up32,
            .xp_down32 = xp_down32,
            .tfq5_up_slot = tfq5_up_slot,
            .tfq5_down_slot = tfq5_down_slot,
            .tfq5_up_gemm = tfq5_up_gemm,
            .tfq5_down_gemm = tfq5_down_gemm,
            .tfq5_up_slot_r6 = tfq5_up_slot_r6,
            .tfq5_down_slot_r6 = tfq5_down_slot_r6,
            .tfq5_up_gemm_r6 = tfq5_up_gemm_r6,
            .tfq5_down_gemm_r6 = tfq5_down_gemm_r6,
            .tfq5_fwht_x_up = tfq5_fwht_x_up,
            .tfq5_fwht_x_down = tfq5_fwht_x_down,
            .tfq5_splitk_r6 = tfq5_splitk_r6,
            .tfq5_splitk_r6_h32 = tfq5_splitk_r6_h32,
            .tfq5_splitk_r6_h32_b1 = tfq5_splitk_r6_h32_b1,
            .tfq5_up_to_down_xrot = tfq5_up_to_down_xrot,
            .tfq5_reduce_y_up = tfq5_reduce_y_up,
            .tfq5_reduce_y_down = tfq5_reduce_y_down,
            .tfq5_reduce_y_down_rms = tfq5_reduce_y_down_rms,
            .gemm = gemm,
            .relu2 = relu2,
            .q8_nax_bf16 = q8_nax_bf16,
            .q8_nax_relu2 = q8_nax_relu2,
            .q8_nax_f32 = q8_nax_f32,
            .q4_nax_bf16 = q4_nax_bf16,
            .q4_nax_relu2 = q4_nax_relu2,
            .q4_nax_f32 = q4_nax_f32,
            .q4_nax_r16_bf16 = q4_nax_r16_bf16,
            .q4_nax_r16_relu2 = q4_nax_r16_relu2,
            .q4_nax_r16_f32 = q4_nax_r16_f32,
            .q8_nax_r16_f32 = q8_nax_r16_f32,
            .attn = attn,
            .vattn = vattn,
            .ring_vattn = ring_vattn,
            .vattn_min = if (platform.c.getenv("ERGO_VATTN_MIN")) |v| (std.fmt.parseInt(usize, std.mem.span(v), 10) catch 4096) else 4096,
            .new_mm = device.tensorUnits() and platform.c.getenv("ERGO_OLD_MM") == null,
            .inv_freq = inv_freq,
        };
        return m;
    }

    pub fn deinit(m: *Model) void {
        for (m.pipes) |p| p.deinit();
        m.tap_pipe.deinit();
        m.weights.deinit();
        m.queue.deinit();
        m.device.deinit();
        m.gpa.destroy(m);
    }

    pub fn pipe(m: *const Model, k: Kernel) mtl.Pipeline {
        return m.pipes[@intFromEnum(k)];
    }
};

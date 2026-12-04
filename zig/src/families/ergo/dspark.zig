//! Amazon Ergo DSpark drafter (Amazon-FMR/Ergo-dspark: 5-layer Qwen3 GQA 64Q/8KV, block_size=8, Markov rank-256 + confidence head).
//! Runs 100% on Rank 0 (Mac A), sharing Rank 0's tok_embeddings and output.weight.
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
const ks = @import("kernel_sources");
const st = @import("../../core/safetensors.zig");
const mdl = @import("model.zig");
const fwd = @import("forward.zig");
const Model = mdl.Model;

const opt_shared = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

pub const tap_layers = [5]usize{ 0, 15, 30, 45, 60 }; // target_layer_ids = [1, 16, 31, 46, 61] -> layer outputs id - 1
pub const max_absorb: usize = 512;

pub const Config = struct {
    layers: u32 = 5,
    hidden: u32 = 8192,
    heads: u32 = 64,
    kv_heads: u32 = 8,
    head_dim: u32 = 128,
    ffn: u32 = 16384,
    window: u32 = 32768,
    block: u32 = 8,
    mask: u32 = 4,
    rank: u32 = 256,
    vocab: u32 = 262144,
    theta: f64 = 1_000_000.0,
    eps: f32 = 1e-12,

    pub fn ring(c: *const Config) u32 {
        return std.mem.alignForward(u32, c.window + c.block, 128);
    }

    pub fn read(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Config {
        const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(path);
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 20));
        defer gpa.free(bytes);
        var doc = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{});
        defer doc.deinit();
        if (doc.value != .object) return error.BadErgoDSparkConfig;
        const o = doc.value.object;
        const getU = struct {
            fn f(obj: std.json.ObjectMap, k: []const u8, def: u32) u32 {
                const v = obj.get(k) orelse return def;
                return if (v == .integer and v.integer >= 0) @intCast(v.integer) else def;
            }
        }.f;
        const getF = struct {
            fn f(obj: std.json.ObjectMap, k: []const u8, def: f64) f64 {
                const v = obj.get(k) orelse return def;
                return switch (v) {
                    .float => |x| x,
                    .integer => |i| @floatFromInt(i),
                    else => def,
                };
            }
        }.f;
        var mask_id: u32 = 4;
        if (o.get("dflash_config")) |df| if (df == .object) {
            mask_id = getU(df.object, "mask_token_id", 4);
        };
        return .{
            .layers = getU(o, "num_hidden_layers", 5),
            .hidden = getU(o, "hidden_size", 8192),
            .heads = getU(o, "num_attention_heads", 64),
            .kv_heads = getU(o, "num_key_value_heads", 8),
            .head_dim = getU(o, "head_dim", 128),
            .ffn = getU(o, "intermediate_size", 16384),
            .window = getU(o, "sliding_window", 32768),
            .block = getU(o, "block_size", 8),
            .mask = mask_id,
            .rank = getU(o, "markov_rank", 256),
            .vocab = getU(o, "vocab_size", 262144),
            .theta = getF(o, "rope_theta", 1_000_000.0),
            .eps = @floatCast(getF(o, "rms_norm_eps", 1e-12)),
        };
    }
};

const QMat = struct {
    w: mtl.Buffer,
    s: ?mtl.Buffer = null,
    bits: u8 = 16,
    fn deinit(q: QMat) void {
        q.w.deinit();
        if (q.s) |sb| sb.deinit();
    }
    fn append(q: QMat, gpa: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer)) !void {
        try list.append(gpa, q.w);
        if (q.s) |sb| try list.append(gpa, sb);
    }
};

const Layer = struct {
    in_norm: mtl.Buffer,
    post_norm: mtl.Buffer,
    q_norm: mtl.Buffer,
    k_norm: mtl.Buffer,
    q: QMat,
    k: mtl.Buffer,
    v: mtl.Buffer,
    o: QMat,
    gate: QMat,
    up: QMat,
    down: QMat,
};

const DsPipe = enum(usize) { capture_tap, norm16, add_norm, qk_rope128, silu_mul, topk32, mwalk, q4_bf16, q4_f32, q8_bf16, q8_f32, pair_bcast_embed, pair_add_norm };
const pipe_names = [_][:0]const u8{ "ds_capture_tap", "ds_norm16", "ds_add_norm", "ds_qk_rope128", "ds_silu_mul", "ds_topk32", "ds_mwalk", "ds_q4_mv_r8_bf16", "ds_q4_mv_r8_f32", "ds_q8_mv_r8_bf16", "ds_q8_mv_r8_f32", "ds_pair_bcast_embed", "ds_pair_add_norm_spin" };
const DsPairArgs = extern struct { rows: u32, width: u32, x: u32, pad: u32 = 0, eps: f32, pad0: f32 = 0, pad1: f32 = 0, pad2: f32 = 0 };

const EmbedArgs = extern struct { rows: u32, width: u32 };
const DsNormArgs = extern struct { rows: u32, width: u32, add: u32, eps: f32 };
const DsQkArgs = extern struct { rows: u32, q_heads: u32, kv_heads: u32, start: u32, ring: u32, eps: f32, pad0: f32 = 0, pad1: f32 = 0 };
const AttnArgs = extern struct { rows: u32, q_heads: u32, kv_heads: u32, head_dim: u32, start: u32, ring: u32, swa_window: u32, splits: u32, scale: f32, non_causal: u32 = 0, pad1: u32 = 0, pad2: u32 = 0 };
const SiluArgs = extern struct { rows: u32, width: u32 };
const TopkArgs = extern struct { n: u32, stride: u32, chunks: u32, from_ids: u32 };
const MwalkArgs = extern struct { slots: u32, rank: u32, top: u32, vocab: u32, stride: u32, hidden: u32 };

fn preadAll(fd: c_int, off: u64, dst: []u8) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const want = @min(dst.len - done, 16 * 1024 * 1024);
        const r = std.c.pread(fd, dst.ptr + done, want, @intCast(off + done));
        if (r <= 0) return error.ShortRead;
        done += @intCast(r);
    }
}


const DsQArgs = extern struct { rows: u32, n: u32, k: u32, pad: u32 = 0 };

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn quantizeWorker(src: [*]const u16, dst_w: [*]u8, dst_s: [*]f16, n0: usize, n1: usize, k: usize, bits: u8) void {
    const groups = k >> 5;
    if (bits == 4) {
        const rowb = k >> 1;
        for (n0..n1) |r| {
            const sr = src + r * k;
            const wr = dst_w + r * rowb;
            const srow = dst_s + r * groups;
            for (0..groups) |g| {
                const sg = sr + g * 32;
                var amax: f32 = 0.0;
                var vals: [32]f32 = undefined;
                for (0..32) |i| {
                    const v = bf16ToF32(sg[i]);
                    vals[i] = v;
                    const av = @abs(v);
                    if (av > amax) amax = av;
                }
                const sc: f32 = if (amax > 0.0) amax / 7.0 else 0.0;
                const inv: f32 = if (sc > 0.0) 1.0 / sc else 0.0;
                srow[g] = @floatCast(sc);
                const wg = wr + g * 16;
                for (0..16) |i| {
                    const q0 = @as(u8, @intCast(std.math.clamp(@as(i32, @intFromFloat(@round(vals[2 * i] * inv))) + 8, 1, 15)));
                    const q1 = @as(u8, @intCast(std.math.clamp(@as(i32, @intFromFloat(@round(vals[2 * i + 1] * inv))) + 8, 1, 15)));
                    wg[i] = q0 | (q1 << 4);
                }
            }
        }
    } else {
        for (n0..n1) |r| {
            const sr = src + r * k;
            const wr: [*]i8 = @ptrCast(dst_w + r * k);
            const srow = dst_s + r * groups;
            for (0..groups) |g| {
                const sg = sr + g * 32;
                var amax: f32 = 0.0;
                var vals: [32]f32 = undefined;
                for (0..32) |i| {
                    const v = bf16ToF32(sg[i]);
                    vals[i] = v;
                    const av = @abs(v);
                    if (av > amax) amax = av;
                }
                const sc: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
                const inv: f32 = if (sc > 0.0) 1.0 / sc else 0.0;
                srow[g] = @floatCast(sc);
                const wg = wr + g * 32;
                for (0..32) |i| {
                    wg[i] = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round(vals[i] * inv))), -127, 127));
                }
            }
        }
    }
}

fn quantizeBuf(dev: mtl.Device, src_bytes: []const u8, n: usize, k: usize, bits: u8, tot: *usize) !QMat {
    const groups = k >> 5;
    const w_bytes = if (bits == 4) n * (k >> 1) else n * k;
    const s_bytes = n * groups * 2;
    const wb = try dev.buffer(@max(w_bytes, 16), opt_shared);
    errdefer wb.deinit();
    const sb = try dev.buffer(@max(s_bytes, 16), opt_shared);
    errdefer sb.deinit();
    const src_u16: [*]const u16 = @ptrCast(@alignCast(src_bytes.ptr));
    const dst_s: [*]f16 = @ptrCast(@alignCast(sb.contents()));
    const n_thr: usize = @min(@as(usize, 8), @max(@as(usize, 1), n / 256));
    var threads: [8]?std.Thread = @splat(null);
    const step = (n + n_thr - 1) / n_thr;
    for (0..n_thr) |ti| {
        const a0 = ti * step;
        const a1 = @min(n, a0 + step);
        if (a0 < a1) threads[ti] = try std.Thread.spawn(.{}, quantizeWorker, .{ src_u16, wb.contents(), dst_s, a0, a1, k, bits });
    }
    for (threads) |th| if (th) |t| t.join();
    tot.* += w_bytes + s_bytes;
    return .{ .w = wb, .s = sb, .bits = bits };
}

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    target: *const Model,
    config: Config,
    pipes: [pipe_names.len]mtl.Pipeline,
    inv_freq: [64]f64,
    // Weights
    fc: QMat,
    hidden_norm: mtl.Buffer,
    norm: mtl.Buffer,
    w1: mtl.Buffer,
    w2: mtl.Buffer,
    cw: mtl.Buffer,
    cb: mtl.Buffer,
    layers: []Layer,
    head_q: ?QMat = null,
    q_bits: u8 = 16,
    tp_on: bool = false,
    heads_l: u32 = 64,
    kv_l: u32 = 8,
    ffn_l: u32 = 16384,
    // Request-stable per-slot KV ring caches (max_slots x 5 layers; Keys-Concurrency-Patch!)
    max_slots: usize = 1,
    k_cache: []mtl.Buffer,
    v_cache: []mtl.Buffer,
    ctx_len: usize = 0,
    non_causal: bool = true,
    // Scratch buffers
    ids: mtl.Buffer,
    resid: mtl.Buffer,
    x: mtl.Buffer,
    y: mtl.Buffer,
    q_in: mtl.Buffer,
    k_in: mtl.Buffer,
    v_in: mtl.Buffer,
    q_out: mtl.Buffer,
    attn_o: mtl.Buffer,
    gate_buf: mtl.Buffer,
    up_buf: mtl.Buffer,
    act_buf: mtl.Buffer,
    fcx: mtl.Buffer,
    hctx: mtl.Buffer,
    cos_tab: mtl.Buffer,
    sin_tab: mtl.Buffer,
    po: mtl.Buffer,
    pm: mtl.Buffer,
    pl: mtl.Buffer,
    logits: mtl.Buffer,
    tv1: mtl.Buffer,
    ti1: mtl.Buffer,
    tv2: mtl.Buffer,
    ti2: mtl.Buffer,
    uv: mtl.Buffer,
    ui: mtl.Buffer,
    seq: mtl.Buffer,
    conf: mtl.Buffer,
    weight_bytes: usize = 0,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, target: *const Model, dir: []const u8) !*Drafter {
        const c = try Config.read(gpa, io, dir);
        if (c.hidden != target.config.hidden or c.vocab != target.config.vocab) return error.DSparkTargetMismatch;
        const dev = target.device;

        const ds_src = try std.fmt.allocPrint(gpa, "#define ERGO_TP_RANK {d}u\n{s}", .{ target.tp.rank, ks.ergo_dspark });
        defer gpa.free(ds_src);
        const lib = try mtl.Library.fromSource(dev, ds_src, .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise });
        defer lib.deinit();
        var pipes: [pipe_names.len]mtl.Pipeline = undefined;
        for (pipe_names, 0..) |nm, idx| pipes[idx] = try mtl.Pipeline.init(dev, lib, nm, false);

        // Open model.safetensors directly
        const path = try std.fs.path.joinZ(gpa, &.{ dir, "model.safetensors" });
        defer gpa.free(path);
        const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY });
        if (fd < 0) return error.DSparkFileNotFound;
        defer _ = std.c.close(fd);
        _ = std.c.fcntl(fd, std.c.F.NOCACHE, @as(c_int, 1));
        var stat_buf: std.c.Stat = undefined;
        if (std.c.fstat(fd, &stat_buf) < 0) return error.FstatFailed;
        const fsz: usize = @intCast(stat_buf.size);
        var h8: [8]u8 = undefined;
        try preadAll(fd, 0, &h8);
        const hlen = try st.headerSize(std.mem.readInt(u64, &h8, .little), fsz);
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const hbuf = try arena.allocator().alloc(u8, hlen);
        try preadAll(fd, 8, hbuf);
        const data_start: u64 = 8 + hlen;
        const entries = try st.parseHeaderPrefixes(arena.allocator(), hbuf, fsz - @as(usize, @intCast(data_start)), &.{});

        var wbytes: usize = 0;
        const loadT = struct {
            fn f(d: mtl.Device, f_fd: c_int, ds: u64, ents: st.Header, nm: []const u8, tot: *usize) !mtl.Buffer {
                const e = ents.get(nm) orelse {
                    std.log.err("ergo dspark: missing tensor {s}", .{nm});
                    return error.MissingTensor;
                };
                const nb = e.end - e.begin;
                const buf = try d.buffer(@max(nb, 16), opt_shared);
                errdefer buf.deinit();
                try preadAll(f_fd, ds + e.begin, buf.contents()[0..nb]);
                tot.* += nb;
                return buf;
            }
        }.f;

        const tp_on = target.tp.on() and (target.weights.head_q8_w != null) and (platform.c.getenv("ERGO_NO_TP_DSPARK") == null);
        const heads_l: u32 = if (tp_on) c.heads / 2 else c.heads;
        const kv_l: u32 = if (tp_on) c.kv_heads / 2 else c.kv_heads;
        const ffn_l: u32 = if (tp_on) c.ffn / 2 else c.ffn;
        const r_rank: usize = if (tp_on) target.tp.rank else 0;

        const hidden_norm = try loadT(dev, fd, data_start, entries, "hidden_norm.weight", &wbytes);
        const norm = try loadT(dev, fd, data_start, entries, "norm.weight", &wbytes);
        const need_mw = (!tp_on or target.tp.rank == 0);
        const w1 = if (need_mw) try loadT(dev, fd, data_start, entries, "markov_head.markov_w1.weight", &wbytes) else try dev.buffer(16, opt_shared);
        const w2 = if (need_mw) try loadT(dev, fd, data_start, entries, "markov_head.markov_w2.weight", &wbytes) else try dev.buffer(16, opt_shared);
        const cw = if (need_mw) try loadT(dev, fd, data_start, entries, "confidence_head.proj.weight", &wbytes) else try dev.buffer(16, opt_shared);
        const cb = if (need_mw) try loadT(dev, fd, data_start, entries, "confidence_head.proj.bias", &wbytes) else try dev.buffer(16, opt_shared);

        const q_bits: u8 = blk: {
            const raw = platform.c.getenv("ERGO_DSPARK_Q") orelse break :blk 4;
            const v = std.fmt.parseInt(u8, std.mem.span(raw), 10) catch break :blk 4;
            break :blk if (v == 4 or v == 8) v else 16;
        };
        const loadTRows = struct {
            fn f(d: mtl.Device, f_fd: c_int, ds: u64, ents: st.Header, nm: []const u8, r0: usize, rn: usize, k: usize, tot: *usize) !mtl.Buffer {
                const e = ents.get(nm) orelse return error.MissingTensor;
                const rowb = k * 2;
                const nb = rn * rowb;
                const buf = try d.buffer(@max(nb, 16), opt_shared);
                errdefer buf.deinit();
                try preadAll(f_fd, ds + e.begin + @as(u64, @intCast(r0 * rowb)), buf.contents()[0..nb]);
                tot.* += nb;
                return buf;
            }
        }.f;
        const loadQRows = struct {
            fn f(alloc: std.mem.Allocator, d: mtl.Device, f_fd: c_int, ds: u64, ents: st.Header, nm: []const u8, r0: usize, rn: usize, k: usize, bits: u8, tot: *usize) !QMat {
                if (bits == 16) return .{ .w = try loadTRows(d, f_fd, ds, ents, nm, r0, rn, k, tot), .s = null, .bits = 16 };
                const e = ents.get(nm) orelse return error.MissingTensor;
                const rowb = k * 2;
                const nb = rn * rowb;
                const tmp = try alloc.alloc(u8, nb);
                defer alloc.free(tmp);
                try preadAll(f_fd, ds + e.begin + @as(u64, @intCast(r0 * rowb)), tmp);
                return try quantizeBuf(d, tmp, rn, k, bits, tot);
            }
        }.f;
        const loadQCols = struct {
            fn f(alloc: std.mem.Allocator, d: mtl.Device, f_fd: c_int, ds: u64, ents: st.Header, nm: []const u8, n: usize, k_full: usize, c0: usize, cn: usize, bits: u8, tot: *usize) !QMat {
                if (c0 == 0 and cn == k_full) return try loadQRows(alloc, d, f_fd, ds, ents, nm, 0, n, k_full, bits, tot);
                const e = ents.get(nm) orelse return error.MissingTensor;
                const full_tmp = try alloc.alloc(u8, e.end - e.begin);
                defer alloc.free(full_tmp);
                try preadAll(f_fd, ds + e.begin, full_tmp);
                const packed_tmp = try alloc.alloc(u8, n * cn * 2);
                defer alloc.free(packed_tmp);
                const s_row = k_full * 2;
                const d_row = cn * 2;
                const c_off = c0 * 2;
                for (0..n) |r| {
                    @memcpy(packed_tmp[r * d_row ..][0..d_row], full_tmp[r * s_row + c_off ..][0..d_row]);
                }
                if (bits == 16) {
                    const buf = try d.buffer(@max(packed_tmp.len, 16), opt_shared);
                    @memcpy(buf.contents()[0..packed_tmp.len], packed_tmp);
                    tot.* += packed_tmp.len;
                    return .{ .w = buf, .s = null, .bits = 16 };
                }
                return try quantizeBuf(d, packed_tmp, n, cn, bits, tot);
            }
        }.f;

        const h: usize = c.hidden;
        const fc_bits: u8 = if (q_bits != 16 and platform.c.getenv("ERGO_DS_BF16_FC") == null) 8 else 16;
        const fc = try loadQRows(gpa, dev, fd, data_start, entries, "fc.weight", 0, h, 5 * h, fc_bits, &wbytes);
        const qw_full: usize = @as(usize, c.heads) * c.head_dim;
        const qw: usize = @as(usize, heads_l) * c.head_dim;
        const kvw: usize = @as(usize, kv_l) * c.head_dim;
        const q_r0: usize = r_rank * qw;
        const kv_r0: usize = r_rank * kvw;
        const ffn_r0: usize = r_rank * @as(usize, ffn_l);
        const layers = try gpa.alloc(Layer, c.layers);
        var nb: [96]u8 = undefined;
        for (0..c.layers) |i| {
            layers[i] = .{
                .in_norm = try loadT(dev, fd, data_start, entries, try std.fmt.bufPrint(&nb, "layers.{d}.input_layernorm.weight", .{i}), &wbytes),
                .post_norm = try loadT(dev, fd, data_start, entries, try std.fmt.bufPrint(&nb, "layers.{d}.post_attention_layernorm.weight", .{i}), &wbytes),
                .q_norm = try loadT(dev, fd, data_start, entries, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_norm.weight", .{i}), &wbytes),
                .k_norm = try loadT(dev, fd, data_start, entries, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_norm.weight", .{i}), &wbytes),
                .q = try loadQRows(gpa, dev, fd, data_start, entries, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_proj.weight", .{i}), q_r0, qw, h, q_bits, &wbytes),
                .k = try loadTRows(dev, fd, data_start, entries, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_proj.weight", .{i}), kv_r0, kvw, h, &wbytes),
                .v = try loadTRows(dev, fd, data_start, entries, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.v_proj.weight", .{i}), kv_r0, kvw, h, &wbytes),
                .o = try loadQCols(gpa, dev, fd, data_start, entries, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.o_proj.weight", .{i}), h, qw_full, q_r0, qw, q_bits, &wbytes),
                .gate = try loadQRows(gpa, dev, fd, data_start, entries, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.gate_proj.weight", .{i}), ffn_r0, ffn_l, h, q_bits, &wbytes),
                .up = try loadQRows(gpa, dev, fd, data_start, entries, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.up_proj.weight", .{i}), ffn_r0, ffn_l, h, q_bits, &wbytes),
                .down = try loadQCols(gpa, dev, fd, data_start, entries, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.down_proj.weight", .{i}), h, c.ffn, ffn_r0, ffn_l, q_bits, &wbytes),
            };
        }
        var head_q: ?QMat = null;
        if (!tp_on and q_bits != 16 and target.weights.head_q8_w == null) {
            if (target.weights.head) |hw| {
                head_q = try quantizeBuf(dev, hw.contents()[0 .. @as(usize, c.vocab) * h * 2], c.vocab, h, q_bits, &wbytes);
            } else if (platform.c.getenv("ERGO_MODEL_DIR")) |mdir| {
                // Load output.weight directly from target shard 1 with F_NOCACHE and quantize into DSpark head_q
                const spath = try std.fs.path.joinZ(gpa, &.{ std.mem.span(mdir), "model-00001-of-00065.safetensors" });
                defer gpa.free(spath);
                const sfd = std.c.open(spath.ptr, .{ .ACCMODE = .RDONLY });
                if (sfd >= 0) {
                    defer _ = std.c.close(sfd);
                    _ = std.c.fcntl(sfd, std.c.F.NOCACHE, @as(c_int, 1));
                    var sstat: std.c.Stat = undefined;
                    if (std.c.fstat(sfd, &sstat) >= 0) {
                        const sfsz: usize = @intCast(sstat.size);
                        var sh8: [8]u8 = undefined;
                        try preadAll(sfd, 0, &sh8);
                        const shlen = try st.headerSize(std.mem.readInt(u64, &sh8, .little), sfsz);
                        const shbuf = try arena.allocator().alloc(u8, shlen);
                        try preadAll(sfd, 8, shbuf);
                        const sds: u64 = 8 + shlen;
                        const sents = try st.parseHeaderPrefixes(arena.allocator(), shbuf, sfsz - @as(usize, @intCast(sds)), &.{"output.weight"});
                        if (sents.get("output.weight")) |oe| {
                            const tmp_h = try gpa.alloc(u8, oe.end - oe.begin);
                            defer gpa.free(tmp_h);
                            try preadAll(sfd, sds + oe.begin, tmp_h);
                            head_q = try quantizeBuf(dev, tmp_h, c.vocab, h, q_bits, &wbytes);
                        }
                    }
                }
            }
        }

        const max_slots: usize = blk: {
            const raw = platform.c.getenv("ERGO_DSPARK_SLOTS") orelse break :blk 1;
            const v = std.fmt.parseInt(usize, std.mem.span(raw), 10) catch break :blk 1;
            break :blk @max(@as(usize, 1), @min(v, 16));
        };
        var c_mut = c;
        if (max_slots > 1) {
            const win_cap: u32 = blk: {
                const raw = platform.c.getenv("ERGO_DSPARK_WIN") orelse break :blk 4096;
                break :blk std.fmt.parseInt(u32, std.mem.span(raw), 10) catch 4096;
            };
            if (win_cap < c_mut.window) c_mut.window = win_cap;
        }
        // Request-stable KV ring caches (max_slots * layers)
        const k_cache = try gpa.alloc(mtl.Buffer, max_slots * c_mut.layers);
        const v_cache = try gpa.alloc(mtl.Buffer, max_slots * c_mut.layers);
        const kv_bytes: usize = @as(usize, c_mut.ring()) * kv_l * c_mut.head_dim * 2;
        for (0 .. max_slots * c_mut.layers) |i| {
            k_cache[i] = try dev.buffer(kv_bytes, opt_shared);
            v_cache[i] = try dev.buffer(kv_bytes, opt_shared);
        }

        const B: usize = c.block;
        const lv_alloc: usize = if (tp_on) @as(usize, target.weights.head_v1 - target.weights.head_v0) else @as(usize, c.vocab);
        const chunks1: usize = (lv_alloc + 2047) / 2048;
        const chunks2: usize = @max(@as(usize, 1), (chunks1 * 32 + 2047) / 2048);

        var inv_freq: [64]f64 = undefined;
        for (0..64) |j| inv_freq[j] = 1.0 / std.math.pow(f64, c.theta, @as(f64, @floatFromInt(2 * j)) / 128.0);

        const d = try gpa.create(Drafter);
        d.* = .{
            .gpa = gpa,
            .target = target,
            .config = c_mut,
            .max_slots = max_slots,
            .pipes = pipes,
            .inv_freq = inv_freq,
            .fc = fc,
            .hidden_norm = hidden_norm,
            .norm = norm,
            .w1 = w1,
            .w2 = w2,
            .cw = cw,
            .cb = cb,
            .layers = layers,
            .head_q = head_q,
            .q_bits = q_bits,
            .tp_on = tp_on,
            .heads_l = heads_l,
            .kv_l = kv_l,
            .ffn_l = ffn_l,
            .k_cache = k_cache,
            .v_cache = v_cache,
            .ids = try dev.buffer(B * 4, opt_shared),
            .resid = try dev.buffer(B * h * 4, opt_shared),
            .x = try dev.buffer(B * h * 2, opt_shared),
            .y = try dev.buffer(B * h * 2, opt_shared),
            .q_in = try dev.buffer(B * qw * 2, opt_shared),
            .k_in = try dev.buffer(max_absorb * kvw * 2, opt_shared),
            .v_in = try dev.buffer(max_absorb * kvw * 2, opt_shared),
            .q_out = try dev.buffer(B * qw * 2, opt_shared),
            .attn_o = try dev.buffer(B * qw * 2, opt_shared),
            .gate_buf = try dev.buffer(B * @as(usize, ffn_l) * 2, opt_shared),
            .up_buf = try dev.buffer(B * @as(usize, ffn_l) * 2, opt_shared),
            .act_buf = try dev.buffer(B * @as(usize, ffn_l) * 2, opt_shared),
            .fcx = try dev.buffer(max_absorb * h * 2, opt_shared),
            .hctx = try dev.buffer(max_absorb * h * 2, opt_shared),
            .cos_tab = try dev.buffer(max_absorb * 64 * 4, opt_shared),
            .sin_tab = try dev.buffer(max_absorb * 64 * 4, opt_shared),
            .po = try dev.buffer(B * @as(usize, heads_l) * 64 * c.head_dim * 4, opt_shared),
            .pm = try dev.buffer(B * @as(usize, heads_l) * 64 * 4, opt_shared),
            .pl = try dev.buffer(B * @as(usize, heads_l) * 64 * 4, opt_shared),
            .logits = try dev.buffer(B * lv_alloc * 4, opt_shared),
            .tv1 = try dev.buffer(B * chunks1 * 32 * 4, opt_shared),
            .ti1 = try dev.buffer(B * chunks1 * 32 * 4, opt_shared),
            .tv2 = try dev.buffer(B * chunks2 * 32 * 4, opt_shared),
            .ti2 = try dev.buffer(B * chunks2 * 32 * 4, opt_shared),
            .uv = try dev.buffer(B * 32 * 4, opt_shared),
            .ui = try dev.buffer(B * 32 * 4, opt_shared),
            .seq = try dev.buffer(16 * 4, opt_shared),
            .conf = try dev.buffer(16 * 4, opt_shared),
            .weight_bytes = wbytes,
        };
        std.log.info("ergo dspark: loaded {s} ({d} layers, GQA {d}/{d} local, block {d}, rank {d}, Q{d}, tp={s}, {d} slot(s) x win {d}, {d:.2} GiB)", .{
            dir, c_mut.layers, heads_l, kv_l, c_mut.block, c_mut.rank, q_bits, if (tp_on) "on" else "off", max_slots, c_mut.window, @as(f64, @floatFromInt(wbytes)) / (1 << 30),
        });
        return d;
    }

    pub fn deinit(d: *Drafter) void {
        for (d.pipes) |p| p.deinit();
        d.fc.deinit();
        inline for (.{ d.hidden_norm, d.norm, d.w1, d.w2, d.cw, d.cb }) |b| b.deinit();
        for (d.layers) |l| {
            inline for (.{ l.in_norm, l.post_norm, l.q_norm, l.k_norm, l.k, l.v }) |b| b.deinit();
            inline for (.{ l.q, l.o, l.gate, l.up, l.down }) |qm| qm.deinit();
        }
        if (d.head_q) |hq| hq.deinit();
        d.gpa.free(d.layers);
        for (d.k_cache) |b| b.deinit();
        for (d.v_cache) |b| b.deinit();
        d.gpa.free(d.k_cache);
        d.gpa.free(d.v_cache);
        inline for (.{ d.ids, d.resid, d.x, d.y, d.q_in, d.k_in, d.v_in, d.q_out, d.attn_o, d.gate_buf, d.up_buf, d.act_buf, d.fcx, d.hctx, d.cos_tab, d.sin_tab, d.po, d.pm, d.pl, d.logits, d.tv1, d.ti1, d.tv2, d.ti2, d.uv, d.ui, d.seq, d.conf }) |b| b.deinit();
        d.gpa.destroy(d);
    }

    pub fn appendBuffers(d: *const Drafter, gpa: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer)) !void {
        try d.fc.append(gpa, list);
        inline for (.{ d.hidden_norm, d.norm, d.w1, d.w2, d.cw, d.cb }) |b| try list.append(gpa, b);
        for (d.layers) |l| {
            inline for (.{ l.in_norm, l.post_norm, l.q_norm, l.k_norm, l.k, l.v }) |b| try list.append(gpa, b);
            inline for (.{ l.q, l.o, l.gate, l.up, l.down }) |qm| try qm.append(gpa, list);
        }
        if (d.head_q) |hq| try hq.append(gpa, list);
        for (d.k_cache) |b| try list.append(gpa, b);
        for (d.v_cache) |b| try list.append(gpa, b);
    }


    fn dispatchQ(d: *const Drafter, e: mtl.ComputeEncoder, x: mtl.Buffer, qm: QMat, y: mtl.Buffer, y_off: usize, rows: usize, n: usize, k: usize, comptime f32_out: bool) void {
        if (qm.bits == 16) {
            fwd.dispatchBf16Proj(d.target, e, x, 0, qm.w, y, y_off, rows, n, k, if (f32_out) .f32 else .bf16);
            return;
        }
        const pk: DsPipe = if (qm.bits == 4) (if (f32_out) .q4_f32 else .q4_bf16) else (if (f32_out) .q8_f32 else .q8_bf16);
        e.setPipeline(d.dp(pk));
        e.setBuffer(x, 0, 0);
        e.setBuffer(qm.w, 0, 1);
        e.setBuffer(qm.s.?, 0, 2);
        e.setBuffer(y, y_off, 3);
        e.setValue(DsQArgs{ .rows = @intCast(rows), .n = @intCast(n), .k = @intCast(k) }, 4);
        if (qm.bits == 4) {
            e.dispatchGroups(mtl.Size.of((n + 7) / 8, 1, 1), mtl.Size.of(128, 1, 1));
        } else {
            e.dispatchGroups(mtl.Size.of((n + 31) / 32, 1, 1), mtl.Size.of(256, 1, 1));
        }
    }

    fn dp(d: *const Drafter, k: DsPipe) mtl.Pipeline {
        return d.pipes[@intFromEnum(k)];
    }

    fn fillCosSin(d: *const Drafter, start: usize, n: usize) void {
        const cos_p = d.cos_tab.slice(f32, n * 64);
        const sin_p = d.sin_tab.slice(f32, n * 64);
        for (0..n) |r| {
            const pos: f64 = @floatFromInt(start + r);
            for (0..64) |j| {
                const ang = pos * d.inv_freq[j];
                cos_p[r * 64 + j] = @floatCast(@cos(ang));
                sin_p[r * 64 + j] = @floatCast(@sin(ang));
            }
        }
    }

    pub fn reset(d: *Drafter) void {
        d.ctx_len = 0;
    }

    /// Absorb `n` target tap rows (BF16 [n, 5 * hidden]) at positions [start .. start + n) into DSpark KV ring.
    pub fn absorb(d: *Drafter, taps: mtl.Buffer, start: usize, n: usize) !void {
        try d.absorbSlot(0, taps, 0, start, n);
    }

    pub fn absorbSlot(d: *Drafter, slot_id: usize, taps: mtl.Buffer, tap_row_off: usize, start: usize, n: usize) !void {
        if (n == 0) return;
        const slot_base = slot_id * d.config.layers;
        const c = &d.config;
        const h: usize = c.hidden;
        const kvw: usize = @as(usize, d.kv_l) * c.head_dim;
        const row_bytes: usize = 5 * h * 2;
        var off: usize = 0;
        while (off < n) {
            const m = @min(max_absorb, n - off);
            d.fillCosSin(start + off, m);
            const cb = d.target.queue.commandBuffer();
            const e = cb.compute(.serial);
            // 1. fc: [m, 5*H] -> [m, H] (Q8 cuts fc DRAM traffic in half: 671 MB -> 356 MB!)
            if (d.fc.bits == 8) {
                const fca = DsQArgs{ .rows = @intCast(m), .n = @intCast(h), .k = @intCast(5 * h) };
                if (m > 16 and d.target.new_mm) {
                    e.setPipeline(d.target.q8_nax_bf16);
                    e.setBuffer(taps, (tap_row_off + off) * row_bytes, 0);
                    e.setBuffer(d.fc.w, 0, 1);
                    e.setBuffer(d.fc.s.?, 0, 2);
                    e.setBuffer(d.fcx, 0, 3);
                    e.setValue(fca, 4);
                    e.dispatchGroups(mtl.Size.of((h + 63) / 64, (m + 63) / 64, 1), mtl.Size.of(128, 1, 1));
                } else if (m > 16) {
                    e.setPipeline(d.target.pipe(.q8_mma_bf16));
                    e.setBuffer(taps, (tap_row_off + off) * row_bytes, 0);
                    e.setBuffer(d.fc.w, 0, 1);
                    e.setBuffer(d.fc.s.?, 0, 2);
                    e.setBuffer(d.fcx, 0, 3);
                    e.setValue(fca, 4);
                    e.dispatchGroups(mtl.Size.of((h + 63) / 64, (m + 31) / 32, 1), mtl.Size.of(128, 1, 1));
                } else {
                    const fast_fc = m <= 9;
                    const pk: mdl.Kernel = if (m == 1) .q8_mv_bf16_r1 else if (m == 2) .q8_mv_bf16_r2 else if (m == 3) .q8_mv_bf16_r3 else if (m == 4) .q8_mv_bf16_r4 else if (m <= 9) .q8_mv_bf16_r9 else .q8_mv_bf16;
                    e.setPipeline(d.target.pipe(pk));
                    e.setBuffer(taps, (tap_row_off + off) * row_bytes, 0);
                    e.setBuffer(d.fc.w, 0, 1);
                    e.setBuffer(d.fc.s.?, 0, 2);
                    e.setBuffer(d.fcx, 0, 3);
                    e.setValue(fca, 4);
                    if (fast_fc) {
                        e.dispatchGroups(mtl.Size.of((h + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
                    } else {
                        e.dispatchGroups(mtl.Size.of((h + 31) / 32, 1, 1), mtl.Size.of(256, 1, 1));
                    }
                }
            } else {
                fwd.dispatchBf16Proj(d.target, e, taps, (tap_row_off + off) * row_bytes, d.fc.w, d.fcx, 0, m, h, 5 * h, .bf16);
            }
            e.barrier();
            // 2. hidden_norm
            e.setPipeline(d.dp(.norm16));
            e.setBuffer(d.fcx, 0, 0);
            e.setBuffer(d.hidden_norm, 0, 1);
            e.setBuffer(d.hctx, 0, 2);
            e.setValue(DsNormArgs{ .rows = @intCast(m), .width = c.hidden, .add = 0, .eps = c.eps }, 3);
            e.dispatchGroups(mtl.Size.of(m, 1, 1), mtl.Size.of(1024, 1, 1));
            e.barrier();
            // 3. Project K, V into each layer's ring cache
            for (d.layers, 0..) |*L, li| {
                fwd.dispatchBf16Proj(d.target, e, d.hctx, 0, L.k, d.k_in, 0, m, kvw, h, .bf16);
                fwd.dispatchBf16Proj(d.target, e, d.hctx, 0, L.v, d.v_in, 0, m, kvw, h, .bf16);
                e.barrier();
                e.setPipeline(d.dp(.qk_rope128));
                e.setBuffer(d.q_in, 0, 0);
                e.setBuffer(d.k_in, 0, 1);
                e.setBuffer(d.v_in, 0, 2);
                e.setBuffer(L.q_norm, 0, 3);
                e.setBuffer(L.k_norm, 0, 4);
                e.setBuffer(d.cos_tab, 0, 5);
                e.setBuffer(d.sin_tab, 0, 6);
                e.setBuffer(d.q_out, 0, 7);
                e.setBuffer(d.k_cache[slot_base + li], 0, 8);
                e.setBuffer(d.v_cache[slot_base + li], 0, 9);
                e.setValue(DsQkArgs{ .rows = @intCast(m), .q_heads = 0, .kv_heads = d.kv_l, .start = @intCast(start + off), .ring = c.ring(), .eps = c.eps }, 10);
                e.dispatchGroups(mtl.Size.of(2 * d.kv_l, m, 1), mtl.Size.of(32, 1, 1));
                e.barrier();
            }
            e.end();
            cb.commit();
            cb.wait();
            if (cb.failure()) |msg| {
                std.log.err("ergo dspark absorb failed: {s}", .{msg});
                return error.GpuFailed;
            }
            off += m;
        }
        d.ctx_len = start + n;
    }

    /// Draft a block of `block` (=8) tokens following `anchor_tok` at position `anchor_pos` (== ctx_len).
    pub fn draft(d: *Drafter, anchor_tok: u32, anchor_pos: usize, out_toks: *[8]u32, out_conf: *[8]f32) !void {
        try d.draftSlot(0, anchor_tok, anchor_pos, out_toks, out_conf);
    }

    pub fn draftSlot(d: *Drafter, slot_id: usize, anchor_tok: u32, anchor_pos: usize, out_toks: *[8]u32, out_conf: *[8]f32) !void {
        const slot_base = slot_id * d.config.layers;
        const c = &d.config;
        const B: usize = c.block;
        const h: usize = c.hidden;
        const qw: usize = @as(usize, d.heads_l) * c.head_dim;
        const kvw: usize = @as(usize, d.kv_l) * c.head_dim;
        const fl: usize = d.ffn_l;

        const id_slice = d.ids.slice(u32, B);
        id_slice[0] = anchor_tok;
        for (1..B) |i| id_slice[i] = c.mask;
        d.seq.slice(u32, 16)[0] = anchor_tok;
        d.fillCosSin(anchor_pos, B);

        const cb = d.target.queue.commandBuffer();
        const e = cb.compute(.serial);

        // 1. Target F32 token embedding (+ broadcast + L0.in_norm when TP=2)
        if (d.tp_on) {
            const pair = d.target.pair.?;
            const eslot = (try pair.gpuBegin(B * h * 4, true)) orelse return error.ErgoTpNeedsGpu;
            if (d.target.tp.has_embed) {
                e.setPipeline(d.target.pipe(.embed_f32));
                e.setBuffer(d.ids, 0, 0);
                e.setBuffer(d.target.weights.embed.?, 0, 1);
                e.setBuffer(eslot.wbuf, eslot.send_off, 2);
                e.setValue(EmbedArgs{ .rows = @intCast(B), .width = c.hidden }, 3);
                e.dispatchThreads(mtl.Size.of(h, B, 1), mtl.Size.of(256, 1, 1));
                e.barrier();
            }
            e.setPipeline(d.dp(.pair_bcast_embed));
            e.setBuffer(eslot.wbuf, eslot.sync_off, 0);
            e.setBuffer(eslot.wbuf, eslot.flag_off, 1);
            e.setBuffer(eslot.wbuf, eslot.send_off, 2);
            e.setBuffer(eslot.wbuf, eslot.recv_off, 3);
            e.setBuffer(d.resid, 0, 4);
            e.setBuffer(d.layers[0].in_norm, 0, 5);
            e.setBuffer(d.x, 0, 6);
            e.setValue(DsPairArgs{ .rows = @intCast(B), .width = c.hidden, .x = @truncate(eslot.x), .eps = c.eps }, 7);
            e.dispatchGroups(mtl.Size.of(B, 1, 1), mtl.Size.of(1024, 1, 1));
            e.barrier();
        } else {
            e.setPipeline(d.target.pipe(.embed_f32));
            e.setBuffer(d.ids, 0, 0);
            e.setBuffer(d.target.weights.embed.?, 0, 1);
            e.setBuffer(d.resid, 0, 2);
            e.setValue(EmbedArgs{ .rows = @intCast(B), .width = c.hidden }, 3);
            e.dispatchThreads(mtl.Size.of(h, B, 1), mtl.Size.of(256, 1, 1));
            e.barrier();
        }

        // 2. Five Qwen3 GQA layers
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
        const max_k = @min(anchor_pos + B, @as(usize, c.window));
        const splits: usize = if (max_k >= 2048) @min(@as(usize, 64), (max_k + 255) / 256) else 1;

        for (d.layers, 0..) |*L, li| {
            if (!d.tp_on) {
                e.setPipeline(d.dp(.add_norm));
                e.setBuffer(d.resid, 0, 0);
                e.setBuffer(d.y, 0, 1);
                e.setBuffer(L.in_norm, 0, 2);
                e.setBuffer(d.x, 0, 3);
                e.setValue(DsNormArgs{ .rows = @intCast(B), .width = c.hidden, .add = if (li > 0) 1 else 0, .eps = c.eps }, 4);
                e.dispatchGroups(mtl.Size.of(B, 1, 1), mtl.Size.of(1024, 1, 1));
                e.barrier();
            }

            d.dispatchQ(e, d.x, L.q, d.q_in, 0, B, qw, h, false);
            fwd.dispatchBf16Proj(d.target, e, d.x, 0, L.k, d.k_in, 0, B, kvw, h, .bf16);
            fwd.dispatchBf16Proj(d.target, e, d.x, 0, L.v, d.v_in, 0, B, kvw, h, .bf16);
            e.barrier();

            e.setPipeline(d.dp(.qk_rope128));
            e.setBuffer(d.q_in, 0, 0);
            e.setBuffer(d.k_in, 0, 1);
            e.setBuffer(d.v_in, 0, 2);
            e.setBuffer(L.q_norm, 0, 3);
            e.setBuffer(L.k_norm, 0, 4);
            e.setBuffer(d.cos_tab, 0, 5);
            e.setBuffer(d.sin_tab, 0, 6);
            e.setBuffer(d.q_out, 0, 7);
            e.setBuffer(d.k_cache[slot_base + li], 0, 8);
            e.setBuffer(d.v_cache[slot_base + li], 0, 9);
            e.setValue(DsQkArgs{ .rows = @intCast(B), .q_heads = d.heads_l, .kv_heads = d.kv_l, .start = @intCast(anchor_pos), .ring = c.ring(), .eps = c.eps }, 10);
            e.dispatchGroups(mtl.Size.of(d.heads_l + 2 * d.kv_l, B, 1), mtl.Size.of(32, 1, 1));
            e.barrier();

            if (d.target.new_mm and max_k >= 1024 and platform.c.getenv("ERGO_DS_OLD_ATTN") == null) {
                const k_min: usize = if (anchor_pos + 1 > c.window) (anchor_pos + 1 - c.window) else 0;
                const blk_lo = k_min / 32;
                const blk_hi = (anchor_pos + B + 31) / 32;
                const nblk = @max(@as(usize, 1), blk_hi - blk_lo);
                const vs: usize = @min(@as(usize, 64), @max(@as(usize, 1), (nblk + 7) / 8));
                const per = (nblk + vs - 1) / vs;
                const RingVaArgs = extern struct { rows: u32, q_heads: u32, kv_heads: u32, start: u32, splits: u32, per: u32, ring: u32, window: u32, scale: f32, non_causal: u32 };
                e.setPipeline(d.target.ring_vattn);
                e.setBuffer(d.q_out, 0, 0);
                e.setBuffer(d.k_cache[slot_base + li], 0, 1);
                e.setBuffer(d.v_cache[slot_base + li], 0, 2);
                e.setBuffer(d.po, 0, 3);
                e.setBuffer(d.pm, 0, 4);
                e.setBuffer(d.pl, 0, 5);
                e.setValue(RingVaArgs{ .rows = @intCast(B), .q_heads = d.heads_l, .kv_heads = d.kv_l, .start = @intCast(anchor_pos), .splits = @intCast(vs), .per = @intCast(per), .ring = c.ring(), .window = c.window, .scale = attn_scale, .non_causal = if (d.non_causal) 1 else 0 }, 6);
                e.dispatchGroups(mtl.Size.of(vs, d.heads_l, 1), mtl.Size.of(32, 1, 1));
                e.barrier();
                const am = AttnArgs{ .rows = @intCast(B), .q_heads = d.heads_l, .kv_heads = d.kv_l, .head_dim = c.head_dim, .start = @intCast(anchor_pos), .ring = c.ring(), .swa_window = c.window, .splits = @intCast(vs), .scale = attn_scale, .non_causal = if (d.non_causal) 1 else 0 };
                e.setPipeline(d.target.pipe(.gqa_merge));
                e.setBuffer(d.po, 0, 0);
                e.setBuffer(d.pm, 0, 1);
                e.setBuffer(d.pl, 0, 2);
                e.setBuffer(d.attn_o, 0, 3);
                e.setValue(am, 4);
                e.dispatchGroups(mtl.Size.of(d.heads_l, B, 1), mtl.Size.of(32, 1, 1));
                e.barrier();
            } else {
                const aa = AttnArgs{ .rows = @intCast(B), .q_heads = d.heads_l, .kv_heads = d.kv_l, .head_dim = c.head_dim, .start = @intCast(anchor_pos), .ring = c.ring(), .swa_window = c.window, .splits = @intCast(splits), .scale = attn_scale, .non_causal = if (d.non_causal) 1 else 0 };
                e.setPipeline(d.target.pipe(.gqa_split));
                e.setBuffer(d.q_out, 0, 0);
                e.setBuffer(d.k_cache[slot_base + li], 0, 1);
                e.setBuffer(d.v_cache[slot_base + li], 0, 2);
                e.setBuffer(d.po, 0, 3);
                e.setBuffer(d.pm, 0, 4);
                e.setBuffer(d.pl, 0, 5);
                e.setBuffer(d.attn_o, 0, 6);
                e.setValue(aa, 7);
                e.dispatchGroups(mtl.Size.of(d.heads_l, B, splits), mtl.Size.of(128, 1, 1));
                e.barrier();
                if (splits > 1) {
                    e.setPipeline(d.target.pipe(.gqa_merge));
                    e.setBuffer(d.po, 0, 0);
                    e.setBuffer(d.pm, 0, 1);
                    e.setBuffer(d.pl, 0, 2);
                    e.setBuffer(d.attn_o, 0, 3);
                    e.setValue(aa, 4);
                    e.dispatchGroups(mtl.Size.of(d.heads_l, B, 1), mtl.Size.of(32, 1, 1));
                    e.barrier();
                }
            }

            if (d.tp_on) {
                const pair = d.target.pair.?;
                const oslot = (try pair.gpuBegin(B * h * 2, true)) orelse return error.ErgoTpNeedsGpu;
                d.dispatchQ(e, d.attn_o, L.o, oslot.wbuf, oslot.send_off, B, h, qw, false);
                e.barrier();
                e.setPipeline(d.dp(.pair_add_norm));
                e.setBuffer(oslot.wbuf, oslot.sync_off, 0);
                e.setBuffer(oslot.wbuf, oslot.flag_off, 1);
                e.setBuffer(oslot.wbuf, oslot.send_off, 2);
                e.setBuffer(oslot.wbuf, oslot.recv_off, 3);
                e.setBuffer(d.resid, 0, 4);
                e.setBuffer(L.post_norm, 0, 5);
                e.setBuffer(d.x, 0, 6);
                e.setValue(DsPairArgs{ .rows = @intCast(B), .width = c.hidden, .x = @truncate(oslot.x), .eps = c.eps }, 7);
                e.dispatchGroups(mtl.Size.of(B, 1, 1), mtl.Size.of(1024, 1, 1));
                e.barrier();
            } else {
                d.dispatchQ(e, d.attn_o, L.o, d.y, 0, B, h, qw, false);
                e.barrier();
                e.setPipeline(d.dp(.add_norm));
                e.setBuffer(d.resid, 0, 0);
                e.setBuffer(d.y, 0, 1);
                e.setBuffer(L.post_norm, 0, 2);
                e.setBuffer(d.x, 0, 3);
                e.setValue(DsNormArgs{ .rows = @intCast(B), .width = c.hidden, .add = 1, .eps = c.eps }, 4);
                e.dispatchGroups(mtl.Size.of(B, 1, 1), mtl.Size.of(1024, 1, 1));
                e.barrier();
            }

            d.dispatchQ(e, d.x, L.gate, d.gate_buf, 0, B, fl, h, false);
            d.dispatchQ(e, d.x, L.up, d.up_buf, 0, B, fl, h, false);
            e.barrier();

            e.setPipeline(d.dp(.silu_mul));
            e.setBuffer(d.gate_buf, 0, 0);
            e.setBuffer(d.up_buf, 0, 1);
            e.setBuffer(d.act_buf, 0, 2);
            e.setValue(SiluArgs{ .rows = @intCast(B), .width = d.ffn_l }, 3);
            e.dispatchThreads(mtl.Size.of(fl, B, 1), mtl.Size.of(256, 1, 1));
            e.barrier();

            if (d.tp_on) {
                const pair = d.target.pair.?;
                const dslot = (try pair.gpuBegin(B * h * 2, true)) orelse return error.ErgoTpNeedsGpu;
                d.dispatchQ(e, d.act_buf, L.down, dslot.wbuf, dslot.send_off, B, h, fl, false);
                e.barrier();
                const next_nw = if (li + 1 < c.layers) d.layers[li + 1].in_norm else d.norm;
                e.setPipeline(d.dp(.pair_add_norm));
                e.setBuffer(dslot.wbuf, dslot.sync_off, 0);
                e.setBuffer(dslot.wbuf, dslot.flag_off, 1);
                e.setBuffer(dslot.wbuf, dslot.send_off, 2);
                e.setBuffer(dslot.wbuf, dslot.recv_off, 3);
                e.setBuffer(d.resid, 0, 4);
                e.setBuffer(next_nw, 0, 5);
                e.setBuffer(d.x, 0, 6);
                e.setValue(DsPairArgs{ .rows = @intCast(B), .width = c.hidden, .x = @truncate(dslot.x), .eps = c.eps }, 7);
                e.dispatchGroups(mtl.Size.of(B, 1, 1), mtl.Size.of(1024, 1, 1));
                e.barrier();
            } else {
                d.dispatchQ(e, d.act_buf, L.down, d.y, 0, B, h, fl, false);
                e.barrier();
            }
        }

        // 3. Final norm + Target LM Head + Top-32
        if (d.tp_on) {
            const lv: u32 = d.target.weights.head_v1 - d.target.weights.head_v0;
            e.setPipeline(d.target.pipe(if (B == 8) .q8_mv_f32_r8 else .q8_mv_f32_r9));
            e.setBuffer(d.x, 0, 0);
            e.setBuffer(d.target.weights.head_q8_w.?, 0, 1);
            e.setBuffer(d.target.weights.head_q8_s.?, 0, 2);
            e.setBuffer(d.logits, 0, 3);
            e.setValue(DsQArgs{ .rows = @intCast(B), .n = lv, .k = c.hidden }, 4);
            if (B == 8) {
                e.dispatchGroups(mtl.Size.of((lv + 31) / 32, 1, 1), mtl.Size.of(256, 1, 1));
            } else {
                e.dispatchGroups(mtl.Size.of((lv + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
            }
            e.barrier();

            const chunks1: u32 = (lv + 2047) / 2048;
            e.setPipeline(d.dp(.topk32));
            e.setBuffer(d.logits, 0, 0);
            e.setBuffer(d.tv1, 0, 1);
            e.setBuffer(d.ti1, 0, 2);
            e.setBuffer(d.tv1, 0, 3);
            e.setBuffer(d.ti1, 0, 4);
            e.setValue(TopkArgs{ .n = lv, .stride = lv, .chunks = chunks1, .from_ids = 0 }, 5);
            e.dispatchGroups(mtl.Size.of(chunks1, B, 1), mtl.Size.of(256, 1, 1));
            e.barrier();

            const chunks2: u32 = (chunks1 * 32 + 2047) / 2048;
            if (chunks2 <= 1) {
                e.setPipeline(d.dp(.topk32));
                e.setBuffer(d.logits, 0, 0);
                e.setBuffer(d.tv1, 0, 1);
                e.setBuffer(d.ti1, 0, 2);
                e.setBuffer(d.uv, 0, 3);
                e.setBuffer(d.ui, 0, 4);
                e.setValue(TopkArgs{ .n = chunks1 * 32, .stride = chunks1 * 32, .chunks = 1, .from_ids = 1 }, 5);
                e.dispatchGroups(mtl.Size.of(1, B, 1), mtl.Size.of(256, 1, 1));
                e.barrier();
            } else {
                e.setPipeline(d.dp(.topk32));
                e.setBuffer(d.logits, 0, 0);
                e.setBuffer(d.tv1, 0, 1);
                e.setBuffer(d.ti1, 0, 2);
                e.setBuffer(d.tv2, 0, 3);
                e.setBuffer(d.ti2, 0, 4);
                e.setValue(TopkArgs{ .n = chunks1 * 32, .stride = chunks1 * 32, .chunks = chunks2, .from_ids = 1 }, 5);
                e.dispatchGroups(mtl.Size.of(chunks2, B, 1), mtl.Size.of(256, 1, 1));
                e.barrier();

                e.setPipeline(d.dp(.topk32));
                e.setBuffer(d.logits, 0, 0);
                e.setBuffer(d.tv2, 0, 1);
                e.setBuffer(d.ti2, 0, 2);
                e.setBuffer(d.uv, 0, 3);
                e.setBuffer(d.ui, 0, 4);
                e.setValue(TopkArgs{ .n = chunks2 * 32, .stride = chunks2 * 32, .chunks = 1, .from_ids = 1 }, 5);
                e.dispatchGroups(mtl.Size.of(1, B, 1), mtl.Size.of(256, 1, 1));
                e.barrier();
            }

            e.end();
            cb.commit();
            cb.wait();
            if (cb.failure()) |msg| {
                std.log.err("ergo dspark tp draft failed: {s}", .{msg});
                return error.GpuFailed;
            }

            // Exchange local [B, 32] (val, id+v0) = 2048 B and merge on Rank 0
            const uv_loc = d.uv.slice(f32, B * 32);
            const ui_loc = d.ui.slice(u32, B * 32);
            const v0 = d.target.weights.head_v0;
            var send_pk: [512]u32 = undefined;
            var recv_pk: [512]u32 = undefined;
            for (0 .. B * 32) |k| {
                send_pk[2 * k] = @bitCast(uv_loc[k]);
                send_pk[2 * k + 1] = ui_loc[k] + v0;
            }
            try d.target.pair.?.swap(std.mem.sliceAsBytes(&send_pk), std.mem.sliceAsBytes(&recv_pk));
            if (d.target.tp.rank != 0) return;

            for (0..B) |b| {
                var c_val: [64]f32 = undefined;
                var c_id: [64]u32 = undefined;
                var used: [64]bool = @splat(false);
                for (0..32) |j| {
                    const idx = b * 32 + j;
                    c_val[j] = @bitCast(send_pk[2 * idx]);
                    c_id[j] = send_pk[2 * idx + 1];
                    c_val[32 + j] = @bitCast(recv_pk[2 * idx]);
                    c_id[32 + j] = recv_pk[2 * idx + 1];
                }
                for (0..32) |out_j| {
                    var best: usize = 0;
                    var best_v: f32 = -std.math.inf(f32);
                    var best_i: u32 = 0xFFFFFFFF;
                    for (0..64) |cand| {
                        if (used[cand]) continue;
                        if (c_val[cand] > best_v or (c_val[cand] == best_v and c_id[cand] < best_i)) {
                            best = cand;
                            best_v = c_val[cand];
                            best_i = c_id[cand];
                        }
                    }
                    used[best] = true;
                    uv_loc[b * 32 + out_j] = best_v;
                    ui_loc[b * 32 + out_j] = best_i;
                }
            }

            // 5. Markov walk + confidence head on Rank 0
            const cb2 = d.target.queue.commandBuffer();
            const e2 = cb2.compute(.serial);
            e2.setPipeline(d.dp(.mwalk));
            e2.setBuffer(d.uv, 0, 0);
            e2.setBuffer(d.ui, 0, 1);
            e2.setBuffer(d.x, 0, 2);
            e2.setBuffer(d.w1, 0, 3);
            e2.setBuffer(d.w2, 0, 4);
            e2.setBuffer(d.cw, 0, 5);
            e2.setBuffer(d.cb, 0, 6);
            e2.setValue(MwalkArgs{ .slots = @intCast(B), .rank = c.rank, .top = 32, .vocab = c.vocab, .stride = 32, .hidden = c.hidden }, 7);
            e2.setBuffer(d.seq, 0, 8);
            e2.setBuffer(d.conf, 0, 9);
            e2.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
            e2.barrier();
            e2.end();
            cb2.commit();
            cb2.wait();
            if (cb2.failure()) |msg| {
                std.log.err("ergo dspark mwalk failed: {s}", .{msg});
                return error.GpuFailed;
            }
        } else {
            e.setPipeline(d.dp(.add_norm));
            e.setBuffer(d.resid, 0, 0);
            e.setBuffer(d.y, 0, 1);
            e.setBuffer(d.norm, 0, 2);
            e.setBuffer(d.x, 0, 3);
            e.setValue(DsNormArgs{ .rows = @intCast(B), .width = c.hidden, .add = 1, .eps = c.eps }, 4);
            e.dispatchGroups(mtl.Size.of(B, 1, 1), mtl.Size.of(1024, 1, 1));
            e.barrier();

            if (d.target.weights.head_q8_w) |hqw| {
                const use_head_nax = (B <= 16 and d.target.new_mm and platform.c.getenv("ERGO_DSPARK_HEAD_NAX") != null);
                e.setPipeline(if (use_head_nax) d.target.q8_nax_r16_f32 else d.target.pipe(if (B == 8) .q8_mv_f32_r8 else .q8_mv_f32_r9));
                e.setBuffer(d.x, 0, 0);
                e.setBuffer(hqw, 0, 1);
                e.setBuffer(d.target.weights.head_q8_s.?, 0, 2);
                e.setBuffer(d.logits, 0, 3);
                e.setValue(DsQArgs{ .rows = @intCast(B), .n = c.vocab, .k = c.hidden }, 4);
                if (use_head_nax) {
                    e.dispatchGroups(mtl.Size.of((c.vocab + 127) / 128, 1, 1), mtl.Size.of(128, 1, 1));
                } else if (B == 8) {
                    e.dispatchGroups(mtl.Size.of((c.vocab + 31) / 32, 1, 1), mtl.Size.of(256, 1, 1));
                } else {
                    e.dispatchGroups(mtl.Size.of((c.vocab + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
                }
            } else if (d.head_q) |hq| {
                d.dispatchQ(e, d.x, hq, d.logits, 0, B, c.vocab, h, true);
            } else {
                fwd.dispatchBf16Proj(d.target, e, d.x, 0, d.target.weights.head.?, d.logits, 0, B, c.vocab, h, .f32);
            }
            e.barrier();

            const chunks1: u32 = (c.vocab + 2047) / 2048;
            e.setPipeline(d.dp(.topk32));
            e.setBuffer(d.logits, 0, 0);
            e.setBuffer(d.tv1, 0, 1);
            e.setBuffer(d.ti1, 0, 2);
            e.setBuffer(d.tv1, 0, 3);
            e.setBuffer(d.ti1, 0, 4);
            e.setValue(TopkArgs{ .n = c.vocab, .stride = c.vocab, .chunks = chunks1, .from_ids = 0 }, 5);
            e.dispatchGroups(mtl.Size.of(chunks1, B, 1), mtl.Size.of(256, 1, 1));
            e.barrier();

            const chunks2: u32 = (chunks1 * 32 + 2047) / 2048;
            e.setPipeline(d.dp(.topk32));
            e.setBuffer(d.logits, 0, 0);
            e.setBuffer(d.tv1, 0, 1);
            e.setBuffer(d.ti1, 0, 2);
            e.setBuffer(d.tv2, 0, 3);
            e.setBuffer(d.ti2, 0, 4);
            e.setValue(TopkArgs{ .n = chunks1 * 32, .stride = chunks1 * 32, .chunks = chunks2, .from_ids = 1 }, 5);
            e.dispatchGroups(mtl.Size.of(chunks2, B, 1), mtl.Size.of(256, 1, 1));
            e.barrier();

            e.setPipeline(d.dp(.topk32));
            e.setBuffer(d.logits, 0, 0);
            e.setBuffer(d.tv2, 0, 1);
            e.setBuffer(d.ti2, 0, 2);
            e.setBuffer(d.uv, 0, 3);
            e.setBuffer(d.ui, 0, 4);
            e.setValue(TopkArgs{ .n = chunks2 * 32, .stride = chunks2 * 32, .chunks = 1, .from_ids = 1 }, 5);
            e.dispatchGroups(mtl.Size.of(1, B, 1), mtl.Size.of(256, 1, 1));
            e.barrier();

            e.setPipeline(d.dp(.mwalk));
            e.setBuffer(d.uv, 0, 0);
            e.setBuffer(d.ui, 0, 1);
            e.setBuffer(d.x, 0, 2);
            e.setBuffer(d.w1, 0, 3);
            e.setBuffer(d.w2, 0, 4);
            e.setBuffer(d.cw, 0, 5);
            e.setBuffer(d.cb, 0, 6);
            e.setValue(MwalkArgs{ .slots = @intCast(B), .rank = c.rank, .top = 32, .vocab = c.vocab, .stride = 32, .hidden = c.hidden }, 7);
            e.setBuffer(d.seq, 0, 8);
            e.setBuffer(d.conf, 0, 9);
            e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
            e.barrier();

            e.end();
            cb.commit();
            cb.wait();
            if (cb.failure()) |msg| {
                std.log.err("ergo dspark draft failed: {s}", .{msg});
                return error.GpuFailed;
            }
        }
        const seq_out = d.seq.slice(u32, 16);
        const cf_out = d.conf.slice(f32, 16);
        for (0..B) |i| {
            out_toks[i] = seq_out[1 + i];
            out_conf[i] = cf_out[i];
        }
    }

    pub const AltBranch = struct {
        slot: u32 = 255,
        len: usize = 0,
        toks: [3]u32 = @splat(0),
        confs: [3]f32 = @splat(0),
    };

    pub fn lastAlt(d: *const Drafter) AltBranch {
        const seq_s = d.seq.slice(u32, 16);
        const cf_s = d.conf.slice(f32, 16);
        const sl = seq_s[9];
        if (sl >= 4) return .{};
        const alen: usize = @min(@as(usize, 3), @as(usize, d.config.block) - @as(usize, sl));
        var ab = AltBranch{ .slot = sl, .len = alen };
        for (0..alen) |j| {
            ab.toks[j] = seq_s[10 + j];
            ab.confs[j] = cf_s[8 + j];
        }
        return ab;
    }
};

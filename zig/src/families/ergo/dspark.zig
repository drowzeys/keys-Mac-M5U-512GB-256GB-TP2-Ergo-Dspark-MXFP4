//! Amazon Ergo DSpark drafter (Amazon-FMR/Ergo-dspark: 5-layer Qwen3 GQA 64Q/8KV, block_size=8, Markov rank-256 + confidence head).
//! Runs 100% on Rank 0 (Mac A), sharing Rank 0's tok_embeddings and output.weight.
const std = @import("std");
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

const Layer = struct {
    in_norm: mtl.Buffer,
    post_norm: mtl.Buffer,
    q_norm: mtl.Buffer,
    k_norm: mtl.Buffer,
    q: mtl.Buffer,
    k: mtl.Buffer,
    v: mtl.Buffer,
    o: mtl.Buffer,
    gate: mtl.Buffer,
    up: mtl.Buffer,
    down: mtl.Buffer,
};

const DsPipe = enum(usize) { capture_tap, norm16, add_norm, qk_rope128, silu_mul, topk32, mwalk };
const pipe_names = [_][:0]const u8{ "ds_capture_tap", "ds_norm16", "ds_add_norm", "ds_qk_rope128", "ds_silu_mul", "ds_topk32", "ds_mwalk" };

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

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    target: *const Model,
    config: Config,
    pipes: [pipe_names.len]mtl.Pipeline,
    inv_freq: [64]f64,
    // Weights
    fc: mtl.Buffer,
    hidden_norm: mtl.Buffer,
    norm: mtl.Buffer,
    w1: mtl.Buffer,
    w2: mtl.Buffer,
    cw: mtl.Buffer,
    cb: mtl.Buffer,
    layers: []Layer,
    // Per-stream KV ring caches (5 layers)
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

        const lib = try mtl.Library.fromSource(dev, ks.ergo_dspark, .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise });
        defer lib.deinit();
        var pipes: [pipe_names.len]mtl.Pipeline = undefined;
        for (pipe_names, 0..) |nm, idx| pipes[idx] = try mtl.Pipeline.init(dev, lib, nm, false);

        // Open model.safetensors directly
        const path = try std.fs.path.joinZ(gpa, &.{ dir, "model.safetensors" });
        defer gpa.free(path);
        const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY });
        if (fd < 0) return error.DSparkFileNotFound;
        defer _ = std.c.close(fd);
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

        const fc = try loadT(dev, fd, data_start, entries, "fc.weight", &wbytes);
        const hidden_norm = try loadT(dev, fd, data_start, entries, "hidden_norm.weight", &wbytes);
        const norm = try loadT(dev, fd, data_start, entries, "norm.weight", &wbytes);
        const w1 = try loadT(dev, fd, data_start, entries, "markov_head.markov_w1.weight", &wbytes);
        const w2 = try loadT(dev, fd, data_start, entries, "markov_head.markov_w2.weight", &wbytes);
        const cw = try loadT(dev, fd, data_start, entries, "confidence_head.proj.weight", &wbytes);
        const cb = try loadT(dev, fd, data_start, entries, "confidence_head.proj.bias", &wbytes);

        const layers = try gpa.alloc(Layer, c.layers);
        var nb: [96]u8 = undefined;
        for (0..c.layers) |i| {
            layers[i] = .{
                .in_norm = try loadT(dev, fd, data_start, entries, try std.fmt.bufPrint(&nb, "layers.{d}.input_layernorm.weight", .{i}), &wbytes),
                .post_norm = try loadT(dev, fd, data_start, entries, try std.fmt.bufPrint(&nb, "layers.{d}.post_attention_layernorm.weight", .{i}), &wbytes),
                .q_norm = try loadT(dev, fd, data_start, entries, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_norm.weight", .{i}), &wbytes),
                .k_norm = try loadT(dev, fd, data_start, entries, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_norm.weight", .{i}), &wbytes),
                .q = try loadT(dev, fd, data_start, entries, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_proj.weight", .{i}), &wbytes),
                .k = try loadT(dev, fd, data_start, entries, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_proj.weight", .{i}), &wbytes),
                .v = try loadT(dev, fd, data_start, entries, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.v_proj.weight", .{i}), &wbytes),
                .o = try loadT(dev, fd, data_start, entries, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.o_proj.weight", .{i}), &wbytes),
                .gate = try loadT(dev, fd, data_start, entries, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.gate_proj.weight", .{i}), &wbytes),
                .up = try loadT(dev, fd, data_start, entries, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.up_proj.weight", .{i}), &wbytes),
                .down = try loadT(dev, fd, data_start, entries, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.down_proj.weight", .{i}), &wbytes),
            };
        }

        // KV ring caches
        const k_cache = try gpa.alloc(mtl.Buffer, c.layers);
        const v_cache = try gpa.alloc(mtl.Buffer, c.layers);
        const kv_bytes: usize = @as(usize, c.ring()) * c.kv_heads * c.head_dim * 2;
        for (0..c.layers) |i| {
            k_cache[i] = try dev.buffer(kv_bytes, opt_shared);
            v_cache[i] = try dev.buffer(kv_bytes, opt_shared);
        }

        const h: usize = c.hidden;
        const B: usize = c.block;
        const qw: usize = @as(usize, c.heads) * c.head_dim;
        const kvw: usize = @as(usize, c.kv_heads) * c.head_dim;
        const chunks1: usize = (@as(usize, c.vocab) + 2047) / 2048; // 128
        const chunks2: usize = (chunks1 * 32 + 2047) / 2048;         // 2

        var inv_freq: [64]f64 = undefined;
        for (0..64) |j| inv_freq[j] = 1.0 / std.math.pow(f64, c.theta, @as(f64, @floatFromInt(2 * j)) / 128.0);

        const d = try gpa.create(Drafter);
        d.* = .{
            .gpa = gpa,
            .target = target,
            .config = c,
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
            .gate_buf = try dev.buffer(B * c.ffn * 2, opt_shared),
            .up_buf = try dev.buffer(B * c.ffn * 2, opt_shared),
            .act_buf = try dev.buffer(B * c.ffn * 2, opt_shared),
            .fcx = try dev.buffer(max_absorb * h * 2, opt_shared),
            .hctx = try dev.buffer(max_absorb * h * 2, opt_shared),
            .cos_tab = try dev.buffer(max_absorb * 64 * 4, opt_shared),
            .sin_tab = try dev.buffer(max_absorb * 64 * 4, opt_shared),
            .po = try dev.buffer(B * c.heads * 64 * c.head_dim * 4, opt_shared),
            .pm = try dev.buffer(B * c.heads * 64 * 4, opt_shared),
            .pl = try dev.buffer(B * c.heads * 64 * 4, opt_shared),
            .logits = try dev.buffer(B * c.vocab * 4, opt_shared),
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
        std.log.info("ergo dspark: loaded {s} ({d} layers, GQA {d}/{d}, block {d}, rank {d}, {d:.2} GiB)", .{
            dir, c.layers, c.heads, c.kv_heads, c.block, c.rank, @as(f64, @floatFromInt(wbytes)) / (1 << 30),
        });
        return d;
    }

    pub fn deinit(d: *Drafter) void {
        for (d.pipes) |p| p.deinit();
        inline for (.{ d.fc, d.hidden_norm, d.norm, d.w1, d.w2, d.cw, d.cb }) |b| b.deinit();
        for (d.layers) |l| inline for (.{ l.in_norm, l.post_norm, l.q_norm, l.k_norm, l.q, l.k, l.v, l.o, l.gate, l.up, l.down }) |b| b.deinit();
        d.gpa.free(d.layers);
        for (d.k_cache) |b| b.deinit();
        for (d.v_cache) |b| b.deinit();
        d.gpa.free(d.k_cache);
        d.gpa.free(d.v_cache);
        inline for (.{ d.ids, d.resid, d.x, d.y, d.q_in, d.k_in, d.v_in, d.q_out, d.attn_o, d.gate_buf, d.up_buf, d.act_buf, d.fcx, d.hctx, d.cos_tab, d.sin_tab, d.po, d.pm, d.pl, d.logits, d.tv1, d.ti1, d.tv2, d.ti2, d.uv, d.ui, d.seq, d.conf }) |b| b.deinit();
        d.gpa.destroy(d);
    }

    pub fn appendBuffers(d: *const Drafter, gpa: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer)) !void {
        inline for (.{ d.fc, d.hidden_norm, d.norm, d.w1, d.w2, d.cw, d.cb }) |b| try list.append(gpa, b);
        for (d.layers) |l| inline for (.{ l.in_norm, l.post_norm, l.q_norm, l.k_norm, l.q, l.k, l.v, l.o, l.gate, l.up, l.down }) |b| try list.append(gpa, b);
        for (d.k_cache) |b| try list.append(gpa, b);
        for (d.v_cache) |b| try list.append(gpa, b);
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
        if (n == 0) return;
        const c = &d.config;
        const h: usize = c.hidden;
        const kvw: usize = @as(usize, c.kv_heads) * c.head_dim;
        const row_bytes: usize = 5 * h * 2;
        var off: usize = 0;
        while (off < n) {
            const m = @min(max_absorb, n - off);
            d.fillCosSin(start + off, m);
            const cb = d.target.queue.commandBuffer();
            const e = cb.compute(.serial);
            // 1. fc: [m, 5*H] -> [m, H]
            fwd.dispatchBf16Proj(d.target, e, taps, off * row_bytes, d.fc, d.fcx, 0, m, h, 5 * h, .bf16);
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
                e.setBuffer(d.k_cache[li], 0, 8);
                e.setBuffer(d.v_cache[li], 0, 9);
                e.setValue(DsQkArgs{ .rows = @intCast(m), .q_heads = 0, .kv_heads = c.kv_heads, .start = @intCast(start + off), .ring = c.ring(), .eps = c.eps }, 10);
                e.dispatchGroups(mtl.Size.of(2 * c.kv_heads, m, 1), mtl.Size.of(32, 1, 1));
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
        const c = &d.config;
        const B: usize = c.block;
        const h: usize = c.hidden;
        const qw: usize = @as(usize, c.heads) * c.head_dim;
        const kvw: usize = @as(usize, c.kv_heads) * c.head_dim;

        const id_slice = d.ids.slice(u32, B);
        id_slice[0] = anchor_tok;
        for (1..B) |i| id_slice[i] = c.mask;
        d.seq.slice(u32, 16)[0] = anchor_tok;
        d.fillCosSin(anchor_pos, B);

        const cb = d.target.queue.commandBuffer();
        const e = cb.compute(.serial);

        // 1. Target F32 token embedding
        e.setPipeline(d.target.pipe(.embed_f32));
        e.setBuffer(d.ids, 0, 0);
        e.setBuffer(d.target.weights.embed.?, 0, 1);
        e.setBuffer(d.resid, 0, 2);
        e.setValue(EmbedArgs{ .rows = @intCast(B), .width = c.hidden }, 3);
        e.dispatchThreads(mtl.Size.of(h, B, 1), mtl.Size.of(256, 1, 1));
        e.barrier();

        // 2. Five Qwen3 GQA layers
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
        const max_k = @min(anchor_pos + B, @as(usize, c.window));
        const splits: usize = if (max_k >= 2048) @min(@as(usize, 64), (max_k + 255) / 256) else 1;
        for (d.layers, 0..) |*L, li| {
            e.setPipeline(d.dp(.add_norm));
            e.setBuffer(d.resid, 0, 0);
            e.setBuffer(d.y, 0, 1);
            e.setBuffer(L.in_norm, 0, 2);
            e.setBuffer(d.x, 0, 3);
            e.setValue(DsNormArgs{ .rows = @intCast(B), .width = c.hidden, .add = if (li > 0) 1 else 0, .eps = c.eps }, 4);
            e.dispatchGroups(mtl.Size.of(B, 1, 1), mtl.Size.of(1024, 1, 1));
            e.barrier();

            fwd.dispatchBf16Proj(d.target, e, d.x, 0, L.q, d.q_in, 0, B, qw, h, .bf16);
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
            e.setBuffer(d.k_cache[li], 0, 8);
            e.setBuffer(d.v_cache[li], 0, 9);
            e.setValue(DsQkArgs{ .rows = @intCast(B), .q_heads = c.heads, .kv_heads = c.kv_heads, .start = @intCast(anchor_pos), .ring = c.ring(), .eps = c.eps }, 10);
            e.dispatchGroups(mtl.Size.of(c.heads + 2 * c.kv_heads, B, 1), mtl.Size.of(32, 1, 1));
            e.barrier();

            const aa = AttnArgs{ .rows = @intCast(B), .q_heads = c.heads, .kv_heads = c.kv_heads, .head_dim = c.head_dim, .start = @intCast(anchor_pos), .ring = c.ring(), .swa_window = c.window, .splits = @intCast(splits), .scale = attn_scale, .non_causal = if (d.non_causal) 1 else 0 };
            e.setPipeline(d.target.pipe(.gqa_split));
            e.setBuffer(d.q_out, 0, 0);
            e.setBuffer(d.k_cache[li], 0, 1);
            e.setBuffer(d.v_cache[li], 0, 2);
            e.setBuffer(d.po, 0, 3);
            e.setBuffer(d.pm, 0, 4);
            e.setBuffer(d.pl, 0, 5);
            e.setBuffer(d.attn_o, 0, 6);
            e.setValue(aa, 7);
            e.dispatchGroups(mtl.Size.of(c.heads, B, splits), mtl.Size.of(128, 1, 1));
            e.barrier();
            if (splits > 1) {
                e.setPipeline(d.target.pipe(.gqa_merge));
                e.setBuffer(d.po, 0, 0);
                e.setBuffer(d.pm, 0, 1);
                e.setBuffer(d.pl, 0, 2);
                e.setBuffer(d.attn_o, 0, 3);
                e.setValue(aa, 4);
                e.dispatchGroups(mtl.Size.of(c.heads, B, 1), mtl.Size.of(32, 1, 1));
                e.barrier();
            }

            fwd.dispatchBf16Proj(d.target, e, d.attn_o, 0, L.o, d.y, 0, B, h, qw, .bf16);
            e.barrier();

            e.setPipeline(d.dp(.add_norm));
            e.setBuffer(d.resid, 0, 0);
            e.setBuffer(d.y, 0, 1);
            e.setBuffer(L.post_norm, 0, 2);
            e.setBuffer(d.x, 0, 3);
            e.setValue(DsNormArgs{ .rows = @intCast(B), .width = c.hidden, .add = 1, .eps = c.eps }, 4);
            e.dispatchGroups(mtl.Size.of(B, 1, 1), mtl.Size.of(1024, 1, 1));
            e.barrier();

            fwd.dispatchBf16Proj(d.target, e, d.x, 0, L.gate, d.gate_buf, 0, B, c.ffn, h, .bf16);
            fwd.dispatchBf16Proj(d.target, e, d.x, 0, L.up, d.up_buf, 0, B, c.ffn, h, .bf16);
            e.barrier();

            e.setPipeline(d.dp(.silu_mul));
            e.setBuffer(d.gate_buf, 0, 0);
            e.setBuffer(d.up_buf, 0, 1);
            e.setBuffer(d.act_buf, 0, 2);
            e.setValue(SiluArgs{ .rows = @intCast(B), .width = c.ffn }, 3);
            e.dispatchThreads(mtl.Size.of(c.ffn, B, 1), mtl.Size.of(256, 1, 1));
            e.barrier();

            fwd.dispatchBf16Proj(d.target, e, d.act_buf, 0, L.down, d.y, 0, B, h, c.ffn, .bf16);
            e.barrier();
        }

        // 3. Final norm + Target LM Head (FP32 logits [B, 262144])
        e.setPipeline(d.dp(.add_norm));
        e.setBuffer(d.resid, 0, 0);
        e.setBuffer(d.y, 0, 1);
        e.setBuffer(d.norm, 0, 2);
        e.setBuffer(d.x, 0, 3);
        e.setValue(DsNormArgs{ .rows = @intCast(B), .width = c.hidden, .add = 1, .eps = c.eps }, 4);
        e.dispatchGroups(mtl.Size.of(B, 1, 1), mtl.Size.of(1024, 1, 1));
        e.barrier();

        fwd.dispatchBf16Proj(d.target, e, d.x, 0, d.target.weights.head.?, d.logits, 0, B, c.vocab, h, .f32);
        e.barrier();

        // 4. 3-stage Top-32 over 262,144 vocab (128 chunks -> 2 chunks -> 1 chunk)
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

        // 5. Markov walk + confidence head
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
        const seq_out = d.seq.slice(u32, 16);
        const cf_out = d.conf.slice(f32, 16);
        for (0..B) |i| {
            out_toks[i] = seq_out[1 + i];
            out_conf[i] = cf_out[i];
        }
    }
};

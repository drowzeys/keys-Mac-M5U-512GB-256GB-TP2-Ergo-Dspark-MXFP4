//! Amazon Ergo (1.1T / 55B active MXFP4 MoE) configuration & uneven TP/EP split plan.
const std = @import("std");
const platform = @import("sys");

pub const Tp = struct {
    ranks: u32 = 1,
    rank: u32 = 0,
    // Uneven routed expert range [e0, e1) out of 256 (default 184 / 72 for 512 GB + 256 GB).
    e0: u32 = 0,
    e1: u32 = 256,
    // Which rank owns the shared expert (or both when shared_tp == true for symmetric 50/50 TP=2).
    has_shared: bool = true,
    shared_tp: bool = false,
    s0: u32 = 0,
    s1: u32 = 8192,
    // Uneven GQA KV-head range [kv0, kv1) out of 8 (default 6 / 2 -> 48 / 16 Q heads).
    kv0: u32 = 0,
    kv1: u32 = 8,
    q0: u32 = 0,
    q1: u32 = 64,
    // Layer 0 dense MLP intermediate range [d0, d1) out of 32768.
    d0: u32 = 0,
    d1: u32 = 32768,
    // Only rank 0 holds tok_embeddings (8 GiB) & output.weight (4 GiB) -> saves 12 GiB on Mac B.
    has_embed: bool = true,
    has_head: bool = true,

    pub fn on(t: Tp) bool {
        return t.ranks > 1;
    }
    pub fn localExperts(t: Tp) u32 {
        return t.e1 - t.e0;
    }
    pub fn localKv(t: Tp) u32 {
        return t.kv1 - t.kv0;
    }
    pub fn localQ(t: Tp) u32 {
        return t.q1 - t.q0;
    }
    pub fn localDense(t: Tp) u32 {
        return t.d1 - t.d0;
    }
    pub fn localShared(t: Tp) u32 {
        return t.s1 - t.s0;
    }
};

pub const Config = struct {
    layers: u32 = 64,
    hidden: u32 = 8192,
    heads: u32 = 64,
    kv_heads: u32 = 8,
    head_dim: u32 = 128,
    dense_layers: u32 = 1,
    dense_inter: u32 = 32768,
    moe_inter: u32 = 4096,
    shared_inter: u32 = 8192,
    experts: u32 = 256,
    topk: u32 = 8,
    routed_scale: f32 = 2.8284271247461903,
    swa_window: u32 = 512,
    global_every: u32 = 4,
    global_attn_scale: ?f32 = null,
    rope_theta: f64 = 1_000_000.0,
    eps: f32 = 1e-12,
    is_tfq5: bool = false,
    vocab: u32 = 262144,
    max_pos: u32 = 1048576,
    eos: [4]u32 = .{ 1, 0, 0, 0 },
    eos_n: usize = 1,

    pub fn isGlobal(c: *const Config, layer: usize) bool {
        return ((layer + 1) % c.global_every) == 0;
    }

    pub fn isDense(c: *const Config, layer: usize) bool {
        return layer < c.dense_layers;
    }

    pub fn gqaGroups(c: *const Config) u32 {
        return c.heads / c.kv_heads;
    }

    pub fn split(c: *const Config, ranks: u32, rank: u32) !Tp {
        if (ranks <= 1) return .{
            .ranks = 1,
            .rank = 0,
            .e0 = 0,
            .e1 = c.experts,
            .has_shared = true,
            .shared_tp = false,
            .s0 = 0,
            .s1 = c.shared_inter,
            .kv0 = 0,
            .kv1 = c.kv_heads,
            .q0 = 0,
            .q1 = c.heads,
            .d0 = 0,
            .d1 = c.dense_inter,
            .has_embed = true,
            .has_head = true,
        };
        if (ranks != 2 or rank >= 2) return error.ErgoTpTwoRanksOnly;
        const shared_tp_on = c.is_tfq5 and (platform.c.getenv("ERGO_TP_SHARED") != null);
        const def_exp: u64 = if (c.is_tfq5) (if (shared_tp_on) 136 else 132) else 176;
        const r0_exp: u32 = @intCast(envU64("ERGO_TP_EXPERTS", def_exp));
        if (r0_exp == 0 or r0_exp >= c.experts) return error.BadErgoTpExperts;
        const r0_kv: u32 = @intCast(envU64("ERGO_TP_KV_HEADS", 4));
        if (r0_kv == 0 or r0_kv >= c.kv_heads) return error.BadErgoTpKvHeads;
        const def_sh: u64 = if (c.is_tfq5) 0 else 1;
        const shared_rank: u32 = @intCast(envU64("ERGO_TP_SHARED_RANK", def_sh));
        const g = c.gqaGroups();
        const d_split: u32 = std.mem.alignForward(u32, @intCast((@as(u64, c.dense_inter) * r0_kv) / c.kv_heads), 64);
        const s_half: u32 = c.shared_inter / 2;
        const e0: u32 = if (rank == 0) 0 else r0_exp;
        const e1: u32 = if (rank == 0) r0_exp else c.experts;
        const kv0: u32 = if (rank == 0) 0 else r0_kv;
        const kv1: u32 = if (rank == 0) r0_kv else c.kv_heads;
        const d0: u32 = if (rank == 0) 0 else d_split;
        const d1: u32 = if (rank == 0) d_split else c.dense_inter;
        return .{
            .ranks = 2,
            .rank = rank,
            .e0 = e0,
            .e1 = e1,
            .has_shared = if (shared_tp_on) true else (rank == shared_rank),
            .shared_tp = shared_tp_on,
            .s0 = if (shared_tp_on) (if (rank == 0) 0 else s_half) else 0,
            .s1 = if (shared_tp_on) (if (rank == 0) s_half else c.shared_inter) else c.shared_inter,
            .kv0 = kv0,
            .kv1 = kv1,
            .q0 = kv0 * g,
            .q1 = kv1 * g,
            .d0 = d0,
            .d1 = d1,
            .has_embed = (rank == 0),
            .has_head = (rank == 0),
        };
    }
};

fn envU64(name: [*:0]const u8, def: u64) u64 {
    const v = platform.c.getenv(name) orelse return def;
    return std.fmt.parseInt(u64, std.mem.span(v), 10) catch def;
}

pub fn isErgo(io: std.Io, dir: []const u8) bool {
    var buf: [1024]u8 = undefined;
    const path = std.fmt.bufPrint(&buf, "{s}/config.json", .{dir}) catch return false;
    const data = std.Io.Dir.cwd().readFileAlloc(io, path, std.heap.page_allocator, .limited(1 << 20)) catch return false;
    defer std.heap.page_allocator.free(data);
    return std.mem.indexOf(u8, data, "\"model_type\": \"ergo\"") != null or std.mem.indexOf(u8, data, "\"model_type\":\"ergo\"") != null;
}

pub fn read(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Config {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 20));
    defer gpa.free(bytes);
    var doc = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{});
    defer doc.deinit();
    if (doc.value != .object) return error.BadErgoConfig;
    const o = doc.value.object;
    const mt = o.get("model_type") orelse return error.BadErgoConfig;
    if (mt != .string or !std.mem.eql(u8, mt.string, "ergo")) return error.NotErgoModel;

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

    var c = Config{
        .layers = getU(o, "num_hidden_layers", 64),
        .hidden = getU(o, "hidden_size", 8192),
        .heads = getU(o, "num_attention_heads", 64),
        .kv_heads = getU(o, "num_key_value_heads", 8),
        .head_dim = getU(o, "head_dim", 128),
        .dense_layers = getU(o, "num_dense_blocks", 1),
        .dense_inter = getU(o, "first_dense_intermediate_size", 32768),
        .moe_inter = getU(o, "moe_intermediate_size", 4096),
        .shared_inter = getU(o, "shared_intermediate_size", 8192),
        .experts = getU(o, "num_experts", 256),
        .topk = getU(o, "num_experts_per_tok", 8),
        .routed_scale = @floatCast(getF(o, "moe_routed_scaling_factor", 2.8284271247461903)),
        .swa_window = getU(o, "local_attention_window", 512),
        .global_every = getU(o, "global_attention_every_n_layers", 4),
        .rope_theta = getF(o, "rope_theta", 1_000_000.0),
        .eps = @floatCast(getF(o, "rms_norm_eps", 1e-12)),
        .vocab = getU(o, "vocab_size", 262144),
        .max_pos = getU(o, "max_position_embeddings", 1048576),
    };
    if (o.get("global_attention_scale")) |gs| {
        if (gs == .float) c.global_attn_scale = @floatCast(gs.float) else if (gs == .integer) c.global_attn_scale = @floatFromInt(gs.integer);
    }
    if (o.get("eos_token_id")) |ev| {
        if (ev == .integer and ev.integer >= 0) {
            c.eos[0] = @intCast(ev.integer);
            c.eos_n = 1;
        } else if (ev == .array) {
            var n: usize = 0;
            for (ev.array.items) |it| if (it == .integer and it.integer >= 0 and n < c.eos.len) {
                c.eos[n] = @intCast(it.integer);
                n += 1;
            };
            if (n > 0) c.eos_n = n;
        }
    }
    // Also read generation_config.json if present (Ergo puts <ctrl100>=248 there!)
    const gpath = try std.fs.path.join(gpa, &.{ dir, "generation_config.json" });
    defer gpa.free(gpath);
    if (std.Io.Dir.cwd().readFileAlloc(io, gpath, gpa, .limited(1 << 20))) |gbytes| {
        defer gpa.free(gbytes);
        if (std.json.parseFromSlice(std.json.Value, gpa, gbytes, .{})) |gdoc| {
            defer gdoc.deinit();
            if (gdoc.value == .object) if (gdoc.value.object.get("eos_token_id")) |ev| {
                if (ev == .array) {
                    var n: usize = 0;
                    for (ev.array.items) |it| if (it == .integer and it.integer >= 0 and n < c.eos.len) {
                        c.eos[n] = @intCast(it.integer);
                        n += 1;
                    };
                    if (n > 0) c.eos_n = n;
                }
            };
        } else |_| {}
    } else |_| {}
    // Auto-detect TensorFold TFQ5 checkpoint (Ergo-TFQ-Balanced: pw_v5_tables.bin + moe_L*.tffp5)
    const tpath = try std.fs.path.joinZ(gpa, &.{ dir, "pw_v5_tables.bin" });
    defer gpa.free(tpath);
    const tfd = std.c.open(tpath.ptr, .{ .ACCMODE = .RDONLY });
    if (tfd >= 0) {
        _ = std.c.close(tfd);
        c.is_tfq5 = true;
    }
    return c;
}

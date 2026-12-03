//! Scratch & KV cache allocations for Amazon Ergo (48 fixed-512 ring SWA layers + 16 global NoPE layers).
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("config.zig");

pub const window_rows: usize = 16;
pub const prompt_rows: usize = 4096;
pub const max_splits: usize = 64;

pub const Scratch = struct {
    rows: usize,
    ids: mtl.Buffer,         // u32 [rows]
    resid: mtl.Buffer,       // f32 [rows, hidden]
    x: mtl.Buffer,           // bf16 [rows, hidden]
    qkv: mtl.Buffer,         // bf16 [rows, (q_local + 2*kv_local)*head_dim]
    q: mtl.Buffer,           // bf16 [rows, q_local, head_dim]
    attn_o: mtl.Buffer,      // bf16 [rows, q_local, head_dim]
    branch: mtl.Buffer,      // f32 [rows, hidden] (local partial when single-Mac or staging)
    dense_act: mtl.Buffer,   // bf16 [rows, max(local_dense, shared_inter)]
    shared_out: mtl.Buffer,  // bf16 [rows, hidden]
    router_out: mtl.Buffer,  // f32 [rows, experts]
    tids: mtl.Buffer,        // u32 [rows, topk]
    tw: mtl.Buffer,          // f32 [rows, topk]
    slots: mtl.Buffer,       // u32 [experts * 3]
    nslots: mtl.Buffer,      // u32 [1]
    pairs: mtl.Buffer,       // u32 [rows * topk]
    where: mtl.Buffer,       // u32 [rows * topk]
    xp_act: mtl.Buffer,      // bf16 [rows * topk, moe_inter]
    xp_out: mtl.Buffer,      // bf16 [rows * topk, hidden]
    cos_tab: mtl.Buffer,     // f32 [rows, head_dim/2]
    sin_tab: mtl.Buffer,     // f32 [rows, head_dim/2]
    po: mtl.Buffer,          // f32 [rows, q_local, max_splits, head_dim]
    pm: mtl.Buffer,          // f32 [rows, q_local, max_splits]
    pl: mtl.Buffer,          // f32 [rows, q_local, max_splits]
    logits: mtl.Buffer,      // f32 [vocab] (last row logits, or all rows if rows <= window_rows)
    logits_rows: usize,
    argmax: mtl.Buffer,      // u32 [lrows]
    argmax_val: mtl.Buffer,  // f32 [lrows]
    taps: mtl.Buffer,
    row_slot: mtl.Buffer,    // u32 [rows] for ragged batching
    row_pos: mtl.Buffer,     // u32 [rows] for ragged batching
    tfq_xrot: mtl.Buffer,    // f32 [max_pairs, hidden] pre-FWHT inputs for TFQ5 decode/verify (small scratch only)
    tfq_part: mtl.Buffer,    // f32 [8, max_pairs, hidden] split-K partials for TFQ5 decode/verify (small scratch only)

    pub fn init(device: mtl.Device, c: *const cfg.Config, tp: cfg.Tp, rows: usize) !Scratch {
        const opt = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const h: usize = c.hidden;
        const ql: usize = tp.localQ();
        const kvl: usize = tp.localKv();
        const hd: usize = c.head_dim;
        const qkv_w: usize = (ql + 2 * kvl) * hd;
        const act_w: usize = @max(@as(usize, tp.localDense()), @as(usize, c.shared_inter));
        const max_pairs: usize = rows * c.topk;
        const lrows: usize = if (rows <= 80) rows else 1;
        const tfq_small = c.is_tfq5 and rows <= 80;
        return .{
            .rows = rows,
            .ids = try device.buffer(@max(rows * 4, 64), opt),
            .resid = try device.buffer(rows * h * 4, opt),
            .x = try device.buffer(rows * h * 2, opt),
            .qkv = try device.buffer(rows * qkv_w * 2, opt),
            .q = try device.buffer(rows * ql * hd * 2, opt),
            .attn_o = try device.buffer(rows * ql * hd * 2, opt),
            .branch = try device.buffer(rows * h * 4, opt),
            .dense_act = try device.buffer(rows * act_w * 2, opt),
            .shared_out = try device.buffer(rows * h * 2, opt),
            .router_out = try device.buffer(rows * c.experts * 4, opt),
            .tids = try device.buffer(@max(max_pairs * 4, 64), opt),
            .tw = try device.buffer(@max(max_pairs * 4, 64), opt),
            .slots = try device.buffer(@as(usize, c.experts) * 3 * 4, opt),
            .nslots = try device.buffer(64, opt),
            .pairs = try device.buffer(@max(max_pairs * 4, 64), opt),
            .where = try device.buffer(@max(max_pairs * 4, 64), opt),
            .xp_act = try device.buffer(max_pairs * c.moe_inter * 2, opt),
            .xp_out = try device.buffer(max_pairs * h * 2, opt),
            .cos_tab = try device.buffer(rows * (hd / 2) * 4, opt),
            .sin_tab = try device.buffer(rows * (hd / 2) * 4, opt),
            .po = try device.buffer(@max(lrows, @min(rows, window_rows)) * ql * max_splits * hd * 4, opt),
            .pm = try device.buffer(@max(lrows, @min(rows, window_rows)) * ql * max_splits * 4, opt),
            .pl = try device.buffer(@max(lrows, @min(rows, window_rows)) * ql * max_splits * 4, opt),
            .logits = try device.buffer(lrows * c.vocab * 4, opt),
            .logits_rows = lrows,
            .argmax = try device.buffer(@max(lrows * 4, 64), opt),
            .argmax_val = try device.buffer(@max(lrows * 4, 64), opt),
            .taps = try device.buffer(5 * rows * h * 2, opt),
            .row_slot = try device.buffer(@max(rows * 4, 64), opt),
            .row_pos = try device.buffer(@max(rows * 4, 64), opt),
            .tfq_xrot = try device.buffer(if (tfq_small) (max_pairs * h * 4) else 64, opt),
            .tfq_part = try device.buffer(if (tfq_small) (16 * max_pairs * h * 4) else 64, opt),
        };
    }

    pub fn deinit(s: *Scratch) void {
        inline for (.{
            s.ids, s.resid, s.x, s.qkv, s.q, s.attn_o, s.branch, s.dense_act, s.shared_out,
            s.router_out, s.tids, s.tw, s.slots, s.nslots, s.pairs, s.where, s.xp_act, s.xp_out,
            s.cos_tab, s.sin_tab, s.po, s.pm, s.pl, s.logits, s.argmax, s.argmax_val, s.taps, s.row_slot, s.row_pos,
            s.tfq_xrot, s.tfq_part,
        }) |b| b.deinit();
    }

    pub fn appendBuffers(s: *const Scratch, gpa: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer)) !void {
        inline for (.{
            s.ids, s.resid, s.x, s.qkv, s.q, s.attn_o, s.branch, s.dense_act, s.shared_out,
            s.router_out, s.tids, s.tw, s.slots, s.nslots, s.pairs, s.where, s.xp_act, s.xp_out,
            s.cos_tab, s.sin_tab, s.po, s.pm, s.pl, s.logits, s.argmax, s.argmax_val, s.taps, s.row_slot, s.row_pos,
            s.tfq_xrot, s.tfq_part,
        }) |b| try list.append(gpa, b);
    }
};

pub const LayerKv = struct {
    k: mtl.Buffer, // bf16 [ring, kv_local, head_dim]
    v: mtl.Buffer, // bf16 [ring, kv_local, head_dim]
    ring: u32,
};

pub const Cache = struct {
    gpa: std.mem.Allocator,
    layers: []LayerKv,
    capacity: usize,
    max_slots: usize = 1,
    len: usize = 0,
    bytes: usize = 0,

    pub fn init(gpa: std.mem.Allocator, device: mtl.Device, c: *const cfg.Config, tp: cfg.Tp, n_layers: usize, capacity: usize, chunk_rows: usize) !Cache {
        return initSlots(gpa, device, c, tp, n_layers, capacity, chunk_rows, 1);
    }

    pub fn initSlots(gpa: std.mem.Allocator, device: mtl.Device, c: *const cfg.Config, tp: cfg.Tp, n_layers: usize, capacity: usize, chunk_rows: usize, max_slots: usize) !Cache {
        const opt = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const kvl: usize = tp.localKv();
        const hd: usize = c.head_dim;
        const list = try gpa.alloc(LayerKv, n_layers);
        var made: usize = 0;
        errdefer {
            for (list[0..made]) |lk| {
                lk.k.deinit();
                lk.v.deinit();
            }
            gpa.free(list);
        }
        var total: usize = 0;
        for (0..n_layers) |i| {
            // a chunk writes all its rows before attention reads: the ring must keep the window behind the chunk first row too
            const ring: usize = if (c.isGlobal(i)) capacity else @min(capacity, @as(usize, c.swa_window) + @max(chunk_rows, if (max_slots > 1) @as(usize, 128) else @as(usize, 1024)));
            const one = max_slots * ring * kvl * hd * 2;
            list[i] = .{
                .k = try device.buffer(one, opt),
                .v = try device.buffer(one, opt),
                .ring = @intCast(ring),
            };
            total += 2 * one;
            made += 1;
        }
        return .{ .gpa = gpa, .layers = list, .capacity = capacity, .max_slots = max_slots, .bytes = total };
    }

    pub fn deinit(ca: *Cache) void {
        for (ca.layers) |lk| {
            lk.k.deinit();
            lk.v.deinit();
        }
        ca.gpa.free(ca.layers);
    }

    pub fn appendBuffers(ca: *const Cache, gpa: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer)) !void {
        for (ca.layers) |lk| {
            try list.append(gpa, lk.k);
            try list.append(gpa, lk.v);
        }
    }
};

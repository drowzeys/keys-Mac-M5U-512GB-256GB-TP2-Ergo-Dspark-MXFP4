//! One initial inventory and a stable follow hook for every served GLM-5.3 cache and saved state.
const std = @import("std");
const mtl = @import("metal");
const Resident = mtl.resident.Resident;

/// Weights, routers and scratches in one residency set for the keepalive, inside the family's load limit (h.limit;
/// the 70%-of-RAM rule when unset): GLM-5.3's 391-397 GiB need GLM_AX_LOAD_LIMIT_GB past 70% of a 512 GB Mac.
pub fn hold(h: anytype) !void {
    // opt-in (GLM_AX_RESIDENCY=1): measured on a 512 GB M5 Ultra, holding the 391 GiB set did not change decode, and a
    // new prompt after an idle gap took 16.0 s against 8.4 s without it (4.9k tokens)
    // a tandem pair holds its set by default (its blocks idle between hops and would be unwired: GLM_AX_NO_RESIDENCY=1
    // still turns it off)
    // tensor parallel (two-Mac serving) holds none by default: its exchanges spin inside the encoder, so a forward is
    // one command buffer and nothing idles (measured at 32k: 1,018 tok/s of prefill without a set, 1,004 with one and an
    // encoder break an exchange); at a 1M context a held set made a 28-row prompt take 119 s (state.caches_resident)
    // 12-01: with every exchange spinning inside the encoder (no GLM_AX_TP_EVENT, no GLM_AX_TP_CHUNK_EVENT) tensor
    // parallel holds a set again: a forward is one command buffer, so the 1M stall is gone (1M config: 28 rows 0.3 s,
    // 934 tok/s at 8k after 30 s idle), and the first chunk after an idle gap is 7.4 s instead of 9.9-10.2 s (an 8k
    // prompt after 30 s idle: 1,053 tok/s against 830)
    const tp_spin = h.model.tp.on() and std.c.getenv("GLM_AX_TP_EVENT") == null and std.c.getenv("GLM_AX_TP_CHUNK_EVENT") == null;
    const asked = std.c.getenv("GLM_AX_RESIDENCY") != null or h.model.tandem != null or tp_spin;
    if (!asked or std.c.getenv("GLM_AX_NO_RESIDENCY") != null) {
        h.resident = null;
        h.warm = .{ .queue = h.model.tickQueue() };
        return;
    }
    var list: std.ArrayList(mtl.Buffer) = .empty;
    defer list.deinit(h.gpa);
    const m = h.model;
    for (m.checkpoint.shards.items) |sh| try list.append(h.gpa, sh.buffer);
    for (m.weights.layers) |l| if (l.ffn == .moe) try list.appendSlice(h.gpa, &.{ l.ffn.moe.router, l.ffn.moe.bias });
    try mtl.resident.fields.append(h.gpa, &list, &h.metal.scratch);
    try mtl.resident.fields.append(h.gpa, &list, &h.metal.prompt);
    h.resident = try Resident.holdUnder(h.gpa, h.io, m.device, m.queue, list.items, "glm_ax", h.limit);
    if (h.resident) |*r| h.metal.setResident(r.follow());
    h.warm = if (h.resident) |*r| r.target() else .{ .queue = m.tickQueue() };
}

pub fn drop(h: anytype) void {
    h.metal.setResident(null);
    if (h.resident) |*r| r.deinit();
    h.resident = null;
    h.warm = .{ .queue = h.model.tickQueue() };
}

/// The harnesses' residency set for one model (as the server builds it): its weights (shards, owned layers' routers),
/// `scratches` and `extra` buffers, on the model's queue; caches join through the result's follow(). Null with
/// GLM_AX_NO_RESIDENCY=1 (the A/B), or when the set does not fit.
pub fn holdModel(gpa: std.mem.Allocator, io: std.Io, m: anytype, scratches: anytype, extra: []const mtl.Buffer, name: []const u8) !?Resident {
    if (std.c.getenv("GLM_AX_NO_RESIDENCY") != null) return null;
    var list: std.ArrayList(mtl.Buffer) = .empty;
    defer list.deinit(gpa);
    for (m.checkpoint.shards.items) |sh| try list.append(gpa, sh.buffer);
    for (m.weights.layers, 0..) |l, i| if (m.weights.has(i) and l.ffn == .moe) try list.appendSlice(gpa, &.{ l.ffn.moe.router, l.ffn.moe.bias });
    inline for (scratches) |s| try mtl.resident.fields.append(gpa, &list, s);
    try list.appendSlice(gpa, extra);
    const limit: ?u64 = blk: {
        if (std.c.getenv("GLM_AX_LOAD_LIMIT_GB")) |v| {
            if (std.fmt.parseInt(u64, std.mem.span(v), 10)) |gb| break :blk gb * (1 << 30) else |_| {}
        }
        if (mtl.ResidencySet.totalRam()) |ram| {
            const guard: u64 = 42 * (1 << 30);
            if (ram > guard) break :blk ram - guard;
        }
        break :blk null;
    };
    return Resident.holdUnder(gpa, io, m.device, m.queue, list.items, name, limit);
}

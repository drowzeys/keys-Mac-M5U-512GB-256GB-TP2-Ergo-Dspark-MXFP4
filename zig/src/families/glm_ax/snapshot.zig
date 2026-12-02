//! A stream's prompt state kept for reuse: every layer's first `at` keys and the full layers' index keys.
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("config.zig");
const st = @import("state.zig");

/// One kept state: its bytes on the GPU (private) and the prompt tokens it holds.
pub const Snap = struct {
    buf: mtl.Buffer,
    at: u32,
    bytes: u64,
    freed: bool = false, // its storage given back early (a stream needed the room); its entry goes at the pass's report
    follow: ?mtl.ResidencySet.Follow = null,
    /// GLM_AX_SNAP_ASYNC=1: the save's copy, committed and not yet waited on (retained); settled before any use.
    pending: ?mtl.CommandBuffer = null,

    /// Wait for the save's copy, if it is still in flight.
    pub fn settle(self: *Snap) !void {
        const cb = self.pending orelse return;
        self.pending = null;
        defer cb.release();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("glm_ax prompt state copy: {s}", .{msg});
            return error.GpuFailed;
        }
    }

    pub fn free(self: *Snap) void {
        self.settle() catch {};
        if (!self.freed) {
            if (self.follow) |f| f.leave(f.ctx, self.buf);
            self.buf.deinit();
        }
        self.freed = true;
    }
};

fn stack(c: *const cfg.Config) usize {
    return c.layers + c.mtp;
}

/// Bytes a state after `at` prompt tokens takes.
pub fn bytes(c: *const cfg.Config, at: usize) u64 {
    var total: u64 = 0;
    for (0..stack(c)) |i| total += at * (st.keyBytes() + if (c.full.isSet(i)) @as(u64, st.indexBytes()) else 0);
    return total;
}

/// Copy `cache`'s state at its length into a new snapshot.
pub fn save(device: mtl.Device, queue: mtl.Queue, c: *const cfg.Config, cache: *const st.Cache) !Snap {
    const n = bytes(c, cache.len);
    const buf = try device.buffer(@intCast(@max(n, 16)), mtl.ResourceOptions.private);
    errdefer buf.deinit();
    // GLM_AX_SNAP_ASYNC=1: the copy is committed on the forward's queue and left in flight (the next forward, on the
    // same queue, runs after it; the rows it copies are below the cache's length, which later steps only append past)
    const pending = try copy(queue, c, cache, buf, true, asyncOn());
    if (cache.follow) |f| f.join(f.ctx, buf);
    return .{ .buf = buf, .at = @intCast(cache.len), .bytes = n, .follow = cache.follow, .pending = pending };
}

/// Make `cache` (empty, any capacity past the state) hold `snap`'s state.
pub fn restore(queue: mtl.Queue, c: *const cfg.Config, snap: *Snap, cache: *st.Cache) !void {
    if (snap.freed or snap.at >= cache.capacity) return error.GlmSnapshotGone;
    try snap.settle();
    cache.len = snap.at;
    errdefer cache.len = 0;
    _ = try copy(queue, c, cache, snap.buf, false, false);
}

fn asyncOn() bool {
    const v = std.c.getenv("GLM_AX_SNAP_ASYNC") orelse return false;
    return v[0] == '1';
}

/// The pieces between the cache and a snapshot buffer, one blit pass: waited on, or (`leave`) committed and returned
/// retained for the caller to wait on.
fn copy(queue: mtl.Queue, c: *const cfg.Config, cache: *const st.Cache, buf: mtl.Buffer, out: bool, leave: bool) !?mtl.CommandBuffer {
    if (cache.len == 0) return null;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.blit();
    var at: usize = 0;
    for (0..stack(c)) |i| {
        const kn = cache.len * st.keyBytes();
        if (out) e.copy(cache.kv, cache.keys(i), buf, at, kn) else e.copy(buf, at, cache.kv, cache.keys(i), kn);
        at += kn;
        if (!c.full.isSet(i)) continue;
        const in = cache.len * st.indexBytes();
        if (out) e.copy(cache.index, cache.indexKeys(i), buf, at, in) else e.copy(buf, at, cache.index, cache.indexKeys(i), in);
        at += in;
    }
    e.end();
    if (leave) {
        const kept = cb.retain();
        cb.commit();
        return kept;
    }
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("glm_ax prompt state copy: {s}", .{msg});
        return error.GpuFailed;
    }
    return null;
}

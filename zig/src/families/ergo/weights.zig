//! Direct sliced safetensors loader for Amazon Ergo MXFP4:
//! - Reads ONLY this rank's uneven slices ([e0..e1) experts, [kv0..kv1) GQA heads, shared expert only on shared_rank,
//!   embed/lm_head only on rank 0) directly into untracked Metal buffers.
//! - Supports BOTH local pread AND 4xTB5 remote shard_srv (ERGO_REMOTE_SHARDS / GLM_AX_REMOTE_SHARDS) with 0 SSD on Mac B!
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
const st = @import("../../core/safetensors.zig");
const file_cache = @import("../../core/checkpoint_file_cache.zig");
const cfg = @import("config.zig");

const opt_shared = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

pub const DenseMlp = struct {
    up: mtl.Buffer,   // bf16 [d_local, hidden]
    down: mtl.Buffer, // bf16 [hidden, d_local]
};

pub const SharedExpert = struct {
    up: mtl.Buffer,    // bf16 OR packed q8 (w @ 0, f16 s @ up_s_off)
    up_s_off: usize = 0,
    down: mtl.Buffer,  // bf16 OR packed q8 (w @ 0, f16 s @ down_s_off)
    down_s_off: usize = 0,
    norm: mtl.Buffer,  // f32 [hidden]
};

pub const Moe = struct {
    router: mtl.Buffer,       // bf16 [experts, hidden] (transposed from [hidden, experts])
    router_bias: mtl.Buffer,  // f32 [experts]
    up_p: mtl.Buffer,         // u8 [e_local, moe_inter, hidden/2]
    up_s: mtl.Buffer,         // u8 [e_local, moe_inter, hidden/32]
    down_p: mtl.Buffer,       // u8 [e_local, hidden, moe_inter/2]
    down_s: mtl.Buffer,       // u8 [e_local, hidden, moe_inter/32]
    exp_norm: mtl.Buffer,     // f32 [e_local, hidden]
    shared: ?SharedExpert,
};

pub const Ffn = union(enum) {
    dense: DenseMlp,
    moe: Moe,
};

pub const Layer = struct {
    attn_norm: mtl.Buffer,      // f32 [hidden]
    post_attn_norm: mtl.Buffer, // f32 [hidden]
    attn_gates: mtl.Buffer,     // f32 [2 * hidden] (precomputed branch_gate, residual_gate)
    ffn_norm: mtl.Buffer,       // f32 [hidden]
    post_ffn_norm: mtl.Buffer,  // f32 [hidden]
    ffn_gates: mtl.Buffer,      // f32 [2 * hidden]
    q_norm: mtl.Buffer,         // f32 [head_dim]
    k_norm: mtl.Buffer,         // f32 [head_dim]
    wqkv: mtl.Buffer,           // bf16 OR packed q8
    wqkv_s_off: usize = 0,
    wo: mtl.Buffer,             // bf16 OR packed q8
    wo_s_off: usize = 0,
    ffn: Ffn,
};

pub const Weights = struct {
    gpa: std.mem.Allocator,
    embed: ?mtl.Buffer = null, // f32 [vocab, hidden] (rank 0 only)
    norm: mtl.Buffer,          // f32 [hidden]
    head: ?mtl.Buffer = null,  // bf16 [vocab, hidden] (rank 0 only)
    head_q8_w: ?mtl.Buffer = null,
    head_q8_s: ?mtl.Buffer = null,
    head_v0: u32 = 0,
    head_v1: u32 = 0,
    layers: []Layer,
    resident_bytes: usize = 0,

    pub fn deinit(w: *Weights) void {
        if (w.embed) |b| b.deinit();
        w.norm.deinit();
        if (w.head) |b| b.deinit();
        if (w.head_q8_w) |b| b.deinit();
        if (w.head_q8_s) |b| b.deinit();
        for (w.layers) |l| {
            inline for (.{ l.attn_norm, l.post_attn_norm, l.attn_gates, l.ffn_norm, l.post_ffn_norm, l.ffn_gates, l.q_norm, l.k_norm, l.wqkv, l.wo }) |b| b.deinit();
            switch (l.ffn) {
                .dense => |d| {
                    d.up.deinit();
                    d.down.deinit();
                },
                .moe => |m| {
                    inline for (.{ m.router, m.router_bias, m.up_p, m.up_s, m.down_p, m.down_s, m.exp_norm }) |b| b.deinit();
                    if (m.shared) |sh| {
                        sh.up.deinit();
                        sh.down.deinit();
                        sh.norm.deinit();
                    }
                },
            }
        }
        w.gpa.free(w.layers);
    }

    pub fn appendBuffers(w: *const Weights, gpa: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer)) !void {
        if (w.embed) |b| try list.append(gpa, b);
        try list.append(gpa, w.norm);
        if (w.head) |b| try list.append(gpa, b);
        if (w.head_q8_w) |b| try list.append(gpa, b);
        if (w.head_q8_s) |b| try list.append(gpa, b);
        for (w.layers) |l| {
            inline for (.{ l.attn_norm, l.post_attn_norm, l.attn_gates, l.ffn_norm, l.post_ffn_norm, l.ffn_gates, l.q_norm, l.k_norm, l.wqkv, l.wo }) |b| try list.append(gpa, b);
            switch (l.ffn) {
                .dense => |d| {
                    try list.append(gpa, d.up);
                    try list.append(gpa, d.down);
                },
                .moe => |m| {
                    inline for (.{ m.router, m.router_bias, m.up_p, m.up_s, m.down_p, m.down_s, m.exp_norm }) |b| try list.append(gpa, b);
                    if (m.shared) |sh| {
                        try list.append(gpa, sh.up);
                        try list.append(gpa, sh.down);
                        try list.append(gpa, sh.norm);
                    }
                },
            }
        }
    }
};

// --- Minimal local + 4xTB5 remote shard reader (talks shard_srv protocol) ---
const RemotePool = struct {
    const MAX_LINKS = 8;
    const POOL_SZ = 8;
    const Link = struct { src: [64]u8 = @splat(0), dst: [64]u8 = @splat(0), has_src: bool = false, port: u16 = 0 };
    const Slot = struct { mu: std.atomic.Mutex = .unlocked, sock: c_int = -1, link: usize = 0 };

    links: [MAX_LINKS]Link = undefined,
    nlinks: usize = 0,
    slots: [POOL_SZ]Slot = @splat(.{}),
    rr: std.atomic.Value(usize) = .init(0),

    fn parse(spec: []const u8) ?RemotePool {
        var rp = RemotePool{};
        var it = std.mem.tokenizeScalar(u8, spec, ',');
        while (it.next()) |item| {
            if (rp.nlinks >= MAX_LINKS) break;
            var lk = Link{};
            var rest = item;
            if (std.mem.indexOfScalar(u8, rest, '@')) |at| {
                const s = rest[0..at];
                if (s.len >= lk.src.len) continue;
                @memcpy(lk.src[0..s.len], s);
                lk.has_src = true;
                rest = rest[at + 1 ..];
            }
            const colon = std.mem.lastIndexOfScalar(u8, rest, ':') orelse continue;
            const d = rest[0..colon];
            if (d.len >= lk.dst.len) continue;
            @memcpy(lk.dst[0..d.len], d);
            lk.port = std.fmt.parseInt(u16, rest[colon + 1 ..], 10) catch continue;
            rp.links[rp.nlinks] = lk;
            rp.nlinks += 1;
        }
        if (rp.nlinks == 0) return null;
        for (&rp.slots, 0..) |*sl, i| sl.link = i % rp.nlinks;
        return rp;
    }

    fn connectOne(lk: *const Link) !c_int {
        const c = std.c;
        const fd = c.socket(c.AF.INET, c.SOCK.STREAM, 0);
        if (fd < 0) return error.RemoteConnectFailed;
        errdefer _ = c.close(fd);
        var one: c_int = 1;
        _ = c.setsockopt(fd, c.IPPROTO.TCP, 1, &one, @sizeOf(c_int)); // TCP_NODELAY
        var rcvbuf: c_int = 4 * 1024 * 1024;
        _ = c.setsockopt(fd, c.SOL.SOCKET, c.SO.RCVBUF, &rcvbuf, @sizeOf(c_int));
        if (lk.has_src) {
            var sa: c.sockaddr.in = std.mem.zeroes(c.sockaddr.in);
            sa.family = c.AF.INET;
            sa.port = 0;
            if (inet_pton(c.AF.INET, @ptrCast(&lk.src), &sa.addr) != 1) return error.RemoteBadAddr;
            if (c.bind(fd, @ptrCast(&sa), @sizeOf(c.sockaddr.in)) < 0) return error.RemoteBindFailed;
        }
        var da: c.sockaddr.in = std.mem.zeroes(c.sockaddr.in);
        da.family = c.AF.INET;
        da.port = std.mem.nativeToBig(u16, lk.port);
        if (inet_pton(c.AF.INET, @ptrCast(&lk.dst), &da.addr) != 1) return error.RemoteBadAddr;
        if (c.connect(fd, @ptrCast(&da), @sizeOf(c.sockaddr.in)) < 0) return error.RemoteConnectFailed;
        return fd;
    }

    fn sendAll(fd: c_int, buf: []const u8) !void {
        var off: usize = 0;
        while (off < buf.len) {
            const r = std.c.send(fd, buf.ptr + off, buf.len - off, 0);
            if (r <= 0) return error.RemoteIo;
            off += @intCast(r);
        }
    }

    fn recvAll(fd: c_int, buf: []u8) !void {
        var off: usize = 0;
        while (off < buf.len) {
            const r = std.c.recv(fd, buf.ptr + off, buf.len - off, 0);
            if (r <= 0) return error.RemoteIo;
            off += @intCast(r);
        }
    }

    fn acquire(rp: *RemotePool) !*Slot {
        const idx = rp.rr.fetchAdd(1, .monotonic) % POOL_SZ;
        const sl = &rp.slots[idx];
        while (!sl.mu.tryLock()) std.atomic.spinLoopHint();
        if (sl.sock < 0) {
            sl.sock = connectOne(&rp.links[sl.link]) catch |err| {
                sl.mu.unlock();
                return err;
            };
        }
        return sl;
    }

    fn openRemote(rp: *RemotePool, basename: []const u8) !struct { id: u32, size: u64 } {
        const sl = try rp.acquire();
        defer sl.mu.unlock();
        var hdr: [3]u8 = undefined;
        hdr[0] = 1;
        std.mem.writeInt(u16, hdr[1..3], @intCast(basename.len), .little);
        try sendAll(sl.sock, &hdr);
        try sendAll(sl.sock, basename);
        var rep: [12]u8 = undefined;
        try recvAll(sl.sock, &rep);
        const id = std.mem.readInt(u32, rep[0..4], .little);
        const sz = std.mem.readInt(u64, rep[4..12], .little);
        if (id == 0xFFFFFFFF) return error.RemoteFileNotFound;
        return .{ .id = id, .size = sz };
    }

    fn readRemote(rp: *RemotePool, id: u32, off: u64, dst: []u8) !void {
        const sl = try rp.acquire();
        defer sl.mu.unlock();
        var req: [21]u8 = undefined;
        req[0] = 2;
        std.mem.writeInt(u32, req[1..5], id, .little);
        std.mem.writeInt(u64, req[5..13], off, .little);
        std.mem.writeInt(u64, req[13..21], @intCast(dst.len), .little);
        sendAll(sl.sock, &req) catch |err| {
            _ = std.c.close(sl.sock);
            sl.sock = -1;
            return err;
        };
        recvAll(sl.sock, dst) catch |err| {
            _ = std.c.close(sl.sock);
            sl.sock = -1;
            return err;
        };
    }

    fn deinit(rp: *RemotePool) void {
        for (&rp.slots) |*sl| {
            if (sl.sock >= 0) {
                _ = std.c.close(sl.sock);
                sl.sock = -1;
            }
        }
    }
};

extern "c" fn inet_pton(af: c_int, src: [*:0]const u8, dst: *anyopaque) c_int;

const ShardHandle = struct {
    local_fd: c_int = -1,
    remote_id: u32 = 0,
    remote: ?*RemotePool = null,
    file_size: u64 = 0,
    data_start: u64 = 0,
    entries: st.Header = undefined,
    arena: std.heap.ArenaAllocator = undefined,

    fn open(gpa: std.mem.Allocator, dir: []const u8, basename: []const u8, remote: ?*RemotePool) !ShardHandle {
        var sh = ShardHandle{ .remote = remote, .arena = std.heap.ArenaAllocator.init(gpa) };
        errdefer sh.deinit();
        if (remote) |rp| {
            const info = try rp.openRemote(basename);
            sh.remote_id = info.id;
            sh.file_size = info.size;
        } else {
            const full = try std.fs.path.joinZ(gpa, &.{ dir, basename });
            defer gpa.free(full);
            const fd = std.c.open(full.ptr, .{ .ACCMODE = .RDONLY });
            if (fd < 0) return error.FileNotFound;
            _ = std.c.fcntl(fd, std.c.F.NOCACHE, @as(c_int, 1));
            sh.local_fd = fd;
            var stat_buf: std.c.Stat = undefined;
            if (std.c.fstat(fd, &stat_buf) < 0) return error.FstatFailed;
            sh.file_size = @intCast(stat_buf.size);
        }
        var head: [8]u8 = undefined;
        try sh.readExact(0, &head);
        const hlen = try st.headerSize(std.mem.readInt(u64, &head, .little), @intCast(sh.file_size));
        const hbuf = try sh.arena.allocator().alloc(u8, hlen);
        try sh.readExact(8, hbuf);
        sh.data_start = 8 + hlen;
        sh.entries = try st.parseHeaderPrefixes(sh.arena.allocator(), hbuf, @intCast(sh.file_size - sh.data_start), &.{});
        return sh;
    }

    fn deinit(sh: *ShardHandle) void {
        if (sh.local_fd >= 0) {
            file_cache.release(sh.local_fd);
            _ = std.c.close(sh.local_fd);
        }
        sh.arena.deinit();
    }

    fn readExact(sh: *const ShardHandle, off: u64, dst: []u8) !void {
        if (dst.len == 0) return;
        if (sh.remote) |rp| {
            // Split large reads (>8 MiB) across pool connections in parallel if needed, else single read
            return rp.readRemote(sh.remote_id, off, dst);
        }
        var done: usize = 0;
        while (done < dst.len) {
            // an unaligned file offset sends a no-cache read through the file cache: read up to the next page first
            const mis: usize = @intCast((off + done) & 16383);
            const want = if (mis != 0) @min(dst.len - done, 16384 - mis) else @min(dst.len - done, 16 * 1024 * 1024);
            const r = std.c.pread(sh.local_fd, dst.ptr + done, want, @intCast(off + done));
            if (r <= 0) return error.ShortRead;
            done += @intCast(r);
        }
    }

    fn readParallel(sh: *const ShardHandle, off: u64, dst: []u8) !void {
        if (dst.len < 16 * 1024 * 1024) return sh.readExact(off, dst);
        const nthreads: usize = 4;
        const chunk = (dst.len + nthreads - 1) / nthreads;
        var threads: [nthreads]?std.Thread = @splat(null);
        var errs: [nthreads]?anyerror = @splat(null);
        const Worker = struct {
            fn run(s: *const ShardHandle, o: u64, d: []u8, e: *?anyerror) void {
                s.readExact(o, d) catch |err| {
                    e.* = err;
                };
            }
        };
        for (0..nthreads) |i| {
            const b0 = i * chunk;
            if (b0 >= dst.len) break;
            const b1 = @min(b0 + chunk, dst.len);
            threads[i] = try std.Thread.spawn(.{}, Worker.run, .{ sh, off + b0, dst[b0..b1], &errs[i] });
        }
        for (threads, 0..) |mt, i| {
            if (mt) |th| th.join();
            if (errs[i]) |e| return e;
        }
    }

    fn entry(sh: *const ShardHandle, name: []const u8) !st.Entry {
        return sh.entries.get(name) orelse {
            std.log.err("ergo weights: missing tensor {s}", .{name});
            return error.MissingTensor;
        };
    }

    fn loadFull(sh: *const ShardHandle, device: mtl.Device, name: []const u8, total_bytes: *usize) !mtl.Buffer {
        const e = try sh.entry(name);
        const n = e.end - e.begin;
        const buf = try device.buffer(@max(n, 16), opt_shared);
        errdefer buf.deinit();
        try sh.readParallel(sh.data_start + e.begin, buf.contents()[0..n]);
        total_bytes.* += n;
        return buf;
    }

    fn loadSlice(sh: *const ShardHandle, device: mtl.Device, name: []const u8, byte_off: usize, byte_len: usize, total_bytes: *usize) !mtl.Buffer {
        const e = try sh.entry(name);
        if (byte_off + byte_len > e.end - e.begin) return error.SliceOutOfBounds;
        const buf = try device.buffer(@max(byte_len, 16), opt_shared);
        errdefer buf.deinit();
        try sh.readParallel(sh.data_start + e.begin + byte_off, buf.contents()[0..byte_len]);
        total_bytes.* += byte_len;
        return buf;
    }
};

fn buildResidualGates(gpa: std.mem.Allocator, device: mtl.Device, sh: *const ShardHandle, name: []const u8, hidden: usize, total_bytes: *usize) !mtl.Buffer {
    const e = try sh.entry(name);
    const nbytes = hidden * 4;
    if (e.end - e.begin != nbytes) return error.BadGateShape;
    const raw = try gpa.alloc(f32, hidden);
    defer gpa.free(raw);
    try sh.readExact(sh.data_start + e.begin, std.mem.sliceAsBytes(raw));
    const buf = try device.buffer(2 * nbytes, opt_shared);
    const dst = buf.slice(f32, 2 * hidden);
    for (0..hidden) |i| {
        const w: f64 = @floatCast(raw[i]);
        const bg: f64 = 1.0 / (1.0 + @exp(-w));
        // Numerically stable softplus(w) = max(w, 0) + log1p(exp(-|w|))
        const sp: f64 = @max(w, 0.0) + std.math.log1p(@exp(-@abs(w)));
        const rg: f64 = @sqrt(1.0 + bg) * @exp(-0.5 * sp);
        dst[i] = @floatCast(bg);
        dst[hidden + i] = @floatCast(rg);
    }
    total_bytes.* += 2 * nbytes;
    return buf;
}

fn loadTransposedBf16(gpa: std.mem.Allocator, device: mtl.Device, sh: *const ShardHandle, name: []const u8, k_in: usize, n_out: usize, total_bytes: *usize) !mtl.Buffer {
    const e = try sh.entry(name);
    const nbytes = k_in * n_out * 2;
    if (e.end - e.begin != nbytes) return error.BadSharedShape;
    const buf = try device.buffer(nbytes, opt_shared);
    errdefer buf.deinit();
    if (k_in == n_out) {
        // Fast zero-extra-RAM in-place transpose for square [8192, 8192]
        try sh.readParallel(sh.data_start + e.begin, buf.contents()[0..nbytes]);
        const d = buf.slice(u16, k_in * n_out);
        const Ctx = struct {
            d: []u16,
            n: usize,
            tid: usize,
            nt: usize,
            fn run(ctx: *@This()) void {
                const B: usize = 32;
                const n = ctx.n;
                var br: usize = 0;
                var bi: usize = 0;
                while (br < n) : ({ br += B; bi += 1; }) {
                    if (bi % ctx.nt == ctx.tid) {
                        const r_end = @min(br + B, n);
                        for (br..r_end) |r| {
                            for (r + 1..r_end) |c| {
                                const tmp = ctx.d[r * n + c];
                                ctx.d[r * n + c] = ctx.d[c * n + r];
                                ctx.d[c * n + r] = tmp;
                            }
                        }
                        var bc: usize = br + B;
                        while (bc < n) : (bc += B) {
                            const c_end = @min(bc + B, n);
                            for (br..r_end) |r| {
                                for (bc..c_end) |c| {
                                    const tmp = ctx.d[r * n + c];
                                    ctx.d[r * n + c] = ctx.d[c * n + r];
                                    ctx.d[c * n + r] = tmp;
                                }
                            }
                        }
                    }
                }
            }
        };
        const NT: usize = 8;
        var ctxs: [NT]Ctx = undefined;
        var threads: [NT]std.Thread = undefined;
        var spawned: usize = 0;
        for (0..NT) |ti| {
            ctxs[ti] = .{ .d = d, .n = n_out, .tid = ti, .nt = NT };
            threads[ti] = std.Thread.spawn(.{}, Ctx.run, .{&ctxs[ti]}) catch {
                Ctx.run(&ctxs[ti]);
                continue;
            };
            spawned += 1;
        }
        for (0..spawned) |ti| threads[ti].join();
    } else {
        const raw = try gpa.alloc(u16, k_in * n_out);
        defer gpa.free(raw);
        try sh.readParallel(sh.data_start + e.begin, std.mem.sliceAsBytes(raw));
        const d = buf.slice(u16, n_out * k_in);
        for (0..k_in) |k| {
            for (0..n_out) |n| d[n * k_in + k] = raw[k * n_out + n];
        }
    }
    total_bytes.* += nbytes;
    return buf;
}

fn loadTransposedRouter(gpa: std.mem.Allocator, device: mtl.Device, sh: *const ShardHandle, name: []const u8, hidden: usize, experts: usize, total_bytes: *usize) !mtl.Buffer {
    const e = try sh.entry(name);
    const nbytes = hidden * experts * 2;
    if (e.end - e.begin != nbytes) return error.BadRouterShape;
    const raw = try gpa.alloc(u16, hidden * experts);
    defer gpa.free(raw);
    try sh.readExact(sh.data_start + e.begin, std.mem.sliceAsBytes(raw));
    const buf = try device.buffer(nbytes, opt_shared);
    const dst = buf.slice(u16, experts * hidden);
    // gate_kernel in checkpoint is [hidden, experts] -> transpose to [experts, hidden]
    if (e.shape[0] == hidden and e.shape[1] == experts) {
        for (0..hidden) |k| {
            for (0..experts) |n| dst[n * hidden + k] = raw[k * experts + n];
        }
    } else {
        @memcpy(dst, raw);
    }
    total_bytes.* += nbytes;
    return buf;
}

fn loadColSlicedBf16(gpa: std.mem.Allocator, device: mtl.Device, sh: *const ShardHandle, name: []const u8, out_rows: usize, full_k: usize, k0: usize, k1: usize, total_bytes: *usize) !mtl.Buffer {
    const e = try sh.entry(name);
    const lk = k1 - k0;
    const dst_bytes = out_rows * lk * 2;
    const buf = try device.buffer(dst_bytes, opt_shared);
    errdefer buf.deinit();
    if (k0 == 0 and k1 == full_k) {
        try sh.readParallel(sh.data_start + e.begin, buf.contents()[0..dst_bytes]);
    } else {
        // Stream in 64-row blocks to keep temp RAM tiny (~4 MiB)
        const blk_rows: usize = 64;
        const tmp = try gpa.alloc(u16, blk_rows * full_k);
        defer gpa.free(tmp);
        const dst = buf.slice(u16, out_rows * lk);
        var r: usize = 0;
        while (r < out_rows) {
            const rn = @min(blk_rows, out_rows - r);
            try sh.readExact(sh.data_start + e.begin + r * full_k * 2, std.mem.sliceAsBytes(tmp[0 .. rn * full_k]));
            for (0..rn) |j| {
                @memcpy(dst[(r + j) * lk ..][0..lk], tmp[j * full_k + k0 ..][0..lk]);
            }
            r += rn;
        }
    }
    total_bytes.* += dst_bytes;
    return buf;
}

fn loadWqkvSliced(device: mtl.Device, sh: *const ShardHandle, name: []const u8, c: *const cfg.Config, tp: cfg.Tp, total_bytes: *usize) !mtl.Buffer {
    const e = try sh.entry(name);
    const h: usize = c.hidden;
    const hd: usize = c.head_dim;
    const ql: usize = tp.localQ();
    const kvl: usize = tp.localKv();
    const q_rows = ql * hd;
    const kv_rows = kvl * hd;
    const total_rows = q_rows + 2 * kv_rows;
    const dst_bytes = total_rows * h * 2;
    const buf = try device.buffer(dst_bytes, opt_shared);
    errdefer buf.deinit();
    const out = buf.contents();
    const base = sh.data_start + e.begin;
    // Q rows: [q0*hd .. q1*hd)
    const q_src = @as(usize, tp.q0) * hd * h * 2;
    const q_len = q_rows * h * 2;
    try sh.readParallel(base + q_src, out[0..q_len]);
    // K rows: [heads*hd + kv0*hd .. + kv_rows)
    const k_base = @as(usize, c.heads) * hd;
    const k_src = (k_base + @as(usize, tp.kv0) * hd) * h * 2;
    const kv_len = kv_rows * h * 2;
    try sh.readParallel(base + k_src, out[q_len .. q_len + kv_len]);
    // V rows: [(heads + kv_heads)*hd + kv0*hd .. + kv_rows)
    const v_base = @as(usize, c.heads + c.kv_heads) * hd;
    const v_src = (v_base + @as(usize, tp.kv0) * hd) * h * 2;
    try sh.readParallel(base + v_src, out[q_len + kv_len .. q_len + 2 * kv_len]);
    total_bytes.* += dst_bytes;
    return buf;
}


fn q8HeadWorker(src: [*]const u16, dst_w: [*]i8, dst_s: [*]f16, n0: usize, n1: usize, k: usize) void {
    const groups = k >> 5;
    for (n0..n1) |r| {
        const sr = src + r * k;
        const wr = dst_w + r * k;
        const srow = dst_s + r * groups;
        for (0..groups) |g| {
            const sg = sr + g * 32;
            var amax: f32 = 0.0;
            var vals: [32]f32 = undefined;
            for (0..32) |i| {
                const v: f32 = @bitCast(@as(u32, sg[i]) << 16);
                vals[i] = v;
                const av = @abs(v);
                if (av > amax) amax = av;
            }
            const sc: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
            const inv: f32 = if (sc > 0.0) 1.0 / sc else 0.0;
            srow[g] = @floatCast(sc);
            const wg = wr + g * 32;
            for (0..32) |i| wg[i] = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round(vals[i] * inv))), -127, 127));
        }
    }
}

fn loadHeadQ8Slice(gpa: std.mem.Allocator, device: mtl.Device, sh: *const ShardHandle, v0: usize, v1: usize, k: usize, total_bytes: *usize) !struct { w: mtl.Buffer, s: mtl.Buffer } {
    const n = v1 - v0;
    const e = try sh.entry("output.weight");
    const row_b = k * 2;
    const tmp = try gpa.alloc(u8, n * row_b);
    defer gpa.free(tmp);
    try sh.readParallel(sh.data_start + e.begin + v0 * row_b, tmp);
    const groups = k >> 5;
    const wb = try device.buffer(n * k, opt_shared);
    errdefer wb.deinit();
    const sb = try device.buffer(n * groups * 2, opt_shared);
    errdefer sb.deinit();
    const src_u16: [*]const u16 = @ptrCast(@alignCast(tmp.ptr));
    const dst_w: [*]i8 = @ptrCast(wb.contents());
    const dst_s: [*]f16 = @ptrCast(@alignCast(sb.contents()));
    const n_thr: usize = 8;
    var threads: [8]?std.Thread = @splat(null);
    const step = (n + n_thr - 1) / n_thr;
    for (0..n_thr) |ti| {
        const a0 = ti * step;
        const a1 = @min(n, a0 + step);
        if (a0 < a1) threads[ti] = try std.Thread.spawn(.{}, q8HeadWorker, .{ src_u16, dst_w, dst_s, a0, a1, k });
    }
    for (threads) |th| if (th) |t| t.join();
    total_bytes.* += n * k + n * groups * 2;
    return .{ .w = wb, .s = sb };
}


const PackedQ8 = struct { buf: mtl.Buffer, s_off: usize };
fn quantizeCpuPackedQ8(device: mtl.Device, src_u16: [*]const u16, n: usize, k: usize, transposed: bool, total_bytes: *usize) !PackedQ8 {
    const groups = k >> 5;
    const s_off = std.mem.alignForward(usize, n * k, 64);
    const total = s_off + n * groups * 2;
    const buf = try device.buffer(@max(total, 64), opt_shared);
    errdefer buf.deinit();
    const dst_w: [*]i8 = @ptrCast(buf.contents());
    const dst_s: [*]f16 = @ptrCast(@alignCast(buf.contents() + s_off));
    const Ctx = struct {
        src: [*]const u16,
        dw: [*]i8,
        ds: [*]f16,
        n0: usize,
        n1: usize,
        n_tot: usize,
        k: usize,
        tr: bool,
        fn run(ctx: *@This()) void {
            const g_cnt = ctx.k >> 5;
            for (ctx.n0..ctx.n1) |r| {
                const wr = ctx.dw + r * ctx.k;
                const srow = ctx.ds + r * g_cnt;
                for (0..g_cnt) |g| {
                    var amax: f32 = 0.0;
                    var vals: [32]f32 = undefined;
                    const base_k = g * 32;
                    if (!ctx.tr) {
                        const sg = ctx.src + r * ctx.k + base_k;
                        for (0..32) |j| {
                            const v: f32 = @bitCast(@as(u32, sg[j]) << 16);
                            vals[j] = v;
                            const av = @abs(v);
                            if (av > amax) amax = av;
                        }
                    } else {
                        for (0..32) |j| {
                            const v: f32 = @bitCast(@as(u32, ctx.src[(base_k + j) * ctx.n_tot + r]) << 16);
                            vals[j] = v;
                            const av = @abs(v);
                            if (av > amax) amax = av;
                        }
                    }
                    const sc: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
                    const inv: f32 = if (sc > 0.0) 1.0 / sc else 0.0;
                    srow[g] = @floatCast(sc);
                    const wg = wr + base_k;
                    for (0..32) |j| {
                        wg[j] = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round(vals[j] * inv))), -127, 127));
                    }
                }
            }
        }
    };
    const nt: usize = @min(@as(usize, 8), @max(@as(usize, 1), n / 256));
    var ctxs: [8]Ctx = undefined;
    var ths: [8]?std.Thread = @splat(null);
    const step = (n + nt - 1) / nt;
    for (0..nt) |ti| {
        const a0 = ti * step;
        const a1 = @min(n, a0 + step);
        if (a0 < a1) {
            ctxs[ti] = .{ .src = src_u16, .dw = dst_w, .ds = dst_s, .n0 = a0, .n1 = a1, .n_tot = n, .k = k, .tr = transposed };
            ths[ti] = try std.Thread.spawn(.{}, Ctx.run, .{&ctxs[ti]});
        }
    }
    for (ths) |th| if (th) |t| t.join();
    total_bytes.* += total;
    return .{ .buf = buf, .s_off = s_off };
}

fn loadWqkvPackedQ8(device: mtl.Device, sh: *const ShardHandle, name: []const u8, c: *const cfg.Config, tp: cfg.Tp, cpu_tmp: []u8, total_bytes: *usize) !PackedQ8 {
    const e = try sh.entry(name);
    const h: usize = c.hidden;
    const hd: usize = c.head_dim;
    const q_rows = @as(usize, tp.localQ()) * hd;
    const kv_rows = @as(usize, tp.localKv()) * hd;
    const total_rows = q_rows + 2 * kv_rows;
    const base = sh.data_start + e.begin;
    const q_len = q_rows * h * 2;
    const kv_len = kv_rows * h * 2;
    try sh.readParallel(base + @as(usize, tp.q0) * hd * h * 2, cpu_tmp[0..q_len]);
    try sh.readParallel(base + (@as(usize, c.heads) * hd + @as(usize, tp.kv0) * hd) * h * 2, cpu_tmp[q_len .. q_len + kv_len]);
    try sh.readParallel(base + (@as(usize, c.heads + c.kv_heads) * hd + @as(usize, tp.kv0) * hd) * h * 2, cpu_tmp[q_len + kv_len .. q_len + 2 * kv_len]);
    const src_u16: [*]const u16 = @ptrCast(@alignCast(cpu_tmp.ptr));
    return try quantizeCpuPackedQ8(device, src_u16, total_rows, h, false, total_bytes);
}

fn loadColSlicedPackedQ8(gpa: std.mem.Allocator, device: mtl.Device, sh: *const ShardHandle, name: []const u8, out_rows: usize, full_k: usize, k0: usize, k1: usize, cpu_tmp: []u8, total_bytes: *usize) !PackedQ8 {
    const e = try sh.entry(name);
    const lk = k1 - k0;
    const dst_u16: [*]u16 = @ptrCast(@alignCast(cpu_tmp.ptr));
    if (k0 == 0 and k1 == full_k) {
        try sh.readParallel(sh.data_start + e.begin, cpu_tmp[0 .. out_rows * lk * 2]);
    } else {
        const blk_rows: usize = 64;
        const blk = try gpa.alloc(u16, blk_rows * full_k);
        defer gpa.free(blk);
        var r: usize = 0;
        while (r < out_rows) {
            const rn = @min(blk_rows, out_rows - r);
            try sh.readExact(sh.data_start + e.begin + r * full_k * 2, std.mem.sliceAsBytes(blk[0 .. rn * full_k]));
            for (0..rn) |j| @memcpy(dst_u16[(r + j) * lk ..][0..lk], blk[j * full_k + k0 ..][0..lk]);
            r += rn;
        }
    }
    return try quantizeCpuPackedQ8(device, dst_u16, out_rows, lk, false, total_bytes);
}

fn loadTransposedPackedQ8(device: mtl.Device, sh: *const ShardHandle, name: []const u8, k_in: usize, n_out: usize, cpu_tmp: []u8, total_bytes: *usize) !PackedQ8 {
    const e = try sh.entry(name);
    const nbytes = k_in * n_out * 2;
    if (e.end - e.begin != nbytes) return error.BadSharedShape;
    try sh.readParallel(sh.data_start + e.begin, cpu_tmp[0..nbytes]);
    const src_u16: [*]const u16 = @ptrCast(@alignCast(cpu_tmp.ptr));
    return try quantizeCpuPackedQ8(device, src_u16, n_out, k_in, true, total_bytes);
}

pub fn load(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, dir: []const u8, c: *const cfg.Config, tp: cfg.Tp, max_layers: ?u32) !Weights {
    _ = io;
    const n_layers: usize = @min(@as(usize, max_layers orelse c.layers), @as(usize, c.layers));
    const remote_spec = platform.c.getenv("ERGO_REMOTE_SHARDS") orelse platform.c.getenv("GLM_AX_REMOTE_SHARDS");
    var remote_pool: ?RemotePool = if (remote_spec) |s| RemotePool.parse(std.mem.span(s)) else null;
    defer if (remote_pool) |*rp| rp.deinit();
    const rp_ptr: ?*RemotePool = if (remote_pool) |*rp| rp else null;
    if (rp_ptr != null) std.log.info("ergo weights: remote shards enabled across {d} TB5 link(s)", .{remote_pool.?.nlinks});

    var total_bytes: usize = 0;

    // Shard 1: embed, norm, head
    var sh1 = try ShardHandle.open(gpa, dir, "model-00001-of-00065.safetensors", rp_ptr);
    defer sh1.deinit();
    const embed = if (tp.has_embed) try sh1.loadFull(device, "tok_embeddings.weight", &total_bytes) else null;
    errdefer if (embed) |b| b.deinit();
    const norm = try sh1.loadFull(device, "norm.weight", &total_bytes);
    errdefer norm.deinit();
    const want_head = (n_layers == c.layers or platform.c.getenv("ERGO_LOAD_HEAD") != null);
    const use_tp_head_q8 = want_head and tp.on() and platform.c.getenv("ERGO_NO_TP_HEAD") == null;
    var head: ?mtl.Buffer = null;
    var head_q8_w: ?mtl.Buffer = null;
    var head_q8_s: ?mtl.Buffer = null;
    var head_v0: u32 = 0;
    var head_v1: u32 = 0;
    if (use_tp_head_q8) {
        const half_v: u32 = c.vocab / 2;
        head_v0 = if (tp.rank == 0) 0 else half_v;
        head_v1 = if (tp.rank == 0) half_v else c.vocab;
        const hq = try loadHeadQ8Slice(gpa, device, &sh1, head_v0, head_v1, c.hidden, &total_bytes);
        head_q8_w = hq.w;
        head_q8_s = hq.s;
        // ERGO_HEAD_CHECK: the stored head too, to compare the halves' logits against
        if (tp.has_head and platform.c.getenv("ERGO_HEAD_CHECK") != null) head = try sh1.loadFull(device, "output.weight", &total_bytes);
    } else if (tp.has_head and want_head) {
        head = try sh1.loadFull(device, "output.weight", &total_bytes);
    }
    errdefer if (head) |b| b.deinit();
    errdefer if (head_q8_w) |b| b.deinit();
    errdefer if (head_q8_s) |b| b.deinit();

    const layers = try gpa.alloc(Layer, n_layers);
    var loaded: usize = 0;
    errdefer {
        var tmp = Weights{ .gpa = gpa, .embed = embed, .norm = norm, .head = head, .layers = layers[0..loaded] };
        tmp.deinit();
        gpa.free(layers);
    }

    var nb: [128]u8 = undefined;
    var sb: [64]u8 = undefined;
    const h: usize = c.hidden;
    const hd: usize = c.head_dim;
    const el: usize = tp.localExperts();
    const e0: usize = tp.e0;

    const use_q8_attn = (platform.c.getenv("ERGO_NO_Q8_DENSE") == null) and (platform.c.getenv("ERGO_NO_Q8_ATTN") == null);
    const use_q8_shared = (platform.c.getenv("ERGO_NO_Q8_DENSE") == null) and (platform.c.getenv("ERGO_NO_Q8_SHARED") == null);
    const cpu_q8_tmp: []u8 = if (use_q8_attn or use_q8_shared) try gpa.alloc(u8, @max(@as(usize, c.shared_inter), (@as(usize, tp.localQ()) + 2 * @as(usize, tp.localKv())) * hd) * h * 2) else &.{};
    defer if (cpu_q8_tmp.len > 0) gpa.free(cpu_q8_tmp);
    for (0..n_layers) |i| {
        const sname = try std.fmt.bufPrint(&sb, "model-{d:0>5}-of-00065.safetensors", .{i + 2});
        var sh = try ShardHandle.open(gpa, dir, sname, rp_ptr);
        defer sh.deinit();

        const k_an = try std.fmt.bufPrint(&nb, "layers.{d}.attention_norm.weight", .{i});
        const attn_norm = try sh.loadFull(device, k_an, &total_bytes);
        const k_pan = try std.fmt.bufPrint(&nb, "layers.{d}.post_attention_norm.weight", .{i});
        const post_attn_norm = try sh.loadFull(device, k_pan, &total_bytes);
        const k_pag = try std.fmt.bufPrint(&nb, "layers.{d}.post_attention_residual.scale", .{i});
        const attn_gates = try buildResidualGates(gpa, device, &sh, k_pag, h, &total_bytes);
        const k_fn = try std.fmt.bufPrint(&nb, "layers.{d}.ffn_norm.weight", .{i});
        const ffn_norm = try sh.loadFull(device, k_fn, &total_bytes);
        const k_pfn = try std.fmt.bufPrint(&nb, "layers.{d}.post_ffn_norm.weight", .{i});
        const post_ffn_norm = try sh.loadFull(device, k_pfn, &total_bytes);
        const k_pfg = try std.fmt.bufPrint(&nb, "layers.{d}.post_ffn_residual.scale", .{i});
        const ffn_gates = try buildResidualGates(gpa, device, &sh, k_pfg, h, &total_bytes);
        const k_qn = try std.fmt.bufPrint(&nb, "layers.{d}.attention.q_norm.weight", .{i});
        const q_norm = try sh.loadFull(device, k_qn, &total_bytes);
        const k_kn = try std.fmt.bufPrint(&nb, "layers.{d}.attention.k_norm.weight", .{i});
        const k_norm = try sh.loadFull(device, k_kn, &total_bytes);

        const k_wqkv = try std.fmt.bufPrint(&nb, "layers.{d}.attention.wqkv.weight", .{i});
        var wqkv: mtl.Buffer = undefined;
        var wqkv_s_off: usize = 0;
        if (use_q8_attn) {
            const qm = try loadWqkvPackedQ8(device, &sh, k_wqkv, c, tp, cpu_q8_tmp, &total_bytes);
            wqkv = qm.buf;
            wqkv_s_off = qm.s_off;
        } else {
            wqkv = try loadWqkvSliced(device, &sh, k_wqkv, c, tp, &total_bytes);
        }
        const k_wo = try std.fmt.bufPrint(&nb, "layers.{d}.attention.wo.weight", .{i});
        var wo: mtl.Buffer = undefined;
        var wo_s_off: usize = 0;
        if (use_q8_attn) {
            const qm = try loadColSlicedPackedQ8(gpa, device, &sh, k_wo, h, @as(usize, c.heads) * hd, @as(usize, tp.q0) * hd, @as(usize, tp.q1) * hd, cpu_q8_tmp, &total_bytes);
            wo = qm.buf;
            wo_s_off = qm.s_off;
        } else {
            wo = try loadColSlicedBf16(gpa, device, &sh, k_wo, h, @as(usize, c.heads) * hd, @as(usize, tp.q0) * hd, @as(usize, tp.q1) * hd, &total_bytes);
        }

        const ffn: Ffn = if (c.isDense(i)) blk: {
            const k_up = try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.up.weight", .{i});
            const up = try sh.loadSlice(device, k_up, @as(usize, tp.d0) * h * 2, @as(usize, tp.localDense()) * h * 2, &total_bytes);
            const k_dn = try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.down.weight", .{i});
            const down = try loadColSlicedBf16(gpa, device, &sh, k_dn, h, c.dense_inter, tp.d0, tp.d1, &total_bytes);
            break :blk .{ .dense = .{ .up = up, .down = down } };
        } else blk: {
            const k_rt = try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.gate_kernel", .{i});
            const router = try loadTransposedRouter(gpa, device, &sh, k_rt, h, c.experts, &total_bytes);
            const k_rb = try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.router_bias", .{i});
            const router_bias = try sh.loadFull(device, k_rb, &total_bytes);

            const mi: usize = c.moe_inter;
            const up_p_per = mi * (h / 2);
            const up_s_per = mi * (h / 32);
            const dn_p_per = h * (mi / 2);
            const dn_s_per = h * (mi / 32);
            const en_per = h * 4;

            const k_upp = try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.up_proj", .{i});
            const up_p = try sh.loadSlice(device, k_upp, e0 * up_p_per, el * up_p_per, &total_bytes);
            const k_ups = try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.up_proj_scale", .{i});
            const up_s = try sh.loadSlice(device, k_ups, e0 * up_s_per, el * up_s_per, &total_bytes);
            const k_dnp = try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.down_proj", .{i});
            const down_p = try sh.loadSlice(device, k_dnp, e0 * dn_p_per, el * dn_p_per, &total_bytes);
            const k_dns = try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.down_proj_scale", .{i});
            const down_s = try sh.loadSlice(device, k_dns, e0 * dn_s_per, el * dn_s_per, &total_bytes);
            const k_en = try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.expert_output_norm.scale", .{i});
            const exp_norm = try sh.loadSlice(device, k_en, e0 * en_per, el * en_per, &total_bytes);

            const shared: ?SharedExpert = if (tp.has_shared) sh_blk: {
                const k_su = try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.shared_up_proj", .{i});
                var su: mtl.Buffer = undefined;
                var su_s_off: usize = 0;
                if (use_q8_shared) {
                    const qm = try loadTransposedPackedQ8(device, &sh, k_su, h, c.shared_inter, cpu_q8_tmp, &total_bytes);
                    su = qm.buf;
                    su_s_off = qm.s_off;
                } else {
                    su = try loadTransposedBf16(gpa, device, &sh, k_su, h, c.shared_inter, &total_bytes);
                }
                const k_sd = try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.shared_down_proj", .{i});
                var sd: mtl.Buffer = undefined;
                var sd_s_off: usize = 0;
                if (use_q8_shared) {
                    const qm = try loadTransposedPackedQ8(device, &sh, k_sd, c.shared_inter, h, cpu_q8_tmp, &total_bytes);
                    sd = qm.buf;
                    sd_s_off = qm.s_off;
                } else {
                    sd = try loadTransposedBf16(gpa, device, &sh, k_sd, c.shared_inter, h, &total_bytes);
                }
                const k_sn = try std.fmt.bufPrint(&nb, "layers.{d}.feed_forward.shared_expert_output_norm.scale", .{i});
                const sn = try sh.loadFull(device, k_sn, &total_bytes);
                break :sh_blk .{ .up = su, .up_s_off = su_s_off, .down = sd, .down_s_off = sd_s_off, .norm = sn };
            } else null;

            break :blk .{ .moe = .{
                .router = router,
                .router_bias = router_bias,
                .up_p = up_p,
                .up_s = up_s,
                .down_p = down_p,
                .down_s = down_s,
                .exp_norm = exp_norm,
                .shared = shared,
            } };
        };

        layers[i] = .{
            .attn_norm = attn_norm,
            .post_attn_norm = post_attn_norm,
            .attn_gates = attn_gates,
            .ffn_norm = ffn_norm,
            .post_ffn_norm = post_ffn_norm,
            .ffn_gates = ffn_gates,
            .q_norm = q_norm,
            .k_norm = k_norm,
            .wqkv = wqkv,
            .wqkv_s_off = wqkv_s_off,
            .wo = wo,
            .wo_s_off = wo_s_off,
            .ffn = ffn,
        };
        loaded += 1;
        if (loaded % 8 == 0 or loaded == n_layers) {
            std.log.info("ergo rank {d}: loaded {d}/{d} layers ({d:.2} GiB)", .{ tp.rank, loaded, n_layers, @as(f64, @floatFromInt(total_bytes)) / (1 << 30) });
        }
    }

    return .{
        .gpa = gpa,
        .embed = embed,
        .norm = norm,
        .head = head,
        .head_q8_w = head_q8_w,
        .head_q8_s = head_q8_s,
        .head_v0 = head_v0,
        .head_v1 = head_v1,
        .layers = layers,
        .resident_bytes = total_bytes,
    };
}

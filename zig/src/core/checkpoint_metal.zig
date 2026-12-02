//! The shared safetensors index read into Metal buffers: one shared buffer a shard, each tensor at its data offset.
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
const st = @import("core").safetensors;
const file_cache = @import("core").checkpoint_file_cache;

pub const DType = st.DType;

pub const Tensor = struct {
    buffer: mtl.Buffer,
    offset: usize,
    bytes: usize,
    dtype: DType,
    shape: [st.max_rank]usize = @splat(1),
    rank: usize = 0,

    pub fn count(self: Tensor) usize {
        return self.bytes / self.dtype.size();
    }

    /// The tensor's bytes as host memory (shared storage).
    pub fn host(self: Tensor, comptime T: type) []const T {
        const base: [*]const u8 = self.buffer.contents() + self.offset;
        return @as([*]const T, @ptrCast(@alignCast(base)))[0 .. self.bytes / @sizeOf(T)];
    }
};

const Shard = struct { buffer: mtl.Buffer, bytes: usize };

/// A tensor left in its shard file at load: `read` copies its bytes out.
pub const Deferred = struct { file: usize, at: usize, bytes: usize, dtype: DType, shape: [st.max_rank]usize = @splat(1), rank: usize = 0 };

/// Names (of tensors of `rank`) that stay in their files at load: a family reads them once, into layouts it owns.
pub const Later = *const fn (name: []const u8, rank: usize) bool;

/// A shard file that deferred tensors stay in, and its address-only views' reservation once one is asked for.
const File = struct { fd: platform.c.fd_t, end: usize = 0, views: ?[]align(std.heap.page_size_min) u8 = null };

/// Kept tensors pack at this alignment; reads this large or larger run on 8 threads.
pub const alignment = 256;
const parallel_bytes = 4 << 20;

/// Safetensors read into one buffer a shard from its data start: MLX's files put tensors at odd file offsets.
pub const Checkpoint = struct {
    allocator: std.mem.Allocator,
    shards: std.ArrayList(Shard) = .empty,
    tensors: std.StringHashMapUnmanaged(Tensor) = .empty,
    deferred: std.StringHashMapUnmanaged(Deferred) = .empty,
    selected_bytes: usize = 0, // what addFileSelected would hold: each file's span from its first selected tensor to its last
    files: std.ArrayList(File) = .empty,

    pub fn init(allocator: std.mem.Allocator) Checkpoint {
        return .{ .allocator = allocator };
    }

    /// Read `path`'s tensors, each named `prefix ++ name`.
    pub fn addFile(self: *Checkpoint, device: mtl.Device, path: [:0]const u8, prefix: []const u8) !void {
        return self.addFileSplit(device, path, prefix, null, null);
    }

    /// Load only `selected`'s tensor namespace and its contiguous data region; names retain the caller's prefix.
    pub fn addFileSelected(self: *Checkpoint, device: mtl.Device, path: [:0]const u8, prefix: []const u8, selected: ?[]const u8) !void {
        return self.addFileSplit(device, path, prefix, selected, null);
    }

    /// As addFileSelected; with `later`, its named tensors stay in the file for `read`, the rest pack into one buffer.
    pub fn addFileSplit(self: *Checkpoint, device: mtl.Device, path: [:0]const u8, prefix: []const u8, selected: ?[]const u8, later: ?Later) !void {
        const prefixes: []const []const u8 = if (selected) |s| &.{s} else &.{};
        return self.addFileSplitPrefixes(device, path, prefix, prefixes, later);
    }

    /// As addFileSplit, selecting any tensor starting with one of `prefixes` (empty selects all).
    pub fn addFileSplitPrefixes(self: *Checkpoint, device: mtl.Device, path: [:0]const u8, prefix: []const u8, prefixes: []const []const u8, later: ?Later) !void {
        const use_remote = Remote.ensureInit();
        var fd: platform.c.fd_t = -1;
        var file_size: usize = 0;
        if (use_remote) {
            const rf = Remote.openFile(path) catch {
                std.log.err("cannot open remote shard {s}", .{path});
                return error.OpenFailed;
            };
            fd = rf.fd;
            file_size = rf.size;
        } else {
            fd = platform.c.open(path, .{ .ACCMODE = .RDONLY });
            if (fd < 0) {
                std.log.err("cannot open {s}", .{path});
                return error.OpenFailed;
            }
            const end = platform.c.lseek(fd, 0, platform.c.SEEK.END);
            if (end < 8) {
                _ = platform.c.close(fd);
                return error.BadSafetensors;
            }
            file_size = std.math.cast(usize, end) orelse {
                _ = platform.c.close(fd);
                return error.BadSafetensors;
            };
        }
        var held = false;
        defer if (!held and fd >= 0) {
            file_cache.release(fd);
            _ = platform.c.close(fd);
        };
        if (file_size < 8) return error.BadSafetensors;
        var head: [8]u8 = undefined;
        try readAll(fd, &head, 0);
        const header_len = try st.headerSize(std.mem.readInt(u64, &head, .little), file_size);
        const header = try self.allocator.alloc(u8, header_len);
        defer self.allocator.free(header);
        try readAll(fd, header, 8);
        const data_start = 8 + header_len;
        const data_len = file_size - data_start;

        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const entries = try st.parseHeaderPrefixes(arena.allocator(), header, data_len, prefixes);
        if (entries.count() == 0) return;
        var begin: usize = if (prefixes.len == 0) 0 else data_len;
        var limit: usize = if (prefixes.len == 0) data_len else 0;
        for (entries.values()) |e| {
            begin = @min(begin, e.begin);
            limit = @max(limit, e.end);
        }
        const bytes = limit - begin;
        self.selected_bytes += bytes;
        if (later) |pick| return self.split(device, fd, &held, data_start, entries, prefix, pick);
        const buffer = try device.buffer(@max(bytes, 16), mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        var transferred = false;
        errdefer if (!transferred) buffer.deinit();
        try readParallel(fd, buffer.contents()[0..bytes], data_start + begin);
        try self.shards.append(self.allocator, .{ .buffer = buffer, .bytes = bytes });
        transferred = true;
        var it = entries.iterator();
        while (it.next()) |entry| {
            const e = entry.value_ptr.*;
            var t = Tensor{ .buffer = buffer, .offset = e.begin - begin, .bytes = e.end - e.begin, .dtype = e.dtype, .rank = e.rank };
            for (0..e.rank) |i| t.shape[i] = e.shape[i];
            const name = try std.mem.concat(self.allocator, u8, &.{ prefix, entry.key_ptr.* });
            errdefer self.allocator.free(name);
            const slot = try self.tensors.getOrPut(self.allocator, name);
            if (slot.found_existing) return error.DuplicateTensor;
            slot.value_ptr.* = t;
        }
    }

    /// The kept entries packed into one buffer, the `later` ones recorded for `read`; `held` once the file stays open.
    fn split(self: *Checkpoint, device: mtl.Device, fd: platform.c.fd_t, held: *bool, data_start: usize, entries: st.Header, prefix: []const u8, later: Later) !void {
        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const names = try arena.allocator().alloc([]const u8, entries.count());
        const deferred = try arena.allocator().alloc(bool, entries.count());
        var bytes: usize = 0;
        var any = false;
        for (entries.keys(), entries.values(), names, deferred) |key, e, *name, *d| {
            name.* = try std.mem.concat(arena.allocator(), u8, &.{ prefix, key });
            if (self.tensors.contains(name.*) or self.deferred.contains(name.*)) return error.DuplicateTensor;
            d.* = later(name.*, e.rank);
            any = any or d.*;
            if (!d.*) bytes = std.mem.alignForward(usize, bytes, alignment) + (e.end - e.begin);
        }
        var buffer: ?mtl.Buffer = null;
        if (bytes > 0) {
            const b = try device.buffer(bytes, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
            self.shards.append(self.allocator, .{ .buffer = b, .bytes = bytes }) catch |err| {
                b.deinit();
                return err;
            };
            buffer = b;
        }
        if (any) {
            try self.files.append(self.allocator, .{ .fd = fd });
            held.* = true;
        }
        var at: usize = 0;
        for (entries.values(), names, deferred) |e, name, d| {
            var shape: [st.max_rank]usize = @splat(1);
            for (0..e.rank) |i| shape[i] = e.shape[i];
            const n = e.end - e.begin;
            if (!d) {
                at = std.mem.alignForward(usize, at, alignment);
                try readInto(fd, buffer.?.contents()[at..][0..n], data_start + e.begin);
            }
            const key = try self.allocator.dupe(u8, name);
            errdefer self.allocator.free(key);
            if (d) {
                const file = &self.files.items[self.files.items.len - 1];
                file.end = @max(file.end, data_start + e.end);
                try self.deferred.put(self.allocator, key, .{ .file = self.files.items.len - 1, .at = data_start + e.begin, .bytes = n, .dtype = e.dtype, .shape = shape, .rank = e.rank });
            } else {
                try self.tensors.put(self.allocator, key, .{ .buffer = buffer.?, .offset = at, .bytes = n, .dtype = e.dtype, .shape = shape, .rank = e.rank });
                at += n;
            }
        }
    }

    /// Bytes [from, from + dest.len) of the deferred tensor `name`, from its file.
    pub fn read(self: *const Checkpoint, name: []const u8, from: usize, dest: []u8) !void {
        const d = self.deferred.get(name) orelse return error.MissingTensor;
        if (from > d.bytes or dest.len > d.bytes - from) return error.ShortRead;
        const fd = self.files.items[d.file].fd;
        if (fd == -1) return error.ShardClosed;
        try readInto(fd, dest, d.at + from);
    }

    /// Deferred `name`'s address-only view: its length, unique for the checkpoint's life, unreadable (no memory).
    pub fn view(self: *Checkpoint, name: []const u8) ![]const u8 {
        const d = self.deferred.get(name) orelse return error.MissingTensor;
        const file = &self.files.items[d.file];
        const span = file.views orelse try std.posix.mmap(null, file.end, .{}, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
        file.views = span;
        return span[d.at..][0..d.bytes];
    }

    /// Close the files the deferred tensors live in, once load has read them.
    pub fn closeFiles(self: *Checkpoint) void {
        for (self.files.items) |*file| {
            if (file.fd >= 0) {
                file_cache.release(file.fd);
                _ = platform.c.close(file.fd);
            }
            file.fd = -1;
        }
    }

    /// Name the tensors a safetensors `header` places in `buffer`, its data region of `data_len` bytes.
    pub fn index(self: *Checkpoint, buffer: mtl.Buffer, header: []const u8, data_len: usize, prefix: []const u8) !void {
        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const entries = try st.parseHeader(arena.allocator(), header, data_len);
        var it = entries.iterator();
        while (it.next()) |entry| {
            const e = entry.value_ptr.*;
            var t = Tensor{ .buffer = buffer, .offset = e.begin, .bytes = e.end - e.begin, .dtype = e.dtype, .rank = e.rank };
            for (0..e.rank) |i| t.shape[i] = e.shape[i];
            const name = try std.mem.concat(self.allocator, u8, &.{ prefix, entry.key_ptr.* });
            try self.tensors.put(self.allocator, name, t);
        }
    }

    pub fn get(self: *const Checkpoint, name: []const u8) !Tensor {
        return self.tensors.get(name) orelse {
            if (self.deferred.contains(name)) {
                std.log.warn("checkpoint tensor {s} stays in its file: read it through a Stage", .{name});
                return error.DeferredTensor;
            }
            std.log.err("checkpoint has no tensor {s}", .{name});
            return error.MissingTensor;
        };
    }

    pub fn has(self: *const Checkpoint, name: []const u8) bool {
        return self.tensors.contains(name) or self.deferred.contains(name);
    }

    /// Hold a buffer made after loading as a shard: the checkpoint frees it.
    pub fn own(self: *Checkpoint, buffer: mtl.Buffer, bytes: usize) !void {
        try self.shards.append(self.allocator, .{ .buffer = buffer, .bytes = bytes });
    }

    /// Name `t` (in a shard or an owned buffer), in place of any tensor already of that name.
    pub fn set(self: *Checkpoint, name: []const u8, t: Tensor) !void {
        if (self.tensors.getPtr(name)) |old| {
            old.* = t;
            return;
        }
        const key = try self.allocator.dupe(u8, name);
        errdefer self.allocator.free(key);
        try self.tensors.put(self.allocator, key, t);
    }

    /// Bytes held in shard buffers.
    pub fn residentBytes(self: *const Checkpoint) usize {
        var total: usize = 0;
        for (self.shards.items) |s| total += s.bytes;
        return total;
    }

    pub fn deinit(self: *Checkpoint) void {
        self.closeFiles();
        for (self.files.items) |file| if (file.views) |span| std.posix.munmap(span);
        self.files.deinit(self.allocator);
        var dk = self.deferred.keyIterator();
        while (dk.next()) |k| self.allocator.free(k.*);
        self.deferred.deinit(self.allocator);
        var it = self.tensors.keyIterator();
        while (it.next()) |k| self.allocator.free(k.*);
        self.tensors.deinit(self.allocator);
        for (self.shards.items) |s| s.buffer.deinit();
        self.shards.deinit(self.allocator);
    }
};

/// A repack's source: deferred tensors read into one reused shared buffer, each view valid until `reset`.
pub const Stage = struct {
    device: mtl.Device,
    buffer: ?mtl.Buffer = null,
    used: usize = 0,

    /// Room for the deferred tensors among `names` (a kept one is read where it is), reserved while the stage is empty.
    pub fn reserve(s: *Stage, ck: *const Checkpoint, names: []const []const u8) !void {
        if (s.used != 0) return error.StageInUse;
        var bytes: usize = 0;
        for (names) |name| {
            if (ck.deferred.get(name)) |d| bytes = std.mem.alignForward(usize, bytes, alignment) + d.bytes else if (!ck.tensors.contains(name)) return error.MissingTensor;
        }
        if (s.buffer) |b| {
            if (b.length() >= bytes) return;
            b.deinit();
            s.buffer = null;
        }
        s.buffer = try s.device.buffer(@max(bytes, 16), mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    }

    /// `name`: a kept tensor where it is, a deferred one read into the stage.
    pub fn read(s: *Stage, ck: *const Checkpoint, name: []const u8) !Tensor {
        const d = ck.deferred.get(name) orelse return ck.get(name);
        const buffer = s.buffer orelse return error.StageFull;
        const at = std.mem.alignForward(usize, s.used, alignment);
        if (at + d.bytes > buffer.length()) return error.StageFull;
        try ck.read(name, 0, buffer.contents()[at..][0..d.bytes]);
        s.used = at + d.bytes;
        return .{ .buffer = buffer, .offset = at, .bytes = d.bytes, .dtype = d.dtype, .shape = d.shape, .rank = d.rank };
    }

    pub fn reset(s: *Stage) void {
        s.used = 0;
    }

    pub fn deinit(s: *Stage) void {
        if (s.buffer) |b| b.deinit();
        s.buffer = null;
        s.used = 0;
    }
};


// --- Zero-disk 4xTB5 remote shard reader (8 persistent pooled sockets, src@dst:port) ---
const Remote = struct {
    const SockAddrIn = extern struct {
        sin_len: u8 = @sizeOf(SockAddrIn),
        sin_family: u8 = 2, // AF_INET
        sin_port: u16 = 0,
        sin_addr: u32 = 0,
        sin_zero: [8]u8 = @splat(0),
    };
    extern "c" fn socket(domain: c_int, sock_type: c_int, protocol: c_int) c_int;
    extern "c" fn bind(s: c_int, addr: *const SockAddrIn, len: u32) c_int;
    extern "c" fn connect(s: c_int, addr: *const SockAddrIn, len: u32) c_int;
    extern "c" fn send(s: c_int, buf: *const anyopaque, len: usize, flags: c_int) isize;
    extern "c" fn recv(s: c_int, buf: *anyopaque, len: usize, flags: c_int) isize;
    extern "c" fn setsockopt(s: c_int, level: c_int, optname: c_int, optval: *const anyopaque, optlen: u32) c_int;
    extern "c" fn inet_pton(af: c_int, src: [*:0]const u8, dst: *anyopaque) c_int;

    const Ep = struct { src: u32, dst: u32, port: u16 };
    const Slot = struct {
        lock: std.atomic.Value(u32) = .init(0),
        sock: c_int = -1,
        ep_idx: usize = 0,
    };
    var eps: [8]Ep = undefined;
    var n_eps: usize = 0;
    var slots: [8]Slot = @splat(.{});
    var inited: std.atomic.Value(u32) = .init(0);
    var rr: std.atomic.Value(usize) = .init(0);

    fn parseIp(ip_s: []const u8) ?u32 {
        var ip_z: [64]u8 = undefined;
        if (ip_s.len == 0 or ip_s.len >= ip_z.len) return null;
        @memcpy(ip_z[0..ip_s.len], ip_s);
        ip_z[ip_s.len] = 0;
        var addr_be: u32 = 0;
        if (inet_pton(2, @ptrCast(&ip_z), &addr_be) != 1) return null;
        return addr_be;
    }

    fn ensureInit() bool {
        const st0 = inited.load(.acquire);
        if (st0 != 0) return st0 == 2;
        const env = std.c.getenv("GLM_AX_REMOTE_SHARDS") orelse {
            inited.store(1, .release);
            return false;
        };
        const span = std.mem.span(env);
        if (span.len == 0) {
            inited.store(1, .release);
            return false;
        }
        var count: usize = 0;
        var it = std.mem.splitScalar(u8, span, ',');
        while (it.next()) |tok| {
            if (count >= 8) break;
            const col = std.mem.indexOfScalar(u8, tok, ':') orelse continue;
            const host_part = tok[0..col];
            const port = std.fmt.parseInt(u16, tok[col + 1 ..], 10) catch continue;
            var src_be: u32 = 0;
            var dst_s: []const u8 = host_part;
            if (std.mem.indexOfScalar(u8, host_part, '@')) |at_i| {
                src_be = parseIp(host_part[0..at_i]) orelse continue;
                dst_s = host_part[at_i + 1 ..];
            }
            const dst_be = parseIp(dst_s) orelse continue;
            eps[count] = .{ .src = src_be, .dst = dst_be, .port = std.mem.nativeToBig(u16, port) };
            count += 1;
        }
        n_eps = count;
        for (0..slots.len) |k| slots[k].ep_idx = if (count > 0) k % count else 0;
        inited.store(if (count > 0) 2 else 1, .release);
        if (count > 0) std.log.info("checkpoint: remote shards enabled across {d} TB5 link(s)", .{count});
        return count > 0;
    }

    fn acquireSlot() *Slot {
        const start = rr.fetchAdd(1, .monotonic);
        while (true) {
            for (0..slots.len) |off| {
                const sl = &slots[(start + off) % slots.len];
                if (sl.lock.cmpxchgWeak(0, 1, .acquire, .monotonic) == null) return sl;
            }
            std.atomic.spinLoopHint();
        }
    }

    fn ensureConn(sl: *Slot) !c_int {
        if (sl.sock >= 0) return sl.sock;
        if (n_eps == 0) return error.OpenFailed;
        const ep = eps[sl.ep_idx % n_eps];
        const s = socket(2, 1, 0);
        if (s < 0) return error.OpenFailed;
        var one: c_int = 1;
        var rbuf: c_int = 4 * 1024 * 1024;
        _ = setsockopt(s, 6, 1, &one, @sizeOf(c_int)); // TCP_NODELAY
        _ = setsockopt(s, 0xffff, 0x1002, &rbuf, @sizeOf(c_int)); // SO_RCVBUF
        if (ep.src != 0) {
            var lsa = SockAddrIn{ .sin_port = 0, .sin_addr = ep.src };
            if (bind(s, &lsa, @sizeOf(SockAddrIn)) < 0) {
                _ = platform.c.close(s);
                return error.OpenFailed;
            }
        }
        var sa = SockAddrIn{ .sin_port = ep.port, .sin_addr = ep.dst };
        if (connect(s, &sa, @sizeOf(SockAddrIn)) < 0) {
            _ = platform.c.close(s);
            return error.OpenFailed;
        }
        sl.sock = s;
        return s;
    }

    fn dropConn(sl: *Slot) void {
        if (sl.sock >= 0) {
            _ = platform.c.close(sl.sock);
            sl.sock = -1;
        }
    }

    fn sendAll(sl: *Slot, data: []const u8) !void {
        var off: usize = 0;
        while (off < data.len) {
            const n = send(sl.sock, data.ptr + off, data.len - off, 0);
            if (n <= 0) {
                dropConn(sl);
                return error.ShortRead;
            }
            off += @intCast(n);
        }
    }

    fn recvAll(sl: *Slot, data: []u8) !void {
        var off: usize = 0;
        while (off < data.len) {
            const n = recv(sl.sock, data.ptr + off, data.len - off, 0);
            if (n <= 0) {
                dropConn(sl);
                return error.ShortRead;
            }
            off += @intCast(n);
        }
    }

    fn openFile(path: [:0]const u8) !struct { fd: platform.c.fd_t, size: usize } {
        const sl = acquireSlot();
        defer sl.lock.store(0, .release);
        _ = try ensureConn(sl);
        const base = std.fs.path.basename(path);
        if (base.len == 0 or base.len > 255) return error.OpenFailed;
        var req: [3 + 256]u8 = undefined;
        req[0] = 1;
        std.mem.writeInt(u16, req[1..3], @intCast(base.len), .little);
        @memcpy(req[3..][0..base.len], base);
        try sendAll(sl, req[0 .. 3 + base.len]);
        var rep: [12]u8 = undefined;
        try recvAll(sl, &rep);
        const id = std.mem.readInt(u32, rep[0..4], .little);
        const fsz = std.mem.readInt(u64, rep[4..12], .little);
        if (id == 0xFFFFFFFF) return error.OpenFailed;
        return .{ .fd = -1000 - @as(platform.c.fd_t, @intCast(id)), .size = @intCast(fsz) };
    }

    fn readBytes(id: u32, dest: []u8, at: usize) !void {
        if (dest.len == 0) return;
        const sl = acquireSlot();
        defer sl.lock.store(0, .release);
        _ = try ensureConn(sl);
        var req: [21]u8 = undefined;
        req[0] = 2;
        std.mem.writeInt(u32, req[1..5], id, .little);
        std.mem.writeInt(u64, req[5..13], @intCast(at), .little);
        std.mem.writeInt(u64, req[13..21], @intCast(dest.len), .little);
        try sendAll(sl, &req);
        try recvAll(sl, dest);
    }
};

/// The most one pread asks for: macOS refuses a count above INT_MAX, so a longer span takes several calls.
const max_pread = 1 << 30;

fn readAll(fd: platform.c.fd_t, dest: []u8, at: usize) !void {
    if (fd <= -1000) return Remote.readBytes(@intCast(-1000 - fd), dest, at);
    var done: usize = 0;
    while (done < dest.len) {
        const n = platform.c.pread(fd, dest.ptr + done, @min(dest.len - done, max_pread), @intCast(at + done));
        if (n <= 0) return error.ShortRead;
        done += @intCast(n);
    }
}

const Part = struct { fd: platform.c.fd_t, dest: []u8, at: usize, failed: bool = false };

fn readPart(part: *Part) void {
    readAll(part.fd, part.dest, part.at) catch {
        part.failed = true;
    };
}

/// pread `dest.len` bytes from `at` on 8 threads (page cache or disk, the copy is the load's main cost).
fn readParallel(fd: platform.c.fd_t, dest: []u8, at: usize) !void {
    const n_threads = 8;
    var parts: [n_threads]Part = undefined;
    var threads: [n_threads]?std.Thread = @splat(null);
    const chunk = (dest.len + n_threads - 1) / n_threads;
    for (0..n_threads) |i| {
        const lo = @min(i * chunk, dest.len);
        const hi = @min(lo + chunk, dest.len);
        parts[i] = .{ .fd = fd, .dest = dest[lo..hi], .at = at + lo };
        threads[i] = std.Thread.spawn(.{}, readPart, .{&parts[i]}) catch null;
        if (threads[i] == null) readPart(&parts[i]);
    }
    for (threads) |t| if (t) |th| th.join();
    for (parts) |p| if (p.failed) return error.ShortRead;
}

/// One tensor's bytes: small ones on this thread, large ones on 8.
fn readInto(fd: platform.c.fd_t, dest: []u8, at: usize) !void {
    return if (dest.len >= parallel_bytes) readParallel(fd, dest, at) else readAll(fd, dest, at);
}

/// A three-tensor safetensors file in `tmp`, each data byte its own offset; returns its path.
fn fixture(gpa: std.mem.Allocator, tmp: *std.testing.TmpDir) ![:0]u8 {
    const header =
        \\{"padding":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},
        \\ "text.weight":{"dtype":"U32","shape":[2,3],"data_offsets":[4,28]},
        \\ "text.scales":{"dtype":"BF16","shape":[1],"data_offsets":[28,30]}}
    ;
    var data: [8 + header.len + 30]u8 = undefined;
    std.mem.writeInt(u64, data[0..8], header.len, .little);
    @memcpy(data[8..][0..header.len], header);
    for (data[8 + header.len ..], 0..) |*b, i| b.* = @intCast(i);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "fixture.safetensors", .data = &data });
    return std.fmt.allocPrintSentinel(gpa, ".zig-cache/tmp/{s}/fixture.safetensors", .{tmp.sub_path}, 0);
}

test "full and selected checkpoint views retain data, ownership and relative offsets" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try fixture(gpa, &tmp);
    defer gpa.free(path);
    var full = Checkpoint.init(gpa);
    defer full.deinit();
    try full.addFile(device, path, "");
    var selected = Checkpoint.init(gpa);
    defer selected.deinit();
    try selected.addFileSelected(device, path, "", "text.");
    try std.testing.expectEqual(@as(usize, 30), full.residentBytes());
    try std.testing.expectEqual(@as(usize, 26), selected.residentBytes());
    try std.testing.expectEqual(selected.residentBytes(), selected.selected_bytes);
    const a = try full.get("text.weight");
    const b = try selected.get("text.weight");
    try std.testing.expectEqual(@as(usize, 4), a.offset);
    try std.testing.expectEqual(@as(usize, 0), b.offset);
    try std.testing.expectEqualSlices(u32, a.host(u32), b.host(u32));
    try std.testing.expectEqualSlices(u16, (try full.get("text.scales")).host(u16), (try selected.get("text.scales")).host(u16));
    try std.testing.expect(!selected.has("padding"));
    try std.testing.expectError(error.DuplicateTensor, selected.addFileSelected(device, path, "", "text."));
    try selected.addFileSelected(device, path, "", "absent.");
}

test "a split checkpoint keeps later tensors in the file, packs the rest, and stages the same bytes" {
    const log_level = std.testing.log_level;
    std.testing.log_level = .err;
    defer std.testing.log_level = log_level;
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try fixture(gpa, &tmp);
    defer gpa.free(path);
    var full = Checkpoint.init(gpa);
    defer full.deinit();
    try full.addFile(device, path, "");
    const Weights = struct {
        fn later(name: []const u8, rank: usize) bool {
            return rank == 2 and std.mem.endsWith(u8, name, ".weight");
        }
    };
    var split = Checkpoint.init(gpa);
    defer split.deinit();
    try split.addFileSplit(device, path, "", "text.", Weights.later);
    try std.testing.expectEqual(@as(usize, 2), split.residentBytes());
    try std.testing.expectEqual(@as(usize, 26), split.selected_bytes); // the span addFileSelected holds for "text."
    try std.testing.expect(split.has("text.weight"));
    try std.testing.expectError(error.DeferredTensor, split.get("text.weight"));
    try std.testing.expectEqualSlices(u16, (try full.get("text.scales")).host(u16), (try split.get("text.scales")).host(u16));
    var stage = Stage{ .device = device };
    defer stage.deinit();
    try stage.reserve(&split, &.{ "text.weight", "text.scales" });
    const w = try stage.read(&split, "text.weight");
    try std.testing.expectEqualSlices(u32, (try full.get("text.weight")).host(u32), w.host(u32));
    try std.testing.expectEqual((try split.get("text.scales")).buffer.id, (try stage.read(&split, "text.scales")).buffer.id);
    try std.testing.expectError(error.StageInUse, stage.reserve(&split, &.{"text.weight"}));
    var part: [8]u8 = undefined;
    try split.read("text.weight", 4, &part);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes((try full.get("text.weight")).host(u32))[4..12], &part);
    try std.testing.expectError(error.ShortRead, split.read("text.weight", 20, &part));
    const v = try split.view("text.weight");
    try std.testing.expectEqual(@as(usize, 24), v.len);
    try std.testing.expect(v.ptr == (try split.view("text.weight")).ptr);
    split.closeFiles();
    try std.testing.expectError(error.ShardClosed, split.read("text.weight", 0, &part));
    try std.testing.expectEqualSlices(u32, (try full.get("text.weight")).host(u32), w.host(u32));
    try std.testing.expectEqualSlices(u16, (try full.get("text.scales")).host(u16), (try split.get("text.scales")).host(u16));
}

test "a span longer than one pread may ask for is read whole" {
    const len: usize = (1 << 31) + 4096;
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrintSentinel(gpa, ".zig-cache/tmp/{s}/sparse.bin", .{tmp.sub_path}, 0);
    defer gpa.free(path);
    const fd = platform.c.open(path, .{ .ACCMODE = .RDWR, .CREAT = true }, @as(platform.c.mode_t, 0o600));
    if (fd < 0) return error.SkipZigTest;
    defer _ = platform.c.close(fd);
    const tail = "the last bytes";
    if (platform.c.pwrite(fd, tail.ptr, tail.len, @intCast(len - tail.len)) != tail.len) return error.SkipZigTest;
    const dest = std.posix.mmap(null, len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0) catch return error.SkipZigTest;
    defer std.posix.munmap(dest);
    try readAll(fd, dest, 0);
    try std.testing.expectEqualStrings(tail, dest[len - tail.len ..]);
    try std.testing.expectEqual(@as(u8, 0), dest[max_pread]);
    try std.testing.expectError(error.ShortRead, readAll(fd, dest[0..2], len - 1));
}

test {
    _ = file_cache;
}

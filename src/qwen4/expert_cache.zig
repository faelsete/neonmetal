const std = @import("std");

/// Per-layer `.rfrt` byte offsets, per-expert strides, and Metal shared destination pointers
/// for streaming evicted/missed MoE experts directly into GPU unified memory (`MTLResourceStorageModeShared`).
pub const LayerFileOffsets = struct {
    gate_w_off: u64,
    gate_s_off: u64,
    up_w_off: u64,
    up_s_off: u64,
    down_w_off: u64,
    down_s_off: u64,
    gu_w_stride: usize,
    gu_s_stride: usize,
    down_w_stride: usize,
    down_s_stride: usize,
    gate_w_ptr: [*]u8,
    gate_s_ptr: [*]u8,
    up_w_ptr: [*]u8,
    up_s_ptr: [*]u8,
    down_w_ptr: [*]u8,
    down_s_ptr: [*]u8,
};

const LayerCache = struct {
    exp_to_slot: []i16, // [num_experts], -1 = not resident
    slot_to_exp: []i16, // [num_slots], -1 = empty
    slot_last_used: []u64, // [num_slots]

    fn deinit(self: *LayerCache, allocator: std.mem.Allocator) void {
        allocator.free(self.slot_last_used);
        allocator.free(self.slot_to_exp);
        allocator.free(self.exp_to_slot);
    }
};

const MissJob = struct {
    exp: u16,
    slot: u16,
};

/// Per-Layer LRU Expert Store (SSD Streaming) for Qwen4 MoE.
/// Keeps `num_slots` out of `num_experts` resident per layer in Metal shared memory and
/// streams misses on demand via parallel `pread` directly into the Metal buffer slots.
/// Zero Metal kernel changes: logical expert IDs are remapped in-place to slot IDs `0..num_slots-1`.
pub const Qwen4ExpertCache = struct {
    allocator: std.mem.Allocator,
    fd: std.posix.fd_t,
    num_layers: usize,
    num_experts: usize,
    num_slots: usize,
    is_hint4l: bool,
    d: usize,
    moe_ff: usize,
    tick: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    offsets: []LayerFileOffsets,
    layers: []LayerCache,

    pub fn init(
        allocator: std.mem.Allocator,
        src_fd: std.posix.fd_t,
        num_layers: usize,
        num_experts: usize,
        num_slots: usize,
        is_hint4l: bool,
        d: usize,
        moe_ff: usize,
        layer_offsets: []const LayerFileOffsets,
    ) !Qwen4ExpertCache {
        std.debug.assert(layer_offsets.len == num_layers);
        std.debug.assert(num_slots > 0 and num_slots < num_experts);

        const dup_fd = std.c.dup(src_fd);
        if (dup_fd < 0) return error.SystemResources;
        errdefer _ = std.c.close(dup_fd);

        const offsets = try allocator.dupe(LayerFileOffsets, layer_offsets);
        errdefer allocator.free(offsets);

        const layers = try allocator.alloc(LayerCache, num_layers);
        var built: usize = 0;
        errdefer {
            for (0..built) |i| layers[i].deinit(allocator);
            allocator.free(layers);
        }

        for (0..num_layers) |li| {
            const exp_to_slot = try allocator.alloc(i16, num_experts);
            errdefer allocator.free(exp_to_slot);
            const slot_to_exp = try allocator.alloc(i16, num_slots);
            errdefer allocator.free(slot_to_exp);
            const slot_last_used = try allocator.alloc(u64, num_slots);
            errdefer allocator.free(slot_last_used);

            // Cache starts warm with experts 0..num_slots-1 preloaded into slots 0..num_slots-1.
            @memset(exp_to_slot, -1);
            for (0..num_slots) |s| {
                exp_to_slot[s] = @intCast(s);
                slot_to_exp[s] = @intCast(s);
                slot_last_used[s] = 0;
            }

            layers[li] = .{
                .exp_to_slot = exp_to_slot,
                .slot_to_exp = slot_to_exp,
                .slot_last_used = slot_last_used,
            };
            built += 1;
        }

        return .{
            .allocator = allocator,
            .fd = dup_fd,
            .num_layers = num_layers,
            .num_experts = num_experts,
            .num_slots = num_slots,
            .is_hint4l = is_hint4l,
            .d = d,
            .moe_ff = moe_ff,
            .offsets = offsets,
            .layers = layers,
        };
    }

    pub fn deinit(self: *Qwen4ExpertCache) void {
        for (self.layers) |*lc| lc.deinit(self.allocator);
        self.allocator.free(self.layers);
        self.allocator.free(self.offsets);
        _ = std.c.close(self.fd);
    }

    pub fn hitRate(self: *const Qwen4ExpertCache) f64 {
        const total = self.hits + self.misses;
        if (total == 0) return 1.0;
        return @as(f64, @floatFromInt(self.hits)) / @as(f64, @floatFromInt(total));
    }

    /// Ensures every logical expert ID in `topk_idx` is resident in `layer_idx`'s GPU slot table,
    /// streaming misses from `.rfrt` via `pread` (parallelized when `misses >= 2`), and rewrites
    /// `topk_idx` in place to slot indices `0..num_slots-1`.
    pub fn ensureResidentAndRemap(self: *Qwen4ExpertCache, layer_idx: usize, topk_idx: []u32) !void {
        self.tick += 1;
        const cur_tick = self.tick;
        const lc = &self.layers[layer_idx];
        const off = &self.offsets[layer_idx];

        // Pass 1: pin all currently resident experts needed by this batch so they cannot be evicted.
        for (topk_idx) |raw_e| {
            const e: usize = @intCast(raw_e);
            const s = lc.exp_to_slot[e];
            if (s >= 0) {
                lc.slot_last_used[@intCast(s)] = cur_tick;
            }
        }

        // Pass 2: collect unique misses and assign LRU victim slots.
        var miss_stack: [512]MissJob = undefined;
        var miss_heap: ?[]MissJob = null;
        defer if (miss_heap) |h| self.allocator.free(h);
        const miss_buf: []MissJob = if (self.num_slots <= miss_stack.len)
            miss_stack[0..self.num_slots]
        else blk: {
            const h = try self.allocator.alloc(MissJob, self.num_slots);
            miss_heap = h;
            break :blk h;
        };
        var n_miss: usize = 0;

        for (topk_idx) |raw_e| {
            const e: usize = @intCast(raw_e);
            if (lc.exp_to_slot[e] >= 0) {
                self.hits += 1;
                continue;
            }
            self.misses += 1;

            // Find LRU victim slot with slot_last_used < cur_tick.
            var victim: usize = 0;
            var best_tick: u64 = std.math.maxInt(u64);
            for (lc.slot_last_used, 0..) |lu, s| {
                if (lu < cur_tick and lu < best_tick) {
                    best_tick = lu;
                    victim = s;
                    if (lu == 0) break; // Never-used preloaded slot: optimal victim immediately.
                }
            }
            std.debug.assert(best_tick < cur_tick);

            const old_exp = lc.slot_to_exp[victim];
            if (old_exp >= 0) {
                lc.exp_to_slot[@intCast(old_exp)] = -1;
            }
            lc.exp_to_slot[e] = @intCast(victim);
            lc.slot_to_exp[victim] = @intCast(e);
            lc.slot_last_used[victim] = cur_tick;
            miss_buf[n_miss] = .{ .exp = @intCast(e), .slot = @intCast(victim) };
            n_miss += 1;
        }

        // Pass 3: stream missed experts from SSD directly into Metal shared buffers.
        if (n_miss == 1) {
            try streamOneExpert(self.fd, off, miss_buf[0]);
        } else if (n_miss >= 2) {
            var next_job = std.atomic.Value(usize).init(0);
            var failed = std.atomic.Value(bool).init(false);
            const WorkerCtx = struct {
                fd: std.posix.fd_t,
                off: *const LayerFileOffsets,
                jobs: []const MissJob,
                next_job: *std.atomic.Value(usize),
                failed: *std.atomic.Value(bool),

                fn run(ctx: *@This()) void {
                    while (true) {
                        const idx = ctx.next_job.fetchAdd(1, .monotonic);
                        if (idx >= ctx.jobs.len) break;
                        if (ctx.failed.load(.monotonic)) break;
                        streamOneExpert(ctx.fd, ctx.off, ctx.jobs[idx]) catch {
                            ctx.failed.store(true, .monotonic);
                            return;
                        };
                    }
                }
            };
            var wctx = WorkerCtx{
                .fd = self.fd,
                .off = off,
                .jobs = miss_buf[0..n_miss],
                .next_job = &next_job,
                .failed = &failed,
            };
            const n_threads: usize = @min(@as(usize, 8), n_miss);
            var threads: [7]?std.Thread = @splat(null);
            for (0..n_threads - 1) |ti| {
                threads[ti] = std.Thread.spawn(.{}, WorkerCtx.run, .{&wctx}) catch null;
            }
            WorkerCtx.run(&wctx);
            for (0..n_threads - 1) |ti| {
                if (threads[ti]) |t| t.join();
            }
            if (failed.load(.monotonic)) return error.TruncatedFile;
        }

        // Pass 4: remap logical expert IDs in place to resident slot indices.
        for (topk_idx) |*slot_ref| {
            const e: usize = @intCast(slot_ref.*);
            slot_ref.* = @intCast(lc.exp_to_slot[e]);
        }
    }
};

fn streamOneExpert(fd: std.posix.fd_t, off: *const LayerFileOffsets, job: MissJob) !void {
    const e: u64 = job.exp;
    const s: usize = job.slot;

    try preadAll(fd, off.gate_w_off + e * off.gu_w_stride, off.gate_w_ptr[s * off.gu_w_stride ..][0..off.gu_w_stride]);
    try preadAll(fd, off.gate_s_off + e * off.gu_s_stride, off.gate_s_ptr[s * off.gu_s_stride ..][0..off.gu_s_stride]);
    try preadAll(fd, off.up_w_off + e * off.gu_w_stride, off.up_w_ptr[s * off.gu_w_stride ..][0..off.gu_w_stride]);
    try preadAll(fd, off.up_s_off + e * off.gu_s_stride, off.up_s_ptr[s * off.gu_s_stride ..][0..off.gu_s_stride]);
    try preadAll(fd, off.down_w_off + e * off.down_w_stride, off.down_w_ptr[s * off.down_w_stride ..][0..off.down_w_stride]);
    try preadAll(fd, off.down_s_off + e * off.down_s_stride, off.down_s_ptr[s * off.down_s_stride ..][0..off.down_s_stride]);
}

fn preadAll(fd: std.posix.fd_t, offset: u64, dst: []u8) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const want = @min(@as(usize, 32 * 1024 * 1024), dst.len - done);
        const rc = std.c.pread(fd, dst[done..].ptr, want, @intCast(offset + done));
        if (rc <= 0) return error.TruncatedFile;
        done += @intCast(rc);
    }
}

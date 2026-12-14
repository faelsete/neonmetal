const std = @import("std");
const builtin = @import("builtin");
const metal = @import("../metal/mod.zig");
const config_mod = @import("config.zig");

const KvPrecision = metal.KvPrecision;
const Qwen4Config = config_mod.Qwen4Config;

pub const BLOCK_TOKENS: usize = 16;
pub const DEFAULT_SINK_BLOCKS: usize = 4;
pub const DEFAULT_RECENT_BLOCKS: usize = 32;
pub const INVALID_SLOT: u32 = 0xFFFF_FFFF;

pub const FieldKind = enum {
    k_cache,
    v_cache,
    k_scales,
    v_scales,
};

pub const LayerTarget = struct {
    k_ptr: [*]u8,
    v_ptr: [*]u8,
    ks_ptr: ?[*]u8,
    vs_ptr: ?[*]u8,
    blk_to_slot_ptr: [*]u32,
    blk_to_slot_cap: usize,
};

const IoJob = struct {
    blk: u32,
    slot: u32,
};

const LayerLru = struct {
    slot_to_blk: []u32,
    slot_prev: []u32,
    slot_next: []u32,
    free_slots: []u32,
    free_top: usize,
    head: u32,
    tail: u32,
    slot_dirty: []bool,
    slot_pin_epoch: []u64,
    blk_to_slot: []u32,
    blk_spilled: []bool,
    logical_cap: usize,
    latest_blk: u32,
    has_latest: bool,
    has_evicted: bool,

    fn deinit(self: *LayerLru, allocator: std.mem.Allocator) void {
        allocator.free(self.blk_spilled);
        allocator.free(self.blk_to_slot);
        allocator.free(self.slot_pin_epoch);
        allocator.free(self.slot_dirty);
        allocator.free(self.free_slots);
        allocator.free(self.slot_next);
        allocator.free(self.slot_prev);
        allocator.free(self.slot_to_blk);
    }

    fn resetState(self: *LayerLru, hot_blocks: usize, target: *const LayerTarget) void {
        self.head = INVALID_SLOT;
        self.tail = INVALID_SLOT;
        self.free_top = hot_blocks;
        // Pop in ascending order 0, 1, 2, ... so seq_len <= kv_hot_tokens keeps blk_to_slot[b] == b.
        for (0..hot_blocks) |i| {
            self.free_slots[i] = @intCast(hot_blocks - 1 - i);
            self.slot_to_blk[i] = INVALID_SLOT;
            self.slot_prev[i] = INVALID_SLOT;
            self.slot_next[i] = INVALID_SLOT;
            self.slot_dirty[i] = false;
            self.slot_pin_epoch[i] = 0;
        }
        @memset(self.blk_to_slot, INVALID_SLOT);
        @memset(self.blk_spilled, false);
        @memset(target.blk_to_slot_ptr[0..target.blk_to_slot_cap], INVALID_SLOT);
        self.latest_blk = 0;
        self.has_latest = false;
        self.has_evicted = false;
    }

    inline fn unlink(self: *LayerLru, slot: u32) void {
        const s: usize = @intCast(slot);
        const prev = self.slot_prev[s];
        const next = self.slot_next[s];
        if (prev != INVALID_SLOT) {
            self.slot_next[@intCast(prev)] = next;
        } else {
            self.head = next;
        }
        if (next != INVALID_SLOT) {
            self.slot_prev[@intCast(next)] = prev;
        } else {
            self.tail = prev;
        }
        self.slot_prev[s] = INVALID_SLOT;
        self.slot_next[s] = INVALID_SLOT;
    }

    inline fn pushHead(self: *LayerLru, slot: u32) void {
        const s: usize = @intCast(slot);
        self.slot_prev[s] = INVALID_SLOT;
        self.slot_next[s] = self.head;
        if (self.head != INVALID_SLOT) {
            self.slot_prev[@intCast(self.head)] = slot;
        } else {
            self.tail = slot;
        }
        self.head = slot;
    }

    inline fn moveToHead(self: *LayerLru, slot: u32) void {
        if (self.head == slot) return;
        self.unlink(slot);
        self.pushHead(slot);
    }

    inline fn isStaticPinned(self: *const LayerLru, blk: u32, sink_blocks: usize, recent_blocks: usize) bool {
        if (blk < sink_blocks) return true;
        if (!self.has_latest) return false;
        const win_start: usize = (@as(usize, self.latest_blk) + 1) -| recent_blocks;
        return @as(usize, blk) >= win_start;
    }
};

var spill_seq = std.atomic.Value(u64).init(1);

pub fn alignHotTokens(raw_hot_tokens: usize) usize {
    if (raw_hot_tokens == 0) return 0;
    return std.mem.alignForward(usize, raw_hot_tokens, BLOCK_TOKENS);
}

/// Phase 2B MFlash-Metal: O(1) LRU hot-block pool in `storageModeShared` unified memory +
/// unlinked APFS `F_NOCACHE` spill file (`0-ULP` lossless cold storage for 256K-1M contexts).
pub const MFlashKvStore = struct {
    allocator: std.mem.Allocator,
    num_layers: usize,
    n_kv_heads: usize,
    head_dim: usize,
    n_groups: usize,
    elem_bytes: usize,
    kv_precision: KvPrecision,
    hot_tokens: usize,
    hot_blocks: usize,
    sink_blocks: usize,
    recent_blocks: usize,
    kv_block_bytes: usize,
    sc_block_bytes: usize,
    block_disk_bytes: usize,

    spill_fd: ?std.posix.fd_t = null,
    scratch_io: []u8,
    jobs_spill: []IoJob,
    jobs_reload: []IoJob,
    tmp_seen_stamp: []u32,
    tmp_req_blks: []u32,
    tmp_stamp: u32 = 1,
    epoch: u64 = 1,

    hits: u64 = 0,
    misses: u64 = 0,
    spills: u64 = 0,
    reloads: u64 = 0,

    targets: []LayerTarget,
    layers: []LayerLru,

    pub fn init(
        allocator: std.mem.Allocator,
        cfg: *const Qwen4Config,
        num_layers: usize,
        kv_precision: KvPrecision,
        hot_tokens_in: usize,
        logical_cap_tokens: usize,
        targets_in: []const LayerTarget,
    ) !MFlashKvStore {
        std.debug.assert(num_layers > 0);
        std.debug.assert(targets_in.len == num_layers);
        const hot_tokens = alignHotTokens(hot_tokens_in);
        std.debug.assert(hot_tokens >= BLOCK_TOKENS);
        const hot_blocks = hot_tokens / BLOCK_TOKENS;

        const elem_bytes: usize = if (kv_precision == .i8) 1 else @sizeOf(f32);
        const n_groups: usize = if (kv_precision == .i8) (cfg.head_dim + 63) / 64 else 0;
        const n_kv = cfg.num_key_value_heads;
        const kv_block_bytes = BLOCK_TOKENS * cfg.head_dim * elem_bytes;
        const sc_block_bytes = if (kv_precision == .i8) BLOCK_TOKENS * n_groups * @sizeOf(f16) else 0;
        const block_disk_bytes = n_kv * (2 * kv_block_bytes + 2 * sc_block_bytes);

        const logical_cap = @max(@as(usize, 1), (logical_cap_tokens + BLOCK_TOKENS - 1) / BLOCK_TOKENS);

        const targets = try allocator.dupe(LayerTarget, targets_in);
        errdefer allocator.free(targets);

        const scratch_io = try allocator.alloc(u8, block_disk_bytes);
        errdefer allocator.free(scratch_io);

        const jobs_spill = try allocator.alloc(IoJob, hot_blocks);
        errdefer allocator.free(jobs_spill);
        const jobs_reload = try allocator.alloc(IoJob, hot_blocks);
        errdefer allocator.free(jobs_reload);

        const init_stamp_cap = @max(logical_cap, targets[0].blk_to_slot_cap);
        const tmp_seen_stamp = try allocator.alloc(u32, init_stamp_cap);
        errdefer allocator.free(tmp_seen_stamp);
        @memset(tmp_seen_stamp, 0);
        const tmp_req_blks = try allocator.alloc(u32, init_stamp_cap);
        errdefer allocator.free(tmp_req_blks);

        const layers = try allocator.alloc(LayerLru, num_layers);
        var built: usize = 0;
        errdefer {
            for (0..built) |i| layers[i].deinit(allocator);
            allocator.free(layers);
        }

        for (0..num_layers) |li| {
            const cap = @max(logical_cap, targets[li].blk_to_slot_cap);
            const slot_to_blk = try allocator.alloc(u32, hot_blocks);
            errdefer allocator.free(slot_to_blk);
            const slot_prev = try allocator.alloc(u32, hot_blocks);
            errdefer allocator.free(slot_prev);
            const slot_next = try allocator.alloc(u32, hot_blocks);
            errdefer allocator.free(slot_next);
            const free_slots = try allocator.alloc(u32, hot_blocks);
            errdefer allocator.free(free_slots);
            const slot_dirty = try allocator.alloc(bool, hot_blocks);
            errdefer allocator.free(slot_dirty);
            const slot_pin_epoch = try allocator.alloc(u64, hot_blocks);
            errdefer allocator.free(slot_pin_epoch);
            const blk_to_slot = try allocator.alloc(u32, cap);
            errdefer allocator.free(blk_to_slot);
            const blk_spilled = try allocator.alloc(bool, cap);
            errdefer allocator.free(blk_spilled);

            layers[li] = .{
                .slot_to_blk = slot_to_blk,
                .slot_prev = slot_prev,
                .slot_next = slot_next,
                .free_slots = free_slots,
                .free_top = hot_blocks,
                .head = INVALID_SLOT,
                .tail = INVALID_SLOT,
                .slot_dirty = slot_dirty,
                .slot_pin_epoch = slot_pin_epoch,
                .blk_to_slot = blk_to_slot,
                .blk_spilled = blk_spilled,
                .logical_cap = cap,
                .latest_blk = 0,
                .has_latest = false,
                .has_evicted = false,
            };
            layers[li].resetState(hot_blocks, &targets[li]);
            built += 1;
        }

        return .{
            .allocator = allocator,
            .num_layers = num_layers,
            .n_kv_heads = n_kv,
            .head_dim = cfg.head_dim,
            .n_groups = n_groups,
            .elem_bytes = elem_bytes,
            .kv_precision = kv_precision,
            .hot_tokens = hot_tokens,
            .hot_blocks = hot_blocks,
            .sink_blocks = DEFAULT_SINK_BLOCKS,
            .recent_blocks = DEFAULT_RECENT_BLOCKS,
            .kv_block_bytes = kv_block_bytes,
            .sc_block_bytes = sc_block_bytes,
            .block_disk_bytes = block_disk_bytes,
            .spill_fd = null,
            .scratch_io = scratch_io,
            .jobs_spill = jobs_spill,
            .jobs_reload = jobs_reload,
            .tmp_seen_stamp = tmp_seen_stamp,
            .tmp_req_blks = tmp_req_blks,
            .targets = targets,
            .layers = layers,
        };
    }

    pub fn deinit(self: *MFlashKvStore) void {
        if (self.spill_fd) |fd| {
            _ = std.c.close(fd);
            self.spill_fd = null;
        }
        for (self.layers) |*l| l.deinit(self.allocator);
        self.allocator.free(self.layers);
        self.allocator.free(self.targets);
        self.allocator.free(self.tmp_req_blks);
        self.allocator.free(self.tmp_seen_stamp);
        self.allocator.free(self.jobs_reload);
        self.allocator.free(self.jobs_spill);
        self.allocator.free(self.scratch_io);
    }

    pub fn reset(self: *MFlashKvStore) void {
        if (self.spill_fd) |fd| {
            _ = std.c.close(fd);
            self.spill_fd = null;
        }
        for (self.layers, 0..) |*l, li| {
            l.resetState(self.hot_blocks, &self.targets[li]);
        }
        self.epoch = 1;
        self.hits = 0;
        self.misses = 0;
        self.spills = 0;
        self.reloads = 0;
    }

    pub fn resetStats(self: *MFlashKvStore) void {
        self.hits = 0;
        self.misses = 0;
        self.spills = 0;
        self.reloads = 0;
    }

    pub fn hasSpillFile(self: *const MFlashKvStore) bool {
        return self.spill_fd != null;
    }

    pub fn hasAnyEviction(self: *const MFlashKvStore) bool {
        for (self.layers) |*l| {
            if (l.has_evicted) return true;
        }
        return false;
    }

    pub fn allPrefixBlocksResident(self: *const MFlashKvStore, layer_idx: usize, num_blks: usize) bool {
        if (num_blks == 0) return true;
        if (num_blks > self.hot_blocks) return false;
        const l = &self.layers[layer_idx];
        if (l.has_evicted) return false;
        if (num_blks > l.logical_cap) return false;
        for (l.blk_to_slot[0..num_blks]) |s| {
            if (s == INVALID_SLOT) return false;
        }
        return true;
    }

    pub fn ensureLogicalBlocks(
        self: *MFlashKvStore,
        new_cap_tokens: usize,
        new_targets: []const LayerTarget,
    ) !void {
        std.debug.assert(new_targets.len == self.num_layers);
        const need_blks = @max(@as(usize, 1), (new_cap_tokens + BLOCK_TOKENS - 1) / BLOCK_TOKENS);
        var max_want_cap: usize = need_blks;
        for (0..self.num_layers) |li| {
            self.targets[li] = new_targets[li];
            const t = &self.targets[li];
            const l = &self.layers[li];
            const want_cap = @max(need_blks, t.blk_to_slot_cap);
            if (want_cap > max_want_cap) max_want_cap = want_cap;
            if (want_cap > l.logical_cap) {
                const new_map = try self.allocator.alloc(u32, want_cap);
                errdefer self.allocator.free(new_map);
                const new_spilled = try self.allocator.alloc(bool, want_cap);
                @memcpy(new_map[0..l.logical_cap], l.blk_to_slot);
                @memset(new_map[l.logical_cap..], INVALID_SLOT);
                @memcpy(new_spilled[0..l.logical_cap], l.blk_spilled);
                @memset(new_spilled[l.logical_cap..], false);
                self.allocator.free(l.blk_to_slot);
                self.allocator.free(l.blk_spilled);
                l.blk_to_slot = new_map;
                l.blk_spilled = new_spilled;
                l.logical_cap = want_cap;
            }
            const sync_n = @min(t.blk_to_slot_cap, l.logical_cap);
            @memcpy(t.blk_to_slot_ptr[0..sync_n], l.blk_to_slot[0..sync_n]);
            if (t.blk_to_slot_cap > sync_n) {
                @memset(t.blk_to_slot_ptr[sync_n..t.blk_to_slot_cap], INVALID_SLOT);
            }
        }
        if (max_want_cap > self.tmp_seen_stamp.len) {
            const new_stamps = try self.allocator.alloc(u32, max_want_cap);
            errdefer self.allocator.free(new_stamps);
            const new_req = try self.allocator.alloc(u32, max_want_cap);
            @memset(new_stamps, 0);
            self.allocator.free(self.tmp_seen_stamp);
            self.allocator.free(self.tmp_req_blks);
            self.tmp_seen_stamp = new_stamps;
            self.tmp_req_blks = new_req;
            self.tmp_stamp = 1;
        }
    }

    pub fn shrinkLogicalBlocks(
        self: *MFlashKvStore,
        new_cap_tokens: usize,
        new_targets: []const LayerTarget,
    ) !void {
        std.debug.assert(new_targets.len == self.num_layers);
        const need_blks = @max(@as(usize, 1), (new_cap_tokens + BLOCK_TOKENS - 1) / BLOCK_TOKENS);
        var max_want_cap: usize = need_blks;
        for (0..self.num_layers) |li| {
            self.targets[li] = new_targets[li];
            const t = &self.targets[li];
            const l = &self.layers[li];
            const want_cap = @max(need_blks, t.blk_to_slot_cap);
            if (want_cap > max_want_cap) max_want_cap = want_cap;
            if (want_cap < l.logical_cap) {
                const new_map = try self.allocator.alloc(u32, want_cap);
                errdefer self.allocator.free(new_map);
                const new_spilled = try self.allocator.alloc(bool, want_cap);
                self.allocator.free(l.blk_to_slot);
                self.allocator.free(l.blk_spilled);
                l.blk_to_slot = new_map;
                l.blk_spilled = new_spilled;
                l.logical_cap = want_cap;
            }
            l.resetState(self.hot_blocks, t);
        }
        if (max_want_cap < self.tmp_seen_stamp.len) {
            const new_stamps = try self.allocator.alloc(u32, max_want_cap);
            errdefer self.allocator.free(new_stamps);
            const new_req = try self.allocator.alloc(u32, max_want_cap);
            @memset(new_stamps, 0);
            self.allocator.free(self.tmp_seen_stamp);
            self.allocator.free(self.tmp_req_blks);
            self.tmp_seen_stamp = new_stamps;
            self.tmp_req_blks = new_req;
            self.tmp_stamp = 1;
        }
    }

    pub fn beginCollect(self: *MFlashKvStore) u32 {
        if (self.tmp_stamp == std.math.maxInt(u32)) {
            @memset(self.tmp_seen_stamp, 0);
            self.tmp_stamp = 1;
        } else {
            self.tmp_stamp += 1;
        }
        return self.tmp_stamp;
    }

    pub fn collectRangeCountAdded(self: *MFlashKvStore, stamp: u32, blk_beg: usize, blk_end: usize) usize {
        var added: usize = 0;
        for (blk_beg..blk_end) |b| {
            if (b < self.tmp_seen_stamp.len and self.tmp_seen_stamp[b] != stamp) {
                added += 1;
            }
        }
        return added;
    }

    pub fn commitRangeCollect(self: *MFlashKvStore, stamp: u32, cnt: *usize, blk_beg: usize, blk_end: usize) void {
        for (blk_beg..blk_end) |b| {
            if (b < self.tmp_seen_stamp.len and self.tmp_seen_stamp[b] != stamp) {
                self.tmp_seen_stamp[b] = stamp;
                self.tmp_req_blks[cnt.*] = @intCast(b);
                cnt.* += 1;
            }
        }
    }

    pub fn needsSyncForEnsure(self: *const MFlashKvStore, layer_idx: usize, block_ids: []const u32) bool {
        const l = &self.layers[layer_idx];
        for (block_ids) |b| {
            if (b >= l.logical_cap or l.blk_to_slot[b] == INVALID_SLOT) return true;
        }
        return false;
    }

    pub fn updateTargets(self: *MFlashKvStore, new_targets: []const LayerTarget) void {
        std.debug.assert(new_targets.len == self.num_layers);
        for (0..self.num_layers) |li| {
            self.targets[li] = new_targets[li];
            const t = &self.targets[li];
            const l = &self.layers[li];
            const sync_n = @min(t.blk_to_slot_cap, l.logical_cap);
            @memcpy(t.blk_to_slot_ptr[0..sync_n], l.blk_to_slot[0..sync_n]);
            if (t.blk_to_slot_cap > sync_n) {
                @memset(t.blk_to_slot_ptr[sync_n..t.blk_to_slot_cap], INVALID_SLOT);
            }
        }
    }

    /// Invalidates any logical MFlash blocks strictly beyond `new_pos` (used by `restoreStateTo`
    /// and `restorePrefixCheckpoint`). Tokens within `[0, new_pos)` stay 100% intact in RAM/disk.
    pub fn invalidateBlocksFromPos(self: *MFlashKvStore, new_pos: usize) void {
        if (new_pos == 0) {
            self.reset();
            return;
        }
        const max_valid_blk: u32 = @intCast((new_pos - 1) / BLOCK_TOKENS);
        for (0..self.num_layers) |li| {
            const l = &self.layers[li];
            const t = &self.targets[li];
            for (0..self.hot_blocks) |si| {
                const blk = l.slot_to_blk[si];
                if (blk != INVALID_SLOT and blk > max_valid_blk) {
                    const s_u32: u32 = @intCast(si);
                    l.unlink(s_u32);
                    l.slot_to_blk[si] = INVALID_SLOT;
                    l.slot_dirty[si] = false;
                    l.slot_pin_epoch[si] = 0;
                    l.free_slots[l.free_top] = s_u32;
                    l.free_top += 1;
                    if (blk < l.logical_cap) l.blk_to_slot[blk] = INVALID_SLOT;
                    if (blk < t.blk_to_slot_cap) t.blk_to_slot_ptr[blk] = INVALID_SLOT;
                }
            }
            const clear_from = @min(@as(usize, max_valid_blk) + 1, l.logical_cap);
            if (clear_from < l.logical_cap) {
                @memset(l.blk_spilled[clear_from..], false);
            }
            l.latest_blk = max_valid_blk;
            l.has_latest = true;
            if (l.has_evicted and new_pos <= self.hot_tokens) {
                var all_id = true;
                for (0..clear_from) |b| {
                    if (l.blk_spilled[b] or l.blk_to_slot[b] != @as(u32, @intCast(b))) {
                        all_id = false;
                        break;
                    }
                }
                if (all_id) l.has_evicted = false;
            }
        }
    }

    pub fn needsSyncForWrite(self: *const MFlashKvStore, layer_idx: usize, blk_beg: usize, blk_end: usize) bool {
        const l = &self.layers[layer_idx];
        if (blk_beg >= blk_end) return false;
        var missing: usize = 0;
        for (blk_beg..blk_end) |b| {
            if (b >= l.logical_cap or l.blk_to_slot[b] == INVALID_SLOT) {
                missing += 1;
                if (b < l.logical_cap and l.blk_spilled[b]) return true;
            }
        }
        return missing > l.free_top;
    }

    pub fn prepareBlocksForWrite(
        self: *MFlashKvStore,
        layer_idx: usize,
        blk_beg: usize,
        blk_end: usize,
    ) !void {
        if (blk_beg >= blk_end) return;
        const count = blk_end - blk_beg;
        if (count > self.hot_blocks) return error.HotPoolCapacityExceeded;
        const l = &self.layers[layer_idx];
        const t = &self.targets[layer_idx];
        if (blk_end > l.logical_cap or blk_end > t.blk_to_slot_cap) return error.LogicalBlockOutOfRange;

        self.epoch += 1;
        const cur_epoch = self.epoch;

        for (blk_beg..blk_end) |b| {
            const slot = l.blk_to_slot[b];
            if (slot != INVALID_SLOT) {
                self.hits += 1;
                l.slot_pin_epoch[@intCast(slot)] = cur_epoch;
                l.slot_dirty[@intCast(slot)] = true;
                l.moveToHead(slot);
            }
        }

        var n_spill: usize = 0;
        var n_reload: usize = 0;
        for (blk_beg..blk_end) |b| {
            if (l.blk_to_slot[b] != INVALID_SLOT) continue;
            self.misses += 1;

            const slot = try self.allocVictimSlot(layer_idx, cur_epoch);
            const s_idx: usize = @intCast(slot);
            const old_blk = l.slot_to_blk[s_idx];
            if (old_blk != INVALID_SLOT) {
                if (l.slot_dirty[s_idx]) {
                    self.jobs_spill[n_spill] = .{ .blk = old_blk, .slot = slot };
                    n_spill += 1;
                }
                l.blk_to_slot[old_blk] = INVALID_SLOT;
                t.blk_to_slot_ptr[old_blk] = INVALID_SLOT;
                l.has_evicted = true;
            }
            const b_u32: u32 = @intCast(b);
            l.slot_to_blk[s_idx] = b_u32;
            l.blk_to_slot[b] = slot;
            t.blk_to_slot_ptr[b] = slot;
            l.slot_dirty[s_idx] = true;
            l.slot_pin_epoch[s_idx] = cur_epoch;
            l.pushHead(slot);

            if (l.blk_spilled[b]) {
                self.jobs_reload[n_reload] = .{ .blk = b_u32, .slot = slot };
                n_reload += 1;
            }
        }

        if (n_spill > 0) {
            try self.flushSpillJobs(layer_idx, self.jobs_spill[0..n_spill]);
        }
        if (n_reload > 0) {
            try self.executeReloadJobs(layer_idx, self.jobs_reload[0..n_reload]);
        }

        const last_b: u32 = @intCast(blk_end - 1);
        if (!l.has_latest or last_b > l.latest_blk) {
            l.latest_blk = last_b;
            l.has_latest = true;
        }
    }

    pub fn ensureBlocksResident(self: *MFlashKvStore, layer_idx: usize, block_ids: []const u32) !void {
        if (block_ids.len == 0) return;
        const l = &self.layers[layer_idx];
        const t = &self.targets[layer_idx];

        self.epoch += 1;
        const cur_epoch = self.epoch;
        var pinned_in_req: usize = 0;

        for (block_ids) |b| {
            if (b >= l.logical_cap or b >= t.blk_to_slot_cap) return error.LogicalBlockOutOfRange;
            const slot = l.blk_to_slot[b];
            if (slot != INVALID_SLOT) {
                const s_idx: usize = @intCast(slot);
                if (l.slot_pin_epoch[s_idx] != cur_epoch) {
                    pinned_in_req += 1;
                    if (pinned_in_req > self.hot_blocks) return error.HotPoolCapacityExceeded;
                    l.slot_pin_epoch[s_idx] = cur_epoch;
                    l.moveToHead(slot);
                    self.hits += 1;
                }
            }
        }

        var n_spill: usize = 0;
        var n_reload: usize = 0;
        for (block_ids) |b| {
            if (l.blk_to_slot[b] != INVALID_SLOT) continue;
            pinned_in_req += 1;
            if (pinned_in_req > self.hot_blocks) return error.HotPoolCapacityExceeded;
            self.misses += 1;

            const slot = try self.allocVictimSlot(layer_idx, cur_epoch);
            const s_idx: usize = @intCast(slot);
            const old_blk = l.slot_to_blk[s_idx];
            if (old_blk != INVALID_SLOT) {
                if (l.slot_dirty[s_idx]) {
                    self.jobs_spill[n_spill] = .{ .blk = old_blk, .slot = slot };
                    n_spill += 1;
                }
                l.blk_to_slot[old_blk] = INVALID_SLOT;
                t.blk_to_slot_ptr[old_blk] = INVALID_SLOT;
                l.has_evicted = true;
            }
            l.slot_to_blk[s_idx] = b;
            l.blk_to_slot[b] = slot;
            t.blk_to_slot_ptr[b] = slot;
            l.slot_dirty[s_idx] = false;
            l.slot_pin_epoch[s_idx] = cur_epoch;
            l.pushHead(slot);

            if (l.blk_spilled[b]) {
                self.jobs_reload[n_reload] = .{ .blk = b, .slot = slot };
                n_reload += 1;
            }
        }

        if (n_spill > 0) {
            try self.flushSpillJobs(layer_idx, self.jobs_spill[0..n_spill]);
        }
        if (n_reload > 0) {
            try self.executeReloadJobs(layer_idx, self.jobs_reload[0..n_reload]);
        }
    }

    fn allocVictimSlot(self: *MFlashKvStore, layer_idx: usize, cur_epoch: u64) !u32 {
        const l = &self.layers[layer_idx];
        if (l.free_top > 0) {
            l.free_top -= 1;
            return l.free_slots[l.free_top];
        }

        // Tier 2: LRU from tail honoring both cur_epoch pin and sink + recent block pins.
        var cur = l.tail;
        while (cur != INVALID_SLOT) {
            const s_idx: usize = @intCast(cur);
            if (l.slot_pin_epoch[s_idx] != cur_epoch) {
                const blk = l.slot_to_blk[s_idx];
                if (blk == INVALID_SLOT or !l.isStaticPinned(blk, self.sink_blocks, self.recent_blocks)) {
                    l.unlink(cur);
                    return cur;
                }
            }
            cur = l.slot_prev[s_idx];
        }

        // Tier 3: graceful fallback when hot_blocks <= sink_blocks + recent_blocks + active_req.
        cur = l.tail;
        while (cur != INVALID_SLOT) {
            const s_idx: usize = @intCast(cur);
            if (l.slot_pin_epoch[s_idx] != cur_epoch) {
                l.unlink(cur);
                return cur;
            }
            cur = l.slot_prev[s_idx];
        }

        return error.HotPoolCapacityExceeded;
    }

    inline fn fileOffset(self: *const MFlashKvStore, layer_idx: usize, blk: u32) u64 {
        return (@as(u64, blk) * @as(u64, self.num_layers) + @as(u64, layer_idx)) * @as(u64, self.block_disk_bytes);
    }

    fn ensureSpillFd(self: *MFlashKvStore) !std.posix.fd_t {
        if (self.spill_fd) |fd| return fd;
        const env_tmp: []const u8 = if (std.c.getenv("TMPDIR")) |p|
            std.mem.sliceTo(p, 0)
        else
            "/tmp";
        const trimmed = std.mem.trimEnd(u8, env_tmp, "/");
        const base_dir = if (trimmed.len > 0) trimmed else "/tmp";
        const pid: u32 = @intCast(@as(u32, @bitCast(std.c.getpid())));

        var path_buf: [512]u8 = undefined;
        var attempt: usize = 0;
        while (attempt < 64) : (attempt += 1) {
            const seq = spill_seq.fetchAdd(1, .monotonic);
            const slice = std.fmt.bufPrint(&path_buf, "{s}/refract-mflash-{d}-{d}.bin\x00", .{ base_dir, pid, seq }) catch
                std.fmt.bufPrint(&path_buf, "/tmp/refract-mflash-{d}-{d}.bin\x00", .{ pid, seq }) catch unreachable;
            const path_z: [:0]const u8 = slice[0 .. slice.len - 1 :0];
            const flags = std.c.O{
                .ACCMODE = .RDWR,
                .CREAT = true,
                .EXCL = true,
                .CLOEXEC = true,
            };
            const fd = std.c.open(path_z.ptr, flags, @as(std.c.mode_t, 0o600));
            if (fd >= 0) {
                _ = std.c.unlink(path_z.ptr);
                if (comptime builtin.os.tag == .macos) {
                    _ = std.c.fcntl(fd, std.c.F.NOCACHE, @as(c_int, 1));
                }
                self.spill_fd = fd;
                return fd;
            }
            if (std.c.errno(fd) != .EXIST) {
                return error.SpillFileOpenFailed;
            }
        }
        return error.SpillFileOpenFailed;
    }

    fn packSlotToBuf(self: *const MFlashKvStore, layer_idx: usize, slot: u32, dst: []u8) void {
        const t = &self.targets[layer_idx];
        const s: usize = @intCast(slot);
        var pos: usize = 0;
        for (0..self.n_kv_heads) |h| {
            const src_off = (h * self.hot_blocks + s) * self.kv_block_bytes;
            @memcpy(dst[pos..][0..self.kv_block_bytes], t.k_ptr[src_off..][0..self.kv_block_bytes]);
            pos += self.kv_block_bytes;
        }
        for (0..self.n_kv_heads) |h| {
            const src_off = (h * self.hot_blocks + s) * self.kv_block_bytes;
            @memcpy(dst[pos..][0..self.kv_block_bytes], t.v_ptr[src_off..][0..self.kv_block_bytes]);
            pos += self.kv_block_bytes;
        }
        if (self.sc_block_bytes > 0) {
            const ks = t.ks_ptr.?;
            const vs = t.vs_ptr.?;
            for (0..self.n_kv_heads) |h| {
                const src_off = (h * self.hot_blocks + s) * self.sc_block_bytes;
                @memcpy(dst[pos..][0..self.sc_block_bytes], ks[src_off..][0..self.sc_block_bytes]);
                pos += self.sc_block_bytes;
            }
            for (0..self.n_kv_heads) |h| {
                const src_off = (h * self.hot_blocks + s) * self.sc_block_bytes;
                @memcpy(dst[pos..][0..self.sc_block_bytes], vs[src_off..][0..self.sc_block_bytes]);
                pos += self.sc_block_bytes;
            }
        }
    }

    fn unpackBufToSlot(self: *const MFlashKvStore, layer_idx: usize, slot: u32, src: []const u8) void {
        const t = &self.targets[layer_idx];
        const s: usize = @intCast(slot);
        var pos: usize = 0;
        for (0..self.n_kv_heads) |h| {
            const dst_off = (h * self.hot_blocks + s) * self.kv_block_bytes;
            @memcpy(t.k_ptr[dst_off..][0..self.kv_block_bytes], src[pos..][0..self.kv_block_bytes]);
            pos += self.kv_block_bytes;
        }
        for (0..self.n_kv_heads) |h| {
            const dst_off = (h * self.hot_blocks + s) * self.kv_block_bytes;
            @memcpy(t.v_ptr[dst_off..][0..self.kv_block_bytes], src[pos..][0..self.kv_block_bytes]);
            pos += self.kv_block_bytes;
        }
        if (self.sc_block_bytes > 0) {
            const ks = t.ks_ptr.?;
            const vs = t.vs_ptr.?;
            for (0..self.n_kv_heads) |h| {
                const dst_off = (h * self.hot_blocks + s) * self.sc_block_bytes;
                @memcpy(ks[dst_off..][0..self.sc_block_bytes], src[pos..][0..self.sc_block_bytes]);
                pos += self.sc_block_bytes;
            }
            for (0..self.n_kv_heads) |h| {
                const dst_off = (h * self.hot_blocks + s) * self.sc_block_bytes;
                @memcpy(vs[dst_off..][0..self.sc_block_bytes], src[pos..][0..self.sc_block_bytes]);
                pos += self.sc_block_bytes;
            }
        }
    }

    fn flushSpillJobs(self: *MFlashKvStore, layer_idx: usize, jobs: []const IoJob) !void {
        const fd = try self.ensureSpillFd();
        const l = &self.layers[layer_idx];

        if (jobs.len == 1) {
            const j = jobs[0];
            self.packSlotToBuf(layer_idx, j.slot, self.scratch_io);
            try pwriteAll(fd, self.fileOffset(layer_idx, j.blk), self.scratch_io);
            l.blk_spilled[j.blk] = true;
            self.spills += 1;
            return;
        }

        const n_threads = @min(@as(usize, 8), jobs.len);
        const batch_scratch = try self.allocator.alloc(u8, n_threads * self.block_disk_bytes);
        defer self.allocator.free(batch_scratch);

        var next_job = std.atomic.Value(usize).init(0);
        var failed = std.atomic.Value(bool).init(false);
        const Ctx = struct {
            store: *const MFlashKvStore,
            fd: std.posix.fd_t,
            layer_idx: usize,
            jobs: []const IoJob,
            scratch: []u8,
            next_job: *std.atomic.Value(usize),
            failed: *std.atomic.Value(bool),

            fn run(ctx: *@This(), tid: usize) void {
                const my_buf = ctx.scratch[tid * ctx.store.block_disk_bytes ..][0..ctx.store.block_disk_bytes];
                while (true) {
                    const idx = ctx.next_job.fetchAdd(1, .monotonic);
                    if (idx >= ctx.jobs.len or ctx.failed.load(.monotonic)) break;
                    const j = ctx.jobs[idx];
                    ctx.store.packSlotToBuf(ctx.layer_idx, j.slot, my_buf);
                    pwriteAll(ctx.fd, ctx.store.fileOffset(ctx.layer_idx, j.blk), my_buf) catch {
                        ctx.failed.store(true, .monotonic);
                        return;
                    };
                }
            }
        };
        var ctx = Ctx{
            .store = self,
            .fd = fd,
            .layer_idx = layer_idx,
            .jobs = jobs,
            .scratch = batch_scratch,
            .next_job = &next_job,
            .failed = &failed,
        };
        const Helper = struct {
            fn entry(c: *Ctx, tid: usize) void {
                c.run(tid);
            }
        };
        var threads: [7]?std.Thread = @splat(null);
        for (0..n_threads - 1) |ti| {
            threads[ti] = std.Thread.spawn(.{}, Helper.entry, .{ &ctx, ti + 1 }) catch null;
        }
        ctx.run(0);
        for (0..n_threads - 1) |ti| {
            if (threads[ti]) |th| th.join();
        }
        if (failed.load(.monotonic)) return error.SpillWriteFailed;
        for (jobs) |j| l.blk_spilled[j.blk] = true;
        self.spills += jobs.len;
    }

    fn executeReloadJobs(self: *MFlashKvStore, layer_idx: usize, jobs: []const IoJob) !void {
        const fd = self.spill_fd orelse return error.MissingSpillFile;

        if (jobs.len == 1) {
            const j = jobs[0];
            try preadAll(fd, self.fileOffset(layer_idx, j.blk), self.scratch_io);
            self.unpackBufToSlot(layer_idx, j.slot, self.scratch_io);
            self.reloads += 1;
            return;
        }

        const n_threads = @min(@as(usize, 8), jobs.len);
        const batch_scratch = try self.allocator.alloc(u8, n_threads * self.block_disk_bytes);
        defer self.allocator.free(batch_scratch);

        var next_job = std.atomic.Value(usize).init(0);
        var failed = std.atomic.Value(bool).init(false);
        const Ctx = struct {
            store: *const MFlashKvStore,
            fd: std.posix.fd_t,
            layer_idx: usize,
            jobs: []const IoJob,
            scratch: []u8,
            next_job: *std.atomic.Value(usize),
            failed: *std.atomic.Value(bool),

            fn run(ctx: *@This(), tid: usize) void {
                const my_buf = ctx.scratch[tid * ctx.store.block_disk_bytes ..][0..ctx.store.block_disk_bytes];
                while (true) {
                    const idx = ctx.next_job.fetchAdd(1, .monotonic);
                    if (idx >= ctx.jobs.len or ctx.failed.load(.monotonic)) break;
                    const j = ctx.jobs[idx];
                    preadAll(ctx.fd, ctx.store.fileOffset(ctx.layer_idx, j.blk), my_buf) catch {
                        ctx.failed.store(true, .monotonic);
                        return;
                    };
                    ctx.store.unpackBufToSlot(ctx.layer_idx, j.slot, my_buf);
                }
            }
        };
        var ctx = Ctx{
            .store = self,
            .fd = fd,
            .layer_idx = layer_idx,
            .jobs = jobs,
            .scratch = batch_scratch,
            .next_job = &next_job,
            .failed = &failed,
        };
        const Helper = struct {
            fn entry(c: *Ctx, tid: usize) void {
                c.run(tid);
            }
        };
        var threads: [7]?std.Thread = @splat(null);
        for (0..n_threads - 1) |ti| {
            threads[ti] = std.Thread.spawn(.{}, Helper.entry, .{ &ctx, ti + 1 }) catch null;
        }
        ctx.run(0);
        for (0..n_threads - 1) |ti| {
            if (threads[ti]) |th| th.join();
        }
        if (failed.load(.monotonic)) return error.SpillReadFailed;
        self.reloads += jobs.len;
    }

    inline fn fieldDiskOffsetInBlock(self: *const MFlashKvStore, field: FieldKind, head: usize) usize {
        return switch (field) {
            .k_cache => head * self.kv_block_bytes,
            .v_cache => (self.n_kv_heads + head) * self.kv_block_bytes,
            .k_scales => (2 * self.n_kv_heads) * self.kv_block_bytes + head * self.sc_block_bytes,
            .v_scales => (2 * self.n_kv_heads) * self.kv_block_bytes + (self.n_kv_heads + head) * self.sc_block_bytes,
        };
    }

    inline fn fieldRamBase(self: *const MFlashKvStore, layer_idx: usize, field: FieldKind) [*]u8 {
        const t = &self.targets[layer_idx];
        return switch (field) {
            .k_cache => t.k_ptr,
            .v_cache => t.v_ptr,
            .k_scales => t.ks_ptr.?,
            .v_scales => t.vs_ptr.?,
        };
    }

    inline fn fieldRowBytes(self: *const MFlashKvStore, field: FieldKind) usize {
        return switch (field) {
            .k_cache, .v_cache => self.head_dim * self.elem_bytes,
            .k_scales, .v_scales => self.n_groups * @sizeOf(f16),
        };
    }

    /// Reads sequential logical tokens `[tok_start .. tok_end)` of `(layer_idx, field, head)`
    /// across both hot RAM slots and spilled APFS blocks into `dst` (for `kv_disk_cache.save()`).
    pub fn readLogicalFieldRange(
        self: *MFlashKvStore,
        layer_idx: usize,
        field: FieldKind,
        head: usize,
        tok_start: usize,
        tok_end: usize,
        dst: []u8,
    ) !void {
        if (tok_start >= tok_end) return;
        const l = &self.layers[layer_idx];
        const row_bytes = self.fieldRowBytes(field);
        const blk_bytes = BLOCK_TOKENS * row_bytes;
        const ram_base = self.fieldRamBase(layer_idx, field);
        const field_disk_off = self.fieldDiskOffsetInBlock(field, head);

        var cur_tok = tok_start;
        var dst_off: usize = 0;
        while (cur_tok < tok_end) {
            const blk: u32 = @intCast(cur_tok / BLOCK_TOKENS);
            const in_blk = cur_tok % BLOCK_TOKENS;
            const take_toks = @min(BLOCK_TOKENS - in_blk, tok_end - cur_tok);
            const nbytes = take_toks * row_bytes;
            const in_off = in_blk * row_bytes;

            const slot = if (blk < l.logical_cap) l.blk_to_slot[blk] else INVALID_SLOT;
            if (slot != INVALID_SLOT) {
                const src_off = (head * self.hot_blocks + @as(usize, slot)) * blk_bytes + in_off;
                @memcpy(dst[dst_off..][0..nbytes], ram_base[src_off..][0..nbytes]);
            } else {
                const fd = self.spill_fd orelse return error.MissingSpillFile;
                const off = self.fileOffset(layer_idx, blk) + @as(u64, field_disk_off + in_off);
                try preadAll(fd, off, dst[dst_off..][0..nbytes]);
            }
            cur_tok += take_toks;
            dst_off += nbytes;
        }
    }

    /// Initializes layer `(layer_idx)` hot+cold state cleanly from sequential `.rfkv` blocks
    /// during `kv_disk_cache.load()`. Hot blocks occupy fixed slots marked dirty; colder blocks
    /// are streamed straight into the APFS `F_NOCACHE` spill file.
    pub fn prepareDiskLoadLayerPlan(self: *MFlashKvStore, layer_idx: usize, seq_len: usize) void {
        const l = &self.layers[layer_idx];
        const t = &self.targets[layer_idx];
        l.resetState(self.hot_blocks, t);
        if (seq_len == 0) return;

        const num_blks = (seq_len + BLOCK_TOKENS - 1) / BLOCK_TOKENS;
        if (num_blks <= self.hot_blocks) {
            for (0..num_blks) |b| {
                const s: u32 = @intCast(b);
                l.free_top -= 1;
                const popped = l.free_slots[l.free_top];
                std.debug.assert(popped == s);
                l.slot_to_blk[b] = s;
                l.blk_to_slot[b] = popped;
                t.blk_to_slot_ptr[b] = popped;
                l.slot_dirty[b] = true;
                l.pushHead(popped);
            }
            l.latest_blk = @intCast(num_blks - 1);
            l.has_latest = true;
            l.has_evicted = false;
            return;
        }

        // seq_len > hot_tokens: keep sink + trailing hot_blocks in RAM; spill middle blocks to disk.
        const keep_sink = if (self.hot_blocks > self.sink_blocks + 2) self.sink_blocks else 0;
        const keep_tail = self.hot_blocks - keep_sink;
        const tail_start = num_blks - keep_tail;

        for (0..num_blks) |b| {
            const is_hot = (b < keep_sink) or (b >= tail_start);
            if (is_hot) {
                l.free_top -= 1;
                const s = l.free_slots[l.free_top];
                const b_u32: u32 = @intCast(b);
                l.slot_to_blk[@intCast(s)] = b_u32;
                l.blk_to_slot[b] = s;
                t.blk_to_slot_ptr[b] = s;
                l.slot_dirty[@intCast(s)] = true;
                l.pushHead(s);
            } else {
                l.blk_spilled[b] = true;
            }
        }
        l.latest_blk = @intCast(num_blks - 1);
        l.has_latest = true;
        l.has_evicted = true;
    }

    pub fn writeLoadedFieldRange(
        self: *MFlashKvStore,
        layer_idx: usize,
        field: FieldKind,
        head: usize,
        tok_start: usize,
        tok_end: usize,
        src: []const u8,
    ) !void {
        if (tok_start >= tok_end) return;
        const l = &self.layers[layer_idx];
        const row_bytes = self.fieldRowBytes(field);
        const blk_bytes = BLOCK_TOKENS * row_bytes;
        const ram_base = self.fieldRamBase(layer_idx, field);
        const field_disk_off = self.fieldDiskOffsetInBlock(field, head);

        var cur_tok = tok_start;
        var src_off: usize = 0;
        while (cur_tok < tok_end) {
            const blk: u32 = @intCast(cur_tok / BLOCK_TOKENS);
            const in_blk = cur_tok % BLOCK_TOKENS;
            const take_toks = @min(BLOCK_TOKENS - in_blk, tok_end - cur_tok);
            const nbytes = take_toks * row_bytes;
            const in_off = in_blk * row_bytes;

            const slot = l.blk_to_slot[blk];
            if (slot != INVALID_SLOT) {
                const dst_off = (head * self.hot_blocks + @as(usize, slot)) * blk_bytes + in_off;
                @memcpy(ram_base[dst_off..][0..nbytes], src[src_off..][0..nbytes]);
            } else {
                const fd = try self.ensureSpillFd();
                const off = self.fileOffset(layer_idx, blk) + @as(u64, field_disk_off + in_off);
                try pwriteAll(fd, off, src[src_off..][0..nbytes]);
            }
            cur_tok += take_toks;
            src_off += nbytes;
        }
    }

    /// Deep-copies all logical blocks `[0..seq_len)` from `src` into `self` (used when handing
    /// off a single-stream session into a `BatchSlotState`).
    pub fn cloneFrom(self: *MFlashKvStore, src: *MFlashKvStore, seq_len: usize) !void {
        std.debug.assert(self.num_layers == src.num_layers);
        std.debug.assert(self.kv_precision == src.kv_precision);
        std.debug.assert(self.head_dim == src.head_dim and self.n_kv_heads == src.n_kv_heads);
        self.reset();
        if (seq_len == 0) return;

        const num_blks = (seq_len + BLOCK_TOKENS - 1) / BLOCK_TOKENS;
        try self.ensureLogicalBlocks(seq_len, self.targets);

        for (0..self.num_layers) |li| {
            self.prepareDiskLoadLayerPlan(li, seq_len);
            const src_l = &src.layers[li];
            const dst_l = &self.layers[li];
            for (0..num_blks) |b| {
                const blk: u32 = @intCast(b);
                const src_slot = src_l.blk_to_slot[b];
                if (src_slot != INVALID_SLOT) {
                    src.packSlotToBuf(li, src_slot, self.scratch_io);
                } else {
                    const s_fd = src.spill_fd orelse return error.MissingSpillFile;
                    try preadAll(s_fd, src.fileOffset(li, blk), self.scratch_io);
                }
                const dst_slot = dst_l.blk_to_slot[b];
                if (dst_slot != INVALID_SLOT) {
                    self.unpackBufToSlot(li, dst_slot, self.scratch_io);
                } else {
                    const d_fd = try self.ensureSpillFd();
                    try pwriteAll(d_fd, self.fileOffset(li, blk), self.scratch_io);
                }
            }
        }
    }
};

fn pwriteAll(fd: std.posix.fd_t, offset: u64, src: []const u8) !void {
    var done: usize = 0;
    while (done < src.len) {
        const want = @min(@as(usize, 32 * 1024 * 1024), src.len - done);
        const rc = std.c.pwrite(fd, src[done..].ptr, want, @intCast(offset + done));
        if (rc < 0) {
            if (std.c.errno(rc) == .INTR) continue;
            return error.SpillWriteFailed;
        }
        if (rc == 0) return error.SpillWriteFailed;
        done += @intCast(rc);
    }
}

fn preadAll(fd: std.posix.fd_t, offset: u64, dst: []u8) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const want = @min(@as(usize, 32 * 1024 * 1024), dst.len - done);
        const rc = std.c.pread(fd, dst[done..].ptr, want, @intCast(offset + done));
        if (rc < 0) {
            if (std.c.errno(rc) == .INTR) continue;
            return error.SpillReadFailed;
        }
        if (rc == 0) return error.SpillReadFailed;
        done += @intCast(rc);
    }
}

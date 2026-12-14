const std = @import("std");
const Io = std.Io;
const metal = @import("../metal/mod.zig");
const wsp = @import("../conversion/wsp.zig");
const qwen38 = @import("../qwen38/mod.zig");
const config_mod = @import("config.zig");
const rfrt_io = @import("rfrt_io.zig");
const metal_kernels = @import("metal_kernels.zig");

const Sha256 = std.crypto.hash.sha2.Sha256;
const StreamingSafetensors = wsp.StreamingSafetensors;
const Device = metal.Device;
const Buffer = metal.Buffer;
const BufferSlice = metal.BufferSlice;
const Qwen4Config = config_mod.Qwen4Config;
const Qwen4KernelLib = metal_kernels.Qwen4KernelLib;
const Q4DType = rfrt_io.Q4DType;
const Q4Residency = rfrt_io.Q4Residency;
const Q4TensorEntry = rfrt_io.Q4TensorEntry;
const AFFINE_GROUP_SIZE = config_mod.AFFINE_GROUP_SIZE;
const HINT8_BLOCK_SIZE = config_mod.HINT8_BLOCK_SIZE;

const STREAM_BUF_BYTES: usize = 64 * 1024 * 1024;
const GPU_CHUNK_MAX_BYTES: usize = 64 * 1024 * 1024;

pub const ConvertOptions = struct {
    moe_hint4l: bool = false,
    include_vision: bool = true,
    /// `null` includes MTP when `dflash2_dir == null` and omits the redundant 823 MiB MTP head when DFlash-2 is embedded.
    include_mtp: ?bool = null,
};

pub const ConvertReport = struct {
    total_tensors: usize,
    gpu_tensors: usize,
    host_mmap_tensors: usize,
    gpu_bytes: u64,
    host_mmap_bytes: u64,
    file_size: u64,
    has_ple: bool,
    has_mtp: bool = false,
    mtp_norms_folded: bool = false,
    has_dflash2: bool,
    dflash2_tensors: usize,
    dflash2_bytes: u64,
    has_vision: bool,
    elapsed_ms: f64,
};

const ShardTensorLoc = struct {
    shard_idx: usize,
    dtype: SrcDType,
    rank: u8,
    dims: [5]usize,
    file_offset: u64,
    byte_len: u64,
};

const SrcDType = enum {
    f32,
    f16,
    bf16,
    u8,
    u32,
    i32,
    i64,
    u64,

    fn fromStr(s: []const u8) !SrcDType {
        if (std.mem.eql(u8, s, "F32")) return .f32;
        if (std.mem.eql(u8, s, "F16")) return .f16;
        if (std.mem.eql(u8, s, "BF16")) return .bf16;
        if (std.mem.eql(u8, s, "U8")) return .u8;
        if (std.mem.eql(u8, s, "U32")) return .u32;
        if (std.mem.eql(u8, s, "I32")) return .i32;
        if (std.mem.eql(u8, s, "I64")) return .i64;
        if (std.mem.eql(u8, s, "U64")) return .u64;
        return error.UnsupportedDType;
    }

    fn byteSize(self: SrcDType) usize {
        return switch (self) {
            .u8 => 1,
            .f16, .bf16 => 2,
            .f32, .u32, .i32 => 4,
            .i64, .u64 => 8,
        };
    }
};

const OpenShard = struct {
    file: Io.File,
    payload_offset: u64,
};

const StreamingSafetensorsIndex = struct {
    allocator: std.mem.Allocator,
    io: Io,
    shards: std.ArrayList(OpenShard) = .empty,
    tensors: std.StringHashMap(ShardTensorLoc),
    owned_names: std.ArrayList([]u8) = .empty,

    fn init(allocator: std.mem.Allocator, io: Io) StreamingSafetensorsIndex {
        return .{
            .allocator = allocator,
            .io = io,
            .tensors = std.StringHashMap(ShardTensorLoc).init(allocator),
        };
    }

    fn deinit(self: *StreamingSafetensorsIndex) void {
        for (self.shards.items) |*s| s.file.close(self.io);
        self.shards.deinit(self.allocator);
        self.tensors.deinit();
        for (self.owned_names.items) |n| self.allocator.free(n);
        self.owned_names.deinit(self.allocator);
    }

    fn addSafetensorsFile(self: *StreamingSafetensorsIndex, dir: Io.Dir, path: []const u8) !void {
        var file = try dir.openFile(self.io, path, .{});
        errdefer file.close(self.io);

        var len_buf: [8]u8 = undefined;
        try rfrt_io.readExactAt(&file, self.io, 0, &len_buf);
        const hdr_len = std.mem.readInt(u64, &len_buf, .little);
        if (hdr_len == 0 or hdr_len > 100 * 1024 * 1024) return error.InvalidHeader;

        const hdr_bytes = try self.allocator.alloc(u8, @intCast(hdr_len));
        defer self.allocator.free(hdr_bytes);
        try rfrt_io.readExactAt(&file, self.io, 8, hdr_bytes);

        const payload_offset: u64 = 8 + hdr_len;
        const shard_idx = self.shards.items.len;
        try self.shards.append(self.allocator, .{ .file = file, .payload_offset = payload_offset });

        var parsed = std.json.parseFromSlice(std.json.Value, self.allocator, hdr_bytes, .{}) catch return error.InvalidHeader;
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidHeader;

        var it = parsed.value.object.iterator();
        while (it.next()) |kv| {
            const key = kv.key_ptr.*;
            if (std.mem.eql(u8, key, "__metadata__")) continue;
            if (kv.value_ptr.* != .object) return error.InvalidHeader;
            const obj = kv.value_ptr.*.object;

            const dt_v = obj.get("dtype") orelse return error.InvalidHeader;
            if (dt_v != .string) return error.InvalidHeader;
            const dtype = try SrcDType.fromStr(dt_v.string);

            const sh_v = obj.get("shape") orelse return error.InvalidHeader;
            if (sh_v != .array or sh_v.array.items.len == 0 or sh_v.array.items.len > 5) return error.InvalidHeader;
            var dims: [5]usize = .{ 0, 0, 0, 0, 0 };
            for (sh_v.array.items, 0..) |d_v, i| {
                if (d_v != .integer or d_v.integer < 0) return error.InvalidHeader;
                dims[i] = @intCast(d_v.integer);
            }

            const off_v = obj.get("data_offsets") orelse return error.InvalidHeader;
            if (off_v != .array or off_v.array.items.len != 2) return error.InvalidHeader;
            const start: u64 = @intCast(off_v.array.items[0].integer);
            const end: u64 = @intCast(off_v.array.items[1].integer);
            if (end < start) return error.InvalidHeader;

            const name_copy = try self.allocator.dupe(u8, key);
            errdefer self.allocator.free(name_copy);
            const gop = try self.tensors.getOrPut(name_copy);
            if (gop.found_existing) {
                self.allocator.free(name_copy);
                continue;
            }
            try self.owned_names.append(self.allocator, name_copy);
            gop.value_ptr.* = .{
                .shard_idx = shard_idx,
                .dtype = dtype,
                .rank = @intCast(sh_v.array.items.len),
                .dims = dims,
                .file_offset = payload_offset + start,
                .byte_len = end - start,
            };
        }
    }

    fn openMlxDir(allocator: std.mem.Allocator, dir: Io.Dir, io: Io, dir_path: []const u8) !StreamingSafetensorsIndex {
        var idx = StreamingSafetensorsIndex.init(allocator, io);
        errdefer idx.deinit();

        const index_path = try std.fs.path.join(allocator, &.{ dir_path, "model.safetensors.index.json" });
        defer allocator.free(index_path);

        const index_bytes = try dir.readFileAlloc(io, index_path, allocator, .limited(64 * 1024 * 1024));
        defer allocator.free(index_bytes);

        var parsed = std.json.parseFromSlice(std.json.Value, allocator, index_bytes, .{}) catch return error.InvalidIndexJson;
        defer parsed.deinit();
        const wm = (parsed.value.object.get("weight_map") orelse return error.InvalidIndexJson).object;

        var seen = std.StringHashMap(void).init(allocator);
        defer seen.deinit();
        var shard_files: std.ArrayList([]const u8) = .empty;
        defer shard_files.deinit(allocator);

        var it = wm.iterator();
        while (it.next()) |kv| {
            if (kv.value_ptr.* != .string) return error.InvalidIndexJson;
            const sf = kv.value_ptr.*.string;
            const gop = try seen.getOrPut(sf);
            if (!gop.found_existing) {
                try shard_files.append(allocator, sf);
            }
        }
        std.mem.sort([]const u8, shard_files.items, {}, struct {
            fn lt(_: void, a: []const u8, b: []const u8) bool {
                return std.mem.order(u8, a, b) == .lt;
            }
        }.lt);

        for (shard_files.items) |sf| {
            const full = try std.fs.path.join(allocator, &.{ dir_path, sf });
            defer allocator.free(full);
            try idx.addSafetensorsFile(dir, full);
        }
        if (!seen.contains("model-mtp.safetensors")) {
            const mtp_path = try std.fs.path.join(allocator, &.{ dir_path, "model-mtp.safetensors" });
            defer allocator.free(mtp_path);
            idx.addSafetensorsFile(dir, mtp_path) catch |err| switch (err) {
                error.FileNotFound => {},
                else => return err,
            };
        }
        return idx;
    }

    fn get(self: *const StreamingSafetensorsIndex, name: []const u8) ?ShardTensorLoc {
        return self.tensors.get(name);
    }

    fn readSliceAt(self: *StreamingSafetensorsIndex, loc: ShardTensorLoc, rel_offset: u64, dst: []u8) !void {
        try rfrt_io.readExactAt(&self.shards.items[loc.shard_idx].file, self.io, loc.file_offset + rel_offset, dst);
    }

    fn readAlloc(self: *StreamingSafetensorsIndex, loc: ShardTensorLoc) ![]u8 {
        const buf = try self.allocator.alloc(u8, @intCast(loc.byte_len));
        errdefer self.allocator.free(buf);
        try rfrt_io.readExactAt(&self.shards.items[loc.shard_idx].file, self.io, loc.file_offset, buf);
        return buf;
    }

    fn streamCopyTo(self: *StreamingSafetensorsIndex, loc: ShardTensorLoc, dst_file: *Io.File, dst_offset: u64, scratch: []u8) !void {
        var remaining: u64 = loc.byte_len;
        var src_off: u64 = loc.file_offset;
        var out_off: u64 = dst_offset;
        while (remaining > 0) {
            const chunk: usize = @intCast(@min(remaining, @as(u64, scratch.len)));
            try rfrt_io.readExactAt(&self.shards.items[loc.shard_idx].file, self.io, src_off, scratch[0..chunk]);
            try rfrt_io.writeExactAt(dst_file, self.io, out_off, scratch[0..chunk]);
            src_off += chunk;
            out_off += chunk;
            remaining -= chunk;
        }
    }
};

const Hint8FromA8G64Job = struct {
    src_w: ShardTensorLoc,
    src_s: ShardTensorLoc,
    src_b: ShardTensorLoc,
    num_experts: usize,
    rows_per_expert: usize,
    cols: usize,
    scales_entry_idx: usize,
};

const Hint8FromBf16Job = struct {
    src_bf16: ShardTensorLoc,
    num_experts: usize,
    rows_per_expert: usize,
    cols: usize,
    scales_entry_idx: usize,
};

const ExpertFusedLayout = enum {
    /// `[E, 2 * moe_ff, D]`: rows `[0..moe_ff]` = gate, `[moe_ff..2*moe_ff]` = up.
    e_2ff_d,
    /// `[E, D, 2 * moe_ff]`: transposed, cols `[0..moe_ff]` = gate, `[moe_ff..2*moe_ff]` = up.
    e_d_2ff,
};

const FusedGateUpFromBf16Job = struct {
    src_bf16: ShardTensorLoc,
    layout: ExpertFusedLayout,
    moe_hint4l: bool = false,
    num_experts: usize,
    moe_ff: usize,
    d: usize,
    gate_scales_entry_idx: usize,
    up_weight_entry_idx: usize,
    up_scales_entry_idx: usize,
};

const TransposedExpertsFromBf16Job = struct {
    src_bf16: ShardTensorLoc,
    moe_hint4l: bool = false,
    num_experts: usize,
    rows_per_expert: usize,
    cols: usize,
    scales_entry_idx: usize,
};

const A8G64FromBf16Job = struct {
    src_bf16: ShardTensorLoc,
    rows: usize,
    cols: usize,
    scales_entry_idx: usize,
    biases_entry_idx: usize,
};

const A8G64FromShardedNgramJob = struct {
    head_offset: u64,
    rows: usize,
    cols: usize,
    scales_entry_idx: usize,
    biases_entry_idx: usize,
};

const NormFoldFlags = struct {
    hc_norm: bool = false,
    qk_norm: bool = false,
    idx_norm: bool = false,
    ple_norm: bool = false,
    mtp_norm: bool = false,
    mtp_qk_norm: bool = false,
    mtp_idx_norm: bool = false,
};

/// Virtual row-addressed view over HF BF16 sharded Engram tables (`ngram_embedding.shard_0..N-1.weight`).
const ShardedNgramTable = struct {
    allocator: std.mem.Allocator,
    shards: []ShardTensorLoc,
    shard_row_offsets: []u64, // len = shards.len + 1
    head_offsets: [config_mod.MAX_NGRAM_HEADS]u64 = @splat(0),
    head_vocab_sizes: [config_mod.MAX_NGRAM_HEADS]u64 = @splat(0),
    num_heads: usize,
    cols: usize,

    fn deinit(self: *ShardedNgramTable) void {
        self.allocator.free(self.shards);
        self.allocator.free(self.shard_row_offsets);
    }

    fn tryInit(
        allocator: std.mem.Allocator,
        idx: *StreamingSafetensorsIndex,
        cfg: *const Qwen4Config,
        ple_sp: []const u8,
    ) !?ShardedNgramTable {
        var sb: [192]u8 = undefined;
        const first_name = std.fmt.bufPrint(&sb, "{s}.ple_embedding.ngram_embedding.shard_0.weight", .{ple_sp}) catch return error.CorruptTensorTable;
        if (idx.get(first_name) == null) return null;

        const n_heads = cfg.ngramHeads();
        const hdim = cfg.ngramHeadDim();
        const hash_spec = config_mod.EngramHashSpec.init(cfg, 0);

        var shard_list: std.ArrayList(ShardTensorLoc) = .empty;
        errdefer shard_list.deinit(allocator);
        var offsets_list: std.ArrayList(u64) = .empty;
        errdefer offsets_list.deinit(allocator);
        try offsets_list.append(allocator, 0);

        var total_rows: u64 = 0;
        var si: usize = 0;
        while (true) : (si += 1) {
            const sname = std.fmt.bufPrint(&sb, "{s}.ple_embedding.ngram_embedding.shard_{d}.weight", .{ ple_sp, si }) catch return error.CorruptTensorTable;
            const loc = idx.get(sname) orelse break;
            if (loc.dtype != .bf16 or loc.rank != 2 or loc.dims[1] != hdim) return error.TensorShapeMismatch;
            if (loc.byte_len != @as(u64, loc.dims[0]) * @as(u64, hdim) * 2) return error.TensorShapeMismatch;
            try shard_list.append(allocator, loc);
            total_rows += @as(u64, loc.dims[0]);
            try offsets_list.append(allocator, total_rows);
        }

        var head_offsets: [config_mod.MAX_NGRAM_HEADS]u64 = @splat(0);
        var head_vocab_sizes: [config_mod.MAX_NGRAM_HEADS]u64 = @splat(0);
        var running_off: u64 = 0;
        for (0..n_heads) |h| {
            head_offsets[h] = running_off;
            head_vocab_sizes[h] = hash_spec.head_vocab_sizes[h];
            running_off += hash_spec.head_vocab_sizes[h];
        }

        // Validate & adopt exact `ngram_heads_offsets` / `ngram_heads_vocab_sizes` / `layer_multipliers` when present
        const off_name = std.fmt.bufPrint(&sb, "{s}.ple_embedding.ngram_heads_offsets", .{ple_sp}) catch return error.CorruptTensorTable;
        if (idx.get(off_name)) |loc| {
            if (loc.dtype != .i64 or loc.byte_len != @as(u64, n_heads) * 8) return error.TensorShapeMismatch;
            const raw = try idx.readAlloc(loc);
            defer allocator.free(raw);
            for (0..n_heads) |h| {
                const v = std.mem.readInt(i64, raw[h * 8 ..][0..8], .little);
                if (v < 0) return error.TensorShapeMismatch;
                head_offsets[h] = @intCast(v);
            }
        }
        const vsz_name = std.fmt.bufPrint(&sb, "{s}.ple_embedding.ngram_heads_vocab_sizes", .{ple_sp}) catch return error.CorruptTensorTable;
        if (idx.get(vsz_name)) |loc| {
            if (loc.dtype != .i64 or loc.byte_len != @as(u64, n_heads) * 8) return error.TensorShapeMismatch;
            const raw = try idx.readAlloc(loc);
            defer allocator.free(raw);
            for (0..n_heads) |h| {
                const v = std.mem.readInt(i64, raw[h * 8 ..][0..8], .little);
                if (v < 0 or @as(u64, @intCast(v)) != hash_spec.head_vocab_sizes[h]) return error.TensorShapeMismatch;
                head_vocab_sizes[h] = @intCast(v);
            }
        }
        const mul_name = std.fmt.bufPrint(&sb, "{s}.ple_embedding.layer_multipliers", .{ple_sp}) catch return error.CorruptTensorTable;
        if (idx.get(mul_name)) |loc| {
            if (loc.dtype != .i64 or loc.byte_len != @as(u64, cfg.ngram_size) * 8) return error.TensorShapeMismatch;
            const raw = try idx.readAlloc(loc);
            defer allocator.free(raw);
            for (0..cfg.ngram_size) |i| {
                const v = std.mem.readInt(i64, raw[i * 8 ..][0..8], .little);
                if (v < 0 or @as(u64, @intCast(v)) != hash_spec.multipliers[i]) return error.TensorShapeMismatch;
            }
        }

        for (0..n_heads) |h| {
            if (head_offsets[h] + head_vocab_sizes[h] > total_rows) return error.TensorShapeMismatch;
        }

        return .{
            .allocator = allocator,
            .shards = try shard_list.toOwnedSlice(allocator),
            .shard_row_offsets = try offsets_list.toOwnedSlice(allocator),
            .head_offsets = head_offsets,
            .head_vocab_sizes = head_vocab_sizes,
            .num_heads = n_heads,
            .cols = hdim,
        };
    }

    fn findShardIdx(self: *const ShardedNgramTable, abs_row: u64) usize {
        var lo: usize = 0;
        var hi: usize = self.shards.len;
        while (lo + 1 < hi) {
            const mid = lo + (hi - lo) / 2;
            if (self.shard_row_offsets[mid] <= abs_row) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        return lo;
    }

    fn readRowsBf16(
        self: *const ShardedNgramTable,
        idx: *StreamingSafetensorsIndex,
        start_row: u64,
        row_count: usize,
        dst_bf16: []u8,
    ) !void {
        const row_bytes: u64 = @as(u64, self.cols) * 2;
        std.debug.assert(dst_bf16.len == @as(usize, @intCast(@as(u64, row_count) * row_bytes)));

        var cur_row: u64 = start_row;
        var remaining: usize = row_count;
        var dst_off: usize = 0;
        var si = self.findShardIdx(cur_row);
        while (remaining > 0) {
            const s_start = self.shard_row_offsets[si];
            const s_end = self.shard_row_offsets[si + 1];
            const avail: usize = @intCast(s_end - cur_row);
            const take: usize = @min(remaining, avail);
            const rel_row = cur_row - s_start;
            const byte_len: usize = take * self.cols * 2;
            try idx.readSliceAt(self.shards[si], rel_row * row_bytes, dst_bf16[dst_off .. dst_off + byte_len]);
            cur_row += @as(u64, take);
            remaining -= take;
            dst_off += byte_len;
            si += 1;
        }
    }
};

fn quantizeBf16RowsRangeToA8G64(
    src_bf16: []const u16,
    row_start: usize,
    row_end: usize,
    cols: usize,
    dst_w: []u8,
    dst_s: []u16,
    dst_b: []u16,
) void {
    const G = AFFINE_GROUP_SIZE;
    const groups = cols / G;
    for (row_start..row_end) |r| {
        const src_row = src_bf16[r * cols ..][0..cols];
        const w_row = dst_w[r * cols ..][0..cols];
        const s_row = dst_s[r * groups ..][0..groups];
        const b_row = dst_b[r * groups ..][0..groups];
        for (0..groups) |g| {
            const base = g * G;
            var vals: [G]f32 = undefined;
            var min_v: f32 = config_mod.bf16ToF32(src_row[base]);
            var max_v: f32 = min_v;
            vals[0] = min_v;
            for (1..G) |j| {
                const v = config_mod.bf16ToF32(src_row[base + j]);
                vals[j] = v;
                if (v < min_v) min_v = v;
                if (v > max_v) max_v = v;
            }
            const span = max_v - min_v;
            const scale_raw: f32 = if (span > 0.0) span / 255.0 else 0.0;
            const s_bf16 = config_mod.f32ToBf16(scale_raw);
            const b_bf16 = config_mod.f32ToBf16(min_v);
            s_row[g] = s_bf16;
            b_row[g] = b_bf16;
            const s_f32 = config_mod.bf16ToF32(s_bf16);
            const b_f32 = config_mod.bf16ToF32(b_bf16);
            if (s_f32 > 0.0) {
                const inv_s: f32 = 1.0 / s_f32;
                for (0..G) |j| {
                    const qf = @round((vals[j] - b_f32) * inv_s);
                    w_row[base + j] = @intFromFloat(std.math.clamp(qf, 0.0, 255.0));
                }
            } else {
                @memset(w_row[base .. base + G], 0);
            }
        }
    }
}

fn quantizeBf16ChunkToA8G64(
    src_bf16: []const u16,
    rows: usize,
    cols: usize,
    dst_w: []u8,
    dst_s: []u16,
    dst_b: []u16,
) void {
    const n_threads: usize = if (rows >= 512) @min(@as(usize, 8), rows / 128) else 1;
    if (n_threads <= 1) {
        quantizeBf16RowsRangeToA8G64(src_bf16, 0, rows, cols, dst_w, dst_s, dst_b);
        return;
    }

    const Ctx = struct {
        src_bf16: []const u16,
        r0: usize,
        r1: usize,
        cols: usize,
        dst_w: []u8,
        dst_s: []u16,
        dst_b: []u16,
        fn run(c: @This()) void {
            quantizeBf16RowsRangeToA8G64(c.src_bf16, c.r0, c.r1, c.cols, c.dst_w, c.dst_s, c.dst_b);
        }
    };

    var threads: [8]?std.Thread = @splat(null);
    const per = (rows + n_threads - 1) / n_threads;
    for (1..n_threads) |ti| {
        const r0 = @min(rows, ti * per);
        const r1 = @min(rows, r0 + per);
        if (r0 < r1) {
            threads[ti] = std.Thread.spawn(.{}, Ctx.run, .{Ctx{
                .src_bf16 = src_bf16,
                .r0 = r0,
                .r1 = r1,
                .cols = cols,
                .dst_w = dst_w,
                .dst_s = dst_s,
                .dst_b = dst_b,
            }}) catch blk: {
                quantizeBf16RowsRangeToA8G64(src_bf16, r0, r1, cols, dst_w, dst_s, dst_b);
                break :blk null;
            };
        }
    }
    quantizeBf16RowsRangeToA8G64(src_bf16, 0, @min(rows, per), cols, dst_w, dst_s, dst_b);
    for (1..n_threads) |ti| {
        if (threads[ti]) |t| t.join();
    }
}

fn convertBf16ToA8G64File(
    allocator: std.mem.Allocator,
    idx: *StreamingSafetensorsIndex,
    io: Io,
    out_file: *Io.File,
    w_out_offset: u64,
    s_out_offset: u64,
    b_out_offset: u64,
    job: A8G64FromBf16Job,
) !void {
    const cols = job.cols;
    const groups = cols / AFFINE_GROUP_SIZE;
    const chunk_rows: usize = @min(job.rows, @max(@as(usize, 1), (32 * 1024 * 1024) / (cols * 2)));

    const src_u16 = try allocator.alloc(u16, chunk_rows * cols);
    defer allocator.free(src_u16);
    const dst_w = try allocator.alloc(u8, chunk_rows * cols);
    defer allocator.free(dst_w);
    const dst_s = try allocator.alloc(u16, chunk_rows * groups);
    defer allocator.free(dst_s);
    const dst_b = try allocator.alloc(u16, chunk_rows * groups);
    defer allocator.free(dst_b);

    var r0: usize = 0;
    while (r0 < job.rows) {
        const rc: usize = @min(chunk_rows, job.rows - r0);
        const src_slice = src_u16[0 .. rc * cols];
        try idx.readSliceAt(job.src_bf16, @as(u64, r0) * @as(u64, cols * 2), std.mem.sliceAsBytes(src_slice));
        quantizeBf16ChunkToA8G64(src_slice, rc, cols, dst_w[0 .. rc * cols], dst_s[0 .. rc * groups], dst_b[0 .. rc * groups]);
        try rfrt_io.writeExactAt(out_file, io, w_out_offset + @as(u64, r0) * @as(u64, cols), dst_w[0 .. rc * cols]);
        try rfrt_io.writeExactAt(out_file, io, s_out_offset + @as(u64, r0) * @as(u64, groups * 2), std.mem.sliceAsBytes(dst_s[0 .. rc * groups]));
        try rfrt_io.writeExactAt(out_file, io, b_out_offset + @as(u64, r0) * @as(u64, groups * 2), std.mem.sliceAsBytes(dst_b[0 .. rc * groups]));
        r0 += rc;
    }
}

fn convertShardedNgramToA8G64File(
    allocator: std.mem.Allocator,
    idx: *StreamingSafetensorsIndex,
    sharded: *const ShardedNgramTable,
    io: Io,
    out_file: *Io.File,
    w_out_offset: u64,
    s_out_offset: u64,
    b_out_offset: u64,
    job: A8G64FromShardedNgramJob,
) !void {
    const cols = job.cols;
    const groups = cols / AFFINE_GROUP_SIZE;
    const chunk_rows: usize = @min(job.rows, @max(@as(usize, 1), (32 * 1024 * 1024) / (cols * 2)));

    const src_u16 = try allocator.alloc(u16, chunk_rows * cols);
    defer allocator.free(src_u16);
    const dst_w = try allocator.alloc(u8, chunk_rows * cols);
    defer allocator.free(dst_w);
    const dst_s = try allocator.alloc(u16, chunk_rows * groups);
    defer allocator.free(dst_s);
    const dst_b = try allocator.alloc(u16, chunk_rows * groups);
    defer allocator.free(dst_b);

    var r0: usize = 0;
    while (r0 < job.rows) {
        const rc: usize = @min(chunk_rows, job.rows - r0);
        const src_slice = src_u16[0 .. rc * cols];
        try sharded.readRowsBf16(idx, job.head_offset + @as(u64, r0), rc, std.mem.sliceAsBytes(src_slice));
        quantizeBf16ChunkToA8G64(src_slice, rc, cols, dst_w[0 .. rc * cols], dst_s[0 .. rc * groups], dst_b[0 .. rc * groups]);
        try rfrt_io.writeExactAt(out_file, io, w_out_offset + @as(u64, r0) * @as(u64, cols), dst_w[0 .. rc * cols]);
        try rfrt_io.writeExactAt(out_file, io, s_out_offset + @as(u64, r0) * @as(u64, groups * 2), std.mem.sliceAsBytes(dst_s[0 .. rc * groups]));
        try rfrt_io.writeExactAt(out_file, io, b_out_offset + @as(u64, r0) * @as(u64, groups * 2), std.mem.sliceAsBytes(dst_b[0 .. rc * groups]));
        r0 += rc;
    }
}

const DFlash2F32Job = struct {
    src_name_buf: [80]u8 = @splat(0),
    src_name_len: u8 = 0,
    numel: usize,

    fn init(src_name: []const u8, numel: usize) !DFlash2F32Job {
        if (src_name.len == 0 or src_name.len > 80) return error.CorruptTensorTable;
        var j = DFlash2F32Job{ .src_name_len = @intCast(src_name.len), .numel = numel };
        @memcpy(j.src_name_buf[0..src_name.len], src_name);
        return j;
    }

    fn srcName(self: *const DFlash2F32Job) []const u8 {
        return self.src_name_buf[0..self.src_name_len];
    }
};

const DFlash2I8Job = struct {
    src_name_buf: [80]u8 = @splat(0),
    src_name_len: u8 = 0,
    rows: usize,
    cols: usize,
    scales_entry_idx: usize,

    fn init(src_name: []const u8, rows: usize, cols: usize, scales_entry_idx: usize) !DFlash2I8Job {
        if (src_name.len == 0 or src_name.len > 80) return error.CorruptTensorTable;
        var j = DFlash2I8Job{
            .src_name_len = @intCast(src_name.len),
            .rows = rows,
            .cols = cols,
            .scales_entry_idx = scales_entry_idx,
        };
        @memcpy(j.src_name_buf[0..src_name.len], src_name);
        return j;
    }

    fn srcName(self: *const DFlash2I8Job) []const u8 {
        return self.src_name_buf[0..self.src_name_len];
    }
};

const PlanSource = union(enum) {
    direct: ShardTensorLoc,
    owned_bytes: []u8,
    hint8_from_a8g64: Hint8FromA8G64Job,
    hint8_from_bf16: Hint8FromBf16Job,
    hint4l_from_a8g64: Hint8FromA8G64Job,
    hint4l_from_bf16: Hint8FromBf16Job,
    fused_gate_up_from_bf16: FusedGateUpFromBf16Job,
    transposed_experts_from_bf16: TransposedExpertsFromBf16Job,
    a8g64_from_bf16: A8G64FromBf16Job,
    a8g64_from_sharded_ngram: A8G64FromShardedNgramJob,
    dflash2_f32: DFlash2F32Job,
    dflash2_i8: DFlash2I8Job,
    written_by_pair: void,
};

const PlannedTensor = struct {
    entry: Q4TensorEntry,
    src: PlanSource,
};

/// Reusable Metal GPU staging buffers for streaming MLX Affine-U8-G64 / BF16 -> HINT8-B256 conversion.
const GpuHint8Converter = struct {
    device: *Device,
    kernels: *const Qwen4KernelLib,
    src_w_buf: Buffer, // up to 64 MiB (u8 or bf16)
    src_s_buf: Buffer, // up to 4 MiB (bf16 scales)
    src_b_buf: Buffer, // up to 4 MiB (bf16 biases)
    dst_w_buf: Buffer, // up to 64 MiB (i8 rotated)
    dst_s_buf: Buffer, // up to 4 MiB (f32 block-major scales)

    fn init(device: *Device, kernels: *const Qwen4KernelLib) !GpuHint8Converter {
        var sw = try device.allocShared(GPU_CHUNK_MAX_BYTES);
        errdefer sw.deinit();
        var ss = try device.allocShared(4 * 1024 * 1024);
        errdefer ss.deinit();
        var sb = try device.allocShared(4 * 1024 * 1024);
        errdefer sb.deinit();
        var dw = try device.allocShared(GPU_CHUNK_MAX_BYTES);
        errdefer dw.deinit();
        const ds = try device.allocShared(4 * 1024 * 1024);
        return .{
            .device = device,
            .kernels = kernels,
            .src_w_buf = sw,
            .src_s_buf = ss,
            .src_b_buf = sb,
            .dst_w_buf = dw,
            .dst_s_buf = ds,
        };
    }

    fn deinit(self: *GpuHint8Converter) void {
        self.dst_s_buf.deinit();
        self.dst_w_buf.deinit();
        self.src_b_buf.deinit();
        self.src_s_buf.deinit();
        self.src_w_buf.deinit();
    }

    fn convertA8G64ToFile(
        self: *GpuHint8Converter,
        idx: *StreamingSafetensorsIndex,
        io: Io,
        out_file: *Io.File,
        w_out_offset: u64,
        s_out_offset: u64,
        job: Hint8FromA8G64Job,
    ) !void {
        const cols = job.cols;
        const groups = cols / AFFINE_GROUP_SIZE;
        const sw_bytes = try self.src_w_buf.asBytesMut();
        const ss_bytes = try self.src_s_buf.asBytesMut();
        const sb_bytes = try self.src_b_buf.asBytesMut();
        const dw_bytes = try self.dst_w_buf.asBytesMut();
        const ds_bytes = try self.dst_s_buf.asBytesMut();

        const total_rows = job.num_experts * job.rows_per_expert;
        const max_r_by_w = @max(@as(usize, 1), GPU_CHUNK_MAX_BYTES / cols);
        const max_r_by_sb = @max(@as(usize, 1), (4 * 1024 * 1024) / (groups * 2));
        const max_r_by_ds = @max(@as(usize, 1), (4 * 1024 * 1024) / 4);
        const chunk_r = @min(total_rows, @min(max_r_by_w, @min(max_r_by_sb, max_r_by_ds)));

        var r0: usize = 0;
        while (r0 < total_rows) {
            const rc = @min(chunk_r, total_rows - r0);
            const w_len = rc * cols;
            const sb_len = rc * groups * 2;
            const ds_len = rc * 4;

            try idx.readSliceAt(job.src_w, @as(u64, r0) * @as(u64, cols), sw_bytes[0..w_len]);
            try idx.readSliceAt(job.src_s, @as(u64, r0) * @as(u64, groups * 2), ss_bytes[0..sb_len]);
            try idx.readSliceAt(job.src_b, @as(u64, r0) * @as(u64, groups * 2), sb_bytes[0..sb_len]);

            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try self.kernels.encodeConvertA8G64ToHint8(
                    &enc,
                    BufferSlice.whole(&self.src_w_buf),
                    BufferSlice.whole(&self.src_s_buf),
                    BufferSlice.whole(&self.src_b_buf),
                    BufferSlice.whole(&self.dst_w_buf),
                    BufferSlice.whole(&self.dst_s_buf),
                    1,
                    rc,
                    cols,
                );
            }
            _ = try cmd.commitAndWait(null, "qwen4_convert_hint8_pc");

            try rfrt_io.writeExactAt(out_file, io, w_out_offset + @as(u64, r0) * @as(u64, cols), dw_bytes[0..w_len]);
            try rfrt_io.writeExactAt(out_file, io, s_out_offset + @as(u64, r0) * 4, ds_bytes[0..ds_len]);
            r0 += rc;
        }
    }

    fn convertBf16ToFile(
        self: *GpuHint8Converter,
        idx: *StreamingSafetensorsIndex,
        io: Io,
        out_file: *Io.File,
        w_out_offset: u64,
        s_out_offset: u64,
        job: Hint8FromBf16Job,
    ) !void {
        const cols = job.cols;
        const sw_bytes = try self.src_w_buf.asBytesMut();
        const dw_bytes = try self.dst_w_buf.asBytesMut();
        const ds_bytes = try self.dst_s_buf.asBytesMut();

        const total_rows = job.num_experts * job.rows_per_expert;
        const max_r_by_in = @max(@as(usize, 1), GPU_CHUNK_MAX_BYTES / (cols * 2));
        const max_r_by_ds = @max(@as(usize, 1), (4 * 1024 * 1024) / 4);
        const chunk_r = @min(total_rows, @min(max_r_by_in, max_r_by_ds));

        var r0: usize = 0;
        while (r0 < total_rows) {
            const rc = @min(chunk_r, total_rows - r0);
            const in_len = rc * cols * 2;
            const w_len = rc * cols;
            const ds_len = rc * 4;

            try idx.readSliceAt(job.src_bf16, @as(u64, r0) * @as(u64, cols * 2), sw_bytes[0..in_len]);

            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try self.kernels.encodeConvertBf16ToHint8(
                    &enc,
                    BufferSlice.whole(&self.src_w_buf),
                    BufferSlice.whole(&self.dst_w_buf),
                    BufferSlice.whole(&self.dst_s_buf),
                    1,
                    rc,
                    cols,
                );
            }
            _ = try cmd.commitAndWait(null, "qwen4_convert_bf16_hint8_pc");

            try rfrt_io.writeExactAt(out_file, io, w_out_offset + @as(u64, r0) * @as(u64, cols), dw_bytes[0..w_len]);
            try rfrt_io.writeExactAt(out_file, io, s_out_offset + @as(u64, r0) * 4, ds_bytes[0..ds_len]);
            r0 += rc;
        }
    }

    fn convertA8G64ToHint4lFile(
        self: *GpuHint8Converter,
        idx: *StreamingSafetensorsIndex,
        io: Io,
        out_file: *Io.File,
        w_out_offset: u64,
        s_out_offset: u64,
        job: Hint8FromA8G64Job,
    ) !void {
        const cols = job.cols;
        const packed_cols = cols / 2;
        const groups = cols / AFFINE_GROUP_SIZE;
        const num_blocks = cols / HINT8_BLOCK_SIZE;
        const sw_bytes = try self.src_w_buf.asBytesMut();
        const ss_bytes = try self.src_s_buf.asBytesMut();
        const sb_bytes = try self.src_b_buf.asBytesMut();
        const dw_bytes = try self.dst_w_buf.asBytesMut();
        const ds_bytes = try self.dst_s_buf.asBytesMut();

        const exp_rows = job.rows_per_expert;
        const max_e_by_w = @max(@as(usize, 1), GPU_CHUNK_MAX_BYTES / (exp_rows * cols));
        const max_e_by_sb = @max(@as(usize, 1), (4 * 1024 * 1024) / (exp_rows * groups * 2));
        const max_e_by_ds = @max(@as(usize, 1), (4 * 1024 * 1024) / (exp_rows * num_blocks * 4));
        const chunk_e = @min(job.num_experts, @min(max_e_by_w, @min(max_e_by_sb, max_e_by_ds)));

        var e0: usize = 0;
        while (e0 < job.num_experts) {
            const ec = @min(chunk_e, job.num_experts - e0);
            const r0 = e0 * exp_rows;
            const rc = ec * exp_rows;
            const src_w_len = rc * cols;
            const sb_len = rc * groups * 2;
            const dst_w_len = rc * packed_cols;
            const ds_len = ec * num_blocks * exp_rows * 4;

            try idx.readSliceAt(job.src_w, @as(u64, r0) * @as(u64, cols), sw_bytes[0..src_w_len]);
            try idx.readSliceAt(job.src_s, @as(u64, r0) * @as(u64, groups * 2), ss_bytes[0..sb_len]);
            try idx.readSliceAt(job.src_b, @as(u64, r0) * @as(u64, groups * 2), sb_bytes[0..sb_len]);

            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try self.kernels.encodeA8G64ToHint4lB256(
                    &enc,
                    BufferSlice.whole(&self.src_w_buf),
                    BufferSlice.whole(&self.src_s_buf),
                    BufferSlice.whole(&self.src_b_buf),
                    BufferSlice.whole(&self.dst_w_buf),
                    BufferSlice.whole(&self.dst_s_buf),
                    ec,
                    exp_rows,
                    cols,
                );
            }
            _ = try cmd.commitAndWait(null, "qwen4_convert_hint4l_b256");

            try rfrt_io.writeExactAt(out_file, io, w_out_offset + @as(u64, r0) * @as(u64, packed_cols), dw_bytes[0..dst_w_len]);
            try rfrt_io.writeExactAt(out_file, io, s_out_offset + @as(u64, e0) * @as(u64, num_blocks * exp_rows * 4), ds_bytes[0..ds_len]);
            e0 += ec;
        }
    }

    fn convertBf16ToHint4lFile(
        self: *GpuHint8Converter,
        idx: *StreamingSafetensorsIndex,
        io: Io,
        out_file: *Io.File,
        w_out_offset: u64,
        s_out_offset: u64,
        job: Hint8FromBf16Job,
    ) !void {
        const cols = job.cols;
        const packed_cols = cols / 2;
        const num_blocks = cols / HINT8_BLOCK_SIZE;
        const sw_bytes = try self.src_w_buf.asBytesMut();
        const dw_bytes = try self.dst_w_buf.asBytesMut();
        const ds_bytes = try self.dst_s_buf.asBytesMut();

        const exp_rows = job.rows_per_expert;
        const max_e_by_in = @max(@as(usize, 1), GPU_CHUNK_MAX_BYTES / (exp_rows * cols * 2));
        const max_e_by_ds = @max(@as(usize, 1), (4 * 1024 * 1024) / (exp_rows * num_blocks * 4));
        const chunk_e = @min(job.num_experts, @min(max_e_by_in, max_e_by_ds));

        var e0: usize = 0;
        while (e0 < job.num_experts) {
            const ec = @min(chunk_e, job.num_experts - e0);
            const r0 = e0 * exp_rows;
            const rc = ec * exp_rows;
            const in_len = rc * cols * 2;
            const dst_w_len = rc * packed_cols;
            const ds_len = ec * num_blocks * exp_rows * 4;

            try idx.readSliceAt(job.src_bf16, @as(u64, r0) * @as(u64, cols * 2), sw_bytes[0..in_len]);

            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try self.kernels.encodeBf16ToHint4lB256(
                    &enc,
                    BufferSlice.whole(&self.src_w_buf),
                    BufferSlice.whole(&self.dst_w_buf),
                    BufferSlice.whole(&self.dst_s_buf),
                    ec,
                    exp_rows,
                    cols,
                );
            }
            _ = try cmd.commitAndWait(null, "qwen4_convert_bf16_hint4l_b256");

            try rfrt_io.writeExactAt(out_file, io, w_out_offset + @as(u64, r0) * @as(u64, packed_cols), dw_bytes[0..dst_w_len]);
            try rfrt_io.writeExactAt(out_file, io, s_out_offset + @as(u64, e0) * @as(u64, num_blocks * exp_rows * 4), ds_bytes[0..ds_len]);
            e0 += ec;
        }
    }

    fn encodeAndWriteExpertSlice(
        self: *GpuHint8Converter,
        io: Io,
        out_file: *Io.File,
        w_out_offset: u64,
        s_out_offset: u64,
        e0: usize,
        ec: usize,
        rows: usize,
        cols: usize,
        moe_hint4l: bool,
        label_hint8: []const u8,
        label_hint4l: []const u8,
    ) !void {
        const dw_bytes = try self.dst_w_buf.asBytesMut();
        const ds_bytes = try self.dst_s_buf.asBytesMut();
        const rc = ec * rows;

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var enc = try cmd.beginComputeEncoder();
            defer enc.end();
            if (moe_hint4l) {
                try self.kernels.encodeBf16ToHint4lB256(
                    &enc,
                    BufferSlice.whole(&self.src_w_buf),
                    BufferSlice.whole(&self.dst_w_buf),
                    BufferSlice.whole(&self.dst_s_buf),
                    ec,
                    rows,
                    cols,
                );
            } else {
                try self.kernels.encodeConvertBf16ToHint8(
                    &enc,
                    BufferSlice.whole(&self.src_w_buf),
                    BufferSlice.whole(&self.dst_w_buf),
                    BufferSlice.whole(&self.dst_s_buf),
                    1,
                    rc,
                    cols,
                );
            }
        }
        _ = try cmd.commitAndWait(null, if (moe_hint4l) label_hint4l else label_hint8);

        if (moe_hint4l) {
            const packed_cols = cols / 2;
            const num_blocks = cols / HINT8_BLOCK_SIZE;
            const w_len = rc * packed_cols;
            const ds_len = ec * num_blocks * rows * 4;
            try rfrt_io.writeExactAt(out_file, io, w_out_offset + @as(u64, e0) * @as(u64, rows * packed_cols), dw_bytes[0..w_len]);
            try rfrt_io.writeExactAt(out_file, io, s_out_offset + @as(u64, e0) * @as(u64, num_blocks * rows * 4), ds_bytes[0..ds_len]);
        } else {
            const w_len = rc * cols;
            const ds_len = rc * 4;
            try rfrt_io.writeExactAt(out_file, io, w_out_offset + @as(u64, e0) * @as(u64, rows * cols), dw_bytes[0..w_len]);
            try rfrt_io.writeExactAt(out_file, io, s_out_offset + @as(u64, e0) * @as(u64, rows * 4), ds_bytes[0..ds_len]);
        }
    }

    fn convertFusedGateUpBf16ToFile(
        self: *GpuHint8Converter,
        allocator: std.mem.Allocator,
        idx: *StreamingSafetensorsIndex,
        io: Io,
        out_file: *Io.File,
        gate_w_off: u64,
        gate_s_off: u64,
        up_w_off: u64,
        up_s_off: u64,
        job: FusedGateUpFromBf16Job,
    ) !void {
        const moe_ff = job.moe_ff;
        const d = job.d;
        const one_exp_elems = moe_ff * d;
        const one_exp_bf16_bytes = one_exp_elems * 2;
        const scales_per_exp_bytes = if (job.moe_hint4l) (d / HINT8_BLOCK_SIZE) * moe_ff * 4 else moe_ff * 4;
        const max_e_by_in: usize = @max(@as(usize, 1), @min(@as(usize, 32 * 1024 * 1024), GPU_CHUNK_MAX_BYTES) / one_exp_bf16_bytes);
        const max_e_by_ds: usize = @max(@as(usize, 1), (4 * 1024 * 1024) / scales_per_exp_bytes);
        const chunk_e: usize = @min(job.num_experts, @min(max_e_by_in, max_e_by_ds));

        const raw_e = try allocator.alloc(u16, 2 * one_exp_elems);
        defer allocator.free(raw_e);
        const up_host = try allocator.alloc(u16, chunk_e * one_exp_elems);
        defer allocator.free(up_host);

        const sw_bytes = try self.src_w_buf.asBytesMut();
        const sw_u16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, sw_bytes));

        var e0: usize = 0;
        while (e0 < job.num_experts) {
            const ec: usize = @min(chunk_e, job.num_experts - e0);

            for (0..ec) |ei| {
                const exp_abs = e0 + ei;
                try idx.readSliceAt(
                    job.src_bf16,
                    @as(u64, exp_abs) * @as(u64, 2 * one_exp_bf16_bytes),
                    std.mem.sliceAsBytes(raw_e),
                );
                const g_dst = sw_u16[ei * one_exp_elems ..][0..one_exp_elems];
                const u_dst = up_host[ei * one_exp_elems ..][0..one_exp_elems];
                switch (job.layout) {
                    .e_2ff_d => {
                        @memcpy(g_dst, raw_e[0..one_exp_elems]);
                        @memcpy(u_dst, raw_e[one_exp_elems .. 2 * one_exp_elems]);
                    },
                    .e_d_2ff => {
                        const stride = 2 * moe_ff;
                        for (0..d) |c| {
                            const src_row = raw_e[c * stride ..][0..stride];
                            for (0..moe_ff) |r| {
                                g_dst[r * d + c] = src_row[r];
                                u_dst[r * d + c] = src_row[moe_ff + r];
                            }
                        }
                    },
                }
            }

            // 1. Convert gate slice on Metal GPU
            try self.encodeAndWriteExpertSlice(
                io,
                out_file,
                gate_w_off,
                gate_s_off,
                e0,
                ec,
                moe_ff,
                d,
                job.moe_hint4l,
                "qwen4_convert_bf16_fused_gate_hint8_pc",
                "qwen4_convert_bf16_fused_gate_hint4l_b256",
            );

            // 2. Convert up slice on Metal GPU
            @memcpy(sw_u16[0 .. ec * one_exp_elems], up_host[0 .. ec * one_exp_elems]);
            try self.encodeAndWriteExpertSlice(
                io,
                out_file,
                up_w_off,
                up_s_off,
                e0,
                ec,
                moe_ff,
                d,
                job.moe_hint4l,
                "qwen4_convert_bf16_fused_up_hint8_pc",
                "qwen4_convert_bf16_fused_up_hint4l_b256",
            );

            e0 += ec;
        }
    }

    fn convertTransposedExpertsBf16ToFile(
        self: *GpuHint8Converter,
        allocator: std.mem.Allocator,
        idx: *StreamingSafetensorsIndex,
        io: Io,
        out_file: *Io.File,
        w_out_offset: u64,
        s_out_offset: u64,
        job: TransposedExpertsFromBf16Job,
    ) !void {
        const rows = job.rows_per_expert;
        const cols = job.cols;
        const one_exp_elems = rows * cols;
        const one_exp_bf16_bytes = one_exp_elems * 2;
        const scales_per_exp_bytes = if (job.moe_hint4l) (cols / HINT8_BLOCK_SIZE) * rows * 4 else rows * 4;
        const max_e_by_in: usize = @max(@as(usize, 1), @min(@as(usize, 32 * 1024 * 1024), GPU_CHUNK_MAX_BYTES) / one_exp_bf16_bytes);
        const max_e_by_ds: usize = @max(@as(usize, 1), (4 * 1024 * 1024) / scales_per_exp_bytes);
        const chunk_e: usize = @min(job.num_experts, @min(max_e_by_in, max_e_by_ds));

        const raw_e = try allocator.alloc(u16, one_exp_elems);
        defer allocator.free(raw_e);

        const sw_bytes = try self.src_w_buf.asBytesMut();
        const sw_u16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, sw_bytes));

        var e0: usize = 0;
        while (e0 < job.num_experts) {
            const ec: usize = @min(chunk_e, job.num_experts - e0);

            for (0..ec) |ei| {
                const exp_abs = e0 + ei;
                try idx.readSliceAt(
                    job.src_bf16,
                    @as(u64, exp_abs) * @as(u64, one_exp_bf16_bytes),
                    std.mem.sliceAsBytes(raw_e),
                );
                const dst = sw_u16[ei * one_exp_elems ..][0..one_exp_elems];
                for (0..cols) |c| {
                    const src_row = raw_e[c * rows ..][0..rows];
                    for (0..rows) |r| {
                        dst[r * cols + c] = src_row[r];
                    }
                }
            }

            try self.encodeAndWriteExpertSlice(
                io,
                out_file,
                w_out_offset,
                s_out_offset,
                e0,
                ec,
                rows,
                cols,
                job.moe_hint4l,
                "qwen4_convert_bf16_transposed_exp_hint8_pc",
                "qwen4_convert_bf16_transposed_exp_hint4l_b256",
            );

            e0 += ec;
        }
    }
};

fn probeShouldFoldOne(allocator: std.mem.Allocator, idx: *StreamingSafetensorsIndex, name: []const u8) !bool {
    const loc = idx.get(name) orelse return false;
    const raw = try idx.readAlloc(loc);
    defer allocator.free(raw);
    var sum: f64 = 0.0;
    var count: usize = 0;
    switch (loc.dtype) {
        .bf16 => {
            const u16s: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
            count = u16s.len;
            for (u16s) |b| sum += config_mod.bf16ToF32(b);
        },
        .f32 => {
            const f32s: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, raw));
            count = f32s.len;
            for (f32s) |v| sum += v;
        },
        .f16 => {
            const u16s: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
            count = u16s.len;
            for (u16s) |bits| {
                const h: f16 = @bitCast(bits);
                sum += @as(f32, @floatCast(h));
            }
        },
        else => return false,
    }
    if (count == 0) return false;
    return (sum / @as(f64, @floatFromInt(count))) < 0.5;
}

/// Metal GPU-accelerated streaming conversion of an MLX 8-bit `Qwen4-35B-A3B` directory into a single
/// unified pure 8-bit HINT8-B256 `.rfrt` v1 file (`arch_tag = "qwen4-moe"`), converting dense/HC/PLE/MoE
/// weights to HINT8-B256 on GPU while preserving exact Affine-U8-G64 `embed_tokens`, 27-layer Vision tower,
/// CPU-mmap Engram tables, and optional embedded pre-quantized INT8 `DFlash-2-Agent` drafter (`--dflash2-dir`).
/// Skips all obsolete `mtp.*` tensors.
pub fn convertMlxDirToRfrt(
    allocator: std.mem.Allocator,
    device: *Device,
    dir: Io.Dir,
    io: Io,
    src_dir: []const u8,
    out_rfrt_path: []const u8,
    dflash2_dir: ?[]const u8,
) !ConvertReport {
    return convertMlxDirToRfrtWithOptions(allocator, device, dir, io, src_dir, out_rfrt_path, dflash2_dir, .{});
}

pub fn convertMlxDirToRfrtWithOptions(
    allocator: std.mem.Allocator,
    device: *Device,
    dir: Io.Dir,
    io: Io,
    src_dir: []const u8,
    out_rfrt_path: []const u8,
    dflash2_dir: ?[]const u8,
    opts: ConvertOptions,
) !ConvertReport {
    const t0 = Io.Clock.awake.now(io);

    var cfg = try Qwen4Config.parseFromDir(allocator, dir, io, src_dir);
    defer cfg.deinit();

    var idx = try StreamingSafetensorsIndex.openMlxDir(allocator, dir, io, src_dir);
    defer idx.deinit();

    const lm_pfx: []const u8 = if (idx.get("model.language_model.embed_tokens.weight") != null)
        "model.language_model"
    else
        "model";
    const vis_pfx: []const u8 = if (idx.get("model.visual.patch_embed.proj.weight") != null)
        "model.visual"
    else
        "model.vision_tower";

    var probe_buf: [192]u8 = undefined;
    const want_mtp = opts.include_mtp orelse (dflash2_dir == null);
    const has_mtp_weights = want_mtp and (idx.get("mtp.fc_hidden.weight") != null);
    cfg.has_mtp = has_mtp_weights;
    const has_vision_weights = opts.include_vision and (idx.get(std.fmt.bufPrint(&probe_buf, "{s}.patch_embed.proj.weight", .{vis_pfx}) catch unreachable) != null);
    cfg.has_vision = has_vision_weights;
    const ple_probe = std.fmt.bufPrint(&probe_buf, "{s}.layers.{d}.ple.key_proj.weight", .{ lm_pfx, cfg.ple_layer_idx }) catch unreachable;
    const has_ple_weights = cfg.has_ple and (idx.get(ple_probe) != null);
    cfg.has_ple = has_ple_weights;

    var sharded_ngram_opt: ?ShardedNgramTable = null;
    defer if (sharded_ngram_opt) |*sn| sn.deinit();
    if (cfg.has_ple) {
        const ple_sp_init = std.fmt.bufPrint(&probe_buf, "{s}.layers.{d}.ple", .{ lm_pfx, cfg.ple_layer_idx }) catch unreachable;
        sharded_ngram_opt = try ShardedNgramTable.tryInit(allocator, &idx, &cfg, ple_sp_init);
    }

    var fold_flags = NormFoldFlags{};
    fold_flags.hc_norm = try probeShouldFoldOne(
        allocator,
        &idx,
        std.fmt.bufPrint(&probe_buf, "{s}.layers.0.attn_hyper_connection.hc_norm.weight", .{lm_pfx}) catch unreachable,
    );
    for (0..cfg.num_hidden_layers) |li| {
        if (cfg.layer_types[li] == .full_attention) {
            fold_flags.qk_norm = try probeShouldFoldOne(
                allocator,
                &idx,
                std.fmt.bufPrint(&probe_buf, "{s}.layers.{d}.self_attn.q_norm.weight", .{ lm_pfx, li }) catch unreachable,
            );
            fold_flags.idx_norm = try probeShouldFoldOne(
                allocator,
                &idx,
                std.fmt.bufPrint(&probe_buf, "{s}.layers.{d}.self_attn.indexer.q_layernorm.weight", .{ lm_pfx, li }) catch unreachable,
            );
            break;
        }
    }
    if (cfg.has_ple) {
        fold_flags.ple_norm = try probeShouldFoldOne(
            allocator,
            &idx,
            std.fmt.bufPrint(&probe_buf, "{s}.layers.{d}.ple.norm_key.weight", .{ lm_pfx, cfg.ple_layer_idx }) catch unreachable,
        );
    }
    if (has_mtp_weights) {
        const mtp_probe = if (idx.get("mtp.pre_fc_norm_embedding.weight") != null)
            "mtp.pre_fc_norm_embedding.weight"
        else if (idx.get("mtp.layers.0.attn_hyper_connection.hc_norm.weight") != null)
            "mtp.layers.0.attn_hyper_connection.hc_norm.weight"
        else
            "mtp.layers.0.self_attn.q_norm.weight";
        fold_flags.mtp_norm = fold_flags.hc_norm or try probeShouldFoldOne(allocator, &idx, mtp_probe);
        fold_flags.mtp_qk_norm = if (idx.get("mtp.layers.0.self_attn.q_norm.weight") != null)
            try probeShouldFoldOne(allocator, &idx, "mtp.layers.0.self_attn.q_norm.weight")
        else
            fold_flags.mtp_norm;
        const mtp_idx_probe = if (idx.get("mtp.layers.0.self_attn.indexer.q_layernorm.weight") != null)
            "mtp.layers.0.self_attn.indexer.q_layernorm.weight"
        else
            "mtp.layers.0.self_attn.indexer.k_layernorm.weight";
        fold_flags.mtp_idx_norm = try probeShouldFoldOne(allocator, &idx, mtp_idx_probe);
    }
    const mtp_fold_one = fold_flags.mtp_norm;

    var df_cfg_opt: ?qwen38.dflash2.DFlash2Config = null;
    var df_cfg_json_opt: ?[]u8 = null;
    errdefer if (df_cfg_json_opt) |b| allocator.free(b);
    var df_st_opt: ?StreamingSafetensors = null;
    defer if (df_st_opt) |*st| st.deinit();

    if (dflash2_dir) |df_dir| {
        const df_cfg_path = try std.fs.path.join(allocator, &.{ df_dir, "config.json" });
        defer allocator.free(df_cfg_path);
        const df_cfg_bytes = try dir.readFileAlloc(io, df_cfg_path, allocator, .limited(4 * 1024 * 1024));
        errdefer allocator.free(df_cfg_bytes);
        const df_cfg = try qwen38.dflash2.DFlash2Config.parseFromConfigJson(allocator, df_cfg_bytes);
        if (df_cfg.hidden_size != cfg.hidden_size or df_cfg.vocab_size != cfg.vocab_size) {
            return error.TensorShapeMismatch;
        }
        for (df_cfg.targetLayers()) |tid| {
            if (tid >= cfg.num_hidden_layers) return error.TensorShapeMismatch;
        }
        var df_st = try StreamingSafetensors.openDirPath(allocator, io, df_dir);
        errdefer df_st.deinit();
        if (df_st.locs.len != df_cfg.expectedTensorCount()) return error.TensorCountMismatch;
        df_cfg_opt = df_cfg;
        df_cfg_json_opt = df_cfg_bytes;
        df_st_opt = df_st;
        cfg.has_dflash2 = true;
    } else {
        cfg.has_dflash2 = false;
    }

    var plan: std.ArrayList(PlannedTensor) = .empty;
    defer {
        for (plan.items) |it| {
            switch (it.src) {
                .owned_bytes => |b| allocator.free(b),
                else => {},
            }
        }
        plan.deinit(allocator);
    }

    const Planner = struct {
        alloc: std.mem.Allocator,
        idx: *StreamingSafetensorsIndex,
        plan: *std.ArrayList(PlannedTensor),
        moe_hint4l: bool = false,

        fn addDirect(
            self: *@This(),
            dst_name: []const u8,
            src_name: []const u8,
            dtype: Q4DType,
            res: Q4Residency,
            dims: []const usize,
        ) !void {
            const loc = self.idx.get(src_name) orelse return error.MissingTensor;
            var numel: u64 = 1;
            for (dims) |d| numel = std.math.mul(u64, numel, @as(u64, d)) catch return error.ByteSizeOverflow;
            const expected_bytes = try dtype.tensorByteLen(numel);
            if (loc.byte_len != expected_bytes) return error.TensorShapeMismatch;
            const entry = try Q4TensorEntry.init(dst_name, dtype, res, dims, 0, loc.byte_len);
            try self.plan.append(self.alloc, .{ .entry = entry, .src = .{ .direct = loc } });
        }

        fn addBf16DirectOrCast(
            self: *@This(),
            dst_name: []const u8,
            src_name: []const u8,
            res: Q4Residency,
            dims: []const usize,
        ) !void {
            const loc = self.idx.get(src_name) orelse return error.MissingTensor;
            var numel: u64 = 1;
            for (dims) |d| numel = std.math.mul(u64, numel, @as(u64, d)) catch return error.ByteSizeOverflow;
            if (loc.dtype == .bf16) {
                if (loc.byte_len != numel * 2) return error.TensorShapeMismatch;
                const entry = try Q4TensorEntry.init(dst_name, .bf16, res, dims, 0, loc.byte_len);
                try self.plan.append(self.alloc, .{ .entry = entry, .src = .{ .direct = loc } });
                return;
            }
            if (loc.byte_len != numel * loc.dtype.byteSize()) return error.TensorShapeMismatch;
            const raw = try self.idx.readAlloc(loc);
            defer self.alloc.free(raw);
            const out_bytes = try self.alloc.alloc(u8, @intCast(numel * 2));
            errdefer self.alloc.free(out_bytes);
            const out_u16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, out_bytes));
            switch (loc.dtype) {
                .f32 => {
                    const f32s: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, raw));
                    for (f32s, 0..) |v, i| out_u16[i] = config_mod.f32ToBf16(v);
                },
                .f16 => {
                    const u16s: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
                    for (u16s, 0..) |bits, i| {
                        const h: f16 = @bitCast(bits);
                        out_u16[i] = config_mod.f32ToBf16(@floatCast(h));
                    }
                },
                else => return error.UnsupportedDType,
            }
            const entry = try Q4TensorEntry.init(dst_name, .bf16, res, dims, 0, out_bytes.len);
            try self.plan.append(self.alloc, .{ .entry = entry, .src = .{ .owned_bytes = out_bytes } });
        }

        fn addAffine(
            self: *@This(),
            dst_prefix: []const u8,
            src_prefix: []const u8,
            res: Q4Residency,
            rows: usize,
            cols: usize,
        ) !void {
            const groups = cols / AFFINE_GROUP_SIZE;
            var db: [128]u8 = undefined;
            var sb: [192]u8 = undefined;
            const w_src = std.fmt.bufPrint(&sb, "{s}.weight", .{src_prefix}) catch unreachable;
            const w_loc = self.idx.get(w_src) orelse return error.MissingTensor;
            if (w_loc.dtype == .bf16) {
                const w_bytes: u64 = @as(u64, rows) * @as(u64, cols);
                const sb_bytes: u64 = @as(u64, rows) * @as(u64, groups) * 2;
                if (w_loc.byte_len != w_bytes * 2) return error.TensorShapeMismatch;
                const s_idx = self.plan.items.len + 1;
                const b_idx = self.plan.items.len + 2;
                try self.plan.append(self.alloc, .{
                    .entry = try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.weight", .{dst_prefix}) catch unreachable, .u8, res, &.{ rows, cols }, 0, w_bytes),
                    .src = .{ .a8g64_from_bf16 = .{
                        .src_bf16 = w_loc,
                        .rows = rows,
                        .cols = cols,
                        .scales_entry_idx = s_idx,
                        .biases_entry_idx = b_idx,
                    } },
                });
                try self.plan.append(self.alloc, .{
                    .entry = try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.scales", .{dst_prefix}) catch unreachable, .bf16, res, &.{ rows, groups }, 0, sb_bytes),
                    .src = .written_by_pair,
                });
                try self.plan.append(self.alloc, .{
                    .entry = try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.biases", .{dst_prefix}) catch unreachable, .bf16, res, &.{ rows, groups }, 0, sb_bytes),
                    .src = .written_by_pair,
                });
                return;
            }
            try self.addDirect(
                std.fmt.bufPrint(&db, "{s}.weight", .{dst_prefix}) catch unreachable,
                w_src,
                .u8,
                res,
                &.{ rows, cols },
            );
            try self.addDirect(
                std.fmt.bufPrint(&db, "{s}.scales", .{dst_prefix}) catch unreachable,
                std.fmt.bufPrint(&sb, "{s}.scales", .{src_prefix}) catch unreachable,
                .bf16,
                res,
                &.{ rows, groups },
            );
            try self.addDirect(
                std.fmt.bufPrint(&db, "{s}.biases", .{dst_prefix}) catch unreachable,
                std.fmt.bufPrint(&sb, "{s}.biases", .{src_prefix}) catch unreachable,
                .bf16,
                res,
                &.{ rows, groups },
            );
        }

        fn addAffineFromShardedNgram(
            self: *@This(),
            dst_prefix: []const u8,
            head_offset: u64,
            rows: usize,
            cols: usize,
        ) !void {
            const groups = cols / AFFINE_GROUP_SIZE;
            const w_bytes: u64 = @as(u64, rows) * @as(u64, cols);
            const sb_bytes: u64 = @as(u64, rows) * @as(u64, groups) * 2;
            var db: [128]u8 = undefined;
            const s_idx = self.plan.items.len + 1;
            const b_idx = self.plan.items.len + 2;
            try self.plan.append(self.alloc, .{
                .entry = try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.weight", .{dst_prefix}) catch unreachable, .u8, .host_mmap, &.{ rows, cols }, 0, w_bytes),
                .src = .{ .a8g64_from_sharded_ngram = .{
                    .head_offset = head_offset,
                    .rows = rows,
                    .cols = cols,
                    .scales_entry_idx = s_idx,
                    .biases_entry_idx = b_idx,
                } },
            });
            try self.plan.append(self.alloc, .{
                .entry = try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.scales", .{dst_prefix}) catch unreachable, .bf16, .host_mmap, &.{ rows, groups }, 0, sb_bytes),
                .src = .written_by_pair,
            });
            try self.plan.append(self.alloc, .{
                .entry = try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.biases", .{dst_prefix}) catch unreachable, .bf16, .host_mmap, &.{ rows, groups }, 0, sb_bytes),
                .src = .written_by_pair,
            });
        }

        fn addHint4l(
            self: *@This(),
            dst_prefix: []const u8,
            src_prefix: []const u8,
            num_experts: usize,
            rows_per_expert: usize,
            cols: usize,
        ) !void {
            const total_rows = num_experts * rows_per_expert;
            const packed_cols = cols / 2;
            const groups = cols / AFFINE_GROUP_SIZE;
            const num_blocks = cols / HINT8_BLOCK_SIZE;
            var db: [128]u8 = undefined;
            var sb: [160]u8 = undefined;

            const w_loc = self.idx.get(std.fmt.bufPrint(&sb, "{s}.weight", .{src_prefix}) catch unreachable) orelse return error.MissingTensor;
            const src_w_bytes: u64 = @as(u64, total_rows) * @as(u64, cols);
            const dst_w_bytes: u64 = @as(u64, total_rows) * @as(u64, packed_cols);
            const s_bytes: u64 = @as(u64, num_experts) * @as(u64, num_blocks) * @as(u64, rows_per_expert) * 4;

            const w_entry = try Q4TensorEntry.init(
                std.fmt.bufPrint(&db, "{s}.weight", .{dst_prefix}) catch unreachable,
                .u4_nf4,
                .gpu,
                &.{ total_rows, packed_cols },
                0,
                dst_w_bytes,
            );
            const s_entry = try Q4TensorEntry.init(
                std.fmt.bufPrint(&db, "{s}.scales", .{dst_prefix}) catch unreachable,
                .f32,
                .gpu,
                &.{ num_experts, num_blocks, rows_per_expert },
                0,
                s_bytes,
            );

            const scales_idx = self.plan.items.len + 1;
            if (w_loc.dtype == .bf16) {
                if (w_loc.byte_len != src_w_bytes * 2) return error.TensorShapeMismatch;
                try self.plan.append(self.alloc, .{
                    .entry = w_entry,
                    .src = .{ .hint4l_from_bf16 = .{
                        .src_bf16 = w_loc,
                        .num_experts = num_experts,
                        .rows_per_expert = rows_per_expert,
                        .cols = cols,
                        .scales_entry_idx = scales_idx,
                    } },
                });
            } else {
                const s_loc = self.idx.get(std.fmt.bufPrint(&sb, "{s}.scales", .{src_prefix}) catch unreachable) orelse return error.MissingTensor;
                const b_loc = self.idx.get(std.fmt.bufPrint(&sb, "{s}.biases", .{src_prefix}) catch unreachable) orelse return error.MissingTensor;
                if (w_loc.byte_len != src_w_bytes) return error.TensorShapeMismatch;
                if (s_loc.byte_len != @as(u64, total_rows) * @as(u64, groups) * 2) return error.TensorShapeMismatch;
                if (b_loc.byte_len != @as(u64, total_rows) * @as(u64, groups) * 2) return error.TensorShapeMismatch;
                try self.plan.append(self.alloc, .{
                    .entry = w_entry,
                    .src = .{ .hint4l_from_a8g64 = .{
                        .src_w = w_loc,
                        .src_s = s_loc,
                        .src_b = b_loc,
                        .num_experts = num_experts,
                        .rows_per_expert = rows_per_expert,
                        .cols = cols,
                        .scales_entry_idx = scales_idx,
                    } },
                });
            }
            try self.plan.append(self.alloc, .{ .entry = s_entry, .src = .written_by_pair });
        }

        /// Plans GPU-streaming conversion of a dense (`num_experts = 1`) or MoE (`num_experts = E`)
        /// affine-g64 or BF16 linear projection into HINT8-PC (`i8` weights + 1 per-channel `f32` scale/row).
        fn addHint8(
            self: *@This(),
            dst_prefix: []const u8,
            src_prefix: []const u8,
            num_experts: usize,
            rows_per_expert: usize,
            cols: usize,
        ) !void {
            const total_rows = num_experts * rows_per_expert;
            const groups = cols / AFFINE_GROUP_SIZE;
            var db: [128]u8 = undefined;
            var sb: [160]u8 = undefined;

            const w_loc = self.idx.get(std.fmt.bufPrint(&sb, "{s}.weight", .{src_prefix}) catch unreachable) orelse return error.MissingTensor;
            const w_bytes: u64 = @as(u64, total_rows) * @as(u64, cols);
            const s_bytes: u64 = @as(u64, total_rows) * 4;

            const w_entry = try Q4TensorEntry.init(
                std.fmt.bufPrint(&db, "{s}.weight", .{dst_prefix}) catch unreachable,
                .i8,
                .gpu,
                &.{ total_rows, cols },
                0,
                w_bytes,
            );
            const s_entry = if (num_experts == 1)
                try Q4TensorEntry.init(
                    std.fmt.bufPrint(&db, "{s}.scales", .{dst_prefix}) catch unreachable,
                    .f32,
                    .gpu,
                    &.{rows_per_expert},
                    0,
                    s_bytes,
                )
            else
                try Q4TensorEntry.init(
                    std.fmt.bufPrint(&db, "{s}.scales", .{dst_prefix}) catch unreachable,
                    .f32,
                    .gpu,
                    &.{ num_experts, rows_per_expert },
                    0,
                    s_bytes,
                );

            const scales_idx = self.plan.items.len + 1;
            if (w_loc.dtype == .bf16) {
                if (w_loc.byte_len != w_bytes * 2) return error.TensorShapeMismatch;
                try self.plan.append(self.alloc, .{
                    .entry = w_entry,
                    .src = .{ .hint8_from_bf16 = .{
                        .src_bf16 = w_loc,
                        .num_experts = num_experts,
                        .rows_per_expert = rows_per_expert,
                        .cols = cols,
                        .scales_entry_idx = scales_idx,
                    } },
                });
            } else {
                const s_loc = self.idx.get(std.fmt.bufPrint(&sb, "{s}.scales", .{src_prefix}) catch unreachable) orelse return error.MissingTensor;
                const b_loc = self.idx.get(std.fmt.bufPrint(&sb, "{s}.biases", .{src_prefix}) catch unreachable) orelse return error.MissingTensor;
                if (w_loc.byte_len != w_bytes) return error.TensorShapeMismatch;
                if (s_loc.byte_len != @as(u64, total_rows) * @as(u64, groups) * 2) return error.TensorShapeMismatch;
                if (b_loc.byte_len != @as(u64, total_rows) * @as(u64, groups) * 2) return error.TensorShapeMismatch;
                try self.plan.append(self.alloc, .{
                    .entry = w_entry,
                    .src = .{ .hint8_from_a8g64 = .{
                        .src_w = w_loc,
                        .src_s = s_loc,
                        .src_b = b_loc,
                        .num_experts = num_experts,
                        .rows_per_expert = rows_per_expert,
                        .cols = cols,
                        .scales_entry_idx = scales_idx,
                    } },
                });
            }
            try self.plan.append(self.alloc, .{
                .entry = s_entry,
                .src = .written_by_pair,
            });
        }

        fn addNormBf16(self: *@This(), dst_name: []const u8, src_name: []const u8, len: usize, fold_one: bool) !void {
            if (!fold_one) {
                return self.addBf16DirectOrCast(dst_name, src_name, .gpu, &.{len});
            }
            const loc = self.idx.get(src_name) orelse return error.MissingTensor;
            if (loc.byte_len != len * loc.dtype.byteSize()) return error.TensorShapeMismatch;
            const raw = try self.idx.readAlloc(loc);
            defer self.alloc.free(raw);
            const out_bytes = try self.alloc.alloc(u8, len * 2);
            errdefer self.alloc.free(out_bytes);
            const out_u16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, out_bytes));
            switch (loc.dtype) {
                .bf16 => {
                    const u16s: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
                    for (u16s, 0..) |b, i| out_u16[i] = config_mod.f32ToBf16(1.0 + config_mod.bf16ToF32(b));
                },
                .f32 => {
                    const f32s: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, raw));
                    for (f32s, 0..) |v, i| out_u16[i] = config_mod.f32ToBf16(1.0 + v);
                },
                .f16 => {
                    const u16s: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
                    for (u16s, 0..) |bits, i| {
                        const h: f16 = @bitCast(bits);
                        out_u16[i] = config_mod.f32ToBf16(1.0 + @as(f32, @floatCast(h)));
                    }
                },
                else => return error.UnsupportedDType,
            }
            const entry = try Q4TensorEntry.init(dst_name, .bf16, .gpu, &.{len}, 0, out_bytes.len);
            try self.plan.append(self.alloc, .{ .entry = entry, .src = .{ .owned_bytes = out_bytes } });
        }

        fn addSharedExpertGateBf16(self: *@This(), dst_name: []const u8, src_prefix: []const u8, cols: usize) !void {
            var sb: [192]u8 = undefined;
            const w_name = std.fmt.bufPrint(&sb, "{s}.weight", .{src_prefix}) catch unreachable;
            const w_loc = self.idx.get(w_name) orelse return error.MissingTensor;
            if (w_loc.dtype == .bf16 or w_loc.dtype == .f32 or w_loc.dtype == .f16) {
                return self.addBf16DirectOrCast(dst_name, w_name, .gpu, &.{cols});
            }
            const s_loc = self.idx.get(std.fmt.bufPrint(&sb, "{s}.scales", .{src_prefix}) catch unreachable) orelse return error.MissingTensor;
            const b_loc = self.idx.get(std.fmt.bufPrint(&sb, "{s}.biases", .{src_prefix}) catch unreachable) orelse return error.MissingTensor;
            const w_bytes = try self.idx.readAlloc(w_loc);
            defer self.alloc.free(w_bytes);
            const s_bytes = try self.idx.readAlloc(s_loc);
            defer self.alloc.free(s_bytes);
            const b_bytes = try self.idx.readAlloc(b_loc);
            defer self.alloc.free(b_bytes);

            const s_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, s_bytes));
            const b_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, b_bytes));
            const out_bytes = try self.alloc.alloc(u8, cols * 2);
            errdefer self.alloc.free(out_bytes);
            const groups = cols / AFFINE_GROUP_SIZE;
            for (0..groups) |g| {
                const s = config_mod.bf16ToF32(s_u16[g]);
                const b = config_mod.bf16ToF32(b_u16[g]);
                for (0..AFFINE_GROUP_SIZE) |j| {
                    const idx_col = g * AFFINE_GROUP_SIZE + j;
                    const bv = config_mod.f32ToBf16(@as(f32, @floatFromInt(w_bytes[idx_col])) * s + b);
                    std.mem.writeInt(u16, out_bytes[idx_col * 2 ..][0..2], bv, .little);
                }
            }
            const entry = try Q4TensorEntry.init(dst_name, .bf16, .gpu, &.{cols}, 0, out_bytes.len);
            try self.plan.append(self.alloc, .{ .entry = entry, .src = .{ .owned_bytes = out_bytes } });
        }

        fn addHc(self: *@This(), dst_prefix: []const u8, src_prefix: []const u8, c: *const Qwen4Config, use_combine: bool, fold_norm: bool) !void {
            const hc_dim = c.hcDim();
            const lr = c.hc_lowrank;
            const groups = hc_dim / AFFINE_GROUP_SIZE;
            var db: [128]u8 = undefined;
            var sb: [160]u8 = undefined;

            try self.addNormBf16(
                std.fmt.bufPrint(&db, "{s}.hc_norm", .{dst_prefix}) catch unreachable,
                std.fmt.bufPrint(&sb, "{s}.hc_norm.weight", .{src_prefix}) catch unreachable,
                hc_dim,
                fold_norm,
            );

            const inject_name = std.fmt.bufPrint(&sb, "{s}.block_inject_weight.weight", .{src_prefix}) catch unreachable;
            if (use_combine and self.idx.get(inject_name) != null) {
                // Separate `block_inject_weight.weight` (BF16) + `input_mix_weight_down` -> merge & quantize to HINT8-B256!
                const inj_loc = self.idx.get(inject_name).?;
                const down_w_loc = self.idx.get(std.fmt.bufPrint(&sb, "{s}.input_mix_weight_down.weight", .{src_prefix}) catch unreachable) orelse return error.MissingTensor;
                const total_rows = lr + c.hc_count;
                const merged_f32 = try self.alloc.alloc(f32, total_rows * hc_dim);
                defer self.alloc.free(merged_f32);

                if (down_w_loc.dtype == .bf16) {
                    if (down_w_loc.byte_len != lr * hc_dim * 2) return error.TensorShapeMismatch;
                    const dw_raw = try self.idx.readAlloc(down_w_loc);
                    defer self.alloc.free(dw_raw);
                    const u16s: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, dw_raw));
                    for (0..lr * hc_dim) |i| merged_f32[i] = config_mod.bf16ToF32(u16s[i]);
                } else {
                    const down_s_loc = self.idx.get(std.fmt.bufPrint(&sb, "{s}.input_mix_weight_down.scales", .{src_prefix}) catch unreachable) orelse return error.MissingTensor;
                    const down_b_loc = self.idx.get(std.fmt.bufPrint(&sb, "{s}.input_mix_weight_down.biases", .{src_prefix}) catch unreachable) orelse return error.MissingTensor;
                    const dw_raw = try self.idx.readAlloc(down_w_loc);
                    defer self.alloc.free(dw_raw);
                    const ds_raw = try self.idx.readAlloc(down_s_loc);
                    defer self.alloc.free(ds_raw);
                    const db_raw = try self.idx.readAlloc(down_b_loc);
                    defer self.alloc.free(db_raw);
                    const ds_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, ds_raw));
                    const db_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, db_raw));
                    for (0..lr) |r| {
                        for (0..groups) |g| {
                            const s = config_mod.bf16ToF32(ds_u16[r * groups + g]);
                            const b = config_mod.bf16ToF32(db_u16[r * groups + g]);
                            const base = r * hc_dim + g * AFFINE_GROUP_SIZE;
                            for (0..AFFINE_GROUP_SIZE) |j| {
                                merged_f32[base + j] = @as(f32, @floatFromInt(dw_raw[base + j])) * s + b;
                            }
                        }
                    }
                }
                const inj_elems = c.hc_count * hc_dim;
                if (inj_loc.byte_len != inj_elems * inj_loc.dtype.byteSize()) return error.TensorShapeMismatch;
                const inj_raw = try self.idx.readAlloc(inj_loc);
                defer self.alloc.free(inj_raw);
                const inj_dst = merged_f32[lr * hc_dim ..][0..inj_elems];
                switch (inj_loc.dtype) {
                    .bf16 => {
                        const inj_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, inj_raw));
                        for (0..inj_elems) |i| inj_dst[i] = config_mod.bf16ToF32(inj_u16[i]);
                    },
                    .f32 => @memcpy(std.mem.sliceAsBytes(inj_dst), inj_raw),
                    .f16 => {
                        const inj_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, inj_raw));
                        for (0..inj_elems) |i| {
                            const h: f16 = @bitCast(inj_u16[i]);
                            inj_dst[i] = @floatCast(h);
                        }
                    },
                    else => return error.UnsupportedDType,
                }

                var h8 = try config_mod.Hint8HostMatrix.quantizeFromF32(self.alloc, merged_f32, 1, total_rows, hc_dim);
                errdefer h8.deinit(self.alloc);
                const w_owned = try self.alloc.dupe(u8, std.mem.sliceAsBytes(h8.weight));
                errdefer self.alloc.free(w_owned);
                const s_owned = try self.alloc.dupe(u8, std.mem.sliceAsBytes(h8.scales));
                errdefer self.alloc.free(s_owned);
                h8.deinit(self.alloc);

                try self.plan.append(self.alloc, .{
                    .entry = try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.down.weight", .{dst_prefix}) catch unreachable, .i8, .gpu, &.{ total_rows, hc_dim }, 0, w_owned.len),
                    .src = .{ .owned_bytes = w_owned },
                });
                try self.plan.append(self.alloc, .{
                    .entry = try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.down.scales", .{dst_prefix}) catch unreachable, .f32, .gpu, &.{total_rows}, 0, s_owned.len),
                    .src = .{ .owned_bytes = s_owned },
                });
            } else {
                const down_rows = lr + (if (use_combine) c.hc_count else 0);
                try self.addHint8(
                    std.fmt.bufPrint(&db, "{s}.down", .{dst_prefix}) catch unreachable,
                    std.fmt.bufPrint(&sb, "{s}.input_mix_weight_down", .{src_prefix}) catch unreachable,
                    1,
                    down_rows,
                    hc_dim,
                );
            }

            try self.addHint8(
                std.fmt.bufPrint(&db, "{s}.up", .{dst_prefix}) catch unreachable,
                std.fmt.bufPrint(&sb, "{s}.input_mix_weight_up", .{src_prefix}) catch unreachable,
                1,
                hc_dim,
                lr,
            );
        }

        fn addRoutedExperts(
            self: *@This(),
            dst_pfx: []const u8,
            src_pfx: []const u8,
            c: *const Qwen4Config,
        ) !void {
            const d = c.hidden_size;
            const n_exp = c.num_experts;
            const moe_ff = c.moe_intermediate_size;
            var db: [128]u8 = undefined;
            var sb: [192]u8 = undefined;

            const switch_gate_name = std.fmt.bufPrint(&sb, "{s}.mlp.switch_mlp.gate_proj.weight", .{src_pfx}) catch unreachable;
            if (self.idx.get(switch_gate_name) != null) {
                if (self.moe_hint4l) {
                    try self.addHint4l(std.fmt.bufPrint(&db, "{s}.moe.exp_gate", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.mlp.switch_mlp.gate_proj", .{src_pfx}) catch unreachable, n_exp, moe_ff, d);
                    try self.addHint4l(std.fmt.bufPrint(&db, "{s}.moe.exp_up", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.mlp.switch_mlp.up_proj", .{src_pfx}) catch unreachable, n_exp, moe_ff, d);
                    try self.addHint4l(std.fmt.bufPrint(&db, "{s}.moe.exp_down", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.mlp.switch_mlp.down_proj", .{src_pfx}) catch unreachable, n_exp, d, moe_ff);
                } else {
                    try self.addHint8(std.fmt.bufPrint(&db, "{s}.moe.exp_gate", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.mlp.switch_mlp.gate_proj", .{src_pfx}) catch unreachable, n_exp, moe_ff, d);
                    try self.addHint8(std.fmt.bufPrint(&db, "{s}.moe.exp_up", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.mlp.switch_mlp.up_proj", .{src_pfx}) catch unreachable, n_exp, moe_ff, d);
                    try self.addHint8(std.fmt.bufPrint(&db, "{s}.moe.exp_down", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.mlp.switch_mlp.down_proj", .{src_pfx}) catch unreachable, n_exp, d, moe_ff);
                }
                return;
            }

            // Official HF BF16 fused stacked experts: `mlp.experts.gate_up_proj` + `mlp.experts.down_proj`
            // When `--moe-hint4l` is enabled, routed experts are quantized to HINT4L (4-bit NF4_I8 B256)
            // while keeping the dense/attention/shared-expert trunk in HINT8-PC.
            const gu_loc = self.idx.get(std.fmt.bufPrint(&sb, "{s}.mlp.experts.gate_up_proj", .{src_pfx}) catch unreachable) orelse return error.MissingTensor;
            const dn_loc = self.idx.get(std.fmt.bufPrint(&sb, "{s}.mlp.experts.down_proj", .{src_pfx}) catch unreachable) orelse return error.MissingTensor;
            if (gu_loc.dtype != .bf16 or dn_loc.dtype != .bf16) return error.UnsupportedDType;
            if (gu_loc.rank != 3 or dn_loc.rank != 3) return error.TensorShapeMismatch;
            if (gu_loc.dims[0] != n_exp or dn_loc.dims[0] != n_exp) return error.TensorShapeMismatch;
            if (self.moe_hint4l and (d % HINT8_BLOCK_SIZE != 0 or moe_ff % HINT8_BLOCK_SIZE != 0)) {
                return error.TensorShapeMismatch;
            }

            const gu_layout: ExpertFusedLayout = if (gu_loc.dims[1] == 2 * moe_ff and gu_loc.dims[2] == d)
                .e_2ff_d
            else if (gu_loc.dims[1] == d and gu_loc.dims[2] == 2 * moe_ff)
                .e_d_2ff
            else
                return error.TensorShapeMismatch;

            const gu_expected_bytes: u64 = @as(u64, n_exp) * @as(u64, 2 * moe_ff) * @as(u64, d) * 2;
            if (gu_loc.byte_len != gu_expected_bytes) return error.TensorShapeMismatch;

            const gs_idx = self.plan.items.len + 1;
            const uw_idx = self.plan.items.len + 2;
            const us_idx = self.plan.items.len + 3;

            if (self.moe_hint4l) {
                const packed_d = d / 2;
                const num_blocks_d = d / HINT8_BLOCK_SIZE;
                const w_gu_bytes: u64 = @as(u64, n_exp) * @as(u64, moe_ff) * @as(u64, packed_d);
                const s_gu_bytes: u64 = @as(u64, n_exp) * @as(u64, num_blocks_d) * @as(u64, moe_ff) * 4;
                try self.plan.append(self.alloc, .{
                    .entry = try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.moe.exp_gate.weight", .{dst_pfx}) catch unreachable, .u4_nf4, .gpu, &.{ n_exp * moe_ff, packed_d }, 0, w_gu_bytes),
                    .src = .{ .fused_gate_up_from_bf16 = .{
                        .src_bf16 = gu_loc,
                        .layout = gu_layout,
                        .moe_hint4l = true,
                        .num_experts = n_exp,
                        .moe_ff = moe_ff,
                        .d = d,
                        .gate_scales_entry_idx = gs_idx,
                        .up_weight_entry_idx = uw_idx,
                        .up_scales_entry_idx = us_idx,
                    } },
                });
                try self.plan.append(self.alloc, .{
                    .entry = try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.moe.exp_gate.scales", .{dst_pfx}) catch unreachable, .f32, .gpu, &.{ n_exp, num_blocks_d, moe_ff }, 0, s_gu_bytes),
                    .src = .written_by_pair,
                });
                try self.plan.append(self.alloc, .{
                    .entry = try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.moe.exp_up.weight", .{dst_pfx}) catch unreachable, .u4_nf4, .gpu, &.{ n_exp * moe_ff, packed_d }, 0, w_gu_bytes),
                    .src = .written_by_pair,
                });
                try self.plan.append(self.alloc, .{
                    .entry = try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.moe.exp_up.scales", .{dst_pfx}) catch unreachable, .f32, .gpu, &.{ n_exp, num_blocks_d, moe_ff }, 0, s_gu_bytes),
                    .src = .written_by_pair,
                });
            } else {
                const w_gu_bytes: u64 = @as(u64, n_exp) * @as(u64, moe_ff) * @as(u64, d);
                const s_gu_bytes: u64 = @as(u64, n_exp) * @as(u64, moe_ff) * 4;
                try self.plan.append(self.alloc, .{
                    .entry = try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.moe.exp_gate.weight", .{dst_pfx}) catch unreachable, .i8, .gpu, &.{ n_exp * moe_ff, d }, 0, w_gu_bytes),
                    .src = .{ .fused_gate_up_from_bf16 = .{
                        .src_bf16 = gu_loc,
                        .layout = gu_layout,
                        .moe_hint4l = false,
                        .num_experts = n_exp,
                        .moe_ff = moe_ff,
                        .d = d,
                        .gate_scales_entry_idx = gs_idx,
                        .up_weight_entry_idx = uw_idx,
                        .up_scales_entry_idx = us_idx,
                    } },
                });
                try self.plan.append(self.alloc, .{
                    .entry = try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.moe.exp_gate.scales", .{dst_pfx}) catch unreachable, .f32, .gpu, &.{ n_exp, moe_ff }, 0, s_gu_bytes),
                    .src = .written_by_pair,
                });
                try self.plan.append(self.alloc, .{
                    .entry = try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.moe.exp_up.weight", .{dst_pfx}) catch unreachable, .i8, .gpu, &.{ n_exp * moe_ff, d }, 0, w_gu_bytes),
                    .src = .written_by_pair,
                });
                try self.plan.append(self.alloc, .{
                    .entry = try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.moe.exp_up.scales", .{dst_pfx}) catch unreachable, .f32, .gpu, &.{ n_exp, moe_ff }, 0, s_gu_bytes),
                    .src = .written_by_pair,
                });
            }

            // `experts.down_proj`: `[E, D, moe_ff]` (direct) or `[E, moe_ff, D]` (transposed)
            const raw_dn_elems: u64 = @as(u64, n_exp) * @as(u64, d) * @as(u64, moe_ff);
            if (dn_loc.byte_len != raw_dn_elems * 2) return error.TensorShapeMismatch;
            const dn_scales_idx = self.plan.items.len + 1;
            const dn_w_entry = if (self.moe_hint4l) blk: {
                const packed_ff = moe_ff / 2;
                break :blk try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.moe.exp_down.weight", .{dst_pfx}) catch unreachable, .u4_nf4, .gpu, &.{ n_exp * d, packed_ff }, 0, @as(u64, n_exp) * @as(u64, d) * @as(u64, packed_ff));
            } else try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.moe.exp_down.weight", .{dst_pfx}) catch unreachable, .i8, .gpu, &.{ n_exp * d, moe_ff }, 0, raw_dn_elems);

            const dn_s_entry = if (self.moe_hint4l) blk: {
                const num_blocks_ff = moe_ff / HINT8_BLOCK_SIZE;
                break :blk try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.moe.exp_down.scales", .{dst_pfx}) catch unreachable, .f32, .gpu, &.{ n_exp, num_blocks_ff, d }, 0, @as(u64, n_exp) * @as(u64, num_blocks_ff) * @as(u64, d) * 4);
            } else try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.moe.exp_down.scales", .{dst_pfx}) catch unreachable, .f32, .gpu, &.{ n_exp, d }, 0, @as(u64, n_exp) * @as(u64, d) * 4);

            if (dn_loc.dims[1] == d and dn_loc.dims[2] == moe_ff) {
                if (self.moe_hint4l) {
                    try self.plan.append(self.alloc, .{
                        .entry = dn_w_entry,
                        .src = .{ .hint4l_from_bf16 = .{
                            .src_bf16 = dn_loc,
                            .num_experts = n_exp,
                            .rows_per_expert = d,
                            .cols = moe_ff,
                            .scales_entry_idx = dn_scales_idx,
                        } },
                    });
                } else {
                    try self.plan.append(self.alloc, .{
                        .entry = dn_w_entry,
                        .src = .{ .hint8_from_bf16 = .{
                            .src_bf16 = dn_loc,
                            .num_experts = n_exp,
                            .rows_per_expert = d,
                            .cols = moe_ff,
                            .scales_entry_idx = dn_scales_idx,
                        } },
                    });
                }
            } else if (dn_loc.dims[1] == moe_ff and dn_loc.dims[2] == d) {
                try self.plan.append(self.alloc, .{
                    .entry = dn_w_entry,
                    .src = .{ .transposed_experts_from_bf16 = .{
                        .src_bf16 = dn_loc,
                        .moe_hint4l = self.moe_hint4l,
                        .num_experts = n_exp,
                        .rows_per_expert = d,
                        .cols = moe_ff,
                        .scales_entry_idx = dn_scales_idx,
                    } },
                });
            } else {
                return error.TensorShapeMismatch;
            }
            try self.plan.append(self.alloc, .{
                .entry = dn_s_entry,
                .src = .written_by_pair,
            });
        }

        fn addLayer(self: *@This(), dst_pfx: []const u8, src_pfx: []const u8, c: *const Qwen4Config, lt: config_mod.LayerType, fold_hc: bool, fold_qk: bool, fold_idx: bool) !void {
            const d = c.hidden_size;
            var db: [128]u8 = undefined;
            var sb: [192]u8 = undefined;

            try self.addHc(
                std.fmt.bufPrint(&db, "{s}.attn_hc", .{dst_pfx}) catch unreachable,
                std.fmt.bufPrint(&sb, "{s}.attn_hyper_connection", .{src_pfx}) catch unreachable,
                c,
                true,
                fold_hc,
            );

            switch (lt) {
                .linear_attention => {
                    try self.addHint8(std.fmt.bufPrint(&db, "{s}.gdn.qkv", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.linear_attn.in_proj_qkv", .{src_pfx}) catch unreachable, 1, c.gdnConvDim(), d);
                    try self.addHint8(std.fmt.bufPrint(&db, "{s}.gdn.z", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.linear_attn.in_proj_z", .{src_pfx}) catch unreachable, 1, c.gdnValueDim(), d);
                    try self.addHint8(std.fmt.bufPrint(&db, "{s}.gdn.b", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.linear_attn.in_proj_b", .{src_pfx}) catch unreachable, 1, c.linear_num_value_heads, d);
                    try self.addHint8(std.fmt.bufPrint(&db, "{s}.gdn.a", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.linear_attn.in_proj_a", .{src_pfx}) catch unreachable, 1, c.linear_num_value_heads, d);
                    try self.addBf16DirectOrCast(std.fmt.bufPrint(&db, "{s}.gdn.conv1d", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.linear_attn.conv1d.weight", .{src_pfx}) catch unreachable, .gpu, &.{ c.gdnConvDim(), c.linear_conv_kernel_dim });
                    try self.addBf16DirectOrCast(std.fmt.bufPrint(&db, "{s}.gdn.dt_bias", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.linear_attn.dt_bias", .{src_pfx}) catch unreachable, .gpu, &.{c.linear_num_value_heads});
                    try self.addBf16DirectOrCast(std.fmt.bufPrint(&db, "{s}.gdn.a_log", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.linear_attn.A_log", .{src_pfx}) catch unreachable, .gpu, &.{c.linear_num_value_heads});
                    try self.addBf16DirectOrCast(std.fmt.bufPrint(&db, "{s}.gdn.norm", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.linear_attn.norm.weight", .{src_pfx}) catch unreachable, .gpu, &.{c.linear_value_head_dim});
                    try self.addHint8(std.fmt.bufPrint(&db, "{s}.gdn.out", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.linear_attn.out_proj", .{src_pfx}) catch unreachable, 1, d, c.gdnValueDim());
                },
                .full_attention => {
                    try self.addHint8(std.fmt.bufPrint(&db, "{s}.attn.q", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.self_attn.q_proj", .{src_pfx}) catch unreachable, 1, c.qProjOutDim(), d);
                    try self.addHint8(std.fmt.bufPrint(&db, "{s}.attn.k", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.self_attn.k_proj", .{src_pfx}) catch unreachable, 1, c.kvDim(), d);
                    try self.addHint8(std.fmt.bufPrint(&db, "{s}.attn.v", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.self_attn.v_proj", .{src_pfx}) catch unreachable, 1, c.kvDim(), d);
                    try self.addHint8(std.fmt.bufPrint(&db, "{s}.attn.o", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.self_attn.o_proj", .{src_pfx}) catch unreachable, 1, d, c.qDim());
                    try self.addNormBf16(std.fmt.bufPrint(&db, "{s}.attn.q_norm", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.self_attn.q_norm.weight", .{src_pfx}) catch unreachable, c.head_dim, fold_qk);
                    try self.addNormBf16(std.fmt.bufPrint(&db, "{s}.attn.k_norm", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.self_attn.k_norm.weight", .{src_pfx}) catch unreachable, c.head_dim, fold_qk);
                    try self.addHint8(std.fmt.bufPrint(&db, "{s}.attn.idx_qk", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.self_attn.indexer.index_qk_proj", .{src_pfx}) catch unreachable, 1, c.indexerProjOutDim(), d);
                    try self.addNormBf16(std.fmt.bufPrint(&db, "{s}.attn.idx_qn", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.self_attn.indexer.q_layernorm.weight", .{src_pfx}) catch unreachable, c.indexer_head_dim, fold_idx);
                    try self.addNormBf16(std.fmt.bufPrint(&db, "{s}.attn.idx_kn", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.self_attn.indexer.k_layernorm.weight", .{src_pfx}) catch unreachable, c.indexer_head_dim, fold_idx);
                },
            }

            try self.addHc(
                std.fmt.bufPrint(&db, "{s}.mlp_hc", .{dst_pfx}) catch unreachable,
                std.fmt.bufPrint(&sb, "{s}.mlp_hyper_connection", .{src_pfx}) catch unreachable,
                c,
                true,
                fold_hc,
            );
            try self.addBf16DirectOrCast(std.fmt.bufPrint(&db, "{s}.moe.gate", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.mlp.gate.weight", .{src_pfx}) catch unreachable, .gpu, &.{ c.num_experts, d });
            try self.addRoutedExperts(dst_pfx, src_pfx, c);
            try self.addHint8(std.fmt.bufPrint(&db, "{s}.moe.sh_gate", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.mlp.shared_expert.gate_proj", .{src_pfx}) catch unreachable, 1, c.shared_expert_intermediate_size, d);
            try self.addHint8(std.fmt.bufPrint(&db, "{s}.moe.sh_up", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.mlp.shared_expert.up_proj", .{src_pfx}) catch unreachable, 1, c.shared_expert_intermediate_size, d);
            try self.addHint8(std.fmt.bufPrint(&db, "{s}.moe.sh_down", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.mlp.shared_expert.down_proj", .{src_pfx}) catch unreachable, 1, d, c.shared_expert_intermediate_size);
            try self.addSharedExpertGateBf16(std.fmt.bufPrint(&db, "{s}.moe.sh_egate", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.mlp.shared_expert_gate", .{src_pfx}) catch unreachable, d);
        }

        fn addVisionAsF16(self: *@This(), dst_name: []const u8, src_name: []const u8, dims: []const usize) !void {
            const loc = self.idx.get(src_name) orelse return error.MissingTensor;
            var numel: usize = 1;
            for (dims) |d| numel *= d;
            if (loc.byte_len != numel * loc.dtype.byteSize()) return error.TensorShapeMismatch;
            const raw = try self.idx.readAlloc(loc);
            defer self.alloc.free(raw);
            const out_bytes = try self.alloc.alloc(u8, numel * 2);
            errdefer self.alloc.free(out_bytes);
            switch (loc.dtype) {
                .bf16 => {
                    for (0..numel) |i| {
                        const b = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                        const h: f16 = @floatCast(config_mod.bf16ToF32(b));
                        std.mem.writeInt(u16, out_bytes[i * 2 ..][0..2], @bitCast(h), .little);
                    }
                },
                .f16 => @memcpy(out_bytes, raw),
                .f32 => {
                    for (0..numel) |i| {
                        const v: f32 = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
                        const h: f16 = @floatCast(v);
                        std.mem.writeInt(u16, out_bytes[i * 2 ..][0..2], @bitCast(h), .little);
                    }
                },
                else => return error.UnsupportedDType,
            }
            const entry = try Q4TensorEntry.init(dst_name, .f16, .gpu, dims, 0, out_bytes.len);
            try self.plan.append(self.alloc, .{ .entry = entry, .src = .{ .owned_bytes = out_bytes } });
        }

        fn addVisionAsF32(self: *@This(), dst_name: []const u8, src_name: []const u8, dims: []const usize) !void {
            const loc = self.idx.get(src_name) orelse return error.MissingTensor;
            var numel: usize = 1;
            for (dims) |d| numel *= d;
            if (loc.byte_len != numel * loc.dtype.byteSize()) return error.TensorShapeMismatch;
            const raw = try self.idx.readAlloc(loc);
            defer self.alloc.free(raw);
            const out_bytes = try self.alloc.alloc(u8, numel * 4);
            errdefer self.alloc.free(out_bytes);
            switch (loc.dtype) {
                .bf16 => {
                    for (0..numel) |i| {
                        const b = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                        const v = config_mod.bf16ToF32(b);
                        std.mem.writeInt(u32, out_bytes[i * 4 ..][0..4], @bitCast(v), .little);
                    }
                },
                .f16 => {
                    for (0..numel) |i| {
                        const h: f16 = @bitCast(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
                        const v: f32 = @floatCast(h);
                        std.mem.writeInt(u32, out_bytes[i * 4 ..][0..4], @bitCast(v), .little);
                    }
                },
                .f32 => @memcpy(out_bytes, raw),
                else => return error.UnsupportedDType,
            }
            const entry = try Q4TensorEntry.init(dst_name, .f32, .gpu, dims, 0, out_bytes.len);
            try self.plan.append(self.alloc, .{ .entry = entry, .src = .{ .owned_bytes = out_bytes } });
        }
        fn addDFlash2F32(
            self: *@This(),
            df_st: *const StreamingSafetensors,
            dst_name: []const u8,
            src_name: []const u8,
            dims: []const usize,
        ) !void {
            const loc = df_st.findTensor(src_name) orelse return error.MissingTensor;
            if (loc.shape.len != dims.len) return error.TensorShapeMismatch;
            var numel: usize = 1;
            for (dims, 0..) |d, i| {
                if (loc.shape[i] != d) return error.TensorShapeMismatch;
                numel *= d;
            }
            const entry = try Q4TensorEntry.init(dst_name, .f32, .gpu, dims, 0, @as(u64, numel) * 4);
            try self.plan.append(self.alloc, .{
                .entry = entry,
                .src = .{ .dflash2_f32 = try DFlash2F32Job.init(src_name, numel) },
            });
        }

        fn addDFlash2I8(
            self: *@This(),
            df_st: *const StreamingSafetensors,
            dst_name: []const u8,
            src_name: []const u8,
            rows: usize,
            cols: usize,
        ) !void {
            const loc = df_st.findTensor(src_name) orelse return error.MissingTensor;
            if (loc.shape.len != 2 or loc.shape[0] != rows or loc.shape[1] != cols) return error.TensorShapeMismatch;
            const w_entry = try Q4TensorEntry.init(dst_name, .i8, .gpu, &.{ rows, cols }, 0, @as(u64, rows) * @as(u64, cols));
            var sb: [rfrt_io.Q4_MAX_NAME_LEN + 1]u8 = undefined;
            const sname = std.fmt.bufPrint(&sb, "{s}.scales", .{dst_name}) catch return error.CorruptTensorTable;
            const s_entry = try Q4TensorEntry.init(sname, .f32, .gpu, &.{rows}, 0, @as(u64, rows) * 4);
            const scales_idx = self.plan.items.len + 1;
            try self.plan.append(self.alloc, .{
                .entry = w_entry,
                .src = .{ .dflash2_i8 = try DFlash2I8Job.init(src_name, rows, cols, scales_idx) },
            });
            try self.plan.append(self.alloc, .{
                .entry = s_entry,
                .src = .written_by_pair,
            });
        }
    };

    var p = Planner{ .alloc = allocator, .idx = &idx, .plan = &plan, .moe_hint4l = opts.moe_hint4l };

    // 1. Zone 0 (GPU weights): embed_tokens (a8g64), 40 HINT8-B256 layers, PLE, hc_mixer, lm_head, Vision, optional DFlash-2
    var d_pfx: [32]u8 = undefined;
    var s_pfx: [96]u8 = undefined;
    try p.addAffine(
        "embed_tokens",
        std.fmt.bufPrint(&s_pfx, "{s}.embed_tokens", .{lm_pfx}) catch unreachable,
        .gpu,
        cfg.vocab_size,
        cfg.hidden_size,
    );

    for (0..cfg.num_hidden_layers) |li| {
        const dp = std.fmt.bufPrint(&d_pfx, "L{d}", .{li}) catch unreachable;
        const sp = std.fmt.bufPrint(&s_pfx, "{s}.layers.{d}", .{ lm_pfx, li }) catch unreachable;
        try p.addLayer(dp, sp, &cfg, cfg.layer_types[li], fold_flags.hc_norm, fold_flags.qk_norm, fold_flags.idx_norm);
    }

    if (cfg.has_ple) {
        const ple_sp = std.fmt.bufPrint(&s_pfx, "{s}.layers.{d}.ple", .{ lm_pfx, cfg.ple_layer_idx }) catch unreachable;
        var sb: [192]u8 = undefined;
        try p.addHint8("ple.key_proj", std.fmt.bufPrint(&sb, "{s}.key_proj", .{ple_sp}) catch unreachable, 1, cfg.hcDim(), cfg.ple_embed_dim);
        try p.addHint8("ple.value_proj", std.fmt.bufPrint(&sb, "{s}.value_proj", .{ple_sp}) catch unreachable, 1, cfg.hidden_size, cfg.ple_embed_dim);
        try p.addNormBf16("ple.norm_key", std.fmt.bufPrint(&sb, "{s}.norm_key.weight", .{ple_sp}) catch unreachable, cfg.hcDim(), fold_flags.ple_norm);
        try p.addNormBf16("ple.norm_query", std.fmt.bufPrint(&sb, "{s}.norm_query.weight", .{ple_sp}) catch unreachable, cfg.hcDim(), fold_flags.ple_norm);
        try p.addNormBf16("ple.norm_conv", std.fmt.bufPrint(&sb, "{s}.norm_conv.weight", .{ple_sp}) catch unreachable, cfg.hcDim(), fold_flags.ple_norm);
        try p.addBf16DirectOrCast("ple.conv1d", std.fmt.bufPrint(&sb, "{s}.conv1d.weight", .{ple_sp}) catch unreachable, .gpu, &.{ cfg.hcDim(), cfg.ple_conv_kernel_size });
    }

    try p.addHc("hc_mixer", std.fmt.bufPrint(&s_pfx, "{s}.hyper_connection_mixer", .{lm_pfx}) catch unreachable, &cfg, false, fold_flags.hc_norm);
    if (!cfg.tie_word_embeddings) {
        try p.addHint8("lm_head", "lm_head", 1, cfg.vocab_size, cfg.hidden_size);
    }

    if (cfg.has_mtp) {
        try p.addNormBf16("mtp.pre_fc_norm_emb", "mtp.pre_fc_norm_embedding.weight", cfg.hidden_size, mtp_fold_one);
        try p.addNormBf16("mtp.pre_fc_norm_hid", "mtp.pre_fc_norm_hidden.weight", cfg.hcDim(), mtp_fold_one);
        try p.addHint8("mtp.fc_emb", "mtp.fc_embedding", 1, cfg.hidden_size, cfg.hidden_size);
        try p.addHint8("mtp.fc_hid", "mtp.fc_hidden", 1, cfg.hidden_size, cfg.hidden_size);
        try p.addLayer("mtp.L0", "mtp.layers.0", &cfg, .full_attention, mtp_fold_one, fold_flags.mtp_qk_norm, fold_flags.mtp_idx_norm);
        try p.addHc("mtp.hc_mixer", "mtp.hyper_connection_mixer", &cfg, false, mtp_fold_one);
    }

    var dflash2_tensors: usize = 0;
    var dflash2_bytes: u64 = 0;
    if (df_cfg_opt) |df_cfg| {
        const df_st = &df_st_opt.?;
        const df_start = plan.items.len;

        // Transfer ownership of config JSON bytes into the plan
        const cfg_json = df_cfg_json_opt.?;
        df_cfg_json_opt = null;
        try plan.append(allocator, .{
            .entry = try Q4TensorEntry.init("dflash2.config.json", .u8, .gpu, &.{cfg_json.len}, 0, cfg_json.len),
            .src = .{ .owned_bytes = cfg_json },
        });

        const dd = df_cfg.hidden_size;
        const dff = df_cfg.intermediate_size;
        const dq_dim = df_cfg.qDim();
        const dkv_dim = df_cfg.kvDim();
        const dhd = df_cfg.head_dim;
        const dr = df_cfg.selector_rank;
        const dcproj = df_cfg.convProjOutDim();

        try p.addDFlash2I8(df_st, "dflash2.fc.weight", "fc.weight", dd, df_cfg.fcInDim());
        try p.addDFlash2F32(df_st, "dflash2.hidden_norm.weight", "hidden_norm.weight", &.{dd});
        try p.addDFlash2F32(df_st, "dflash2.norm.weight", "norm.weight", &.{dd});
        try p.addDFlash2I8(df_st, "dflash2.candidate_selector.hidden_projection.weight", "candidate_selector.hidden_projection.weight", dr, dd);
        try p.addDFlash2I8(df_st, "dflash2.candidate_selector.predecessor_codebook", "candidate_selector.predecessor_codebook", df_cfg.vocab_size, dr);
        try p.addDFlash2I8(df_st, "dflash2.candidate_selector.successor_codebook", "candidate_selector.successor_codebook", df_cfg.vocab_size, dr);

        var snb: [80]u8 = undefined;
        var dnb: [rfrt_io.Q4_MAX_NAME_LEN + 1]u8 = undefined;
        for (0..df_cfg.num_hidden_layers) |li| {
            try p.addDFlash2F32(df_st, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.input_layernorm.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.input_layernorm.weight", .{li}) catch unreachable, &.{dd});
            try p.addDFlash2F32(df_st, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.post_attention_layernorm.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.post_attention_layernorm.weight", .{li}) catch unreachable, &.{dd});
            try p.addDFlash2F32(df_st, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.attention_conv.base_kernel", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.attention_conv.base_kernel", .{li}) catch unreachable, &.{ 2, 2, dd });
            try p.addDFlash2I8(df_st, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.attention_conv.kernel_projection.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.attention_conv.kernel_projection.weight", .{li}) catch unreachable, dcproj, dd);
            try p.addDFlash2I8(df_st, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.self_attn.q_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.self_attn.q_proj.weight", .{li}) catch unreachable, dq_dim, dd);
            try p.addDFlash2I8(df_st, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.self_attn.k_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.self_attn.k_proj.weight", .{li}) catch unreachable, dkv_dim, dd);
            try p.addDFlash2I8(df_st, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.self_attn.v_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.self_attn.v_proj.weight", .{li}) catch unreachable, dkv_dim, dd);
            try p.addDFlash2I8(df_st, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.self_attn.o_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.self_attn.o_proj.weight", .{li}) catch unreachable, dd, dq_dim);
            try p.addDFlash2F32(df_st, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.self_attn.q_norm.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.self_attn.q_norm.weight", .{li}) catch unreachable, &.{dhd});
            try p.addDFlash2F32(df_st, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.self_attn.k_norm.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.self_attn.k_norm.weight", .{li}) catch unreachable, &.{dhd});
            try p.addDFlash2F32(df_st, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.mlp_conv.base_kernel", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.mlp_conv.base_kernel", .{li}) catch unreachable, &.{ 2, 2, dd });
            try p.addDFlash2I8(df_st, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.mlp_conv.kernel_projection.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.mlp_conv.kernel_projection.weight", .{li}) catch unreachable, dcproj, dd);
            try p.addDFlash2I8(df_st, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.mlp.gate_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.mlp.gate_proj.weight", .{li}) catch unreachable, dff, dd);
            try p.addDFlash2I8(df_st, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.mlp.up_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.mlp.up_proj.weight", .{li}) catch unreachable, dff, dd);
            try p.addDFlash2I8(df_st, std.fmt.bufPrint(&dnb, "dflash2.layers.{d}.mlp.down_proj.weight", .{li}) catch unreachable, std.fmt.bufPrint(&snb, "layers.{d}.mlp.down_proj.weight", .{li}) catch unreachable, dd, dff);
        }
        dflash2_tensors = plan.items.len - df_start;
        for (plan.items[df_start..]) |it| dflash2_bytes += it.entry.byte_len;
    }

    if (cfg.has_vision) {
        const vc = cfg.vision_config;
        const vd = vc.hidden_size;
        const vff = vc.intermediate_size;
        const patch_in = vc.in_channels * vc.temporal_patch_size * vc.patch_size * vc.patch_size;
        const merge_dim = vd * vc.spatial_merge_size * vc.spatial_merge_size;
        var vb: [128]u8 = undefined;
        var vs: [192]u8 = undefined;
        try p.addVisionAsF16("vision.patch_embed.w", std.fmt.bufPrint(&vs, "{s}.patch_embed.proj.weight", .{vis_pfx}) catch unreachable, &.{ vd, patch_in });
        try p.addVisionAsF32("vision.patch_embed.b", std.fmt.bufPrint(&vs, "{s}.patch_embed.proj.bias", .{vis_pfx}) catch unreachable, &.{vd});
        try p.addVisionAsF32("vision.pos_embed", std.fmt.bufPrint(&vs, "{s}.pos_embed.weight", .{vis_pfx}) catch unreachable, &.{ vc.num_position_embeddings, vd });
        for (0..vc.depth) |bi| {
            try p.addVisionAsF32(std.fmt.bufPrint(&vb, "vision.B{d}.n1.w", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "{s}.blocks.{d}.norm1.weight", .{ vis_pfx, bi }) catch unreachable, &.{vd});
            try p.addVisionAsF32(std.fmt.bufPrint(&vb, "vision.B{d}.n1.b", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "{s}.blocks.{d}.norm1.bias", .{ vis_pfx, bi }) catch unreachable, &.{vd});
            try p.addVisionAsF16(std.fmt.bufPrint(&vb, "vision.B{d}.qkv.w", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "{s}.blocks.{d}.attn.qkv.weight", .{ vis_pfx, bi }) catch unreachable, &.{ 3 * vd, vd });
            try p.addVisionAsF32(std.fmt.bufPrint(&vb, "vision.B{d}.qkv.b", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "{s}.blocks.{d}.attn.qkv.bias", .{ vis_pfx, bi }) catch unreachable, &.{3 * vd});
            try p.addVisionAsF16(std.fmt.bufPrint(&vb, "vision.B{d}.proj.w", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "{s}.blocks.{d}.attn.proj.weight", .{ vis_pfx, bi }) catch unreachable, &.{ vd, vd });
            try p.addVisionAsF32(std.fmt.bufPrint(&vb, "vision.B{d}.proj.b", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "{s}.blocks.{d}.attn.proj.bias", .{ vis_pfx, bi }) catch unreachable, &.{vd});
            try p.addVisionAsF32(std.fmt.bufPrint(&vb, "vision.B{d}.n2.w", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "{s}.blocks.{d}.norm2.weight", .{ vis_pfx, bi }) catch unreachable, &.{vd});
            try p.addVisionAsF32(std.fmt.bufPrint(&vb, "vision.B{d}.n2.b", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "{s}.blocks.{d}.norm2.bias", .{ vis_pfx, bi }) catch unreachable, &.{vd});
            try p.addVisionAsF16(std.fmt.bufPrint(&vb, "vision.B{d}.fc1.w", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "{s}.blocks.{d}.mlp.linear_fc1.weight", .{ vis_pfx, bi }) catch unreachable, &.{ vff, vd });
            try p.addVisionAsF32(std.fmt.bufPrint(&vb, "vision.B{d}.fc1.b", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "{s}.blocks.{d}.mlp.linear_fc1.bias", .{ vis_pfx, bi }) catch unreachable, &.{vff});
            try p.addVisionAsF16(std.fmt.bufPrint(&vb, "vision.B{d}.fc2.w", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "{s}.blocks.{d}.mlp.linear_fc2.weight", .{ vis_pfx, bi }) catch unreachable, &.{ vd, vff });
            try p.addVisionAsF32(std.fmt.bufPrint(&vb, "vision.B{d}.fc2.b", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "{s}.blocks.{d}.mlp.linear_fc2.bias", .{ vis_pfx, bi }) catch unreachable, &.{vd});
        }
        try p.addVisionAsF32("vision.merger.norm.w", std.fmt.bufPrint(&vs, "{s}.merger.norm.weight", .{vis_pfx}) catch unreachable, &.{vd});
        try p.addVisionAsF32("vision.merger.norm.b", std.fmt.bufPrint(&vs, "{s}.merger.norm.bias", .{vis_pfx}) catch unreachable, &.{vd});
        try p.addVisionAsF16("vision.merger.fc1.w", std.fmt.bufPrint(&vs, "{s}.merger.linear_fc1.weight", .{vis_pfx}) catch unreachable, &.{ merge_dim, merge_dim });
        try p.addVisionAsF32("vision.merger.fc1.b", std.fmt.bufPrint(&vs, "{s}.merger.linear_fc1.bias", .{vis_pfx}) catch unreachable, &.{merge_dim});
        try p.addVisionAsF16("vision.merger.fc2.w", std.fmt.bufPrint(&vs, "{s}.merger.linear_fc2.weight", .{vis_pfx}) catch unreachable, &.{ vc.out_hidden_size, merge_dim });
        try p.addVisionAsF32("vision.merger.fc2.b", std.fmt.bufPrint(&vs, "{s}.merger.linear_fc2.bias", .{vis_pfx}) catch unreachable, &.{vc.out_hidden_size});
    }

    // 2. Zone 1 (CPU-mmap Engram tables — placed at the end of the file, 4KB aligned!)
    if (cfg.has_ple) {
        const hash_spec = config_mod.EngramHashSpec.init(&cfg, 0);
        const n_heads = cfg.ngramHeads();
        const hdim = cfg.ngramHeadDim();
        var db: [128]u8 = undefined;
        var sb: [192]u8 = undefined;
        for (0..n_heads) |h| {
            const rows: usize = @intCast(hash_spec.head_vocab_sizes[h]);
            const dst_name = std.fmt.bufPrint(&db, "ple.ngram.{d}", .{h}) catch unreachable;
            if (sharded_ngram_opt) |*sn| {
                try p.addAffineFromShardedNgram(dst_name, sn.head_offsets[h], rows, hdim);
            } else {
                try p.addAffine(
                    dst_name,
                    std.fmt.bufPrint(&sb, "{s}.layers.{d}.ple.ple_embedding.ngram_embedding.{d}", .{ lm_pfx, cfg.ple_layer_idx, h }) catch unreachable,
                    .host_mmap,
                    rows,
                    hdim,
                );
            }
        }
    }

    // 3. Assign aligned offsets & build header + tensor table + SHA-256 digest
    const table_bytes: u64 = @as(u64, plan.items.len) * rfrt_io.Q4_ENTRY_BYTES;
    const data_offset = rfrt_io.alignUp(rfrt_io.Q4_HEADER_BYTES + table_bytes, rfrt_io.Q4_ZONE_ALIGN);
    var cur_off = data_offset;
    var entered_host_zone = false;
    var gpu_count: usize = 0;
    var host_count: usize = 0;
    var gpu_bytes: u64 = 0;
    var host_bytes: u64 = 0;

    for (plan.items) |*it| {
        if (it.entry.residency == .host_mmap and !entered_host_zone) {
            cur_off = rfrt_io.alignUp(cur_off, rfrt_io.Q4_ZONE_ALIGN);
            entered_host_zone = true;
        } else {
            cur_off = rfrt_io.alignUp(cur_off, rfrt_io.Q4_TENSOR_ALIGN);
        }
        it.entry.data_offset = cur_off;
        cur_off += it.entry.byte_len;
        if (it.entry.residency == .gpu) {
            gpu_count += 1;
            gpu_bytes += it.entry.byte_len;
        } else {
            host_count += 1;
            host_bytes += it.entry.byte_len;
        }
    }
    const trailer_offset = rfrt_io.alignUp(cur_off, rfrt_io.Q4_TENSOR_ALIGN);
    const file_size = trailer_offset + rfrt_io.Q4_TRAILER_BYTES;

    var flags: u32 = rfrt_io.FLAG_Q4_HINT8_PC;
    if (opts.moe_hint4l) flags |= rfrt_io.FLAG_Q4_MOE_HINT4L;
    if (cfg.has_ple) flags |= rfrt_io.FLAG_Q4_HAS_PLE;
    if (cfg.has_mtp) flags |= rfrt_io.FLAG_Q4_HAS_MTP;
    if (cfg.has_dflash2) flags |= rfrt_io.FLAG_Q4_HAS_DFLASH2;
    if (cfg.has_vision) flags |= rfrt_io.FLAG_Q4_HAS_VISION;
    if (cfg.tie_word_embeddings) flags |= rfrt_io.FLAG_Q4_TIED_EMBEDDINGS;

    var hdr_raw: [rfrt_io.Q4_HEADER_BYTES]u8 = undefined;
    rfrt_io.encodeHeaderAndMeta(&cfg, flags, plan.items.len, data_offset, file_size, &hdr_raw);

    const table_raw = try allocator.alloc(u8, @intCast(table_bytes));
    defer allocator.free(table_raw);
    for (plan.items, 0..) |it, i| {
        const slot: *[rfrt_io.Q4_ENTRY_BYTES]u8 = @ptrCast(table_raw[i * rfrt_io.Q4_ENTRY_BYTES ..][0..rfrt_io.Q4_ENTRY_BYTES]);
        it.entry.encode(slot);
    }

    var hasher = Sha256.init(.{});
    hasher.update(&hdr_raw);
    hasher.update(table_raw);
    var digest: [rfrt_io.Q4_TRAILER_BYTES]u8 = undefined;
    hasher.final(&digest);

    // 4. Stream output `.rfrt` file with GPU HINT8-B256 conversion & 64 MiB bounce buffer!
    var q4_kernels = try Qwen4KernelLib.init(device);
    defer q4_kernels.deinit();
    var gpu_conv = try GpuHint8Converter.init(device, &q4_kernels);
    defer gpu_conv.deinit();

    var out_file = try dir.createFile(io, out_rfrt_path, .{ .truncate = true });
    defer out_file.close(io);

    try rfrt_io.writeExactAt(&out_file, io, 0, &hdr_raw);
    try rfrt_io.writeExactAt(&out_file, io, rfrt_io.Q4_HEADER_BYTES, table_raw);

    const scratch = try allocator.alloc(u8, STREAM_BUF_BYTES);
    defer allocator.free(scratch);

    for (plan.items) |*it| {
        switch (it.src) {
            .direct => |loc| try idx.streamCopyTo(loc, &out_file, it.entry.data_offset, scratch),
            .owned_bytes => |bytes| try rfrt_io.writeExactAt(&out_file, io, it.entry.data_offset, bytes),
            .hint8_from_a8g64 => |job| {
                const s_off = plan.items[job.scales_entry_idx].entry.data_offset;
                try gpu_conv.convertA8G64ToFile(&idx, io, &out_file, it.entry.data_offset, s_off, job);
            },
            .hint8_from_bf16 => |job| {
                const s_off = plan.items[job.scales_entry_idx].entry.data_offset;
                try gpu_conv.convertBf16ToFile(&idx, io, &out_file, it.entry.data_offset, s_off, job);
            },
            .hint4l_from_a8g64 => |job| {
                const s_off = plan.items[job.scales_entry_idx].entry.data_offset;
                try gpu_conv.convertA8G64ToHint4lFile(&idx, io, &out_file, it.entry.data_offset, s_off, job);
            },
            .hint4l_from_bf16 => |job| {
                const s_off = plan.items[job.scales_entry_idx].entry.data_offset;
                try gpu_conv.convertBf16ToHint4lFile(&idx, io, &out_file, it.entry.data_offset, s_off, job);
            },
            .fused_gate_up_from_bf16 => |job| {
                const gs_off = plan.items[job.gate_scales_entry_idx].entry.data_offset;
                const uw_off = plan.items[job.up_weight_entry_idx].entry.data_offset;
                const us_off = plan.items[job.up_scales_entry_idx].entry.data_offset;
                try gpu_conv.convertFusedGateUpBf16ToFile(allocator, &idx, io, &out_file, it.entry.data_offset, gs_off, uw_off, us_off, job);
            },
            .transposed_experts_from_bf16 => |job| {
                const s_off = plan.items[job.scales_entry_idx].entry.data_offset;
                try gpu_conv.convertTransposedExpertsBf16ToFile(allocator, &idx, io, &out_file, it.entry.data_offset, s_off, job);
            },
            .a8g64_from_bf16 => |job| {
                const s_off = plan.items[job.scales_entry_idx].entry.data_offset;
                const b_off = plan.items[job.biases_entry_idx].entry.data_offset;
                try convertBf16ToA8G64File(allocator, &idx, io, &out_file, it.entry.data_offset, s_off, b_off, job);
            },
            .a8g64_from_sharded_ngram => |job| {
                const s_off = plan.items[job.scales_entry_idx].entry.data_offset;
                const b_off = plan.items[job.biases_entry_idx].entry.data_offset;
                try convertShardedNgramToA8G64File(allocator, &idx, &sharded_ngram_opt.?, io, &out_file, it.entry.data_offset, s_off, b_off, job);
            },
            .dflash2_f32 => |*job| {
                const df_st = &df_st_opt.?;
                const buf = try allocator.alloc(f32, job.numel);
                defer allocator.free(buf);
                try df_st.readTensorAsF32(job.srcName(), buf);
                try rfrt_io.writeExactAt(&out_file, io, it.entry.data_offset, std.mem.sliceAsBytes(buf));
            },
            .dflash2_i8 => |*job| {
                const df_st = &df_st_opt.?;
                const s_off = plan.items[job.scales_entry_idx].entry.data_offset;
                const max_chunk_elems: usize = 16 * 1024 * 1024;
                const chunk_rows: usize = @max(@as(usize, 1), @min(job.rows, max_chunk_elems / @max(job.cols, @as(usize, 1))));
                const tmp_f32 = try allocator.alloc(f32, chunk_rows * job.cols);
                defer allocator.free(tmp_f32);
                const tmp_i8 = try allocator.alloc(i8, chunk_rows * job.cols);
                defer allocator.free(tmp_i8);
                const tmp_sc = try allocator.alloc(f32, chunk_rows);
                defer allocator.free(tmp_sc);

                var r0: usize = 0;
                while (r0 < job.rows) {
                    const take = @min(chunk_rows, job.rows - r0);
                    const elems = take * job.cols;
                    try df_st.readTensorSliceAsF32(job.srcName(), r0 * job.cols, tmp_f32[0..elems]);
                    qwen38.dflash2.quantizeRowsToI8(tmp_f32[0..elems], take, job.cols, tmp_i8[0..elems], tmp_sc[0..take]);
                    try rfrt_io.writeExactAt(&out_file, io, it.entry.data_offset + @as(u64, r0) * @as(u64, job.cols), std.mem.sliceAsBytes(tmp_i8[0..elems]));
                    try rfrt_io.writeExactAt(&out_file, io, s_off + @as(u64, r0) * 4, std.mem.sliceAsBytes(tmp_sc[0..take]));
                    r0 += take;
                }
            },
            .written_by_pair => {},
        }
    }
    try rfrt_io.writeExactAt(&out_file, io, trailer_offset, &digest);

    const elapsed_ns = t0.durationTo(Io.Clock.awake.now(io)).nanoseconds;
    return .{
        .total_tensors = plan.items.len,
        .gpu_tensors = gpu_count,
        .host_mmap_tensors = host_count,
        .gpu_bytes = gpu_bytes,
        .host_mmap_bytes = host_bytes,
        .file_size = file_size,
        .has_ple = cfg.has_ple,
        .has_mtp = cfg.has_mtp,
        .mtp_norms_folded = mtp_fold_one,
        .has_dflash2 = cfg.has_dflash2,
        .dflash2_tensors = dflash2_tensors,
        .dflash2_bytes = dflash2_bytes,
        .has_vision = cfg.has_vision,
        .elapsed_ms = @as(f64, @floatFromInt(elapsed_ns)) / 1_000_000.0,
    };
}

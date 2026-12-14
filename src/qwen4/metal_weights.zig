const std = @import("std");
const Io = std.Io;
const core = @import("../core/mod.zig");
const metal = @import("../metal/mod.zig");
const qwen38 = @import("../qwen38/mod.zig");
const config_mod = @import("config.zig");
const expert_cache_mod = @import("expert_cache.zig");
const rfrt_io = @import("rfrt_io.zig");

const Device = metal.Device;
const Buffer = metal.Buffer;
const BufferSlice = metal.BufferSlice;
const MetalError = core.MetalError;
const Qwen4Config = config_mod.Qwen4Config;
const Qwen4HostWeights = config_mod.Qwen4HostWeights;
const AffineG64HostMatrix = config_mod.AffineG64HostMatrix;
const Hint8HostMatrix = config_mod.Hint8HostMatrix;
const Hint4lHostMatrix = config_mod.Hint4lHostMatrix;
const Q4RfrtFile = rfrt_io.Q4RfrtFile;
const Qwen4EngramMmap = rfrt_io.Qwen4EngramMmap;
const Qwen4CpuEmbedMmap = rfrt_io.Qwen4CpuEmbedMmap;
const HINT8_BLOCK_SIZE = config_mod.HINT8_BLOCK_SIZE;
const HINT8_SEED = config_mod.HINT8_SEED;

/// Device-resident Affine-U8 Group-64 lookup table (used ONLY for `embed_tokens` row lookups).
pub const MetalAffineG64Weight = struct {
    rows: usize,
    cols: usize,
    weight: Buffer, // [rows, cols] u8
    scales: Buffer, // [rows, cols/64] bf16
    biases: Buffer, // [rows, cols/64] bf16

    pub fn deinit(self: *MetalAffineG64Weight) void {
        self.biases.deinit();
        self.scales.deinit();
        self.weight.deinit();
    }

    pub fn gpuBytes(self: *const MetalAffineG64Weight) u64 {
        return self.weight.logical_bytes + self.scales.logical_bytes + self.biases.logical_bytes;
    }

    pub fn uploadFromHost(device: *Device, mat: *const AffineG64HostMatrix) MetalError!MetalAffineG64Weight {
        var w = try allocSharedCopy(device, mat.weight);
        errdefer w.deinit();
        var s = try allocSharedCopy(device, std.mem.sliceAsBytes(mat.scales));
        errdefer s.deinit();
        const b = try allocSharedCopy(device, std.mem.sliceAsBytes(mat.biases));
        return .{ .rows = mat.rows, .cols = mat.cols, .weight = w, .scales = s, .biases = b };
    }
};

const SLICE_ALIGN_BYTES: usize = 256;

fn alignUp(val: usize, alignment: usize) usize {
    return (val + alignment - 1) & ~(alignment - 1);
}

/// Contiguous stacked HINT8 (`I8-H256-B256F`) weight bank holding 1..4 projections sharing
/// the same input dimension `K` (`[qkv; z; b; a]`, `[q; k; v; idx_qk]`, `[sh_gate; sh_up]`, `[ple_k; ple_v]`).
/// ZERO duplicate bytes, ZERO `.rfrt` on-disk change (`pread` reads each tensor directly into its slice offset!).
pub const StackedHint8Bank = struct {
    weights: Buffer,
    scales: Buffer,
    num_slices: usize,
    cols: usize,
    num_blocks: usize,
    seed: u32 = HINT8_SEED,
    slice_rows: [4]usize = .{ 0, 0, 0, 0 },
    weight_offsets: [4]u64 = .{ 0, 0, 0, 0 },
    scale_offsets: [4]u64 = .{ 0, 0, 0, 0 },
    scale_elem_offsets: [4]usize = .{ 0, 0, 0, 0 },

    pub fn deinit(self: *StackedHint8Bank) void {
        self.scales.deinit();
        self.weights.deinit();
    }

    pub fn gpuBytes(self: *const StackedHint8Bank) u64 {
        return self.weights.logical_bytes + self.scales.logical_bytes;
    }

    pub fn weightsSlice(self: *const StackedHint8Bank) BufferSlice {
        return BufferSlice.whole(&self.weights);
    }

    pub fn scalesSlice(self: *const StackedHint8Bank) BufferSlice {
        return BufferSlice.whole(&self.scales);
    }

    pub fn sliceWeightSlice(self: *const StackedHint8Bank, idx: usize) BufferSlice {
        return BufferSlice.at(&self.weights, self.weight_offsets[idx]);
    }

    pub fn sliceScaleSlice(self: *const StackedHint8Bank, idx: usize) BufferSlice {
        return BufferSlice.at(&self.scales, self.scale_offsets[idx]);
    }

    pub fn uploadFromHost(device: *Device, srcs: []const *const Hint8HostMatrix) MetalError!StackedHint8Bank {
        std.debug.assert(srcs.len > 0 and srcs.len <= 4);
        const cols = srcs[0].cols;
        const num_blocks = cols / HINT8_BLOCK_SIZE;
        const seed = srcs[0].seed;

        var slice_rows: [4]usize = .{ 0, 0, 0, 0 };
        var weight_offsets: [4]u64 = .{ 0, 0, 0, 0 };
        var scale_offsets: [4]u64 = .{ 0, 0, 0, 0 };
        var scale_elem_offsets: [4]usize = .{ 0, 0, 0, 0 };

        var total_w_bytes: usize = 0;
        var total_s_bytes: usize = 0;
        for (srcs, 0..) |src, i| {
            std.debug.assert(src.num_experts == 1 and src.cols == cols);
            slice_rows[i] = src.rows_per_expert;
            weight_offsets[i] = @intCast(total_w_bytes);
            total_w_bytes += src.rows_per_expert * cols * @sizeOf(i8);

            const s_off = alignUp(total_s_bytes, SLICE_ALIGN_BYTES);
            scale_offsets[i] = @intCast(s_off);
            scale_elem_offsets[i] = s_off / @sizeOf(f32);
            total_s_bytes = s_off + src.rows_per_expert * @sizeOf(f32);
        }

        var w_buf = try device.allocShared(total_w_bytes);
        errdefer w_buf.deinit();
        var s_buf = try device.allocShared(total_s_bytes);
        errdefer s_buf.deinit();

        const w_dst = try w_buf.asBytesMut();
        const s_dst = try s_buf.asBytesMut();
        @memset(s_dst, 0);
        for (srcs, 0..) |src, i| {
            const w_off: usize = @intCast(weight_offsets[i]);
            const s_off: usize = @intCast(scale_offsets[i]);
            const w_src = std.mem.sliceAsBytes(src.weight);
            const s_src = std.mem.sliceAsBytes(src.scales);
            @memcpy(w_dst[w_off .. w_off + w_src.len], w_src);
            @memcpy(s_dst[s_off .. s_off + s_src.len], s_src);
        }

        return .{
            .weights = w_buf,
            .scales = s_buf,
            .num_slices = srcs.len,
            .cols = cols,
            .num_blocks = num_blocks,
            .seed = seed,
            .slice_rows = slice_rows,
            .weight_offsets = weight_offsets,
            .scale_offsets = scale_offsets,
            .scale_elem_offsets = scale_elem_offsets,
        };
    }
};

/// Canonical device-resident Qwen4 HINT8-B256 weight matrix (dense `num_experts=1` or MoE `num_experts=E`):
/// - `weight`: `[num_experts * rows_per_expert, cols]` signed `i8`
/// - `scales`: `[num_experts, cols / 256, rows_per_expert]` FP32 (per-expert block-major!)
pub const MetalHint8Weight = struct {
    num_experts: usize,
    rows_per_expert: usize,
    cols: usize,
    weight: Buffer,
    scales: Buffer,
    seed: u32 = HINT8_SEED,

    pub fn totalRows(self: *const MetalHint8Weight) usize {
        return self.num_experts * self.rows_per_expert;
    }

    pub fn numBlocks(self: *const MetalHint8Weight) usize {
        return self.cols / HINT8_BLOCK_SIZE;
    }

    pub fn deinit(self: *MetalHint8Weight) void {
        self.scales.deinit();
        self.weight.deinit();
    }

    pub fn gpuBytes(self: *const MetalHint8Weight) u64 {
        return self.weight.logical_bytes + self.scales.logical_bytes;
    }

    pub fn weightsSlice(self: *const MetalHint8Weight) BufferSlice {
        return BufferSlice.whole(&self.weight);
    }

    pub fn scalesSlice(self: *const MetalHint8Weight) BufferSlice {
        return BufferSlice.whole(&self.scales);
    }

    /// Returns a non-owning `qwen38.MetalLinearWeight` view for sharing this HINT8 weight
    /// (e.g. `lm_head`) with `DFlash2MetalSession` with zero VRAM duplication.
    pub fn asLinearWeightView(self: *const MetalHint8Weight) qwen38.gdn_metal.MetalLinearWeight {
        std.debug.assert(self.num_experts == 1);
        return .{
            .i8 = .{
                .weights = self.weight,
                .scales = self.scales,
                .rows = self.rows_per_expert,
                .cols = self.cols,
                .scheme = .per_row,
                .group_size = self.cols,
                .num_groups_per_row = 1,
                .weights_offset = 0,
                .scales_offset = 0,
                .owns_buffers = false,
                .is_hint8 = true,
                .hint8_seed = self.seed,
            },
        };
    }

    pub fn uploadFromHost(device: *Device, mat: *const Hint8HostMatrix) MetalError!MetalHint8Weight {
        var w = try allocSharedCopy(device, std.mem.sliceAsBytes(mat.weight));
        errdefer w.deinit();
        const s = try allocSharedCopy(device, std.mem.sliceAsBytes(mat.scales));
        return .{
            .num_experts = mat.num_experts,
            .rows_per_expert = mat.rows_per_expert,
            .cols = mat.cols,
            .weight = w,
            .scales = s,
            .seed = mat.seed,
        };
    }

    pub fn uploadFromHint4lHost(device: *Device, mat: *const Hint4lHostMatrix) MetalError!MetalHint8Weight {
        var w = try allocSharedCopy(device, mat.weight);
        errdefer w.deinit();
        const s = try allocSharedCopy(device, std.mem.sliceAsBytes(mat.scales));
        return .{
            .num_experts = mat.num_experts,
            .rows_per_expert = mat.rows_per_expert,
            .cols = mat.cols,
            .weight = w,
            .scales = s,
            .seed = mat.seed,
        };
    }

    /// Uploads a dense (`num_experts == 1`) HINT8 matrix padded to `padded_rows` (>= `mat.rows_per_expert`)
    /// so W8A8 NAX `SG_N=64` tiles hit 100% interior fast paths.
    pub fn uploadFromHostPadded(device: *Device, mat: *const Hint8HostMatrix, padded_rows: usize) MetalError!MetalHint8Weight {
        std.debug.assert(mat.num_experts == 1 and padded_rows >= mat.rows_per_expert);
        if (padded_rows == mat.rows_per_expert) return uploadFromHost(device, mat);

        var w = try device.allocShared(padded_rows * mat.cols * @sizeOf(i8));
        errdefer w.deinit();
        const w_dst = try w.asBytesMut();
        const w_src = std.mem.sliceAsBytes(mat.weight);
        @memcpy(w_dst[0..w_src.len], w_src);
        @memset(w_dst[w_src.len..], 0);

        var s = try device.allocShared(padded_rows * @sizeOf(f32));
        errdefer s.deinit();
        const s_bytes = try s.asBytesMut();
        const s_dst: []f32 = @alignCast(std.mem.bytesAsSlice(f32, s_bytes));
        @memset(s_dst, 0);
        @memcpy(s_dst[0..mat.rows_per_expert], mat.scales[0..mat.rows_per_expert]);

        return .{
            .num_experts = 1,
            .rows_per_expert = padded_rows,
            .cols = mat.cols,
            .weight = w,
            .scales = s,
            .seed = mat.seed,
        };
    }
};

pub const MetalHcWeights = struct {
    hc_norm: Buffer, // [hc_dim] bf16
    down: MetalHint8Weight, // padded to multiple of 64 rows for 100% interior W8A8 NAX tiles
    logical_down_rows: usize, // unpadded logical rows (`hc_lowrank + (use_combine ? hc_count : 0)`)
    up: MetalHint8Weight,
    use_combine: bool,

    pub fn deinit(self: *MetalHcWeights) void {
        self.up.deinit();
        self.down.deinit();
        self.hc_norm.deinit();
    }

    pub fn gpuBytes(self: *const MetalHcWeights) u64 {
        return self.hc_norm.logical_bytes + self.down.gpuBytes() + self.up.gpuBytes();
    }
};

pub const MetalGdnWeights = struct {
    in_proj_bank: StackedHint8Bank, // [in_proj_qkv; in_proj_z; in_proj_b; in_proj_a]
    conv1d_weight: Buffer, // [conv_dim, K] f32
    dt_bias: Buffer, // [n_v] f32
    a_log: Buffer, // [n_v] f32
    norm_weight: Buffer, // [dv] f32
    out_proj: MetalHint8Weight,

    pub fn deinit(self: *MetalGdnWeights) void {
        self.out_proj.deinit();
        self.norm_weight.deinit();
        self.a_log.deinit();
        self.dt_bias.deinit();
        self.conv1d_weight.deinit();
        self.in_proj_bank.deinit();
    }

    pub fn gpuBytes(self: *const MetalGdnWeights) u64 {
        return self.in_proj_bank.gpuBytes() + self.conv1d_weight.logical_bytes + self.dt_bias.logical_bytes +
            self.a_log.logical_bytes + self.norm_weight.logical_bytes + self.out_proj.gpuBytes();
    }
};

pub const MetalQsaWeights = struct {
    qkv_idx_bank: StackedHint8Bank, // [q_proj; k_proj; v_proj; indexer_qk_proj]
    o_proj: MetalHint8Weight,
    q_norm: Buffer, // [hd] bf16
    k_norm: Buffer, // [hd] bf16
    indexer_q_norm: Buffer, // [idx_hd] bf16
    indexer_k_norm: Buffer, // [idx_hd] bf16

    pub fn deinit(self: *MetalQsaWeights) void {
        self.indexer_k_norm.deinit();
        self.indexer_q_norm.deinit();
        self.k_norm.deinit();
        self.q_norm.deinit();
        self.o_proj.deinit();
        self.qkv_idx_bank.deinit();
    }

    pub fn gpuBytes(self: *const MetalQsaWeights) u64 {
        return self.qkv_idx_bank.gpuBytes() + self.o_proj.gpuBytes() + self.q_norm.logical_bytes +
            self.k_norm.logical_bytes + self.indexer_q_norm.logical_bytes + self.indexer_k_norm.logical_bytes;
    }
};

pub const MetalHint4lWeight = MetalHint8Weight;

pub const MetalMoeWeights = struct {
    router_gate: Buffer, // [num_experts, D] bf16
    experts_gate: MetalHint8Weight, // [E, moe_ff, D] HINT8-PC or HINT4L-B256 (when is_hint4l)
    experts_up: MetalHint8Weight, // [E, moe_ff, D] HINT8-PC or HINT4L-B256 (when is_hint4l)
    experts_down: MetalHint8Weight, // [E, D, moe_ff] HINT8-PC or HINT4L-B256 (when is_hint4l)
    is_hint4l: bool = false,
    shared_gate_up_bank: StackedHint8Bank, // [shared_gate; shared_up]
    shared_down: MetalHint8Weight, // [D, shared_ff]
    shared_expert_gate: Buffer, // [D] bf16

    pub fn deinit(self: *MetalMoeWeights) void {
        self.shared_expert_gate.deinit();
        self.shared_down.deinit();
        self.shared_gate_up_bank.deinit();
        self.experts_down.deinit();
        self.experts_up.deinit();
        self.experts_gate.deinit();
        self.router_gate.deinit();
    }

    pub fn gpuBytes(self: *const MetalMoeWeights) u64 {
        return self.router_gate.logical_bytes + self.experts_gate.gpuBytes() + self.experts_up.gpuBytes() +
            self.experts_down.gpuBytes() + self.shared_gate_up_bank.gpuBytes() +
            self.shared_down.gpuBytes() + self.shared_expert_gate.logical_bytes;
    }
};

pub const MetalPleWeights = struct {
    kv_bank: StackedHint8Bank, // [key_proj; value_proj]
    norm_key: Buffer, // [hc_dim] bf16
    norm_query: Buffer, // [hc_dim] bf16
    norm_conv: Buffer, // [hc_dim] bf16
    conv1d_weight: Buffer, // [hc_dim, ple_conv_kernel_size] bf16

    pub fn deinit(self: *MetalPleWeights) void {
        self.conv1d_weight.deinit();
        self.norm_conv.deinit();
        self.norm_query.deinit();
        self.norm_key.deinit();
        self.kv_bank.deinit();
    }

    pub fn gpuBytes(self: *const MetalPleWeights) u64 {
        return self.kv_bank.gpuBytes() + self.norm_key.logical_bytes +
            self.norm_query.logical_bytes + self.norm_conv.logical_bytes + self.conv1d_weight.logical_bytes;
    }
};

pub const MetalLayerAttnWeights = union(config_mod.LayerType) {
    linear_attention: MetalGdnWeights,
    full_attention: MetalQsaWeights,

    pub fn deinit(self: *MetalLayerAttnWeights) void {
        switch (self.*) {
            .linear_attention => |*g| g.deinit(),
            .full_attention => |*a| a.deinit(),
        }
    }

    pub fn gpuBytes(self: *const MetalLayerAttnWeights) u64 {
        return switch (self.*) {
            .linear_attention => |*g| g.gpuBytes(),
            .full_attention => |*a| a.gpuBytes(),
        };
    }
};

pub const MetalLayerWeights = struct {
    attn_hc: MetalHcWeights,
    attn: MetalLayerAttnWeights,
    mlp_hc: MetalHcWeights,
    moe: MetalMoeWeights,

    pub fn deinit(self: *MetalLayerWeights) void {
        self.moe.deinit();
        self.mlp_hc.deinit();
        self.attn.deinit();
        self.attn_hc.deinit();
    }

    pub fn gpuBytes(self: *const MetalLayerWeights) u64 {
        return self.attn_hc.gpuBytes() + self.attn.gpuBytes() + self.mlp_hc.gpuBytes() + self.moe.gpuBytes();
    }
};

pub const MetalMtpWeights = struct {
    pre_fc_norm_embedding: Buffer, // [D] bf16
    pre_fc_norm_hidden: Buffer, // [hc_dim] bf16
    fc_embedding: MetalHint8Weight, // [D, D]
    fc_hidden: MetalHint8Weight, // [D, D]
    layer: MetalLayerWeights, // full_attention + MoE
    hc_mixer: MetalHcWeights, // use_combine=false

    pub fn deinit(self: *MetalMtpWeights) void {
        self.hc_mixer.deinit();
        self.layer.deinit();
        self.fc_hidden.deinit();
        self.fc_embedding.deinit();
        self.pre_fc_norm_hidden.deinit();
        self.pre_fc_norm_embedding.deinit();
    }

    pub fn gpuBytes(self: *const MetalMtpWeights) u64 {
        return self.pre_fc_norm_embedding.logical_bytes +
            self.pre_fc_norm_hidden.logical_bytes +
            self.fc_embedding.gpuBytes() +
            self.fc_hidden.gpuBytes() +
            self.layer.gpuBytes() +
            self.hc_mixer.gpuBytes();
    }
};

pub const Qwen4MetalWeights = struct {
    allocator: std.mem.Allocator,
    config: Qwen4Config,
    embed_tokens: ?MetalAffineG64Weight = null,
    cpu_embed: ?Qwen4CpuEmbedMmap = null,
    layers: []MetalLayerWeights,
    ple: ?MetalPleWeights = null,
    hc_mixer: MetalHcWeights,
    lm_head: ?MetalHint8Weight = null,
    mtp: ?MetalMtpWeights = null,
    vision: ?qwen38.vision.Qwen38VisionMetalWeights = null,

    // Engram lookup source: either zero-VRAM mmap of `.rfrt` Zone 1 OR host pointer for synthetic tests.
    engram_mmap: ?Qwen4EngramMmap = null,
    engram_rfrt: ?Q4RfrtFile = null,
    engram_host_tables: ?[]const AffineG64HostMatrix = null,
    engram_hash_spec: ?config_mod.EngramHashSpec = null,
    expert_cache: ?*expert_cache_mod.Qwen4ExpertCache = null,
    model_fingerprint: u64 = 0,

    pub fn deinit(self: *Qwen4MetalWeights) void {
        if (self.expert_cache) |ec| {
            ec.deinit();
            self.allocator.destroy(ec);
        }
        if (self.engram_mmap) |*m| m.deinit();
        if (self.engram_rfrt) |*f| f.deinit();
        if (self.vision) |*v| v.deinit();
        if (self.mtp) |*m| m.deinit();
        if (self.lm_head) |*lm| lm.deinit();
        self.hc_mixer.deinit();
        if (self.ple) |*p| p.deinit();
        for (self.layers) |*l| l.deinit();
        self.allocator.free(self.layers);
        if (self.cpu_embed) |*m| m.deinit();
        if (self.embed_tokens) |*e| e.deinit();
        self.config.deinit();
    }

    pub fn gpuBytes(self: *const Qwen4MetalWeights) u64 {
        var total: u64 = (if (self.embed_tokens) |*e| e.gpuBytes() else 0) + self.hc_mixer.gpuBytes();
        for (self.layers) |*l| total += l.gpuBytes();
        if (self.ple) |*p| total += p.gpuBytes();
        if (self.lm_head) |*lm| total += lm.gpuBytes();
        if (self.mtp) |*m| total += m.gpuBytes();
        if (self.vision) |*v| total += v.totalWeightBytes();
        return total;
    }

    /// Looks up Engram N-gram embeddings for `tokens` into `out_f32` (`[tokens.len * ple_embed_dim]`),
    /// advancing `prev_tokens` in place (works for both mmap `.rfrt` and synthetic host tables!).
    pub fn lookupEngramBatch(
        self: *const Qwen4MetalWeights,
        tokens: []const u32,
        prev_tokens: []u32,
        out_f32: []f32,
    ) void {
        if (self.engram_mmap) |*mm| {
            mm.lookupBatch(tokens, prev_tokens, out_f32);
            return;
        }
        if (self.engram_host_tables) |tables| {
            const spec = self.engram_hash_spec.?;
            const n_heads = spec.ngram_heads;
            const hdim = self.config.ngramHeadDim();
            const ple_dim = n_heads * hdim;
            const hist_len = spec.ngram_size - 1;
            var rows: [config_mod.MAX_NGRAM_HEADS]u64 = @splat(0);
            for (tokens, 0..) |tok, ti| {
                spec.hashStep(tok, prev_tokens, rows[0..n_heads]);
                for (0..hist_len - 1) |i| prev_tokens[i] = prev_tokens[i + 1];
                prev_tokens[hist_len - 1] = tok;
                const dst_tok = out_f32[ti * ple_dim ..][0..ple_dim];
                for (0..n_heads) |h| {
                    tables[h].dequantizeRow(@intCast(rows[h]), dst_tok[h * hdim ..][0..hdim]);
                }
            }
        }
    }

    /// Uploads synthetic `Qwen4HostWeights` directly to Metal unified memory (used by parity tests).
    pub fn uploadFromHost(allocator: std.mem.Allocator, device: *Device, host: *const Qwen4HostWeights) !Qwen4MetalWeights {
        var cfg = try host.config.clone(allocator);
        errdefer cfg.deinit();

        var embed = try MetalAffineG64Weight.uploadFromHost(device, &host.embed_tokens);
        errdefer embed.deinit();

        const layers = try allocator.alloc(MetalLayerWeights, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (0..built) |i| layers[i].deinit();
            allocator.free(layers);
        }
        for (host.layers, 0..) |*hl, li| {
            layers[li] = try uploadLayerFromHost(device, hl);
            built += 1;
        }

        var ple: ?MetalPleWeights = null;
        errdefer if (ple) |*p| p.deinit();
        if (host.ple) |*hp| {
            var kv_bank = try StackedHint8Bank.uploadFromHost(device, &.{ &hp.key_proj, &hp.value_proj });
            errdefer kv_bank.deinit();
            var nk = try allocSharedBf16FromF32(device, hp.norm_key);
            errdefer nk.deinit();
            var nq = try allocSharedBf16FromF32(device, hp.norm_query);
            errdefer nq.deinit();
            var nc = try allocSharedBf16FromF32(device, hp.norm_conv);
            errdefer nc.deinit();
            const cw = try allocSharedBf16FromF32(device, hp.conv1d_weight);
            ple = .{
                .kv_bank = kv_bank,
                .norm_key = nk,
                .norm_query = nq,
                .norm_conv = nc,
                .conv1d_weight = cw,
            };
        }

        var hc_mixer = try uploadHcFromHost(device, &host.hc_mixer);
        errdefer hc_mixer.deinit();

        var lm_head: ?MetalHint8Weight = null;
        errdefer if (lm_head) |*lm| lm.deinit();
        if (host.lm_head) |*hlm| {
            lm_head = try MetalHint8Weight.uploadFromHost(device, hlm);
        }

        var mtp: ?MetalMtpWeights = null;
        errdefer if (mtp) |*m| m.deinit();
        if (host.mtp) |*hm| {
            var pne = try allocSharedBf16FromF32(device, hm.pre_fc_norm_embedding);
            errdefer pne.deinit();
            var pnh = try allocSharedBf16FromF32(device, hm.pre_fc_norm_hidden);
            errdefer pnh.deinit();
            var fe = try MetalHint8Weight.uploadFromHost(device, &hm.fc_embedding);
            errdefer fe.deinit();
            var fh = try MetalHint8Weight.uploadFromHost(device, &hm.fc_hidden);
            errdefer fh.deinit();
            var ml = try uploadLayerFromHost(device, &hm.layer);
            errdefer ml.deinit();
            const mm = try uploadHcFromHost(device, &hm.hc_mixer);
            mtp = .{
                .pre_fc_norm_embedding = pne,
                .pre_fc_norm_hidden = pnh,
                .fc_embedding = fe,
                .fc_hidden = fh,
                .layer = ml,
                .hc_mixer = mm,
            };
        }

        var vis: ?qwen38.vision.Qwen38VisionMetalWeights = null;
        errdefer if (vis) |*v| v.deinit();
        if (host.vision) |*hv| {
            vis = try qwen38.vision.Qwen38VisionMetalWeights.uploadFromHost(allocator, device, hv, .f16, .shared);
        }

        var syn_flags: u32 = rfrt_io.FLAG_Q4_HINT8_PC;
        if (ple != null) syn_flags |= rfrt_io.FLAG_Q4_HAS_PLE;
        if (mtp != null) syn_flags |= rfrt_io.FLAG_Q4_HAS_MTP;
        if (vis != null) syn_flags |= rfrt_io.FLAG_Q4_HAS_VISION;
        if (cfg.tie_word_embeddings) syn_flags |= rfrt_io.FLAG_Q4_TIED_EMBEDDINGS;
        var hdr_raw: [rfrt_io.Q4_HEADER_BYTES]u8 = undefined;
        rfrt_io.encodeHeaderAndMeta(&cfg, syn_flags, 0, rfrt_io.Q4_HEADER_BYTES, 0, &hdr_raw);
        const fingerprint = rfrt_io.computeModelFingerprint(0, &hdr_raw);

        return .{
            .allocator = allocator,
            .config = cfg,
            .embed_tokens = embed,
            .layers = layers,
            .ple = ple,
            .hc_mixer = hc_mixer,
            .lm_head = lm_head,
            .mtp = mtp,
            .vision = vis,
            .engram_host_tables = if (host.ple) |*hp| hp.tables else null,
            .engram_hash_spec = if (cfg.has_ple) config_mod.EngramHashSpec.init(&cfg, 0) else null,
            .model_fingerprint = fingerprint,
        };
    }

    pub const LoadOptions = struct {
        load_vision: bool = true,
        cpu_embed: bool = false,
        expert_slots: ?usize = null,
    };

    /// Loads a `qwen4-moe` HINT8-PC (or hybrid HINT4L MoE) `.rfrt` checkpoint directly into Metal unified memory using
    /// 8 parallel `pread` workers for Zone 0 (GPU weights + optional 27-layer Vision tower)
    /// and zero-copy `mmap` for Zone 1 (CPU Engram tables).
    pub fn loadFromRfrt(
        allocator: std.mem.Allocator,
        device: *Device,
        dir: Io.Dir,
        io: Io,
        rfrt_path: []const u8,
    ) !Qwen4MetalWeights {
        return loadFromRfrtWithOptions(allocator, device, dir, io, rfrt_path, .{});
    }

    pub fn loadFromRfrtWithOptions(
        allocator: std.mem.Allocator,
        device: *Device,
        dir: Io.Dir,
        io: Io,
        rfrt_path: []const u8,
        opts: LoadOptions,
    ) !Qwen4MetalWeights {
        var rfrt = try Q4RfrtFile.open(allocator, dir, io, rfrt_path);
        errdefer rfrt.deinit();

        var cfg = try rfrt.header.config.clone(allocator);
        errdefer cfg.deinit();

        const ReadJob = struct {
            file_offset: u64,
            dst_ptr: [*]u8,
            byte_len: usize,
            convert_bf16_to_f32: bool = false,
            dst_f32_ptr: ?[*]f32 = null,
        };
        var jobs: std.ArrayList(ReadJob) = .empty;
        defer jobs.deinit(allocator);

        const Loader = struct {
            alloc: std.mem.Allocator,
            dev: *Device,
            file: *const Q4RfrtFile,
            jobs: *std.ArrayList(ReadJob),

            fn queueBuf(self: *@This(), name: []const u8, expected_dtype: rfrt_io.Q4DType) !Buffer {
                const e = try self.file.require(name);
                if (e.dtype != expected_dtype) return error.TensorDTypeMismatch;
                var buf = try self.dev.allocShared(@intCast(e.byte_len));
                errdefer buf.deinit();
                const slice = try buf.asBytesMut();
                try self.jobs.append(self.alloc, .{
                    .file_offset = e.data_offset,
                    .dst_ptr = slice.ptr,
                    .byte_len = slice.len,
                });
                return buf;
            }

            fn queueIntoPtr(self: *@This(), name: []const u8, expected_dtype: rfrt_io.Q4DType, dst_bytes: []u8, dst_off: u64) !void {
                const e = try self.file.require(name);
                if (e.dtype != expected_dtype) return error.TensorDTypeMismatch;
                const off: usize = @intCast(dst_off);
                const len: usize = @intCast(e.byte_len);
                if (off + len > dst_bytes.len) return error.TensorShapeMismatch;
                try self.jobs.append(self.alloc, .{
                    .file_offset = e.data_offset,
                    .dst_ptr = dst_bytes[off..].ptr,
                    .byte_len = len,
                });
            }

            fn queueBf16AsF32(self: *@This(), name: []const u8) !Buffer {
                const e = try self.file.require(name);
                if (e.dtype != .bf16) return error.TensorDTypeMismatch;
                const numel: usize = @intCast(e.byte_len / 2);
                var buf = try self.dev.allocShared(numel * @sizeOf(f32));
                errdefer buf.deinit();
                const f32_slice = try buf.asSliceMut(f32);
                try self.jobs.append(self.alloc, .{
                    .file_offset = e.data_offset,
                    .dst_ptr = @ptrCast(f32_slice.ptr),
                    .byte_len = @intCast(e.byte_len),
                    .convert_bf16_to_f32 = true,
                    .dst_f32_ptr = f32_slice.ptr,
                });
                return buf;
            }

            fn queueAffine(self: *@This(), prefix: []const u8, rows: usize, cols: usize) !MetalAffineG64Weight {
                var nb: [128]u8 = undefined;
                var w = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.weight", .{prefix}) catch unreachable, .u8);
                errdefer w.deinit();
                var s = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.scales", .{prefix}) catch unreachable, .bf16);
                errdefer s.deinit();
                const b = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.biases", .{prefix}) catch unreachable, .bf16);
                return .{ .rows = rows, .cols = cols, .weight = w, .scales = s, .biases = b };
            }

            fn queueHint8(self: *@This(), prefix: []const u8, num_experts: usize, rows_per_expert: usize, cols: usize) !MetalHint8Weight {
                var nb: [128]u8 = undefined;
                var w = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.weight", .{prefix}) catch unreachable, .i8);
                errdefer w.deinit();
                const s = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.scales", .{prefix}) catch unreachable, .f32);
                return .{
                    .num_experts = num_experts,
                    .rows_per_expert = rows_per_expert,
                    .cols = cols,
                    .weight = w,
                    .scales = s,
                };
            }

            fn queueHint4l(self: *@This(), prefix: []const u8, num_experts: usize, rows_per_expert: usize, cols: usize) !MetalHint8Weight {
                var nb: [128]u8 = undefined;
                var w = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.weight", .{prefix}) catch unreachable, .u4_nf4);
                errdefer w.deinit();
                const s = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.scales", .{prefix}) catch unreachable, .f32);
                return .{
                    .num_experts = num_experts,
                    .rows_per_expert = rows_per_expert,
                    .cols = cols,
                    .weight = w,
                    .scales = s,
                };
            }

            const ExpertSliceMeta = struct {
                w_off: u64,
                s_off: u64,
                w_stride: usize,
                s_stride: usize,
                w_ptr: [*]u8,
                s_ptr: [*]u8,
            };

            fn queueExpertMatrixPartial(
                self: *@This(),
                prefix: []const u8,
                is_h4l: bool,
                full_experts: usize,
                resident_experts: usize,
                rows_per_expert: usize,
                cols: usize,
                out_meta: *ExpertSliceMeta,
            ) !MetalHint8Weight {
                var nb: [128]u8 = undefined;
                const w_dtype: rfrt_io.Q4DType = if (is_h4l) .u4_nf4 else .i8;
                const we = try self.file.require(std.fmt.bufPrint(&nb, "{s}.weight", .{prefix}) catch unreachable);
                if (we.dtype != w_dtype) return error.TensorDTypeMismatch;
                if (we.byte_len % full_experts != 0) return error.TensorShapeMismatch;
                const w_stride: usize = @intCast(we.byte_len / full_experts);

                const se = try self.file.require(std.fmt.bufPrint(&nb, "{s}.scales", .{prefix}) catch unreachable);
                if (se.dtype != .f32) return error.TensorDTypeMismatch;
                if (se.byte_len % full_experts != 0) return error.TensorShapeMismatch;
                const s_stride: usize = @intCast(se.byte_len / full_experts);

                var w_buf = try self.dev.allocShared(resident_experts * w_stride);
                errdefer w_buf.deinit();
                const w_slice = try w_buf.asBytesMut();
                try self.jobs.append(self.alloc, .{
                    .file_offset = we.data_offset,
                    .dst_ptr = w_slice.ptr,
                    .byte_len = w_slice.len,
                });

                var s_buf = try self.dev.allocShared(resident_experts * s_stride);
                errdefer s_buf.deinit();
                const s_slice = try s_buf.asBytesMut();
                try self.jobs.append(self.alloc, .{
                    .file_offset = se.data_offset,
                    .dst_ptr = s_slice.ptr,
                    .byte_len = s_slice.len,
                });

                out_meta.* = .{
                    .w_off = we.data_offset,
                    .s_off = se.data_offset,
                    .w_stride = w_stride,
                    .s_stride = s_stride,
                    .w_ptr = w_slice.ptr,
                    .s_ptr = s_slice.ptr,
                };
                return .{
                    .num_experts = resident_experts,
                    .rows_per_expert = rows_per_expert,
                    .cols = cols,
                    .weight = w_buf,
                    .scales = s_buf,
                };
            }

            fn queueHint8Padded(self: *@This(), prefix: []const u8, logical_rows: usize, padded_rows: usize, cols: usize) !MetalHint8Weight {
                if (padded_rows == logical_rows) {
                    return self.queueHint8(prefix, 1, logical_rows, cols);
                }
                var nb: [128]u8 = undefined;
                const w_name = std.fmt.bufPrint(&nb, "{s}.weight", .{prefix}) catch unreachable;
                const we = try self.file.require(w_name);
                if (we.dtype != .i8) return error.TensorDTypeMismatch;
                if (we.byte_len != logical_rows * cols) return error.TensorShapeMismatch;

                var w_buf = try self.dev.allocShared(padded_rows * cols);
                errdefer w_buf.deinit();
                const w_bytes = try w_buf.asBytesMut();
                @memset(w_bytes[logical_rows * cols ..], 0);
                try self.jobs.append(self.alloc, .{
                    .file_offset = we.data_offset,
                    .dst_ptr = w_bytes.ptr,
                    .byte_len = @intCast(we.byte_len),
                });

                const s_name = std.fmt.bufPrint(&nb, "{s}.scales", .{prefix}) catch unreachable;
                const se = try self.file.require(s_name);
                if (se.dtype != .f32) return error.TensorDTypeMismatch;
                if (se.byte_len != logical_rows * @sizeOf(f32)) return error.TensorShapeMismatch;

                var s_buf = try self.dev.allocShared(padded_rows * @sizeOf(f32));
                errdefer s_buf.deinit();
                const s_f32 = try s_buf.asSliceMut(f32);
                @memset(s_f32[logical_rows..], 0.0);
                try self.jobs.append(self.alloc, .{
                    .file_offset = se.data_offset,
                    .dst_ptr = @ptrCast(s_f32.ptr),
                    .byte_len = @intCast(se.byte_len),
                });

                return .{
                    .num_experts = 1,
                    .rows_per_expert = padded_rows,
                    .cols = cols,
                    .weight = w_buf,
                    .scales = s_buf,
                };
            }

            fn queueStackedHint8(self: *@This(), prefixes: []const []const u8, rows_list: []const usize, cols: usize) !StackedHint8Bank {
                std.debug.assert(prefixes.len > 0 and prefixes.len <= 4 and prefixes.len == rows_list.len);
                const num_blocks = cols / HINT8_BLOCK_SIZE;
                var slice_rows: [4]usize = .{ 0, 0, 0, 0 };
                var weight_offsets: [4]u64 = .{ 0, 0, 0, 0 };
                var scale_offsets: [4]u64 = .{ 0, 0, 0, 0 };
                var scale_elem_offsets: [4]usize = .{ 0, 0, 0, 0 };

                var total_w_bytes: usize = 0;
                var total_s_bytes: usize = 0;
                for (rows_list, 0..) |r, i| {
                    slice_rows[i] = r;
                    weight_offsets[i] = @intCast(total_w_bytes);
                    total_w_bytes += r * cols * @sizeOf(i8);

                    const s_off = alignUp(total_s_bytes, SLICE_ALIGN_BYTES);
                    scale_offsets[i] = @intCast(s_off);
                    scale_elem_offsets[i] = s_off / @sizeOf(f32);
                    total_s_bytes = s_off + r * @sizeOf(f32);
                }

                var w_buf = try self.dev.allocShared(total_w_bytes);
                errdefer w_buf.deinit();
                var s_buf = try self.dev.allocShared(total_s_bytes);
                errdefer s_buf.deinit();

                const w_bytes = try w_buf.asBytesMut();
                const s_bytes = try s_buf.asBytesMut();
                @memset(s_bytes, 0);

                var nb: [128]u8 = undefined;
                for (prefixes, 0..) |pfx, i| {
                    try self.queueIntoPtr(std.fmt.bufPrint(&nb, "{s}.weight", .{pfx}) catch unreachable, .i8, w_bytes, weight_offsets[i]);
                    try self.queueIntoPtr(std.fmt.bufPrint(&nb, "{s}.scales", .{pfx}) catch unreachable, .f32, s_bytes, scale_offsets[i]);
                }

                return .{
                    .weights = w_buf,
                    .scales = s_buf,
                    .num_slices = prefixes.len,
                    .cols = cols,
                    .num_blocks = num_blocks,
                    .slice_rows = slice_rows,
                    .weight_offsets = weight_offsets,
                    .scale_offsets = scale_offsets,
                    .scale_elem_offsets = scale_elem_offsets,
                };
            }

            fn queueHc(self: *@This(), prefix: []const u8, c: *const Qwen4Config, use_combine: bool) !MetalHcWeights {
                var nb: [128]u8 = undefined;
                const hc_dim = c.hcDim();
                const down_rows = c.hc_lowrank + (if (use_combine) c.hc_count else 0);
                const padded_down_rows = alignUp(down_rows, 64);
                var norm = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.hc_norm", .{prefix}) catch unreachable, .bf16);
                errdefer norm.deinit();
                var down = try self.queueHint8Padded(std.fmt.bufPrint(&nb, "{s}.down", .{prefix}) catch unreachable, down_rows, padded_down_rows, hc_dim);
                errdefer down.deinit();
                const up = try self.queueHint8(std.fmt.bufPrint(&nb, "{s}.up", .{prefix}) catch unreachable, 1, hc_dim, c.hc_lowrank);
                return .{
                    .hc_norm = norm,
                    .down = down,
                    .logical_down_rows = down_rows,
                    .up = up,
                    .use_combine = use_combine,
                };
            }

            fn queueLayer(
                self: *@This(),
                prefix: []const u8,
                c: *const Qwen4Config,
                lt: config_mod.LayerType,
                eff_slots: ?usize,
                out_cache_off: ?*expert_cache_mod.LayerFileOffsets,
            ) !MetalLayerWeights {
                var nb: [128]u8 = undefined;
                const d = c.hidden_size;
                var attn_hc = try self.queueHc(std.fmt.bufPrint(&nb, "{s}.attn_hc", .{prefix}) catch unreachable, c, true);
                errdefer attn_hc.deinit();

                var attn: MetalLayerAttnWeights = switch (lt) {
                    .linear_attention => blk: {
                        var p0: [128]u8 = undefined;
                        var p1: [128]u8 = undefined;
                        var p2: [128]u8 = undefined;
                        var p3: [128]u8 = undefined;
                        const s0 = std.fmt.bufPrint(&p0, "{s}.gdn.qkv", .{prefix}) catch unreachable;
                        const s1 = std.fmt.bufPrint(&p1, "{s}.gdn.z", .{prefix}) catch unreachable;
                        const s2 = std.fmt.bufPrint(&p2, "{s}.gdn.b", .{prefix}) catch unreachable;
                        const s3 = std.fmt.bufPrint(&p3, "{s}.gdn.a", .{prefix}) catch unreachable;
                        var in_bank = try self.queueStackedHint8(
                            &.{ s0, s1, s2, s3 },
                            &.{ c.gdnConvDim(), c.gdnValueDim(), c.linear_num_value_heads, c.linear_num_value_heads },
                            d,
                        );
                        errdefer in_bank.deinit();
                        var conv1d = try self.queueBf16AsF32(std.fmt.bufPrint(&nb, "{s}.gdn.conv1d", .{prefix}) catch unreachable);
                        errdefer conv1d.deinit();
                        var dt_bias = try self.queueBf16AsF32(std.fmt.bufPrint(&nb, "{s}.gdn.dt_bias", .{prefix}) catch unreachable);
                        errdefer dt_bias.deinit();
                        var a_log = try self.queueBf16AsF32(std.fmt.bufPrint(&nb, "{s}.gdn.a_log", .{prefix}) catch unreachable);
                        errdefer a_log.deinit();
                        var norm = try self.queueBf16AsF32(std.fmt.bufPrint(&nb, "{s}.gdn.norm", .{prefix}) catch unreachable);
                        errdefer norm.deinit();
                        const out = try self.queueHint8(std.fmt.bufPrint(&nb, "{s}.gdn.out", .{prefix}) catch unreachable, 1, d, c.gdnValueDim());
                        break :blk .{ .linear_attention = .{
                            .in_proj_bank = in_bank,
                            .conv1d_weight = conv1d,
                            .dt_bias = dt_bias,
                            .a_log = a_log,
                            .norm_weight = norm,
                            .out_proj = out,
                        } };
                    },
                    .full_attention => blk: {
                        var p0: [128]u8 = undefined;
                        var p1: [128]u8 = undefined;
                        var p2: [128]u8 = undefined;
                        var p3: [128]u8 = undefined;
                        const s0 = std.fmt.bufPrint(&p0, "{s}.attn.q", .{prefix}) catch unreachable;
                        const s1 = std.fmt.bufPrint(&p1, "{s}.attn.k", .{prefix}) catch unreachable;
                        const s2 = std.fmt.bufPrint(&p2, "{s}.attn.v", .{prefix}) catch unreachable;
                        const s3 = std.fmt.bufPrint(&p3, "{s}.attn.idx_qk", .{prefix}) catch unreachable;
                        var qkv_bank = try self.queueStackedHint8(
                            &.{ s0, s1, s2, s3 },
                            &.{ c.qProjOutDim(), c.kvDim(), c.kvDim(), c.indexerProjOutDim() },
                            d,
                        );
                        errdefer qkv_bank.deinit();
                        var o = try self.queueHint8(std.fmt.bufPrint(&nb, "{s}.attn.o", .{prefix}) catch unreachable, 1, d, c.qDim());
                        errdefer o.deinit();
                        var qn = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.attn.q_norm", .{prefix}) catch unreachable, .bf16);
                        errdefer qn.deinit();
                        var kn = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.attn.k_norm", .{prefix}) catch unreachable, .bf16);
                        errdefer kn.deinit();
                        var iqn = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.attn.idx_qn", .{prefix}) catch unreachable, .bf16);
                        errdefer iqn.deinit();
                        const ikn = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.attn.idx_kn", .{prefix}) catch unreachable, .bf16);
                        break :blk .{ .full_attention = .{
                            .qkv_idx_bank = qkv_bank,
                            .o_proj = o,
                            .q_norm = qn,
                            .k_norm = kn,
                            .indexer_q_norm = iqn,
                            .indexer_k_norm = ikn,
                        } };
                    },
                };
                errdefer attn.deinit();

                var mlp_hc = try self.queueHc(std.fmt.bufPrint(&nb, "{s}.mlp_hc", .{prefix}) catch unreachable, c, true);
                errdefer mlp_hc.deinit();

                const is_h4l = self.file.header.hasMoeHint4l();
                var gate = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.moe.gate", .{prefix}) catch unreachable, .bf16);
                errdefer gate.deinit();
                var gm: ExpertSliceMeta = undefined;
                var um: ExpertSliceMeta = undefined;
                var dm: ExpertSliceMeta = undefined;
                var eg = if (eff_slots) |slots|
                    try self.queueExpertMatrixPartial(std.fmt.bufPrint(&nb, "{s}.moe.exp_gate", .{prefix}) catch unreachable, is_h4l, c.num_experts, slots, c.moe_intermediate_size, d, &gm)
                else if (is_h4l)
                    try self.queueHint4l(std.fmt.bufPrint(&nb, "{s}.moe.exp_gate", .{prefix}) catch unreachable, c.num_experts, c.moe_intermediate_size, d)
                else
                    try self.queueHint8(std.fmt.bufPrint(&nb, "{s}.moe.exp_gate", .{prefix}) catch unreachable, c.num_experts, c.moe_intermediate_size, d);
                errdefer eg.deinit();
                var eu = if (eff_slots) |slots|
                    try self.queueExpertMatrixPartial(std.fmt.bufPrint(&nb, "{s}.moe.exp_up", .{prefix}) catch unreachable, is_h4l, c.num_experts, slots, c.moe_intermediate_size, d, &um)
                else if (is_h4l)
                    try self.queueHint4l(std.fmt.bufPrint(&nb, "{s}.moe.exp_up", .{prefix}) catch unreachable, c.num_experts, c.moe_intermediate_size, d)
                else
                    try self.queueHint8(std.fmt.bufPrint(&nb, "{s}.moe.exp_up", .{prefix}) catch unreachable, c.num_experts, c.moe_intermediate_size, d);
                errdefer eu.deinit();
                var ed = if (eff_slots) |slots|
                    try self.queueExpertMatrixPartial(std.fmt.bufPrint(&nb, "{s}.moe.exp_down", .{prefix}) catch unreachable, is_h4l, c.num_experts, slots, d, c.moe_intermediate_size, &dm)
                else if (is_h4l)
                    try self.queueHint4l(std.fmt.bufPrint(&nb, "{s}.moe.exp_down", .{prefix}) catch unreachable, c.num_experts, d, c.moe_intermediate_size)
                else
                    try self.queueHint8(std.fmt.bufPrint(&nb, "{s}.moe.exp_down", .{prefix}) catch unreachable, c.num_experts, d, c.moe_intermediate_size);
                errdefer ed.deinit();
                if (eff_slots != null) {
                    if (out_cache_off) |co| {
                        co.* = .{
                            .gate_w_off = gm.w_off,
                            .gate_s_off = gm.s_off,
                            .up_w_off = um.w_off,
                            .up_s_off = um.s_off,
                            .down_w_off = dm.w_off,
                            .down_s_off = dm.s_off,
                            .gu_w_stride = gm.w_stride,
                            .gu_s_stride = gm.s_stride,
                            .down_w_stride = dm.w_stride,
                            .down_s_stride = dm.s_stride,
                            .gate_w_ptr = gm.w_ptr,
                            .gate_s_ptr = gm.s_ptr,
                            .up_w_ptr = um.w_ptr,
                            .up_s_ptr = um.s_ptr,
                            .down_w_ptr = dm.w_ptr,
                            .down_s_ptr = dm.s_ptr,
                        };
                    }
                }

                var sp0: [128]u8 = undefined;
                var sp1: [128]u8 = undefined;
                const sh_g = std.fmt.bufPrint(&sp0, "{s}.moe.sh_gate", .{prefix}) catch unreachable;
                const sh_u = std.fmt.bufPrint(&sp1, "{s}.moe.sh_up", .{prefix}) catch unreachable;
                var sh_gu = try self.queueStackedHint8(
                    &.{ sh_g, sh_u },
                    &.{ c.shared_expert_intermediate_size, c.shared_expert_intermediate_size },
                    d,
                );
                errdefer sh_gu.deinit();
                var sd = try self.queueHint8(std.fmt.bufPrint(&nb, "{s}.moe.sh_down", .{prefix}) catch unreachable, 1, d, c.shared_expert_intermediate_size);
                errdefer sd.deinit();
                const seg = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.moe.sh_egate", .{prefix}) catch unreachable, .bf16);

                return .{
                    .attn_hc = attn_hc,
                    .attn = attn,
                    .mlp_hc = mlp_hc,
                    .moe = .{
                        .router_gate = gate,
                        .experts_gate = eg,
                        .experts_up = eu,
                        .experts_down = ed,
                        .is_hint4l = is_h4l,
                        .shared_gate_up_bank = sh_gu,
                        .shared_down = sd,
                        .shared_expert_gate = seg,
                    },
                };
            }
        };

        var loader = Loader{ .alloc = allocator, .dev = device, .file = &rfrt, .jobs = &jobs };

        var embed: ?MetalAffineG64Weight = null;
        errdefer if (embed) |*e| e.deinit();
        if (!opts.cpu_embed) {
            embed = try loader.queueAffine("embed_tokens", cfg.vocab_size, cfg.hidden_size);
        }

        const eff_slots: ?usize = if (opts.expert_slots) |s| blk: {
            if (s == 0 or s >= cfg.num_experts) break :blk null;
            break :blk @max(s, cfg.num_experts_per_tok);
        } else null;
        const cache_offsets: ?[]expert_cache_mod.LayerFileOffsets = if (eff_slots != null)
            try allocator.alloc(expert_cache_mod.LayerFileOffsets, cfg.num_hidden_layers)
        else
            null;
        defer if (cache_offsets) |co| allocator.free(co);

        const layers = try allocator.alloc(MetalLayerWeights, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (0..built) |i| layers[i].deinit();
            allocator.free(layers);
        }
        var pfx_buf: [32]u8 = undefined;
        for (0..cfg.num_hidden_layers) |li| {
            const pfx = std.fmt.bufPrint(&pfx_buf, "L{d}", .{li}) catch unreachable;
            layers[li] = try loader.queueLayer(
                pfx,
                &cfg,
                cfg.layer_types[li],
                eff_slots,
                if (cache_offsets) |co| &co[li] else null,
            );
            built += 1;
        }

        var ple: ?MetalPleWeights = null;
        errdefer if (ple) |*p| p.deinit();
        if (cfg.has_ple) {
            var kv_bank = try loader.queueStackedHint8(
                &.{ "ple.key_proj", "ple.value_proj" },
                &.{ cfg.hcDim(), cfg.hidden_size },
                cfg.ple_embed_dim,
            );
            errdefer kv_bank.deinit();
            var nk = try loader.queueBuf("ple.norm_key", .bf16);
            errdefer nk.deinit();
            var nq = try loader.queueBuf("ple.norm_query", .bf16);
            errdefer nq.deinit();
            var nc = try loader.queueBuf("ple.norm_conv", .bf16);
            errdefer nc.deinit();
            const cw = try loader.queueBuf("ple.conv1d", .bf16);
            ple = .{
                .kv_bank = kv_bank,
                .norm_key = nk,
                .norm_query = nq,
                .norm_conv = nc,
                .conv1d_weight = cw,
            };
        }

        var hc_mixer = try loader.queueHc("hc_mixer", &cfg, false);
        errdefer hc_mixer.deinit();

        var lm_head: ?MetalHint8Weight = null;
        errdefer if (lm_head) |*lm| lm.deinit();
        if (!cfg.tie_word_embeddings) {
            lm_head = try loader.queueHint8("lm_head", 1, cfg.vocab_size, cfg.hidden_size);
        }

        var mtp: ?MetalMtpWeights = null;
        errdefer if (mtp) |*m| m.deinit();
        if (cfg.has_mtp and rfrt.find("mtp.pre_fc_norm_emb") != null) {
            var pne = try loader.queueBuf("mtp.pre_fc_norm_emb", .bf16);
            errdefer pne.deinit();
            var pnh = try loader.queueBuf("mtp.pre_fc_norm_hid", .bf16);
            errdefer pnh.deinit();
            var fe = try loader.queueHint8("mtp.fc_emb", 1, cfg.hidden_size, cfg.hidden_size);
            errdefer fe.deinit();
            var fh = try loader.queueHint8("mtp.fc_hid", 1, cfg.hidden_size, cfg.hidden_size);
            errdefer fh.deinit();
            var ml = try loader.queueLayer("mtp.L0", &cfg, .full_attention, null, null);
            errdefer ml.deinit();
            const mm = try loader.queueHc("mtp.hc_mixer", &cfg, false);
            mtp = .{
                .pre_fc_norm_embedding = pne,
                .pre_fc_norm_hidden = pnh,
                .fc_embedding = fe,
                .fc_hidden = fh,
                .layer = ml,
                .hc_mixer = mm,
            };
        }

        var vis: ?qwen38.vision.Qwen38VisionMetalWeights = null;
        errdefer if (vis) |*v| v.deinit();
        if (opts.load_vision and cfg.has_vision and rfrt.find("vision.patch_embed.w") != null) {
            var vw = try qwen38.vision.Qwen38VisionMetalWeights.allocEmptyShared(allocator, device, cfg.vision_config, .f16);
            errdefer vw.deinit();
            const vbytes = try vw.buf.?.asBytesMut();

            try loader.queueIntoPtr("vision.patch_embed.w", .f16, vbytes, vw.patch_embed_weight_off);
            try loader.queueIntoPtr("vision.patch_embed.b", .f32, vbytes, vw.patch_embed_bias_off);
            try loader.queueIntoPtr("vision.pos_embed", .f32, vbytes, vw.pos_embed_off);
            var vb: [128]u8 = undefined;
            for (vw.block_offsets, 0..) |off, bi| {
                try loader.queueIntoPtr(std.fmt.bufPrint(&vb, "vision.B{d}.n1.w", .{bi}) catch unreachable, .f32, vbytes, off.norm1_weight);
                try loader.queueIntoPtr(std.fmt.bufPrint(&vb, "vision.B{d}.n1.b", .{bi}) catch unreachable, .f32, vbytes, off.norm1_bias);
                try loader.queueIntoPtr(std.fmt.bufPrint(&vb, "vision.B{d}.qkv.w", .{bi}) catch unreachable, .f16, vbytes, off.qkv_weight);
                try loader.queueIntoPtr(std.fmt.bufPrint(&vb, "vision.B{d}.qkv.b", .{bi}) catch unreachable, .f32, vbytes, off.qkv_bias);
                try loader.queueIntoPtr(std.fmt.bufPrint(&vb, "vision.B{d}.proj.w", .{bi}) catch unreachable, .f16, vbytes, off.proj_weight);
                try loader.queueIntoPtr(std.fmt.bufPrint(&vb, "vision.B{d}.proj.b", .{bi}) catch unreachable, .f32, vbytes, off.proj_bias);
                try loader.queueIntoPtr(std.fmt.bufPrint(&vb, "vision.B{d}.n2.w", .{bi}) catch unreachable, .f32, vbytes, off.norm2_weight);
                try loader.queueIntoPtr(std.fmt.bufPrint(&vb, "vision.B{d}.n2.b", .{bi}) catch unreachable, .f32, vbytes, off.norm2_bias);
                try loader.queueIntoPtr(std.fmt.bufPrint(&vb, "vision.B{d}.fc1.w", .{bi}) catch unreachable, .f16, vbytes, off.fc1_weight);
                try loader.queueIntoPtr(std.fmt.bufPrint(&vb, "vision.B{d}.fc1.b", .{bi}) catch unreachable, .f32, vbytes, off.fc1_bias);
                try loader.queueIntoPtr(std.fmt.bufPrint(&vb, "vision.B{d}.fc2.w", .{bi}) catch unreachable, .f16, vbytes, off.fc2_weight);
                try loader.queueIntoPtr(std.fmt.bufPrint(&vb, "vision.B{d}.fc2.b", .{bi}) catch unreachable, .f32, vbytes, off.fc2_bias);
            }
            try loader.queueIntoPtr("vision.merger.norm.w", .f32, vbytes, vw.merger_norm_weight_off);
            try loader.queueIntoPtr("vision.merger.norm.b", .f32, vbytes, vw.merger_norm_bias_off);
            try loader.queueIntoPtr("vision.merger.fc1.w", .f16, vbytes, vw.merger_fc1_weight_off);
            try loader.queueIntoPtr("vision.merger.fc1.b", .f32, vbytes, vw.merger_fc1_bias_off);
            try loader.queueIntoPtr("vision.merger.fc2.w", .f16, vbytes, vw.merger_fc2_weight_off);
            try loader.queueIntoPtr("vision.merger.fc2.b", .f32, vbytes, vw.merger_fc2_bias_off);
            vis = vw;
        }

        // Execute all GPU weight pread jobs across 8 parallel threads!
        var next_job = std.atomic.Value(usize).init(0);
        var failed = std.atomic.Value(bool).init(false);
        const WorkerCtx = struct {
            fd: std.posix.fd_t,
            jobs: []const ReadJob,
            next_job: *std.atomic.Value(usize),
            failed: *std.atomic.Value(bool),

            fn run(ctx: *@This()) void {
                while (true) {
                    const idx = ctx.next_job.fetchAdd(1, .monotonic);
                    if (idx >= ctx.jobs.len) break;
                    if (ctx.failed.load(.monotonic)) break;
                    const job = ctx.jobs[idx];
                    if (job.convert_bf16_to_f32) {
                        const f32_ptr = job.dst_f32_ptr.?;
                        const numel = job.byte_len / 2;
                        const dst_bytes: [*]u8 = @ptrCast(f32_ptr);
                        const tmp_slice = dst_bytes[job.byte_len .. job.byte_len * 2];
                        preadAll(ctx.fd, job.file_offset, tmp_slice) catch {
                            ctx.failed.store(true, .monotonic);
                            return;
                        };
                        const src_u16: [*]const u16 = @ptrCast(@alignCast(tmp_slice.ptr));
                        for (0..numel) |i| {
                            f32_ptr[i] = config_mod.bf16ToF32(src_u16[i]);
                        }
                    } else {
                        preadAll(ctx.fd, job.file_offset, job.dst_ptr[0..job.byte_len]) catch {
                            ctx.failed.store(true, .monotonic);
                            return;
                        };
                    }
                }
            }
        };

        var wctx = WorkerCtx{
            .fd = rfrt.file.handle,
            .jobs = jobs.items,
            .next_job = &next_job,
            .failed = &failed,
        };
        const n_threads: usize = @min(@as(usize, 8), @max(@as(usize, 1), jobs.items.len));
        var threads: [8]?std.Thread = @splat(null);
        for (0..n_threads - 1) |ti| {
            threads[ti] = std.Thread.spawn(.{}, WorkerCtx.run, .{&wctx}) catch null;
        }
        WorkerCtx.run(&wctx);
        for (0..n_threads - 1) |ti| {
            if (threads[ti]) |t| t.join();
        }
        if (failed.load(.monotonic)) return error.TruncatedFile;

        // Zero-VRAM CPU mmap of `embed_tokens` when `--cpu-embed` is enabled
        var cpu_embed: ?Qwen4CpuEmbedMmap = null;
        errdefer if (cpu_embed) |*m| m.deinit();
        if (opts.cpu_embed) {
            cpu_embed = try Qwen4CpuEmbedMmap.init(&rfrt);
        }

        // Zero-VRAM CPU mmap of Zone 1 (Engram tables)
        var engram_mmap: ?Qwen4EngramMmap = null;
        errdefer if (engram_mmap) |*m| m.deinit();
        if (cfg.has_ple) {
            engram_mmap = try Qwen4EngramMmap.init(&rfrt);
        }

        // Optional Per-Layer LRU Expert Cache (SSD Streaming)
        var expert_cache: ?*expert_cache_mod.Qwen4ExpertCache = null;
        errdefer if (expert_cache) |ec| {
            ec.deinit();
            allocator.destroy(ec);
        };
        if (eff_slots) |slots| {
            const ec = try allocator.create(expert_cache_mod.Qwen4ExpertCache);
            errdefer allocator.destroy(ec);
            ec.* = try expert_cache_mod.Qwen4ExpertCache.init(
                allocator,
                rfrt.file.handle,
                cfg.num_hidden_layers,
                cfg.num_experts,
                slots,
                rfrt.header.hasMoeHint4l(),
                cfg.hidden_size,
                cfg.moe_intermediate_size,
                cache_offsets.?,
            );
            expert_cache = ec;
        }

        const model_fingerprint = rfrt.header.model_fingerprint;

        return .{
            .allocator = allocator,
            .config = cfg,
            .embed_tokens = embed,
            .cpu_embed = cpu_embed,
            .layers = layers,
            .ple = ple,
            .hc_mixer = hc_mixer,
            .lm_head = lm_head,
            .mtp = mtp,
            .vision = vis,
            .engram_mmap = engram_mmap,
            .engram_rfrt = if (cfg.has_ple or opts.cpu_embed) rfrt else blk: {
                rfrt.deinit();
                break :blk null;
            },
            .engram_hash_spec = if (cfg.has_ple) config_mod.EngramHashSpec.init(&cfg, 0) else null,
            .expert_cache = expert_cache,
            .model_fingerprint = model_fingerprint,
        };
    }

    /// Loads ONLY the 27-layer Vision tower (`~1 GiB`) from a `qwen4-moe` `.rfrt` file on demand.
    /// Caller owns the returned weights and should `deinit()` immediately after encoding images.
    pub fn loadVisionFromRfrt(
        allocator: std.mem.Allocator,
        device: *Device,
        dir: Io.Dir,
        io: Io,
        rfrt_path: []const u8,
    ) !?qwen38.vision.Qwen38VisionMetalWeights {
        var rfrt = try Q4RfrtFile.open(allocator, dir, io, rfrt_path);
        defer rfrt.deinit();

        const cfg = &rfrt.header.config;
        if (!cfg.has_vision or rfrt.find("vision.patch_embed.w") == null) return null;

        var vw = try qwen38.vision.Qwen38VisionMetalWeights.allocEmptyShared(allocator, device, cfg.vision_config, .f16);
        errdefer vw.deinit();
        const vbytes = try vw.buf.?.asBytesMut();

        const fd = rfrt.file.handle;
        const readInto = struct {
            fn call(rf: *const Q4RfrtFile, f: std.posix.fd_t, name: []const u8, expected: rfrt_io.Q4DType, base: []u8, off: usize) !void {
                const e = try rf.require(name);
                if (e.dtype != expected) return error.TensorDTypeMismatch;
                try preadAll(f, e.data_offset, base[off..][0..@intCast(e.byte_len)]);
            }
        }.call;

        try readInto(&rfrt, fd, "vision.patch_embed.w", .f16, vbytes, vw.patch_embed_weight_off);
        try readInto(&rfrt, fd, "vision.patch_embed.b", .f32, vbytes, vw.patch_embed_bias_off);
        try readInto(&rfrt, fd, "vision.pos_embed", .f32, vbytes, vw.pos_embed_off);
        var vb: [128]u8 = undefined;
        for (vw.block_offsets, 0..) |off, bi| {
            try readInto(&rfrt, fd, std.fmt.bufPrint(&vb, "vision.B{d}.n1.w", .{bi}) catch unreachable, .f32, vbytes, off.norm1_weight);
            try readInto(&rfrt, fd, std.fmt.bufPrint(&vb, "vision.B{d}.n1.b", .{bi}) catch unreachable, .f32, vbytes, off.norm1_bias);
            try readInto(&rfrt, fd, std.fmt.bufPrint(&vb, "vision.B{d}.qkv.w", .{bi}) catch unreachable, .f16, vbytes, off.qkv_weight);
            try readInto(&rfrt, fd, std.fmt.bufPrint(&vb, "vision.B{d}.qkv.b", .{bi}) catch unreachable, .f32, vbytes, off.qkv_bias);
            try readInto(&rfrt, fd, std.fmt.bufPrint(&vb, "vision.B{d}.proj.w", .{bi}) catch unreachable, .f16, vbytes, off.proj_weight);
            try readInto(&rfrt, fd, std.fmt.bufPrint(&vb, "vision.B{d}.proj.b", .{bi}) catch unreachable, .f32, vbytes, off.proj_bias);
            try readInto(&rfrt, fd, std.fmt.bufPrint(&vb, "vision.B{d}.n2.w", .{bi}) catch unreachable, .f32, vbytes, off.norm2_weight);
            try readInto(&rfrt, fd, std.fmt.bufPrint(&vb, "vision.B{d}.n2.b", .{bi}) catch unreachable, .f32, vbytes, off.norm2_bias);
            try readInto(&rfrt, fd, std.fmt.bufPrint(&vb, "vision.B{d}.fc1.w", .{bi}) catch unreachable, .f16, vbytes, off.fc1_weight);
            try readInto(&rfrt, fd, std.fmt.bufPrint(&vb, "vision.B{d}.fc1.b", .{bi}) catch unreachable, .f32, vbytes, off.fc1_bias);
            try readInto(&rfrt, fd, std.fmt.bufPrint(&vb, "vision.B{d}.fc2.w", .{bi}) catch unreachable, .f16, vbytes, off.fc2_weight);
            try readInto(&rfrt, fd, std.fmt.bufPrint(&vb, "vision.B{d}.fc2.b", .{bi}) catch unreachable, .f32, vbytes, off.fc2_bias);
        }
        try readInto(&rfrt, fd, "vision.merger.norm.w", .f32, vbytes, vw.merger_norm_weight_off);
        try readInto(&rfrt, fd, "vision.merger.norm.b", .f32, vbytes, vw.merger_norm_bias_off);
        try readInto(&rfrt, fd, "vision.merger.fc1.w", .f16, vbytes, vw.merger_fc1_weight_off);
        try readInto(&rfrt, fd, "vision.merger.fc1.b", .f32, vbytes, vw.merger_fc1_bias_off);
        try readInto(&rfrt, fd, "vision.merger.fc2.w", .f16, vbytes, vw.merger_fc2_weight_off);
        try readInto(&rfrt, fd, "vision.merger.fc2.b", .f32, vbytes, vw.merger_fc2_bias_off);
        return vw;
    }
};

fn preadAll(fd: std.posix.fd_t, offset: u64, dst: []u8) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const want = @min(@as(usize, 32 * 1024 * 1024), dst.len - done);
        const rc = std.c.pread(fd, dst[done..].ptr, want, @intCast(offset + done));
        if (rc <= 0) return error.TruncatedFile;
        done += @intCast(rc);
    }
}

fn allocSharedCopy(device: *Device, src: []const u8) MetalError!Buffer {
    var buf = try device.allocShared(src.len);
    errdefer buf.deinit();
    const dst = try buf.asBytesMut();
    @memcpy(dst, src);
    return buf;
}

fn allocSharedBf16FromF32(device: *Device, src: []const f32) MetalError!Buffer {
    var buf = try device.allocShared(src.len * @sizeOf(u16));
    errdefer buf.deinit();
    const dst_bytes = try buf.asBytesMut();
    const dst: []u16 = @alignCast(std.mem.bytesAsSlice(u16, dst_bytes));
    for (src, 0..) |v, i| dst[i] = config_mod.f32ToBf16(v);
    return buf;
}

fn uploadHcFromHost(device: *Device, hc: *const config_mod.HcHostWeights) MetalError!MetalHcWeights {
    var norm = try allocSharedBf16FromF32(device, hc.hc_norm);
    errdefer norm.deinit();
    const logical_down = hc.input_mix_weight_down.rows_per_expert;
    const padded_down = alignUp(logical_down, 64);
    var down = try MetalHint8Weight.uploadFromHostPadded(device, &hc.input_mix_weight_down, padded_down);
    errdefer down.deinit();
    const up = try MetalHint8Weight.uploadFromHost(device, &hc.input_mix_weight_up);
    return .{
        .hc_norm = norm,
        .down = down,
        .logical_down_rows = logical_down,
        .up = up,
        .use_combine = hc.use_combine,
    };
}

fn uploadLayerFromHost(device: *Device, hl: *const config_mod.Qwen4LayerHostWeights) MetalError!MetalLayerWeights {
    var attn_hc = try uploadHcFromHost(device, &hl.attn_hc);
    errdefer attn_hc.deinit();

    var attn: MetalLayerAttnWeights = switch (hl.attn) {
        .linear_attention => |*gw| blk: {
            var in_bank = try StackedHint8Bank.uploadFromHost(device, &.{
                &gw.in_proj_qkv,
                &gw.in_proj_z,
                &gw.in_proj_b,
                &gw.in_proj_a,
            });
            errdefer in_bank.deinit();
            var conv1d = try allocSharedCopy(device, std.mem.sliceAsBytes(gw.conv1d_weight));
            errdefer conv1d.deinit();
            var dt_bias = try allocSharedCopy(device, std.mem.sliceAsBytes(gw.dt_bias));
            errdefer dt_bias.deinit();
            var a_log = try allocSharedCopy(device, std.mem.sliceAsBytes(gw.a_log));
            errdefer a_log.deinit();
            var norm = try allocSharedCopy(device, std.mem.sliceAsBytes(gw.norm_weight));
            errdefer norm.deinit();
            const out = try MetalHint8Weight.uploadFromHost(device, &gw.out_proj);
            break :blk .{ .linear_attention = .{
                .in_proj_bank = in_bank,
                .conv1d_weight = conv1d,
                .dt_bias = dt_bias,
                .a_log = a_log,
                .norm_weight = norm,
                .out_proj = out,
            } };
        },
        .full_attention => |*aw| blk: {
            var qkv_bank = try StackedHint8Bank.uploadFromHost(device, &.{
                &aw.q_proj,
                &aw.k_proj,
                &aw.v_proj,
                &aw.indexer_qk_proj,
            });
            errdefer qkv_bank.deinit();
            var o = try MetalHint8Weight.uploadFromHost(device, &aw.o_proj);
            errdefer o.deinit();
            var qn = try allocSharedBf16FromF32(device, aw.q_norm);
            errdefer qn.deinit();
            var kn = try allocSharedBf16FromF32(device, aw.k_norm);
            errdefer kn.deinit();
            var iqn = try allocSharedBf16FromF32(device, aw.indexer_q_norm);
            errdefer iqn.deinit();
            const ikn = try allocSharedBf16FromF32(device, aw.indexer_k_norm);
            break :blk .{ .full_attention = .{
                .qkv_idx_bank = qkv_bank,
                .o_proj = o,
                .q_norm = qn,
                .k_norm = kn,
                .indexer_q_norm = iqn,
                .indexer_k_norm = ikn,
            } };
        },
    };
    errdefer attn.deinit();

    var mlp_hc = try uploadHcFromHost(device, &hl.mlp_hc);
    errdefer mlp_hc.deinit();

    var gate = try allocSharedBf16FromF32(device, hl.moe.router_gate);
    errdefer gate.deinit();
    var eg = try MetalHint8Weight.uploadFromHost(device, &hl.moe.experts_gate);
    errdefer eg.deinit();
    var eu = try MetalHint8Weight.uploadFromHost(device, &hl.moe.experts_up);
    errdefer eu.deinit();
    var ed = try MetalHint8Weight.uploadFromHost(device, &hl.moe.experts_down);
    errdefer ed.deinit();
    var sh_gu = try StackedHint8Bank.uploadFromHost(device, &.{ &hl.moe.shared_gate, &hl.moe.shared_up });
    errdefer sh_gu.deinit();
    var sd = try MetalHint8Weight.uploadFromHost(device, &hl.moe.shared_down);
    errdefer sd.deinit();
    const seg = try allocSharedBf16FromF32(device, hl.moe.shared_expert_gate);

    return .{
        .attn_hc = attn_hc,
        .attn = attn,
        .mlp_hc = mlp_hc,
        .moe = .{
            .router_gate = gate,
            .experts_gate = eg,
            .experts_up = eu,
            .experts_down = ed,
            .shared_gate_up_bank = sh_gu,
            .shared_down = sd,
            .shared_expert_gate = seg,
        },
    };
}

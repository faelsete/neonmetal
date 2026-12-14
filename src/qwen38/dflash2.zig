const std = @import("std");
const Io = std.Io;
const core = @import("../core/mod.zig");
const metal = @import("../metal/mod.zig");
const generation = @import("../generation/mod.zig");
const wsp = @import("../conversion/wsp.zig");
const gdn_cpu = @import("gdn_cpu.zig");
const gdn_metal = @import("gdn_metal.zig");
const q38p_io = @import("q38p_io.zig");

const CoreError = core.CoreError;
const MetalError = core.MetalError;
const Device = metal.Device;
const Buffer = metal.Buffer;
const StorageMode = metal.StorageMode;
const Library = metal.Library;
const Pipeline = metal.Pipeline;
const ComputeEncoder = metal.ComputeEncoder;
const BytesBinding = metal.BytesBinding;
const BufferSlice = metal.BufferSlice;
const PhotonKernelLib = metal.PhotonKernelLib;
const Int8KernelLib = metal.int8_kernels.Int8KernelLib;
const StreamingSafetensors = wsp.StreamingSafetensors;

const Qwen38KernelLib = gdn_metal.Qwen38KernelLib;
const WeightPrecision = gdn_metal.WeightPrecision;
const MetalLinearWeight = gdn_metal.MetalLinearWeight;
const AdaptiveSuffixDrafter = generation.AdaptiveSuffixDrafter;
const SuffixProposal = generation.SuffixProposal;
const SamplingConfig = generation.SamplingConfig;
const SplitMix64 = generation.SplitMix64;

/// Precompiled Metal library bytes for `kernels/qwen38_dflash2.metal`, built by `build.zig`.
pub const qwen38_dflash2_metallib_bytes: []const u8 = @embedFile("qwen38_dflash2_metallib");

pub const MAX_DFLASH2_BLOCK: usize = 16;
pub const MAX_DFLASH2_TAPS: usize = 8;
pub const MAX_DFLASH2_TOP_K: usize = 32;

pub const DFlash2Error = error{
    InvalidConfig,
    InvalidBlockSize,
    InvalidTapCount,
    InvalidTokenId,
    InvalidShape,
    InvalidRollback,
    TensorCountMismatch,
    TensorShapeMismatch,
} || gdn_metal.MetalRuntimeError || wsp.Error || std.mem.Allocator.Error || generation.SamplerError;

// ============================================================================
// 1. Exact DFlash-2 Architecture Config (`incoai/Qwen3.8-27B-DFlash2`)
// ============================================================================

pub const DFlash2Config = struct {
    vocab_size: usize = 248_320,
    hidden_size: usize = 5120,
    intermediate_size: usize = 17_408,
    num_hidden_layers: usize = 5,
    num_attention_heads: usize = 32,
    num_key_value_heads: usize = 8,
    head_dim: usize = 128,
    rms_norm_eps: f32 = 1e-6,
    rope_theta: f32 = 10_000_000.0,
    sliding_window: usize = 2048,
    num_target_layers: usize = 64,
    block_size: usize = 8,
    conv_group_size: usize = 16,
    conv_kernel_size: usize = 2,
    mask_token_id: u32 = 248_070,
    selector_rank: usize = 256,
    selector_top_k: usize = 16,
    num_target_taps: usize = 5,
    target_layer_ids: [MAX_DFLASH2_TAPS]usize = .{ 5, 19, 33, 47, 61, 0, 0, 0 },

    pub fn qDim(self: DFlash2Config) usize {
        return self.num_attention_heads * self.head_dim;
    }

    pub fn kvDim(self: DFlash2Config) usize {
        return self.num_key_value_heads * self.head_dim;
    }

    pub fn fcInDim(self: DFlash2Config) usize {
        return self.num_target_taps * self.hidden_size;
    }

    pub fn convNumGroups(self: DFlash2Config) usize {
        return self.hidden_size / self.conv_group_size;
    }

    pub fn convProjOutDim(self: DFlash2Config) usize {
        return 2 * self.conv_kernel_size * self.convNumGroups();
    }

    pub fn draftLen(self: DFlash2Config) usize {
        return self.block_size - 1;
    }

    pub fn targetLayers(self: *const DFlash2Config) []const usize {
        return self.target_layer_ids[0..self.num_target_taps];
    }

    pub fn expectedTensorCount(self: DFlash2Config) usize {
        return 6 + 15 * self.num_hidden_layers;
    }

    pub fn expectedQ4RfrtTensorCount(self: DFlash2Config) usize {
        // 1 config.json + 2 global norms + 4 global (i8 + scales) + L * (6 f32 + 9 * 2 i8/scales)
        return 11 + 24 * self.num_hidden_layers;
    }

    pub fn toConfigJson(self: *const DFlash2Config, allocator: std.mem.Allocator) (DFlash2Error || std.mem.Allocator.Error)![]u8 {
        try self.validate();
        var ids_buf: [128]u8 = undefined;
        var ids_len: usize = 0;
        for (self.targetLayers(), 0..) |tid, i| {
            const piece = if (i == 0)
                std.fmt.bufPrint(ids_buf[ids_len..], "{d}", .{tid}) catch return error.InvalidConfig
            else
                std.fmt.bufPrint(ids_buf[ids_len..], ",{d}", .{tid}) catch return error.InvalidConfig;
            ids_len += piece.len;
        }
        return try std.fmt.allocPrint(
            allocator,
            "{{\"vocab_size\":{d},\"hidden_size\":{d},\"intermediate_size\":{d},\"num_hidden_layers\":{d},\"num_attention_heads\":{d},\"num_key_value_heads\":{d},\"head_dim\":{d},\"rms_norm_eps\":{e},\"rope_theta\":{e},\"sliding_window\":{d},\"num_target_layers\":{d},\"dflash_config\":{{\"block_size\":{d},\"conv_group_size\":{d},\"conv_kernel_size\":{d},\"mask_token_id\":{d},\"selector_rank\":{d},\"selector_top_k\":{d},\"target_layer_ids\":[{s}]}}}}",
            .{
                self.vocab_size,
                self.hidden_size,
                self.intermediate_size,
                self.num_hidden_layers,
                self.num_attention_heads,
                self.num_key_value_heads,
                self.head_dim,
                self.rms_norm_eps,
                self.rope_theta,
                self.sliding_window,
                self.num_target_layers,
                self.block_size,
                self.conv_group_size,
                self.conv_kernel_size,
                self.mask_token_id,
                self.selector_rank,
                self.selector_top_k,
                ids_buf[0..ids_len],
            },
        );
    }

    pub fn validate(self: DFlash2Config) DFlash2Error!void {
        if (self.vocab_size == 0 or self.hidden_size == 0 or self.intermediate_size == 0) return error.InvalidConfig;
        if (self.num_hidden_layers == 0) return error.InvalidConfig;
        if (self.num_attention_heads == 0 or self.num_key_value_heads == 0) return error.InvalidConfig;
        if ((self.num_attention_heads % self.num_key_value_heads) != 0) return error.InvalidConfig;
        if (self.head_dim == 0 or (self.head_dim % 2) != 0 or self.head_dim > 256) return error.InvalidConfig;
        if (self.sliding_window == 0) return error.InvalidConfig;
        if (self.block_size < 2 or self.block_size > MAX_DFLASH2_BLOCK) return error.InvalidBlockSize;
        if (self.sliding_window < self.block_size) return error.InvalidConfig;
        if (self.conv_kernel_size != 2) return error.InvalidConfig;
        if (self.conv_group_size == 0 or (self.hidden_size % self.conv_group_size) != 0) return error.InvalidConfig;
        if (self.selector_rank == 0) return error.InvalidConfig;
        if (self.selector_top_k == 0 or self.selector_top_k > MAX_DFLASH2_TOP_K or self.selector_top_k > self.vocab_size) {
            return error.InvalidConfig;
        }
        if (self.num_target_taps == 0 or self.num_target_taps > MAX_DFLASH2_TAPS) return error.InvalidTapCount;
        if (self.mask_token_id >= self.vocab_size) return error.InvalidConfig;
        if (!std.math.isFinite(self.rms_norm_eps) or self.rms_norm_eps <= 0.0) return error.InvalidConfig;
        if (!std.math.isFinite(self.rope_theta) or self.rope_theta <= 0.0) return error.InvalidConfig;
    }

    pub fn parseFromConfigJson(allocator: std.mem.Allocator, json_bytes: []const u8) DFlash2Error!DFlash2Config {
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{}) catch return error.InvalidConfig;
        defer parsed.deinit();
        const root = switch (parsed.value) {
            .object => |o| o,
            else => return error.InvalidConfig,
        };

        var cfg = DFlash2Config{};
        if (jsonUsize(root, "vocab_size")) |v| cfg.vocab_size = v;
        if (jsonUsize(root, "hidden_size")) |v| cfg.hidden_size = v;
        if (jsonUsize(root, "intermediate_size")) |v| cfg.intermediate_size = v;
        if (jsonUsize(root, "num_hidden_layers")) |v| cfg.num_hidden_layers = v;
        if (jsonUsize(root, "num_attention_heads")) |v| cfg.num_attention_heads = v;
        if (jsonUsize(root, "num_key_value_heads")) |v| cfg.num_key_value_heads = v;
        if (jsonUsize(root, "head_dim")) |v| cfg.head_dim = v;
        if (jsonF32(root, "rms_norm_eps")) |v| cfg.rms_norm_eps = v;
        if (jsonF32(root, "rope_theta")) |v| cfg.rope_theta = v;
        if (root.get("rope_parameters")) |rp| {
            if (rp == .object) {
                if (jsonF32(rp.object, "rope_theta")) |v| cfg.rope_theta = v;
            }
        }
        if (jsonUsize(root, "sliding_window")) |v| cfg.sliding_window = v;
        if (jsonUsize(root, "num_target_layers")) |v| cfg.num_target_layers = v;

        if (root.get("dflash_config")) |dc_val| {
            if (dc_val == .object) {
                const dc = dc_val.object;
                if (jsonUsize(dc, "block_size")) |v| cfg.block_size = v;
                if (jsonUsize(dc, "conv_group_size")) |v| cfg.conv_group_size = v;
                if (jsonUsize(dc, "conv_kernel_size")) |v| cfg.conv_kernel_size = v;
                if (jsonUsize(dc, "mask_token_id")) |v| {
                    cfg.mask_token_id = std.math.cast(u32, v) orelse return error.InvalidConfig;
                }
                if (jsonUsize(dc, "selector_rank")) |v| cfg.selector_rank = v;
                if (jsonUsize(dc, "selector_top_k")) |v| cfg.selector_top_k = v;
                if (dc.get("target_layer_ids")) |tids| {
                    if (tids == .array) {
                        if (tids.array.items.len == 0 or tids.array.items.len > MAX_DFLASH2_TAPS) {
                            return error.InvalidTapCount;
                        }
                        cfg.num_target_taps = tids.array.items.len;
                        cfg.target_layer_ids = @splat(0);
                        for (tids.array.items, 0..) |item, i| {
                            cfg.target_layer_ids[i] = switch (item) {
                                .integer => |iv| if (iv >= 0) @intCast(iv) else return error.InvalidConfig,
                                else => return error.InvalidConfig,
                            };
                        }
                    }
                }
            }
        }

        try cfg.validate();
        return cfg;
    }
};

fn jsonUsize(obj: std.json.ObjectMap, key: []const u8) ?usize {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |iv| if (iv >= 0) std.math.cast(usize, iv) else null,
        else => null,
    };
}

fn jsonF32(obj: std.json.ObjectMap, key: []const u8) ?f32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .float => |fv| @floatCast(fv),
        .integer => |iv| @floatFromInt(iv),
        else => null,
    };
}

// ============================================================================
// 2. Metal 4 Kernel ABI & Library (`kernels/qwen38_dflash2.metal`)
// ============================================================================

pub const DFlash2DynConv2Params = extern struct {
    seq_len: u32,
    hidden_size: u32,
    group_size: u32,
    num_groups: u32,
    stage: u32,
    add_residual: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const DFlash2KvRingParams = extern struct {
    count: u32,
    n_kv_heads: u32,
    head_dim: u32,
    start_pos: u32,
    ring_cap: u32,
    mode: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const DFlash2NonCausalSwaParams = extern struct {
    q_len: u32,
    ctx_len: u32,
    ring_cap: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    scale: f32,
    num_splits: u32 = 1,
};

pub const DFlash2SwaSplitCombineParams = extern struct {
    q_len: u32,
    n_heads: u32,
    head_dim: u32,
    num_splits: u32,
};

pub const MAX_DFLASH2_SWA_SPLITS: usize = 16;

pub const MAX_DFLASH2_TOPK_SPLITS: usize = 16;

pub const DFlash2TopKParams = extern struct {
    rows: u32,
    vocab_size: u32,
    top_k: u32,
    num_splits: u32 = 1,
    tail_len: u32 = 0,
    tail_vocab_base: u32 = 0,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const DFlash2ConcatTapsParams = extern struct {
    count: u32,
    num_taps: u32,
    hidden_size: u32,
    _pad: u32 = 0,
};

pub const DFlash2EmbedA8G64Params = extern struct {
    seq_len: u32,
    d: u32,
    groups: u32,
    _pad: u32 = 0,
};

pub const DFlash2PostConvNormParams = extern struct {
    seq_len: u32,
    hidden_size: u32,
    group_size: u32,
    num_groups: u32,
    eps: f32,
    write_f16: u32,
    f16_row_offset: u32,
    f16_row_count: u32,
};

pub const DFlash2RmsNormDualParams = extern struct {
    seq_len: u32,
    hidden_size: u32,
    eps: f32,
    write_f16: u32,
};

pub const DFlash2QkNormRopeParams = extern struct {
    seq_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    pos_offset: u32,
    eps: f32,
    rope_theta: f32,
    _pad: u32 = 0,
};

pub const DFlash2IngestKvAppendParams = extern struct {
    count: u32,
    n_kv_heads: u32,
    head_dim: u32,
    start_pos: u32,
    ring_cap: u32,
    eps: f32,
    rope_theta: f32,
    _pad: u32 = 0,
};

pub const DFlash2NaxM16Params = extern struct {
    m: u32,
    n: u32,
    k: u32,
    _pad: u32 = 0,
};

pub const DFlash2NaxQkvM16Params = extern struct {
    m: u32,
    n_q: u32,
    n_kv: u32,
    k: u32,
};

comptime {
    std.debug.assert(@sizeOf(DFlash2DynConv2Params) == 32);
    std.debug.assert(@sizeOf(DFlash2KvRingParams) == 32);
    std.debug.assert(@sizeOf(DFlash2NonCausalSwaParams) == 32);
    std.debug.assert(@sizeOf(DFlash2SwaSplitCombineParams) == 16);
    std.debug.assert(@sizeOf(DFlash2TopKParams) == 32);
    std.debug.assert(@sizeOf(DFlash2ConcatTapsParams) == 16);
    std.debug.assert(@sizeOf(DFlash2EmbedA8G64Params) == 16);
    std.debug.assert(@sizeOf(DFlash2PostConvNormParams) == 32);
    std.debug.assert(@sizeOf(DFlash2RmsNormDualParams) == 16);
    std.debug.assert(@sizeOf(DFlash2QkNormRopeParams) == 32);
    std.debug.assert(@sizeOf(DFlash2IngestKvAppendParams) == 32);
    std.debug.assert(@sizeOf(DFlash2NaxM16Params) == 16);
    std.debug.assert(@sizeOf(DFlash2NaxQkvM16Params) == 16);
}

fn checkedU32(val: usize) MetalError!u32 {
    return std.math.cast(u32, val) orelse error.InvalidThreadgroupSize;
}

pub const DFlash2KernelLib = struct {
    library: Library,
    dyn_conv2_f32: Pipeline,
    dyn_conv2_pre_f16: Pipeline,
    dyn_conv2_post_rmsnorm_dual: Pipeline,
    rmsnorm_dual: Pipeline,
    qk_rmsnorm_rope_f32: Pipeline,
    ingest_knorm_rope_append_f16: Pipeline,
    kv_ring_op_f32: Pipeline,
    kv_ring_append_f32_to_f16: Pipeline,
    kv_ring_copy_f16: Pipeline,
    noncausal_swa_sdpa_f32: Pipeline,
    noncausal_swa_sdpa_f16kv: Pipeline,
    noncausal_swa_sdpa_f16kv_nax_hd128: ?Pipeline,
    noncausal_swa_sdpa_f16kv_nax_hd128_f16out: ?Pipeline,
    noncausal_swa_sdpa_split_combine_f32: Pipeline,
    noncausal_swa_sdpa_split_combine_f16out: Pipeline,
    topk_f32: Pipeline,
    topk_splitv_stage1_f32: Pipeline,
    topk_splitv_stage2_f32: Pipeline,
    concat_taps_f32: Pipeline,
    embed_lookup_a8g64: Pipeline,
    nax_f16_i8_16x32_f32: ?Pipeline,
    nax_f16_i8_qkv_16x32_f32: ?Pipeline,
    nax_f16_i8_swiglu_16x64_f16: ?Pipeline,
    device_supports_nax: bool,

    fn createOptionalPipeline(library: *const Library, name: [:0]const u8) MetalError!?Pipeline {
        return library.createPipeline(name) catch |err| switch (err) {
            error.FunctionNotFound => null,
            else => return err,
        };
    }

    pub fn init(device: *Device) MetalError!DFlash2KernelLib {
        return initFromData(device, qwen38_dflash2_metallib_bytes);
    }

    pub fn initFromData(device: *Device, metallib_bytes: []const u8) MetalError!DFlash2KernelLib {
        var library = try device.loadLibraryFromData(metallib_bytes);
        errdefer library.deinit();

        var dyn_conv2_f32 = try library.createPipeline("dflash2_dyn_conv2_f32");
        errdefer dyn_conv2_f32.deinit();

        var dyn_conv2_pre_f16 = try library.createPipeline("dflash2_dyn_conv2_pre_f16");
        errdefer dyn_conv2_pre_f16.deinit();

        var dyn_conv2_post_rmsnorm_dual = try library.createPipeline("dflash2_dyn_conv2_post_rmsnorm_dual");
        errdefer dyn_conv2_post_rmsnorm_dual.deinit();

        var rmsnorm_dual = try library.createPipeline("dflash2_rmsnorm_dual");
        errdefer rmsnorm_dual.deinit();

        var qk_rmsnorm_rope_f32 = try library.createPipeline("dflash2_qk_rmsnorm_rope_f32");
        errdefer qk_rmsnorm_rope_f32.deinit();

        var ingest_knorm_rope_append_f16 = try library.createPipeline("dflash2_ingest_knorm_rope_append_f16");
        errdefer ingest_knorm_rope_append_f16.deinit();

        var kv_ring_op_f32 = try library.createPipeline("dflash2_kv_ring_op_f32");
        errdefer kv_ring_op_f32.deinit();

        var kv_ring_append_f32_to_f16 = try library.createPipeline("dflash2_kv_ring_append_f32_to_f16");
        errdefer kv_ring_append_f32_to_f16.deinit();

        var kv_ring_copy_f16 = try library.createPipeline("dflash2_kv_ring_copy_f16");
        errdefer kv_ring_copy_f16.deinit();

        var noncausal_swa_sdpa_f32 = try library.createPipeline("dflash2_noncausal_swa_sdpa_f32");
        errdefer noncausal_swa_sdpa_f32.deinit();

        var noncausal_swa_sdpa_f16kv = try library.createPipeline("dflash2_noncausal_swa_sdpa_f16kv");
        errdefer noncausal_swa_sdpa_f16kv.deinit();

        const hw_nax = device.info.supports_apple10 and device.info.supports_metal4;
        var noncausal_swa_sdpa_f16kv_nax_hd128: ?Pipeline = if (hw_nax)
            try createOptionalPipeline(&library, "dflash2_noncausal_swa_sdpa_f16kv_nax_hd128")
        else
            null;
        errdefer if (noncausal_swa_sdpa_f16kv_nax_hd128) |*p| p.deinit();

        var noncausal_swa_sdpa_f16kv_nax_hd128_f16out: ?Pipeline = if (hw_nax)
            try createOptionalPipeline(&library, "dflash2_noncausal_swa_sdpa_f16kv_nax_hd128_f16out")
        else
            null;
        errdefer if (noncausal_swa_sdpa_f16kv_nax_hd128_f16out) |*p| p.deinit();

        var noncausal_swa_sdpa_split_combine_f32 = try library.createPipeline("dflash2_noncausal_swa_sdpa_split_combine_f32");
        errdefer noncausal_swa_sdpa_split_combine_f32.deinit();

        var noncausal_swa_sdpa_split_combine_f16out = try library.createPipeline("dflash2_noncausal_swa_sdpa_split_combine_f16out");
        errdefer noncausal_swa_sdpa_split_combine_f16out.deinit();

        var topk_f32 = try library.createPipeline("dflash2_topk_f32");
        errdefer topk_f32.deinit();

        var topk_splitv_stage1_f32 = try library.createPipeline("dflash2_topk_splitv_stage1_f32");
        errdefer topk_splitv_stage1_f32.deinit();

        var topk_splitv_stage2_f32 = try library.createPipeline("dflash2_topk_splitv_stage2_f32");
        errdefer topk_splitv_stage2_f32.deinit();

        var concat_taps_f32 = try library.createPipeline("dflash2_concat_taps_f32");
        errdefer concat_taps_f32.deinit();

        var embed_lookup_a8g64 = try library.createPipeline("dflash2_embed_lookup_a8g64");
        errdefer embed_lookup_a8g64.deinit();

        var nax_f16_i8_16x32_f32: ?Pipeline = if (hw_nax)
            try createOptionalPipeline(&library, "dflash2_nax_f16_i8_16x32_f32")
        else
            null;
        errdefer if (nax_f16_i8_16x32_f32) |*p| p.deinit();

        var nax_f16_i8_qkv_16x32_f32: ?Pipeline = if (hw_nax)
            try createOptionalPipeline(&library, "dflash2_nax_f16_i8_qkv_16x32_f32")
        else
            null;
        errdefer if (nax_f16_i8_qkv_16x32_f32) |*p| p.deinit();

        var nax_f16_i8_swiglu_16x64_f16: ?Pipeline = if (hw_nax)
            try createOptionalPipeline(&library, "dflash2_nax_f16_i8_swiglu_16x64_f16")
        else
            null;
        errdefer if (nax_f16_i8_swiglu_16x64_f16) |*p| p.deinit();

        return .{
            .library = library,
            .dyn_conv2_f32 = dyn_conv2_f32,
            .dyn_conv2_pre_f16 = dyn_conv2_pre_f16,
            .dyn_conv2_post_rmsnorm_dual = dyn_conv2_post_rmsnorm_dual,
            .rmsnorm_dual = rmsnorm_dual,
            .qk_rmsnorm_rope_f32 = qk_rmsnorm_rope_f32,
            .ingest_knorm_rope_append_f16 = ingest_knorm_rope_append_f16,
            .kv_ring_op_f32 = kv_ring_op_f32,
            .kv_ring_append_f32_to_f16 = kv_ring_append_f32_to_f16,
            .kv_ring_copy_f16 = kv_ring_copy_f16,
            .noncausal_swa_sdpa_f32 = noncausal_swa_sdpa_f32,
            .noncausal_swa_sdpa_f16kv = noncausal_swa_sdpa_f16kv,
            .noncausal_swa_sdpa_f16kv_nax_hd128 = noncausal_swa_sdpa_f16kv_nax_hd128,
            .noncausal_swa_sdpa_f16kv_nax_hd128_f16out = noncausal_swa_sdpa_f16kv_nax_hd128_f16out,
            .noncausal_swa_sdpa_split_combine_f32 = noncausal_swa_sdpa_split_combine_f32,
            .noncausal_swa_sdpa_split_combine_f16out = noncausal_swa_sdpa_split_combine_f16out,
            .topk_f32 = topk_f32,
            .topk_splitv_stage1_f32 = topk_splitv_stage1_f32,
            .topk_splitv_stage2_f32 = topk_splitv_stage2_f32,
            .concat_taps_f32 = concat_taps_f32,
            .embed_lookup_a8g64 = embed_lookup_a8g64,
            .nax_f16_i8_16x32_f32 = nax_f16_i8_16x32_f32,
            .nax_f16_i8_qkv_16x32_f32 = nax_f16_i8_qkv_16x32_f32,
            .nax_f16_i8_swiglu_16x64_f16 = nax_f16_i8_swiglu_16x64_f16,
            .device_supports_nax = hw_nax,
        };
    }

    pub fn deinit(self: *DFlash2KernelLib) void {
        if (self.nax_f16_i8_swiglu_16x64_f16) |*p| p.deinit();
        if (self.nax_f16_i8_qkv_16x32_f32) |*p| p.deinit();
        if (self.nax_f16_i8_16x32_f32) |*p| p.deinit();
        self.embed_lookup_a8g64.deinit();
        self.concat_taps_f32.deinit();
        self.topk_splitv_stage2_f32.deinit();
        self.topk_splitv_stage1_f32.deinit();
        self.topk_f32.deinit();
        self.noncausal_swa_sdpa_split_combine_f16out.deinit();
        self.noncausal_swa_sdpa_split_combine_f32.deinit();
        if (self.noncausal_swa_sdpa_f16kv_nax_hd128_f16out) |*p| p.deinit();
        if (self.noncausal_swa_sdpa_f16kv_nax_hd128) |*p| p.deinit();
        self.noncausal_swa_sdpa_f16kv.deinit();
        self.noncausal_swa_sdpa_f32.deinit();
        self.kv_ring_copy_f16.deinit();
        self.kv_ring_append_f32_to_f16.deinit();
        self.kv_ring_op_f32.deinit();
        self.ingest_knorm_rope_append_f16.deinit();
        self.qk_rmsnorm_rope_f32.deinit();
        self.rmsnorm_dual.deinit();
        self.dyn_conv2_post_rmsnorm_dual.deinit();
        self.dyn_conv2_pre_f16.deinit();
        self.dyn_conv2_f32.deinit();
        self.library.deinit();
    }

    pub fn hasNaxSdpa(self: *const DFlash2KernelLib) bool {
        return self.device_supports_nax and self.noncausal_swa_sdpa_f16kv_nax_hd128 != null;
    }

    pub fn hasNaxSdpaF16Out(self: *const DFlash2KernelLib) bool {
        return self.device_supports_nax and self.noncausal_swa_sdpa_f16kv_nax_hd128_f16out != null;
    }

    pub fn hasNaxM16(self: *const DFlash2KernelLib) bool {
        return self.device_supports_nax and
            self.nax_f16_i8_16x32_f32 != null and
            self.nax_f16_i8_qkv_16x32_f32 != null and
            self.nax_f16_i8_swiglu_16x64_f16 != null;
    }

    pub fn encodeDynConv2(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        base_kernel: BufferSlice,
        delta: BufferSlice,
        residual: ?BufferSlice,
        out: BufferSlice,
        seq_len: usize,
        hidden_size: usize,
        group_size: usize,
        stage: u32,
    ) MetalError!void {
        if (seq_len == 0 or hidden_size == 0) return;
        const params = DFlash2DynConv2Params{
            .seq_len = try checkedU32(seq_len),
            .hidden_size = try checkedU32(hidden_size),
            .group_size = try checkedU32(group_size),
            .num_groups = try checkedU32(hidden_size / group_size),
            .stage = stage,
            .add_residual = if (residual != null) 1 else 0,
        };
        const res_bind = residual orelse x;
        const tg_x: u64 = @min(@as(u64, @intCast(hidden_size)), @as(u64, 256));
        try enc.dispatchThreads(
            &self.dyn_conv2_f32,
            .{ @intCast(hidden_size), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ x.binding(0), base_kernel.binding(1), delta.binding(2), res_bind.binding(3), out.binding(4) },
            &.{BytesBinding.fromValue(DFlash2DynConv2Params, &params, 5)},
        );
    }

    pub fn encodeDynConv2PreF16(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        base_kernel: BufferSlice,
        delta: BufferSlice,
        out_f16: BufferSlice,
        seq_len: usize,
        hidden_size: usize,
        group_size: usize,
    ) MetalError!void {
        if (seq_len == 0 or hidden_size == 0) return;
        const params = DFlash2DynConv2Params{
            .seq_len = try checkedU32(seq_len),
            .hidden_size = try checkedU32(hidden_size),
            .group_size = try checkedU32(group_size),
            .num_groups = try checkedU32(hidden_size / group_size),
            .stage = 0,
            .add_residual = 0,
        };
        const tg_x: u64 = @min(@as(u64, @intCast(hidden_size)), @as(u64, 256));
        try enc.dispatchThreads(
            &self.dyn_conv2_pre_f16,
            .{ @intCast(hidden_size), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ x.binding(0), base_kernel.binding(1), delta.binding(2), out_f16.binding(3) },
            &.{BytesBinding.fromValue(DFlash2DynConv2Params, &params, 4)},
        );
    }

    pub fn encodeDynConv2PostRmsNormDual(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        sub_out: BufferSlice,
        base_kernel: BufferSlice,
        delta: BufferSlice,
        x_buf: BufferSlice,
        norm_w: BufferSlice,
        normed_out: BufferSlice,
        out_f16: ?BufferSlice,
        seq_len: usize,
        hidden_size: usize,
        group_size: usize,
        eps: f32,
        f16_row_offset: usize,
        f16_row_count: usize,
    ) MetalError!void {
        if (seq_len == 0 or hidden_size == 0) return;
        const params = DFlash2PostConvNormParams{
            .seq_len = try checkedU32(seq_len),
            .hidden_size = try checkedU32(hidden_size),
            .group_size = try checkedU32(group_size),
            .num_groups = try checkedU32(hidden_size / group_size),
            .eps = eps,
            .write_f16 = if (out_f16 != null and f16_row_count > 0) 1 else 0,
            .f16_row_offset = try checkedU32(f16_row_offset),
            .f16_row_count = try checkedU32(f16_row_count),
        };
        const f16_bind = out_f16 orelse normed_out;
        try enc.dispatchThreadgroups(
            &self.dyn_conv2_post_rmsnorm_dual,
            .{ @intCast(seq_len), 1, 1 },
            .{ 256, 1, 1 },
            &.{
                sub_out.binding(0),
                base_kernel.binding(1),
                delta.binding(2),
                x_buf.binding(3),
                norm_w.binding(4),
                normed_out.binding(5),
                f16_bind.binding(6),
            },
            &.{BytesBinding.fromValue(DFlash2PostConvNormParams, &params, 7)},
        );
    }

    pub fn encodeRmsNormDual(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        x_buf: BufferSlice,
        norm_w: BufferSlice,
        normed_out: BufferSlice,
        out_f16: ?BufferSlice,
        seq_len: usize,
        hidden_size: usize,
        eps: f32,
    ) MetalError!void {
        if (seq_len == 0 or hidden_size == 0) return;
        const params = DFlash2RmsNormDualParams{
            .seq_len = try checkedU32(seq_len),
            .hidden_size = try checkedU32(hidden_size),
            .eps = eps,
            .write_f16 = if (out_f16 != null) 1 else 0,
        };
        const f16_bind = out_f16 orelse normed_out;
        try enc.dispatchThreadgroups(
            &self.rmsnorm_dual,
            .{ @intCast(seq_len), 1, 1 },
            .{ 256, 1, 1 },
            &.{
                x_buf.binding(0),
                norm_w.binding(1),
                normed_out.binding(2),
                f16_bind.binding(3),
            },
            &.{BytesBinding.fromValue(DFlash2RmsNormDualParams, &params, 4)},
        );
    }

    pub fn encodeQkRmsNormRope(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k: BufferSlice,
        q_norm: BufferSlice,
        k_norm: BufferSlice,
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        eps: f32,
        rope_theta: f32,
    ) MetalError!void {
        if (seq_len == 0) return;
        const params = DFlash2QkNormRopeParams{
            .seq_len = try checkedU32(seq_len),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .pos_offset = try checkedU32(pos_offset),
            .eps = eps,
            .rope_theta = rope_theta,
        };
        try enc.dispatchThreadgroups(
            &self.qk_rmsnorm_rope_f32,
            .{ @intCast(n_heads + n_kv_heads), @intCast(seq_len), 1 },
            .{ 128, 1, 1 },
            &.{ q.binding(0), k.binding(1), q_norm.binding(2), k_norm.binding(3) },
            &.{BytesBinding.fromValue(DFlash2QkNormRopeParams, &params, 4)},
        );
    }

    pub fn encodeIngestKnormRopeAppendF16(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        k_aux: BufferSlice,
        v_aux: BufferSlice,
        k_norm: BufferSlice,
        k_ring: BufferSlice,
        v_ring: BufferSlice,
        count: usize,
        n_kv_heads: usize,
        head_dim: usize,
        start_pos: usize,
        ring_cap: usize,
        eps: f32,
        rope_theta: f32,
    ) MetalError!void {
        if (count == 0) return;
        const params = DFlash2IngestKvAppendParams{
            .count = try checkedU32(count),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .start_pos = try checkedU32(start_pos),
            .ring_cap = try checkedU32(ring_cap),
            .eps = eps,
            .rope_theta = rope_theta,
        };
        try enc.dispatchThreadgroups(
            &self.ingest_knorm_rope_append_f16,
            .{ @intCast(n_kv_heads), @intCast(count), 1 },
            .{ 128, 1, 1 },
            &.{ k_aux.binding(0), v_aux.binding(1), k_norm.binding(2), k_ring.binding(3), v_ring.binding(4) },
            &.{BytesBinding.fromValue(DFlash2IngestKvAppendParams, &params, 5)},
        );
    }

    pub fn encodeNaxM16(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        x_f16: BufferSlice,
        w_i8: BufferSlice,
        scales: BufferSlice,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0 or k == 0) return;
        const pipe = &(self.nax_f16_i8_16x32_f32 orelse return error.Metal4Unavailable);
        const params = DFlash2NaxM16Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
        };
        const n_tiles = (n + 31) / 32;
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(n_tiles), 1, 1 },
            .{ 256, 1, 1 },
            &.{ x_f16.binding(0), w_i8.binding(1), scales.binding(2), out.binding(3) },
            &.{BytesBinding.fromValue(DFlash2NaxM16Params, &params, 4)},
        );
    }

    pub fn encodeNaxQkvM16(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        x_f16: BufferSlice,
        w_q: BufferSlice,
        s_q: BufferSlice,
        w_k: BufferSlice,
        s_k: BufferSlice,
        w_v: BufferSlice,
        s_v: BufferSlice,
        out_q: BufferSlice,
        out_k: BufferSlice,
        out_v: BufferSlice,
        m: usize,
        n_q: usize,
        n_kv: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or k == 0) return;
        const pipe = &(self.nax_f16_i8_qkv_16x32_f32 orelse return error.Metal4Unavailable);
        const params = DFlash2NaxQkvM16Params{
            .m = try checkedU32(m),
            .n_q = try checkedU32(n_q),
            .n_kv = try checkedU32(n_kv),
            .k = try checkedU32(k),
        };
        const total_tiles = (n_q / 32) + 2 * (n_kv / 32);
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(total_tiles), 1, 1 },
            .{ 256, 1, 1 },
            &.{
                x_f16.binding(0),
                w_q.binding(1),
                s_q.binding(2),
                w_k.binding(3),
                s_k.binding(4),
                w_v.binding(5),
                s_v.binding(6),
                out_q.binding(7),
                out_k.binding(8),
                out_v.binding(9),
            },
            &.{BytesBinding.fromValue(DFlash2NaxQkvM16Params, &params, 10)},
        );
    }

    pub fn encodeNaxSwigluM16F16(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        x_f16: BufferSlice,
        w_gate: BufferSlice,
        s_gate: BufferSlice,
        w_up: BufferSlice,
        s_up: BufferSlice,
        out_f16: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0 or k == 0) return;
        const pipe = &(self.nax_f16_i8_swiglu_16x64_f16 orelse return error.Metal4Unavailable);
        const params = DFlash2NaxM16Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
        };
        const n_tiles = (n + 63) / 64;
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(n_tiles), 1, 1 },
            .{ 128, 1, 1 },
            &.{ x_f16.binding(0), w_gate.binding(1), s_gate.binding(2), w_up.binding(3), s_up.binding(4), out_f16.binding(5) },
            &.{BytesBinding.fromValue(DFlash2NaxM16Params, &params, 6)},
        );
    }

    pub fn encodeKvRingOpF32(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        k_ring: BufferSlice,
        v_ring: BufferSlice,
        k_aux: BufferSlice,
        v_aux: BufferSlice,
        count: usize,
        n_kv_heads: usize,
        head_dim: usize,
        start_pos: usize,
        ring_cap: usize,
        mode: u32,
    ) MetalError!void {
        if (count == 0) return;
        const kv_dim = n_kv_heads * head_dim;
        const params = DFlash2KvRingParams{
            .count = try checkedU32(count),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .start_pos = try checkedU32(start_pos),
            .ring_cap = try checkedU32(ring_cap),
            .mode = mode,
        };
        const tg_x: u64 = @min(@as(u64, @intCast(kv_dim)), @as(u64, 256));
        try enc.dispatchThreads(
            &self.kv_ring_op_f32,
            .{ @intCast(kv_dim), @intCast(count), 1 },
            .{ tg_x, 1, 1 },
            &.{ k_ring.binding(0), v_ring.binding(1), k_aux.binding(2), v_aux.binding(3) },
            &.{BytesBinding.fromValue(DFlash2KvRingParams, &params, 4)},
        );
    }

    pub fn encodeKvRingOp(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        k_ring: BufferSlice,
        v_ring: BufferSlice,
        k_aux: BufferSlice,
        v_aux: BufferSlice,
        count: usize,
        n_kv_heads: usize,
        head_dim: usize,
        start_pos: usize,
        ring_cap: usize,
        mode: u32,
    ) MetalError!void {
        if (count == 0) return;
        const kv_dim = n_kv_heads * head_dim;
        const params = DFlash2KvRingParams{
            .count = try checkedU32(count),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .start_pos = try checkedU32(start_pos),
            .ring_cap = try checkedU32(ring_cap),
            .mode = mode,
        };
        const pipe = if (mode == 0) &self.kv_ring_append_f32_to_f16 else &self.kv_ring_copy_f16;
        const tg_x: u64 = @min(@as(u64, @intCast(kv_dim)), @as(u64, 256));
        try enc.dispatchThreads(
            pipe,
            .{ @intCast(kv_dim), @intCast(count), 1 },
            .{ tg_x, 1, 1 },
            &.{ k_ring.binding(0), v_ring.binding(1), k_aux.binding(2), v_aux.binding(3) },
            &.{BytesBinding.fromValue(DFlash2KvRingParams, &params, 4)},
        );
    }

    pub fn encodeNonCausalSwaSdpaF32(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_ring: BufferSlice,
        v_ring: BufferSlice,
        k_noise: BufferSlice,
        v_noise: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        ctx_len: usize,
        ring_cap: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        const params = DFlash2NonCausalSwaParams{
            .q_len = try checkedU32(q_len),
            .ctx_len = try checkedU32(ctx_len),
            .ring_cap = try checkedU32(ring_cap),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
            .num_splits = 1,
        };
        try enc.dispatchThreadgroups(
            &self.noncausal_swa_sdpa_f32,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ 128, 1, 1 },
            &.{ q.binding(0), k_ring.binding(1), v_ring.binding(2), k_noise.binding(3), v_noise.binding(4), out.binding(5) },
            &.{BytesBinding.fromValue(DFlash2NonCausalSwaParams, &params, 6)},
        );
    }

    pub fn encodeNonCausalSwaSdpa(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_ring: BufferSlice,
        v_ring: BufferSlice,
        k_noise: BufferSlice,
        v_noise: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        ctx_len: usize,
        ring_cap: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        const params = DFlash2NonCausalSwaParams{
            .q_len = try checkedU32(q_len),
            .ctx_len = try checkedU32(ctx_len),
            .ring_cap = try checkedU32(ring_cap),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
            .num_splits = 1,
        };
        try enc.dispatchThreadgroups(
            &self.noncausal_swa_sdpa_f16kv,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ 128, 1, 1 },
            &.{ q.binding(0), k_ring.binding(1), v_ring.binding(2), k_noise.binding(3), v_noise.binding(4), out.binding(5) },
            &.{BytesBinding.fromValue(DFlash2NonCausalSwaParams, &params, 6)},
        );
    }

    /// Dispatches Apple10+ NAX query/GQA-tiled Split-KV non-causal SWA SDPA for `head_dim == 128`.
    /// When `num_splits > 1`, `partial_o` and `partial_ml` must be provided and a split-combine
    /// pass is automatically encoded right after a memory barrier.
    pub fn encodeNonCausalSwaSdpaNaxHd128(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_ring: BufferSlice,
        v_ring: BufferSlice,
        k_noise: BufferSlice,
        v_noise: BufferSlice,
        out: BufferSlice,
        partial_o: ?BufferSlice,
        partial_ml: ?BufferSlice,
        q_len: usize,
        ctx_len: usize,
        ring_cap: usize,
        n_heads: usize,
        n_kv_heads: usize,
        requested_splits: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        const pipe = &(self.noncausal_swa_sdpa_f16kv_nax_hd128 orelse return error.Metal4Unavailable);

        const win_len: usize = if (ring_cap > 0) @min(ctx_len, ring_cap) else 0;
        const total_kv: usize = win_len + q_len;
        const num_tiles: usize = (total_kv + 31) / 32;
        const can_split = (partial_o != null and partial_ml != null);
        const eff_splits: usize = if (can_split)
            @max(@as(usize, 1), @min(@min(requested_splits, MAX_DFLASH2_SWA_SPLITS), num_tiles))
        else
            1;

        const gqa = n_heads / n_kv_heads;
        const total_m = q_len * gqa;
        const q_tiles = (total_m + 31) / 32;

        const params = DFlash2NonCausalSwaParams{
            .q_len = try checkedU32(q_len),
            .ctx_len = try checkedU32(ctx_len),
            .ring_cap = try checkedU32(ring_cap),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = 128,
            .scale = 1.0 / @sqrt(@as(f32, 128.0)),
            .num_splits = try checkedU32(eff_splits),
        };
        const po_bind = partial_o orelse out;
        const pml_bind = partial_ml orelse out;

        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(n_kv_heads), @intCast(q_tiles), @intCast(eff_splits) },
            .{ 128, 1, 1 },
            &.{
                q.binding(0),
                k_ring.binding(1),
                v_ring.binding(2),
                k_noise.binding(3),
                v_noise.binding(4),
                out.binding(5),
                po_bind.binding(6),
                pml_bind.binding(7),
            },
            &.{BytesBinding.fromValue(DFlash2NonCausalSwaParams, &params, 8)},
        );

        if (eff_splits > 1) {
            enc.memoryBarrier();
            const combine_params = DFlash2SwaSplitCombineParams{
                .q_len = try checkedU32(q_len),
                .n_heads = try checkedU32(n_heads),
                .head_dim = 128,
                .num_splits = try checkedU32(eff_splits),
            };
            try enc.dispatchThreadgroups(
                &self.noncausal_swa_sdpa_split_combine_f32,
                .{ @intCast(n_heads), @intCast(q_len), 1 },
                .{ 128, 1, 1 },
                &.{ po_bind.binding(0), pml_bind.binding(1), out.binding(2) },
                &.{BytesBinding.fromValue(DFlash2SwaSplitCombineParams, &combine_params, 3)},
            );
        }
    }

    pub fn encodeNonCausalSwaSdpaNaxHd128F16Out(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_ring: BufferSlice,
        v_ring: BufferSlice,
        k_noise: BufferSlice,
        v_noise: BufferSlice,
        out_f16: BufferSlice,
        partial_o: ?BufferSlice,
        partial_ml: ?BufferSlice,
        q_len: usize,
        ctx_len: usize,
        ring_cap: usize,
        n_heads: usize,
        n_kv_heads: usize,
        requested_splits: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        const pipe = &(self.noncausal_swa_sdpa_f16kv_nax_hd128_f16out orelse return error.Metal4Unavailable);

        const win_len: usize = if (ring_cap > 0) @min(ctx_len, ring_cap) else 0;
        const total_kv: usize = win_len + q_len;
        const num_tiles: usize = (total_kv + 31) / 32;
        const can_split = (partial_o != null and partial_ml != null);
        const eff_splits: usize = if (can_split)
            @max(@as(usize, 1), @min(@min(requested_splits, MAX_DFLASH2_SWA_SPLITS), num_tiles))
        else
            1;

        const gqa = n_heads / n_kv_heads;
        const total_m = q_len * gqa;
        const q_tiles = (total_m + 31) / 32;

        const params = DFlash2NonCausalSwaParams{
            .q_len = try checkedU32(q_len),
            .ctx_len = try checkedU32(ctx_len),
            .ring_cap = try checkedU32(ring_cap),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = 128,
            .scale = 1.0 / @sqrt(@as(f32, 128.0)),
            .num_splits = try checkedU32(eff_splits),
        };
        const po_bind = partial_o orelse out_f16;
        const pml_bind = partial_ml orelse out_f16;

        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(n_kv_heads), @intCast(q_tiles), @intCast(eff_splits) },
            .{ 128, 1, 1 },
            &.{
                q.binding(0),
                k_ring.binding(1),
                v_ring.binding(2),
                k_noise.binding(3),
                v_noise.binding(4),
                out_f16.binding(5),
                po_bind.binding(6),
                pml_bind.binding(7),
            },
            &.{BytesBinding.fromValue(DFlash2NonCausalSwaParams, &params, 8)},
        );

        if (eff_splits > 1) {
            enc.memoryBarrier();
            const combine_params = DFlash2SwaSplitCombineParams{
                .q_len = try checkedU32(q_len),
                .n_heads = try checkedU32(n_heads),
                .head_dim = 128,
                .num_splits = try checkedU32(eff_splits),
            };
            try enc.dispatchThreadgroups(
                &self.noncausal_swa_sdpa_split_combine_f16out,
                .{ @intCast(n_heads), @intCast(q_len), 1 },
                .{ 128, 1, 1 },
                &.{ po_bind.binding(0), pml_bind.binding(1), out_f16.binding(2) },
                &.{BytesBinding.fromValue(DFlash2SwaSplitCombineParams, &combine_params, 3)},
            );
        }
    }

    pub fn encodeTopK(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        logits: BufferSlice,
        out_ids: BufferSlice,
        out_vals: BufferSlice,
        rows: usize,
        vocab_size: usize,
        top_k: usize,
    ) MetalError!void {
        return self.encodeTopKWithTail(enc, logits, out_ids, out_vals, rows, vocab_size, top_k, 0, 0);
    }

    pub fn encodeTopKWithTail(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        logits: BufferSlice,
        out_ids: BufferSlice,
        out_vals: BufferSlice,
        rows: usize,
        vocab_size: usize,
        top_k: usize,
        tail_len: usize,
        tail_vocab_base: usize,
    ) MetalError!void {
        if (rows == 0) return;
        const params = DFlash2TopKParams{
            .rows = try checkedU32(rows),
            .vocab_size = try checkedU32(vocab_size),
            .top_k = try checkedU32(top_k),
            .num_splits = 1,
            .tail_len = try checkedU32(tail_len),
            .tail_vocab_base = try checkedU32(tail_vocab_base),
        };
        try enc.dispatchThreadgroups(
            &self.topk_f32,
            .{ @intCast(rows), 1, 1 },
            .{ 256, 1, 1 },
            &.{ logits.binding(0), out_ids.binding(1), out_vals.binding(2) },
            &.{BytesBinding.fromValue(DFlash2TopKParams, &params, 3)},
        );
    }

    pub fn encodeTopKSplitV(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        logits: BufferSlice,
        part_ids: BufferSlice,
        part_vals: BufferSlice,
        out_ids: BufferSlice,
        out_vals: BufferSlice,
        rows: usize,
        vocab_size: usize,
        top_k: usize,
    ) MetalError!void {
        return self.encodeTopKSplitVWithTail(enc, logits, part_ids, part_vals, out_ids, out_vals, rows, vocab_size, top_k, 0, 0);
    }

    pub fn encodeTopKSplitVWithTail(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        logits: BufferSlice,
        part_ids: BufferSlice,
        part_vals: BufferSlice,
        out_ids: BufferSlice,
        out_vals: BufferSlice,
        rows: usize,
        vocab_size: usize,
        top_k: usize,
        tail_len: usize,
        tail_vocab_base: usize,
    ) MetalError!void {
        if (rows == 0) return;
        const num_splits: usize = if (top_k <= 16) MAX_DFLASH2_TOPK_SPLITS else 8;
        const params = DFlash2TopKParams{
            .rows = try checkedU32(rows),
            .vocab_size = try checkedU32(vocab_size),
            .top_k = try checkedU32(top_k),
            .num_splits = @intCast(num_splits),
            .tail_len = try checkedU32(tail_len),
            .tail_vocab_base = try checkedU32(tail_vocab_base),
        };
        try enc.dispatchThreadgroups(
            &self.topk_splitv_stage1_f32,
            .{ @intCast(num_splits), @intCast(rows), 1 },
            .{ 256, 1, 1 },
            &.{ logits.binding(0), part_ids.binding(1), part_vals.binding(2) },
            &.{BytesBinding.fromValue(DFlash2TopKParams, &params, 3)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.topk_splitv_stage2_f32,
            .{ @intCast(rows), 1, 1 },
            .{ 256, 1, 1 },
            &.{ part_ids.binding(0), part_vals.binding(1), out_ids.binding(2), out_vals.binding(3) },
            &.{BytesBinding.fromValue(DFlash2TopKParams, &params, 4)},
        );
    }

    pub fn encodeConcatTaps(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        taps: BufferSlice,
        out: BufferSlice,
        count: usize,
        num_taps: usize,
        hidden_size: usize,
    ) MetalError!void {
        if (count == 0) return;
        const total_d = num_taps * hidden_size;
        const params = DFlash2ConcatTapsParams{
            .count = try checkedU32(count),
            .num_taps = try checkedU32(num_taps),
            .hidden_size = try checkedU32(hidden_size),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(total_d)), @as(u64, 256));
        try enc.dispatchThreads(
            &self.concat_taps_f32,
            .{ @intCast(total_d), @intCast(count), 1 },
            .{ tg_x, 1, 1 },
            &.{ taps.binding(0), out.binding(1) },
            &.{BytesBinding.fromValue(DFlash2ConcatTapsParams, &params, 2)},
        );
    }

    pub fn encodeEmbedLookupA8G64(
        self: *const DFlash2KernelLib,
        enc: *ComputeEncoder,
        tokens: BufferSlice,
        w: BufferSlice,
        scales: BufferSlice,
        biases: BufferSlice,
        out: BufferSlice,
        seq_len: usize,
        d: usize,
    ) MetalError!void {
        if (seq_len == 0 or d == 0) return;
        const params = DFlash2EmbedA8G64Params{
            .seq_len = try checkedU32(seq_len),
            .d = try checkedU32(d),
            .groups = try checkedU32(d / 64),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(d)), @as(u64, 256));
        try enc.dispatchThreads(
            &self.embed_lookup_a8g64,
            .{ @intCast(d), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ tokens.binding(0), w.binding(1), scales.binding(2), biases.binding(3), out.binding(4) },
            &.{BytesBinding.fromValue(DFlash2EmbedA8G64Params, &params, 5)},
        );
    }
};

// ============================================================================
// 3. Host Weights (FP32) & Compact Host Codebook Table (`f32` or `i8`)
// ============================================================================

pub const DFlash2LayerHostWeights = struct {
    input_layernorm: []f32,
    post_attention_layernorm: []f32,
    attn_conv_base: []f32, // [2, 2, D]
    attn_conv_proj: []f32, // [convProjOutDim, D]
    q_proj: []f32, // [qDim, D]
    k_proj: []f32, // [kvDim, D]
    v_proj: []f32, // [kvDim, D]
    o_proj: []f32, // [D, qDim]
    q_norm: []f32, // [head_dim]
    k_norm: []f32, // [head_dim]
    mlp_conv_base: []f32, // [2, 2, D]
    mlp_conv_proj: []f32, // [convProjOutDim, D]
    gate_proj: []f32, // [FF, D]
    up_proj: []f32, // [FF, D]
    down_proj: []f32, // [D, FF]

    pub fn deinit(self: *DFlash2LayerHostWeights, allocator: std.mem.Allocator) void {
        allocator.free(self.down_proj);
        allocator.free(self.up_proj);
        allocator.free(self.gate_proj);
        allocator.free(self.mlp_conv_proj);
        allocator.free(self.mlp_conv_base);
        allocator.free(self.k_norm);
        allocator.free(self.q_norm);
        allocator.free(self.o_proj);
        allocator.free(self.v_proj);
        allocator.free(self.k_proj);
        allocator.free(self.q_proj);
        allocator.free(self.attn_conv_proj);
        allocator.free(self.attn_conv_base);
        allocator.free(self.post_attention_layernorm);
        allocator.free(self.input_layernorm);
    }
};

pub const DFlash2HostWeights = struct {
    allocator: std.mem.Allocator,
    config: DFlash2Config,
    fc: []f32, // [D, fcInDim]
    hidden_norm: []f32, // [D]
    norm: []f32, // [D]
    selector_hidden_proj: []f32, // [selector_rank, D]
    predecessor_codebook: []f32, // [vocab_size, selector_rank]
    successor_codebook: []f32, // [vocab_size, selector_rank]
    layers: []DFlash2LayerHostWeights,

    pub fn initSynthetic(
        allocator: std.mem.Allocator,
        cfg: DFlash2Config,
        seed: u64,
    ) DFlash2Error!DFlash2HostWeights {
        try cfg.validate();
        var rng = SplitMix64.init(seed);

        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();
        const hd = cfg.head_dim;
        const r = cfg.selector_rank;
        const cproj = cfg.convProjOutDim();

        const fc = try allocRandF32(allocator, d * cfg.fcInDim(), &rng, 0.08);
        errdefer allocator.free(fc);
        const hidden_norm = try allocNormF32(allocator, d, &rng, 0.9, 0.2);
        errdefer allocator.free(hidden_norm);
        const norm = try allocNormF32(allocator, d, &rng, 1.1, 0.2);
        errdefer allocator.free(norm);
        const selector_hidden_proj = try allocRandF32(allocator, r * d, &rng, 0.12);
        errdefer allocator.free(selector_hidden_proj);
        const predecessor_codebook = try allocRandF32(allocator, cfg.vocab_size * r, &rng, 0.25);
        errdefer allocator.free(predecessor_codebook);
        const successor_codebook = try allocRandF32(allocator, cfg.vocab_size * r, &rng, 0.25);
        errdefer allocator.free(successor_codebook);

        const layers = try allocator.alloc(DFlash2LayerHostWeights, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (layers[0..built]) |*lw| lw.deinit(allocator);
            allocator.free(layers);
        }

        for (0..cfg.num_hidden_layers) |li| {
            const input_ln = try allocNormF32(allocator, d, &rng, 0.85, 0.15);
            errdefer allocator.free(input_ln);
            const post_ln = try allocNormF32(allocator, d, &rng, 0.85, 0.15);
            errdefer allocator.free(post_ln);
            const attn_cb = try allocConvBaseF32(allocator, d, &rng);
            errdefer allocator.free(attn_cb);
            const attn_cp = try allocRandF32(allocator, cproj * d, &rng, 0.08);
            errdefer allocator.free(attn_cp);
            const q_p = try allocRandF32(allocator, q_dim * d, &rng, 0.10);
            errdefer allocator.free(q_p);
            const k_p = try allocRandF32(allocator, kv_dim * d, &rng, 0.10);
            errdefer allocator.free(k_p);
            const v_p = try allocRandF32(allocator, kv_dim * d, &rng, 0.10);
            errdefer allocator.free(v_p);
            const o_p = try allocRandF32(allocator, d * q_dim, &rng, 0.10);
            errdefer allocator.free(o_p);
            const q_n = try allocNormF32(allocator, hd, &rng, 1.0, 0.2);
            errdefer allocator.free(q_n);
            const k_n = try allocNormF32(allocator, hd, &rng, 1.0, 0.2);
            errdefer allocator.free(k_n);
            const mlp_cb = try allocConvBaseF32(allocator, d, &rng);
            errdefer allocator.free(mlp_cb);
            const mlp_cp = try allocRandF32(allocator, cproj * d, &rng, 0.08);
            errdefer allocator.free(mlp_cp);
            const gate_p = try allocRandF32(allocator, ff * d, &rng, 0.09);
            errdefer allocator.free(gate_p);
            const up_p = try allocRandF32(allocator, ff * d, &rng, 0.09);
            errdefer allocator.free(up_p);
            const down_p = try allocRandF32(allocator, d * ff, &rng, 0.09);

            layers[li] = .{
                .input_layernorm = input_ln,
                .post_attention_layernorm = post_ln,
                .attn_conv_base = attn_cb,
                .attn_conv_proj = attn_cp,
                .q_proj = q_p,
                .k_proj = k_p,
                .v_proj = v_p,
                .o_proj = o_p,
                .q_norm = q_n,
                .k_norm = k_n,
                .mlp_conv_base = mlp_cb,
                .mlp_conv_proj = mlp_cp,
                .gate_proj = gate_p,
                .up_proj = up_p,
                .down_proj = down_p,
            };
            built += 1;
        }

        return .{
            .allocator = allocator,
            .config = cfg,
            .fc = fc,
            .hidden_norm = hidden_norm,
            .norm = norm,
            .selector_hidden_proj = selector_hidden_proj,
            .predecessor_codebook = predecessor_codebook,
            .successor_codebook = successor_codebook,
            .layers = layers,
        };
    }

    pub fn deinit(self: *DFlash2HostWeights) void {
        for (self.layers) |*lw| lw.deinit(self.allocator);
        self.allocator.free(self.layers);
        self.allocator.free(self.successor_codebook);
        self.allocator.free(self.predecessor_codebook);
        self.allocator.free(self.selector_hidden_proj);
        self.allocator.free(self.norm);
        self.allocator.free(self.hidden_norm);
        self.allocator.free(self.fc);
    }
};

fn allocRandF32(allocator: std.mem.Allocator, len: usize, rng: *SplitMix64, scale: f32) std.mem.Allocator.Error![]f32 {
    const out = try allocator.alloc(f32, len);
    for (out) |*v| {
        const u: f32 = @floatCast(rng.nextUnitF64() * 2.0 - 1.0);
        v.* = u * scale;
    }
    return out;
}

fn allocNormF32(allocator: std.mem.Allocator, len: usize, rng: *SplitMix64, center: f32, spread: f32) std.mem.Allocator.Error![]f32 {
    const out = try allocator.alloc(f32, len);
    for (out) |*v| {
        const u: f32 = @floatCast(rng.nextUnitF64() * 2.0 - 1.0);
        v.* = center + u * spread;
    }
    return out;
}

fn allocConvBaseF32(allocator: std.mem.Allocator, d: usize, rng: *SplitMix64) std.mem.Allocator.Error![]f32 {
    const out = try allocator.alloc(f32, 4 * d);
    // [stage 0 tap 0] ~ 1.0, [stage 0 tap 1] ~ 0.15, [stage 1 tap 0] ~ 1.0, [stage 1 tap 1] ~ 0.15
    for (0..2) |stage| {
        for (0..2) |tap| {
            const base = (stage * 2 + tap) * d;
            const center: f32 = if (tap == 0) 1.0 else 0.12;
            const spread: f32 = 0.12;
            for (0..d) |c| {
                const u: f32 = @floatCast(rng.nextUnitF64() * 2.0 - 1.0);
                out[base + c] = center + u * spread;
            }
        }
    }
    return out;
}

/// Host-accessible codebook (`[vocab_size, rank]`) in either exact FP32 or compact per-row INT8 (`~64 MB` at 248K x 256).
pub const CodebookTable = union(WeightPrecision) {
    f32: struct {
        data: []f32,
        rows: usize,
        cols: usize,
    },
    i8: struct {
        data: []i8,
        scales: []f32,
        rows: usize,
        cols: usize,
    },

    pub fn fromF32(
        allocator: std.mem.Allocator,
        src: []const f32,
        rows: usize,
        cols: usize,
        precision: WeightPrecision,
    ) DFlash2Error!CodebookTable {
        if (src.len != rows * cols) return error.InvalidShape;
        switch (precision) {
            .f32 => {
                const dup = try allocator.dupe(f32, src);
                return .{ .f32 = .{ .data = dup, .rows = rows, .cols = cols } };
            },
            .i8 => {
                const q = try core.quant.quantizeRowWiseI8(allocator, src, rows, cols);
                return .{ .i8 = .{ .data = q.data, .scales = q.scales, .rows = rows, .cols = cols } };
            },
        }
    }

    pub fn fromSafetensorsStreaming(
        allocator: std.mem.Allocator,
        st: *const StreamingSafetensors,
        name: []const u8,
        rows: usize,
        cols: usize,
        precision: WeightPrecision,
    ) DFlash2Error!CodebookTable {
        const loc = st.findTensor(name) orelse return error.TensorNotFound;
        if (loc.shape.len != 2 or loc.shape[0] != rows or loc.shape[1] != cols) {
            return error.TensorShapeMismatch;
        }
        switch (precision) {
            .f32 => {
                const buf = try allocator.alloc(f32, rows * cols);
                errdefer allocator.free(buf);
                try st.readTensorAsF32(name, buf);
                return .{ .f32 = .{ .data = buf, .rows = rows, .cols = cols } };
            },
            .i8 => {
                const q_data = try allocator.alloc(i8, rows * cols);
                errdefer allocator.free(q_data);
                const scales = try allocator.alloc(f32, rows);
                errdefer allocator.free(scales);

                const chunk_rows: usize = @min(rows, @as(usize, 8192));
                const tmp = try allocator.alloc(f32, chunk_rows * cols);
                defer allocator.free(tmp);

                var r0: usize = 0;
                while (r0 < rows) {
                    const take: usize = @min(chunk_rows, rows - r0);
                    try st.readTensorSliceAsF32(name, r0 * cols, tmp[0 .. take * cols]);
                    for (0..take) |ri| {
                        const row_src = tmp[ri * cols ..][0..cols];
                        const row_dst = q_data[(r0 + ri) * cols ..][0..cols];
                        var amax: f32 = 0.0;
                        for (row_src) |v| {
                            const av = @abs(v);
                            if (av > amax) amax = av;
                        }
                        const scale: f32 = amax / 127.0;
                        const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
                        scales[r0 + ri] = scale;
                        for (row_src, 0..) |v, ci| {
                            const scaled = std.math.clamp(v * inv, -127.0, 127.0);
                            row_dst[ci] = @intFromFloat(@round(scaled));
                        }
                    }
                    r0 += take;
                }
                return .{ .i8 = .{ .data = q_data, .scales = scales, .rows = rows, .cols = cols } };
            },
        }
    }

    pub fn fromQ38pStreaming(
        allocator: std.mem.Allocator,
        reader: *const q38p_io.Q38pReader,
        name: []const u8,
        rows: usize,
        cols: usize,
        precision: WeightPrecision,
    ) (DFlash2Error || q38p_io.Q38pError || Io.File.ReadPositionalError)!CodebookTable {
        const entry = reader.findTensor(name) orelse return error.MissingTensor;
        if (entry.dtype != .f16 and entry.dtype != .f32) return error.TensorDTypeMismatch;
        if (entry.ndim != 2 or entry.shape[0] != rows or entry.shape[1] != cols) {
            return error.TensorShapeMismatch;
        }
        switch (precision) {
            .f32 => {
                const buf = try allocator.alloc(f32, rows * cols);
                errdefer allocator.free(buf);
                try reader.readTensorAsF32(name, buf);
                return .{ .f32 = .{ .data = buf, .rows = rows, .cols = cols } };
            },
            .i8 => {
                const q_data = try allocator.alloc(i8, rows * cols);
                errdefer allocator.free(q_data);
                const scales = try allocator.alloc(f32, rows);
                errdefer allocator.free(scales);

                const chunk_rows: usize = @min(rows, @as(usize, 8192));
                const tmp = try allocator.alloc(f32, chunk_rows * cols);
                defer allocator.free(tmp);

                var r0: usize = 0;
                while (r0 < rows) {
                    const take: usize = @min(chunk_rows, rows - r0);
                    try reader.readTensorSliceAsF32(name, r0 * cols, tmp[0 .. take * cols]);
                    for (0..take) |ri| {
                        const row_src = tmp[ri * cols ..][0..cols];
                        const row_dst = q_data[(r0 + ri) * cols ..][0..cols];
                        var amax: f32 = 0.0;
                        for (row_src) |v| {
                            const av = @abs(v);
                            if (av > amax) amax = av;
                        }
                        const scale: f32 = amax / 127.0;
                        const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
                        scales[r0 + ri] = scale;
                        for (row_src, 0..) |v, ci| {
                            const scaled = std.math.clamp(v * inv, -127.0, 127.0);
                            row_dst[ci] = @intFromFloat(@round(scaled));
                        }
                    }
                    r0 += take;
                }
                return .{ .i8 = .{ .data = q_data, .scales = scales, .rows = rows, .cols = cols } };
            },
        }
    }

    pub fn deinit(self: *CodebookTable, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .f32 => |t| allocator.free(t.data),
            .i8 => |t| {
                allocator.free(t.scales);
                allocator.free(t.data);
            },
        }
    }

    pub fn byteLen(self: *const CodebookTable) usize {
        return switch (self.*) {
            .f32 => |t| t.data.len * @sizeOf(f32),
            .i8 => |t| t.data.len * @sizeOf(i8) + t.scales.len * @sizeOf(f32),
        };
    }

    pub fn rowCount(self: *const CodebookTable) usize {
        return switch (self.*) {
            .f32 => |t| t.rows,
            .i8 => |t| t.rows,
        };
    }

    pub fn colCount(self: *const CodebookTable) usize {
        return switch (self.*) {
            .f32 => |t| t.cols,
            .i8 => |t| t.cols,
        };
    }

    pub fn readRowF64(self: *const CodebookTable, row: usize, dst: []f64) void {
        switch (self.*) {
            .f32 => |t| {
                const src = t.data[row * t.cols ..][0..t.cols];
                for (src, 0..) |v, i| dst[i] = v;
            },
            .i8 => |t| {
                const src = t.data[row * t.cols ..][0..t.cols];
                const sc: f64 = t.scales[row];
                for (src, 0..) |v, i| dst[i] = @as(f64, @floatFromInt(v)) * sc;
            },
        }
    }

    pub fn dotRowF64(self: *const CodebookTable, row: usize, vec: []const f64) f64 {
        switch (self.*) {
            .f32 => |t| {
                const src = t.data[row * t.cols ..][0..t.cols];
                var acc: f64 = 0.0;
                for (src, 0..) |v, i| acc += @as(f64, v) * vec[i];
                return acc;
            },
            .i8 => |t| {
                const src = t.data[row * t.cols ..][0..t.cols];
                const sc: f64 = t.scales[row];
                var acc: f64 = 0.0;
                for (src, 0..) |v, i| acc += @as(f64, @floatFromInt(v)) * vec[i];
                return acc * sc;
            },
        }
    }
};

// ============================================================================
// 4. Device-Resident DFlash-2 Weights (`f32` parity OR `i8-nax16` ~1.92 GB)
// ============================================================================

pub const DFlash2LayerMetalWeights = struct {
    input_layernorm: Buffer,
    post_attention_layernorm: Buffer,
    attn_conv_base: Buffer,
    attn_conv_proj: MetalLinearWeight,
    q_proj: MetalLinearWeight,
    k_proj: MetalLinearWeight,
    v_proj: MetalLinearWeight,
    o_proj: MetalLinearWeight,
    q_norm: Buffer,
    k_norm: Buffer,
    mlp_conv_base: Buffer,
    mlp_conv_proj: MetalLinearWeight,
    gate_proj: MetalLinearWeight,
    up_proj: MetalLinearWeight,
    down_proj: MetalLinearWeight,

    pub fn deinit(self: *DFlash2LayerMetalWeights) void {
        self.down_proj.deinit();
        self.up_proj.deinit();
        self.gate_proj.deinit();
        self.mlp_conv_proj.deinit();
        self.mlp_conv_base.deinit();
        self.k_norm.deinit();
        self.q_norm.deinit();
        self.o_proj.deinit();
        self.v_proj.deinit();
        self.k_proj.deinit();
        self.q_proj.deinit();
        self.attn_conv_proj.deinit();
        self.attn_conv_base.deinit();
        self.post_attention_layernorm.deinit();
        self.input_layernorm.deinit();
    }

    pub fn gpuByteLen(self: *const DFlash2LayerMetalWeights) usize {
        return @as(usize, @intCast(self.input_layernorm.logical_bytes)) +
            @as(usize, @intCast(self.post_attention_layernorm.logical_bytes)) +
            @as(usize, @intCast(self.attn_conv_base.logical_bytes)) +
            self.attn_conv_proj.byteLen() +
            self.q_proj.byteLen() +
            self.k_proj.byteLen() +
            self.v_proj.byteLen() +
            self.o_proj.byteLen() +
            @as(usize, @intCast(self.q_norm.logical_bytes)) +
            @as(usize, @intCast(self.k_norm.logical_bytes)) +
            @as(usize, @intCast(self.mlp_conv_base.logical_bytes)) +
            self.mlp_conv_proj.byteLen() +
            self.gate_proj.byteLen() +
            self.up_proj.byteLen() +
            self.down_proj.byteLen();
    }
};

pub const DFlash2MetalWeights = struct {
    allocator: std.mem.Allocator,
    config: DFlash2Config,
    precision: WeightPrecision,
    fc: MetalLinearWeight,
    hidden_norm: Buffer,
    norm: Buffer,
    selector_hidden_proj: MetalLinearWeight,
    predecessor_codebook: CodebookTable,
    successor_codebook: CodebookTable,
    layers: []DFlash2LayerMetalWeights,
    loaded_tensor_count: usize = 0,
    total_params: usize = 0,

    pub fn deinit(self: *DFlash2MetalWeights) void {
        for (self.layers) |*lw| lw.deinit();
        self.allocator.free(self.layers);
        self.successor_codebook.deinit(self.allocator);
        self.predecessor_codebook.deinit(self.allocator);
        self.selector_hidden_proj.deinit();
        self.norm.deinit();
        self.hidden_norm.deinit();
        self.fc.deinit();
    }

    pub fn gpuByteLen(self: *const DFlash2MetalWeights) usize {
        var total: usize = self.fc.byteLen() +
            @as(usize, @intCast(self.hidden_norm.logical_bytes)) +
            @as(usize, @intCast(self.norm.logical_bytes)) +
            self.selector_hidden_proj.byteLen();
        for (self.layers) |*lw| total += lw.gpuByteLen();
        return total;
    }

    pub fn totalMemoryBytes(self: *const DFlash2MetalWeights) usize {
        return self.gpuByteLen() + self.predecessor_codebook.byteLen() + self.successor_codebook.byteLen();
    }

    pub fn uploadFromHost(
        allocator: std.mem.Allocator,
        device: *Device,
        host: *const DFlash2HostWeights,
        precision: WeightPrecision,
        mode: StorageMode,
    ) DFlash2Error!DFlash2MetalWeights {
        const cfg = host.config;
        try cfg.validate();

        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();
        const r = cfg.selector_rank;
        const cproj = cfg.convProjOutDim();

        var fc = try MetalLinearWeight.upload(allocator, device, host.fc, d, cfg.fcInDim(), precision, mode);
        errdefer fc.deinit();
        var hidden_norm = try gdn_metal.uploadF32Buffer(device, host.hidden_norm, mode);
        errdefer hidden_norm.deinit();
        var norm = try gdn_metal.uploadF32Buffer(device, host.norm, mode);
        errdefer norm.deinit();
        var selector_hidden_proj = try MetalLinearWeight.upload(allocator, device, host.selector_hidden_proj, r, d, precision, mode);
        errdefer selector_hidden_proj.deinit();
        var pred_cb = try CodebookTable.fromF32(allocator, host.predecessor_codebook, cfg.vocab_size, r, precision);
        errdefer pred_cb.deinit(allocator);
        var succ_cb = try CodebookTable.fromF32(allocator, host.successor_codebook, cfg.vocab_size, r, precision);
        errdefer succ_cb.deinit(allocator);

        const layers = try allocator.alloc(DFlash2LayerMetalWeights, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (layers[0..built]) |*lw| lw.deinit();
            allocator.free(layers);
        }

        for (host.layers, 0..) |*src, li| {
            var input_ln = try gdn_metal.uploadF32Buffer(device, src.input_layernorm, mode);
            errdefer input_ln.deinit();
            var post_ln = try gdn_metal.uploadF32Buffer(device, src.post_attention_layernorm, mode);
            errdefer post_ln.deinit();
            var attn_cb = try gdn_metal.uploadF32Buffer(device, src.attn_conv_base, mode);
            errdefer attn_cb.deinit();
            var attn_cp = try MetalLinearWeight.upload(allocator, device, src.attn_conv_proj, cproj, d, precision, mode);
            errdefer attn_cp.deinit();
            var q_p = try MetalLinearWeight.upload(allocator, device, src.q_proj, q_dim, d, precision, mode);
            errdefer q_p.deinit();
            var k_p = try MetalLinearWeight.upload(allocator, device, src.k_proj, kv_dim, d, precision, mode);
            errdefer k_p.deinit();
            var v_p = try MetalLinearWeight.upload(allocator, device, src.v_proj, kv_dim, d, precision, mode);
            errdefer v_p.deinit();
            var o_p = try MetalLinearWeight.upload(allocator, device, src.o_proj, d, q_dim, precision, mode);
            errdefer o_p.deinit();
            var q_n = try gdn_metal.uploadF32Buffer(device, src.q_norm, mode);
            errdefer q_n.deinit();
            var k_n = try gdn_metal.uploadF32Buffer(device, src.k_norm, mode);
            errdefer k_n.deinit();
            var mlp_cb = try gdn_metal.uploadF32Buffer(device, src.mlp_conv_base, mode);
            errdefer mlp_cb.deinit();
            var mlp_cp = try MetalLinearWeight.upload(allocator, device, src.mlp_conv_proj, cproj, d, precision, mode);
            errdefer mlp_cp.deinit();
            var gate_p = try MetalLinearWeight.upload(allocator, device, src.gate_proj, ff, d, precision, mode);
            errdefer gate_p.deinit();
            var up_p = try MetalLinearWeight.upload(allocator, device, src.up_proj, ff, d, precision, mode);
            errdefer up_p.deinit();
            const down_p = try MetalLinearWeight.upload(allocator, device, src.down_proj, d, ff, precision, mode);

            layers[li] = .{
                .input_layernorm = input_ln,
                .post_attention_layernorm = post_ln,
                .attn_conv_base = attn_cb,
                .attn_conv_proj = attn_cp,
                .q_proj = q_p,
                .k_proj = k_p,
                .v_proj = v_p,
                .o_proj = o_p,
                .q_norm = q_n,
                .k_norm = k_n,
                .mlp_conv_base = mlp_cb,
                .mlp_conv_proj = mlp_cp,
                .gate_proj = gate_p,
                .up_proj = up_p,
                .down_proj = down_p,
            };
            built += 1;
        }

        return .{
            .allocator = allocator,
            .config = cfg,
            .precision = precision,
            .fc = fc,
            .hidden_norm = hidden_norm,
            .norm = norm,
            .selector_hidden_proj = selector_hidden_proj,
            .predecessor_codebook = pred_cb,
            .successor_codebook = succ_cb,
            .layers = layers,
            .loaded_tensor_count = cfg.expectedTensorCount(),
        };
    }

    /// Streams Apache-2.0 `incoai/Qwen3.8-27B-DFlash2` directly from Hugging Face safetensors
    /// (`config.json` + `model.safetensors`) into GPU `i8-nax16` (or `f32`) 1 tensor at a time!
    /// Verifies exact tensor count (81) and exact shapes for every tensor.
    pub fn loadFromSafetensorsDir(
        allocator: std.mem.Allocator,
        io: Io,
        device: *Device,
        dir_path: []const u8,
        precision: WeightPrecision,
        mode: StorageMode,
    ) DFlash2Error!DFlash2MetalWeights {
        var dir = try Io.Dir.cwd().openDir(io, dir_path, .{});
        defer dir.close(io);

        const cfg_bytes = try dir.readFileAlloc(io, "config.json", allocator, .limited(4 * 1024 * 1024));
        defer allocator.free(cfg_bytes);
        const cfg = try DFlash2Config.parseFromConfigJson(allocator, cfg_bytes);

        var st = try StreamingSafetensors.openDirPath(allocator, io, dir_path);
        defer st.deinit();

        const expected_tensors = cfg.expectedTensorCount();
        if (st.locs.len != expected_tensors) return error.TensorCountMismatch;

        var total_params: usize = 0;
        for (st.locs) |loc| total_params += loc.num_elements;

        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();
        const hd = cfg.head_dim;
        const r = cfg.selector_rank;
        const cproj = cfg.convProjOutDim();

        var fc = try streamLinear2d(allocator, device, &st, "fc.weight", d, cfg.fcInDim(), precision, mode);
        errdefer fc.deinit();
        var hidden_norm = try streamF321d(allocator, device, &st, "hidden_norm.weight", d, mode);
        errdefer hidden_norm.deinit();
        var norm = try streamF321d(allocator, device, &st, "norm.weight", d, mode);
        errdefer norm.deinit();
        var selector_hidden_proj = try streamLinear2d(
            allocator,
            device,
            &st,
            "candidate_selector.hidden_projection.weight",
            r,
            d,
            precision,
            mode,
        );
        errdefer selector_hidden_proj.deinit();
        var pred_cb = try CodebookTable.fromSafetensorsStreaming(
            allocator,
            &st,
            "candidate_selector.predecessor_codebook",
            cfg.vocab_size,
            r,
            precision,
        );
        errdefer pred_cb.deinit(allocator);
        var succ_cb = try CodebookTable.fromSafetensorsStreaming(
            allocator,
            &st,
            "candidate_selector.successor_codebook",
            cfg.vocab_size,
            r,
            precision,
        );
        errdefer succ_cb.deinit(allocator);

        const layers = try allocator.alloc(DFlash2LayerMetalWeights, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (layers[0..built]) |*lw| lw.deinit();
            allocator.free(layers);
        }

        var name_buf: [128]u8 = undefined;
        for (0..cfg.num_hidden_layers) |li| {
            var input_ln = try streamF321d(allocator, device, &st, fmtName(&name_buf, "layers.{d}.input_layernorm.weight", .{li}), d, mode);
            errdefer input_ln.deinit();
            var post_ln = try streamF321d(allocator, device, &st, fmtName(&name_buf, "layers.{d}.post_attention_layernorm.weight", .{li}), d, mode);
            errdefer post_ln.deinit();
            var attn_cb = try streamConvBase3d(allocator, device, &st, fmtName(&name_buf, "layers.{d}.attention_conv.base_kernel", .{li}), d, mode);
            errdefer attn_cb.deinit();
            var attn_cp = try streamLinear2d(allocator, device, &st, fmtName(&name_buf, "layers.{d}.attention_conv.kernel_projection.weight", .{li}), cproj, d, precision, mode);
            errdefer attn_cp.deinit();
            var q_p = try streamLinear2d(allocator, device, &st, fmtName(&name_buf, "layers.{d}.self_attn.q_proj.weight", .{li}), q_dim, d, precision, mode);
            errdefer q_p.deinit();
            var k_p = try streamLinear2d(allocator, device, &st, fmtName(&name_buf, "layers.{d}.self_attn.k_proj.weight", .{li}), kv_dim, d, precision, mode);
            errdefer k_p.deinit();
            var v_p = try streamLinear2d(allocator, device, &st, fmtName(&name_buf, "layers.{d}.self_attn.v_proj.weight", .{li}), kv_dim, d, precision, mode);
            errdefer v_p.deinit();
            var o_p = try streamLinear2d(allocator, device, &st, fmtName(&name_buf, "layers.{d}.self_attn.o_proj.weight", .{li}), d, q_dim, precision, mode);
            errdefer o_p.deinit();
            var q_n = try streamF321d(allocator, device, &st, fmtName(&name_buf, "layers.{d}.self_attn.q_norm.weight", .{li}), hd, mode);
            errdefer q_n.deinit();
            var k_n = try streamF321d(allocator, device, &st, fmtName(&name_buf, "layers.{d}.self_attn.k_norm.weight", .{li}), hd, mode);
            errdefer k_n.deinit();
            var mlp_cb = try streamConvBase3d(allocator, device, &st, fmtName(&name_buf, "layers.{d}.mlp_conv.base_kernel", .{li}), d, mode);
            errdefer mlp_cb.deinit();
            var mlp_cp = try streamLinear2d(allocator, device, &st, fmtName(&name_buf, "layers.{d}.mlp_conv.kernel_projection.weight", .{li}), cproj, d, precision, mode);
            errdefer mlp_cp.deinit();
            var gate_p = try streamLinear2d(allocator, device, &st, fmtName(&name_buf, "layers.{d}.mlp.gate_proj.weight", .{li}), ff, d, precision, mode);
            errdefer gate_p.deinit();
            var up_p = try streamLinear2d(allocator, device, &st, fmtName(&name_buf, "layers.{d}.mlp.up_proj.weight", .{li}), ff, d, precision, mode);
            errdefer up_p.deinit();
            const down_p = try streamLinear2d(allocator, device, &st, fmtName(&name_buf, "layers.{d}.mlp.down_proj.weight", .{li}), d, ff, precision, mode);

            layers[li] = .{
                .input_layernorm = input_ln,
                .post_attention_layernorm = post_ln,
                .attn_conv_base = attn_cb,
                .attn_conv_proj = attn_cp,
                .q_proj = q_p,
                .k_proj = k_p,
                .v_proj = v_p,
                .o_proj = o_p,
                .q_norm = q_n,
                .k_norm = k_n,
                .mlp_conv_base = mlp_cb,
                .mlp_conv_proj = mlp_cp,
                .gate_proj = gate_p,
                .up_proj = up_p,
                .down_proj = down_p,
            };
            built += 1;
        }

        return .{
            .allocator = allocator,
            .config = cfg,
            .precision = precision,
            .fc = fc,
            .hidden_norm = hidden_norm,
            .norm = norm,
            .selector_hidden_proj = selector_hidden_proj,
            .predecessor_codebook = pred_cb,
            .successor_codebook = succ_cb,
            .layers = layers,
            .loaded_tensor_count = st.locs.len,
            .total_params = total_params,
        };
    }

    /// Streams embedded DFlash-2 drafter weights (`dflash2.*`) directly from an open `Q38pReader`
    /// into GPU `i8-nax16` or `f32` without external safetensors files.
    pub fn loadFromQ38pReader(
        allocator: std.mem.Allocator,
        device: *Device,
        reader: *const q38p_io.Q38pReader,
        precision_override: ?WeightPrecision,
        mode: StorageMode,
    ) (DFlash2Error || q38p_io.Q38pError || Io.File.ReadPositionalError)!DFlash2MetalWeights {
        const cfg = reader.header.toDFlash2Config() orelse return error.InvalidConfig;
        try cfg.validate();

        const fc_entry = reader.findTensor("dflash2.fc.weight") orelse return error.MissingTensor;
        if (fc_entry.dtype != .f16 and fc_entry.dtype != .f32) return error.TensorDTypeMismatch;
        const precision: WeightPrecision = precision_override orelse (if (fc_entry.dtype == .f32) .f32 else .i8);

        var drafter_tensors: usize = 0;
        var total_params: usize = 0;
        for (reader.entries) |*e| {
            if (std.mem.startsWith(u8, e.name(), "dflash2.")) {
                drafter_tensors += 1;
                const elems = try e.numElements();
                const elems_usize = std.math.cast(usize, elems) orelse return error.ByteSizeOverflow;
                total_params = std.math.add(usize, total_params, elems_usize) catch return error.ByteSizeOverflow;
            }
        }
        if (drafter_tensors != cfg.expectedTensorCount()) return error.TensorCountMismatch;

        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();
        const hd = cfg.head_dim;
        const r = cfg.selector_rank;
        const cproj = cfg.convProjOutDim();

        var fc = try streamQ38pLinear2d(allocator, device, reader, "dflash2.fc.weight", d, cfg.fcInDim(), precision, mode);
        errdefer fc.deinit();
        var hidden_norm = try streamQ38pF321d(allocator, device, reader, "dflash2.hidden_norm.weight", d, mode);
        errdefer hidden_norm.deinit();
        var norm = try streamQ38pF321d(allocator, device, reader, "dflash2.norm.weight", d, mode);
        errdefer norm.deinit();
        var selector_hidden_proj = try streamQ38pLinear2d(
            allocator,
            device,
            reader,
            "dflash2.candidate_selector.hidden_projection.weight",
            r,
            d,
            precision,
            mode,
        );
        errdefer selector_hidden_proj.deinit();
        var pred_cb = try CodebookTable.fromQ38pStreaming(
            allocator,
            reader,
            "dflash2.candidate_selector.predecessor_codebook",
            cfg.vocab_size,
            r,
            precision,
        );
        errdefer pred_cb.deinit(allocator);
        var succ_cb = try CodebookTable.fromQ38pStreaming(
            allocator,
            reader,
            "dflash2.candidate_selector.successor_codebook",
            cfg.vocab_size,
            r,
            precision,
        );
        errdefer succ_cb.deinit(allocator);

        const layers = try allocator.alloc(DFlash2LayerMetalWeights, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (layers[0..built]) |*lw| lw.deinit();
            allocator.free(layers);
        }

        var name_buf: [128]u8 = undefined;
        for (0..cfg.num_hidden_layers) |li| {
            var input_ln = try streamQ38pF321d(allocator, device, reader, fmtName(&name_buf, "dflash2.layers.{d}.input_layernorm.weight", .{li}), d, mode);
            errdefer input_ln.deinit();
            var post_ln = try streamQ38pF321d(allocator, device, reader, fmtName(&name_buf, "dflash2.layers.{d}.post_attention_layernorm.weight", .{li}), d, mode);
            errdefer post_ln.deinit();
            var attn_cb = try streamQ38pConvBase3d(allocator, device, reader, fmtName(&name_buf, "dflash2.layers.{d}.attention_conv.base_kernel", .{li}), d, mode);
            errdefer attn_cb.deinit();
            var attn_cp = try streamQ38pLinear2d(allocator, device, reader, fmtName(&name_buf, "dflash2.layers.{d}.attention_conv.kernel_projection.weight", .{li}), cproj, d, precision, mode);
            errdefer attn_cp.deinit();
            var q_p = try streamQ38pLinear2d(allocator, device, reader, fmtName(&name_buf, "dflash2.layers.{d}.self_attn.q_proj.weight", .{li}), q_dim, d, precision, mode);
            errdefer q_p.deinit();
            var k_p = try streamQ38pLinear2d(allocator, device, reader, fmtName(&name_buf, "dflash2.layers.{d}.self_attn.k_proj.weight", .{li}), kv_dim, d, precision, mode);
            errdefer k_p.deinit();
            var v_p = try streamQ38pLinear2d(allocator, device, reader, fmtName(&name_buf, "dflash2.layers.{d}.self_attn.v_proj.weight", .{li}), kv_dim, d, precision, mode);
            errdefer v_p.deinit();
            var o_p = try streamQ38pLinear2d(allocator, device, reader, fmtName(&name_buf, "dflash2.layers.{d}.self_attn.o_proj.weight", .{li}), d, q_dim, precision, mode);
            errdefer o_p.deinit();
            var q_n = try streamQ38pF321d(allocator, device, reader, fmtName(&name_buf, "dflash2.layers.{d}.self_attn.q_norm.weight", .{li}), hd, mode);
            errdefer q_n.deinit();
            var k_n = try streamQ38pF321d(allocator, device, reader, fmtName(&name_buf, "dflash2.layers.{d}.self_attn.k_norm.weight", .{li}), hd, mode);
            errdefer k_n.deinit();
            var mlp_cb = try streamQ38pConvBase3d(allocator, device, reader, fmtName(&name_buf, "dflash2.layers.{d}.mlp_conv.base_kernel", .{li}), d, mode);
            errdefer mlp_cb.deinit();
            var mlp_cp = try streamQ38pLinear2d(allocator, device, reader, fmtName(&name_buf, "dflash2.layers.{d}.mlp_conv.kernel_projection.weight", .{li}), cproj, d, precision, mode);
            errdefer mlp_cp.deinit();
            var gate_p = try streamQ38pLinear2d(allocator, device, reader, fmtName(&name_buf, "dflash2.layers.{d}.mlp.gate_proj.weight", .{li}), ff, d, precision, mode);
            errdefer gate_p.deinit();
            var up_p = try streamQ38pLinear2d(allocator, device, reader, fmtName(&name_buf, "dflash2.layers.{d}.mlp.up_proj.weight", .{li}), ff, d, precision, mode);
            errdefer up_p.deinit();
            const down_p = try streamQ38pLinear2d(allocator, device, reader, fmtName(&name_buf, "dflash2.layers.{d}.mlp.down_proj.weight", .{li}), d, ff, precision, mode);

            layers[li] = .{
                .input_layernorm = input_ln,
                .post_attention_layernorm = post_ln,
                .attn_conv_base = attn_cb,
                .attn_conv_proj = attn_cp,
                .q_proj = q_p,
                .k_proj = k_p,
                .v_proj = v_p,
                .o_proj = o_p,
                .q_norm = q_n,
                .k_norm = k_n,
                .mlp_conv_base = mlp_cb,
                .mlp_conv_proj = mlp_cp,
                .gate_proj = gate_p,
                .up_proj = up_p,
                .down_proj = down_p,
            };
            built += 1;
        }

        return .{
            .allocator = allocator,
            .config = cfg,
            .precision = precision,
            .fc = fc,
            .hidden_norm = hidden_norm,
            .norm = norm,
            .selector_hidden_proj = selector_hidden_proj,
            .predecessor_codebook = pred_cb,
            .successor_codebook = succ_cb,
            .layers = layers,
            .loaded_tensor_count = drafter_tensors,
            .total_params = total_params,
        };
    }

    /// Loads pre-quantized per-row INT8 DFlash-2 drafter weights (`dflash2.*` + `dflash2.config.json`)
    /// directly from an open Qwen4 `.rfrt` file (`Q4RfrtFile`) with zero load-time quantization!
    pub fn loadFromQ4Rfrt(
        allocator: std.mem.Allocator,
        device: *Device,
        rfrt: anytype,
        mode: StorageMode,
    ) !DFlash2MetalWeights {
        if (!rfrt.header.hasDFlash2()) return error.InvalidConfig;

        const cfg_entry = try rfrt.require("dflash2.config.json");
        if (cfg_entry.dtype != .u8 or cfg_entry.rank != 1 or cfg_entry.byte_len == 0 or cfg_entry.byte_len > 4 * 1024 * 1024) {
            return error.InvalidConfig;
        }
        const cfg_bytes = try allocator.alloc(u8, @intCast(cfg_entry.byte_len));
        defer allocator.free(cfg_bytes);
        try rfrt.readEntryInto(cfg_entry, cfg_bytes);
        const cfg = try DFlash2Config.parseFromConfigJson(allocator, cfg_bytes);

        var drafter_tensors: usize = 0;
        var total_params: usize = 0;
        for (rfrt.entries) |*e| {
            if (std.mem.startsWith(u8, e.name(), "dflash2.")) {
                drafter_tensors += 1;
                if (e.dtype != .u8 and !std.mem.endsWith(u8, e.name(), ".scales")) {
                    var elems: usize = 1;
                    for (0..e.rank) |ri| elems *= e.dims[ri];
                    total_params += elems;
                }
            }
        }
        if (drafter_tensors != cfg.expectedQ4RfrtTensorCount()) return error.TensorCountMismatch;

        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();
        const hd = cfg.head_dim;
        const r = cfg.selector_rank;
        const cproj = cfg.convProjOutDim();

        var fc = try readQ4LinearI8(allocator, device, rfrt, "dflash2.fc.weight", d, cfg.fcInDim(), mode);
        errdefer fc.deinit();
        var hidden_norm = try readQ4F321d(allocator, device, rfrt, "dflash2.hidden_norm.weight", d, mode);
        errdefer hidden_norm.deinit();
        var norm = try readQ4F321d(allocator, device, rfrt, "dflash2.norm.weight", d, mode);
        errdefer norm.deinit();
        var selector_hidden_proj = try readQ4LinearI8(
            allocator,
            device,
            rfrt,
            "dflash2.candidate_selector.hidden_projection.weight",
            r,
            d,
            mode,
        );
        errdefer selector_hidden_proj.deinit();
        var pred_cb = try readQ4CodebookI8(allocator, rfrt, "dflash2.candidate_selector.predecessor_codebook", cfg.vocab_size, r);
        errdefer pred_cb.deinit(allocator);
        var succ_cb = try readQ4CodebookI8(allocator, rfrt, "dflash2.candidate_selector.successor_codebook", cfg.vocab_size, r);
        errdefer succ_cb.deinit(allocator);

        const layers = try allocator.alloc(DFlash2LayerMetalWeights, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (layers[0..built]) |*lw| lw.deinit();
            allocator.free(layers);
        }

        var name_buf: [128]u8 = undefined;
        for (0..cfg.num_hidden_layers) |li| {
            var input_ln = try readQ4F321d(allocator, device, rfrt, fmtName(&name_buf, "dflash2.layers.{d}.input_layernorm.weight", .{li}), d, mode);
            errdefer input_ln.deinit();
            var post_ln = try readQ4F321d(allocator, device, rfrt, fmtName(&name_buf, "dflash2.layers.{d}.post_attention_layernorm.weight", .{li}), d, mode);
            errdefer post_ln.deinit();
            var attn_cb = try readQ4ConvBase3d(allocator, device, rfrt, fmtName(&name_buf, "dflash2.layers.{d}.attention_conv.base_kernel", .{li}), d, mode);
            errdefer attn_cb.deinit();
            var attn_cp = try readQ4LinearI8(allocator, device, rfrt, fmtName(&name_buf, "dflash2.layers.{d}.attention_conv.kernel_projection.weight", .{li}), cproj, d, mode);
            errdefer attn_cp.deinit();
            var q_p = try readQ4LinearI8(allocator, device, rfrt, fmtName(&name_buf, "dflash2.layers.{d}.self_attn.q_proj.weight", .{li}), q_dim, d, mode);
            errdefer q_p.deinit();
            var k_p = try readQ4LinearI8(allocator, device, rfrt, fmtName(&name_buf, "dflash2.layers.{d}.self_attn.k_proj.weight", .{li}), kv_dim, d, mode);
            errdefer k_p.deinit();
            var v_p = try readQ4LinearI8(allocator, device, rfrt, fmtName(&name_buf, "dflash2.layers.{d}.self_attn.v_proj.weight", .{li}), kv_dim, d, mode);
            errdefer v_p.deinit();
            var o_p = try readQ4LinearI8(allocator, device, rfrt, fmtName(&name_buf, "dflash2.layers.{d}.self_attn.o_proj.weight", .{li}), d, q_dim, mode);
            errdefer o_p.deinit();
            var q_n = try readQ4F321d(allocator, device, rfrt, fmtName(&name_buf, "dflash2.layers.{d}.self_attn.q_norm.weight", .{li}), hd, mode);
            errdefer q_n.deinit();
            var k_n = try readQ4F321d(allocator, device, rfrt, fmtName(&name_buf, "dflash2.layers.{d}.self_attn.k_norm.weight", .{li}), hd, mode);
            errdefer k_n.deinit();
            var mlp_cb = try readQ4ConvBase3d(allocator, device, rfrt, fmtName(&name_buf, "dflash2.layers.{d}.mlp_conv.base_kernel", .{li}), d, mode);
            errdefer mlp_cb.deinit();
            var mlp_cp = try readQ4LinearI8(allocator, device, rfrt, fmtName(&name_buf, "dflash2.layers.{d}.mlp_conv.kernel_projection.weight", .{li}), cproj, d, mode);
            errdefer mlp_cp.deinit();
            var gate_p = try readQ4LinearI8(allocator, device, rfrt, fmtName(&name_buf, "dflash2.layers.{d}.mlp.gate_proj.weight", .{li}), ff, d, mode);
            errdefer gate_p.deinit();
            var up_p = try readQ4LinearI8(allocator, device, rfrt, fmtName(&name_buf, "dflash2.layers.{d}.mlp.up_proj.weight", .{li}), ff, d, mode);
            errdefer up_p.deinit();
            const down_p = try readQ4LinearI8(allocator, device, rfrt, fmtName(&name_buf, "dflash2.layers.{d}.mlp.down_proj.weight", .{li}), d, ff, mode);

            layers[li] = .{
                .input_layernorm = input_ln,
                .post_attention_layernorm = post_ln,
                .attn_conv_base = attn_cb,
                .attn_conv_proj = attn_cp,
                .q_proj = q_p,
                .k_proj = k_p,
                .v_proj = v_p,
                .o_proj = o_p,
                .q_norm = q_n,
                .k_norm = k_n,
                .mlp_conv_base = mlp_cb,
                .mlp_conv_proj = mlp_cp,
                .gate_proj = gate_p,
                .up_proj = up_p,
                .down_proj = down_p,
            };
            built += 1;
        }

        return .{
            .allocator = allocator,
            .config = cfg,
            .precision = .i8,
            .fc = fc,
            .hidden_norm = hidden_norm,
            .norm = norm,
            .selector_hidden_proj = selector_hidden_proj,
            .predecessor_codebook = pred_cb,
            .successor_codebook = succ_cb,
            .layers = layers,
            .loaded_tensor_count = drafter_tensors,
            .total_params = total_params,
        };
    }
};

/// Quantizes `rows x cols` FP32 values into symmetric per-row INT8 (`[-127, 127]`) + FP32 row scales.
pub fn quantizeRowsToI8(src: []const f32, rows: usize, cols: usize, q_dst: []i8, scales_dst: []f32) void {
    std.debug.assert(src.len == rows * cols and q_dst.len == rows * cols and scales_dst.len == rows);
    for (0..rows) |ri| {
        const row_src = src[ri * cols ..][0..cols];
        const row_dst = q_dst[ri * cols ..][0..cols];
        var amax: f32 = 0.0;
        for (row_src) |v| {
            const av = @abs(v);
            if (av > amax) amax = av;
        }
        const scale: f32 = amax / 127.0;
        const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
        scales_dst[ri] = scale;
        for (row_src, 0..) |v, ci| {
            const scaled = std.math.clamp(v * inv, -127.0, 127.0);
            row_dst[ci] = @intFromFloat(@round(scaled));
        }
    }
}

fn readQ4F321d(
    allocator: std.mem.Allocator,
    device: *Device,
    rfrt: anytype,
    name: []const u8,
    expected_len: usize,
    mode: StorageMode,
) !Buffer {
    const e = try rfrt.require(name);
    if (e.dtype != .f32) return error.TensorDTypeMismatch;
    if (e.rank != 1 or e.dims[0] != expected_len) return error.TensorShapeMismatch;
    const data = try allocator.alloc(f32, expected_len);
    defer allocator.free(data);
    try rfrt.readEntryInto(e, std.mem.sliceAsBytes(data));
    return try gdn_metal.uploadF32Buffer(device, data, mode);
}

fn readQ4ConvBase3d(
    allocator: std.mem.Allocator,
    device: *Device,
    rfrt: anytype,
    name: []const u8,
    d: usize,
    mode: StorageMode,
) !Buffer {
    const e = try rfrt.require(name);
    if (e.dtype != .f32) return error.TensorDTypeMismatch;
    if (e.rank != 3 or e.dims[0] != 2 or e.dims[1] != 2 or e.dims[2] != d) return error.TensorShapeMismatch;
    const data = try allocator.alloc(f32, 4 * d);
    defer allocator.free(data);
    try rfrt.readEntryInto(e, std.mem.sliceAsBytes(data));
    return try gdn_metal.uploadF32Buffer(device, data, mode);
}

fn readQ4LinearI8(
    allocator: std.mem.Allocator,
    device: *Device,
    rfrt: anytype,
    name: []const u8,
    rows: usize,
    cols: usize,
    mode: StorageMode,
) !MetalLinearWeight {
    const we = try rfrt.require(name);
    if (we.dtype != .i8) return error.TensorDTypeMismatch;
    if (we.rank != 2 or we.dims[0] != rows or we.dims[1] != cols) return error.TensorShapeMismatch;
    var sb: [128]u8 = undefined;
    const sname = std.fmt.bufPrint(&sb, "{s}.scales", .{name}) catch return error.InvalidConfig;
    const se = try rfrt.require(sname);
    if (se.dtype != .f32) return error.TensorDTypeMismatch;
    if (se.rank != 1 or se.dims[0] != rows) return error.TensorShapeMismatch;

    const q_data = try allocator.alloc(i8, rows * cols);
    defer allocator.free(q_data);
    const scales = try allocator.alloc(f32, rows);
    defer allocator.free(scales);
    try rfrt.readEntryInto(we, std.mem.sliceAsBytes(q_data));
    try rfrt.readEntryInto(se, std.mem.sliceAsBytes(scales));
    return try MetalLinearWeight.uploadRawI8(device, q_data, scales, rows, cols, mode);
}

fn readQ4CodebookI8(
    allocator: std.mem.Allocator,
    rfrt: anytype,
    name: []const u8,
    rows: usize,
    cols: usize,
) !CodebookTable {
    const we = try rfrt.require(name);
    if (we.dtype != .i8) return error.TensorDTypeMismatch;
    if (we.rank != 2 or we.dims[0] != rows or we.dims[1] != cols) return error.TensorShapeMismatch;
    var sb: [128]u8 = undefined;
    const sname = std.fmt.bufPrint(&sb, "{s}.scales", .{name}) catch return error.InvalidConfig;
    const se = try rfrt.require(sname);
    if (se.dtype != .f32) return error.TensorDTypeMismatch;
    if (se.rank != 1 or se.dims[0] != rows) return error.TensorShapeMismatch;

    const q_data = try allocator.alloc(i8, rows * cols);
    errdefer allocator.free(q_data);
    const scales = try allocator.alloc(f32, rows);
    errdefer allocator.free(scales);
    try rfrt.readEntryInto(we, std.mem.sliceAsBytes(q_data));
    try rfrt.readEntryInto(se, std.mem.sliceAsBytes(scales));
    return .{ .i8 = .{ .data = q_data, .scales = scales, .rows = rows, .cols = cols } };
}

fn fmtName(buf: []u8, comptime fmt: []const u8, args: anytype) []const u8 {
    return std.fmt.bufPrint(buf, fmt, args) catch unreachable;
}

fn streamF321d(
    allocator: std.mem.Allocator,
    device: *Device,
    st: *const StreamingSafetensors,
    name: []const u8,
    expected_len: usize,
    mode: StorageMode,
) DFlash2Error!Buffer {
    const loc = st.findTensor(name) orelse return error.TensorNotFound;
    if (loc.shape.len != 1 or loc.shape[0] != expected_len) return error.TensorShapeMismatch;
    const data = try allocator.alloc(f32, expected_len);
    defer allocator.free(data);
    try st.readTensorAsF32(name, data);
    return try gdn_metal.uploadF32Buffer(device, data, mode);
}

fn streamConvBase3d(
    allocator: std.mem.Allocator,
    device: *Device,
    st: *const StreamingSafetensors,
    name: []const u8,
    d: usize,
    mode: StorageMode,
) DFlash2Error!Buffer {
    const loc = st.findTensor(name) orelse return error.TensorNotFound;
    if (loc.shape.len != 3 or loc.shape[0] != 2 or loc.shape[1] != 2 or loc.shape[2] != d) {
        return error.TensorShapeMismatch;
    }
    const data = try allocator.alloc(f32, 4 * d);
    defer allocator.free(data);
    try st.readTensorAsF32(name, data);
    return try gdn_metal.uploadF32Buffer(device, data, mode);
}

/// Streams a 2D weight `[rows, cols]` row-chunked from safetensors -> per-row `i8` (or `f32`)
/// directly to Metal GPU, keeping peak host RAM small even for `fc.weight [5120, 25600]`!
fn streamLinear2d(
    allocator: std.mem.Allocator,
    device: *Device,
    st: *const StreamingSafetensors,
    name: []const u8,
    rows: usize,
    cols: usize,
    precision: WeightPrecision,
    mode: StorageMode,
) DFlash2Error!MetalLinearWeight {
    const loc = st.findTensor(name) orelse return error.TensorNotFound;
    if (loc.shape.len != 2 or loc.shape[0] != rows or loc.shape[1] != cols) {
        return error.TensorShapeMismatch;
    }

    if (precision == .f32) {
        const data = try allocator.alloc(f32, rows * cols);
        defer allocator.free(data);
        try st.readTensorAsF32(name, data);
        return try MetalLinearWeight.upload(allocator, device, data, rows, cols, .f32, mode);
    }

    // Stream in chunks of <= 16M floats (~64 MiB temporary host scratch) directly into i8 + scales.
    const q_data = try allocator.alloc(i8, rows * cols);
    defer allocator.free(q_data);
    const scales = try allocator.alloc(f32, rows);
    defer allocator.free(scales);

    const max_chunk_elems: usize = 16 * 1024 * 1024;
    const chunk_rows: usize = @max(@as(usize, 1), @min(rows, max_chunk_elems / @max(cols, @as(usize, 1))));
    const tmp = try allocator.alloc(f32, chunk_rows * cols);
    defer allocator.free(tmp);

    var r0: usize = 0;
    while (r0 < rows) {
        const take: usize = @min(chunk_rows, rows - r0);
        try st.readTensorSliceAsF32(name, r0 * cols, tmp[0 .. take * cols]);
        for (0..take) |ri| {
            const row_src = tmp[ri * cols ..][0..cols];
            const row_dst = q_data[(r0 + ri) * cols ..][0..cols];
            var amax: f32 = 0.0;
            for (row_src) |v| {
                const av = @abs(v);
                if (av > amax) amax = av;
            }
            const scale: f32 = amax / 127.0;
            const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
            scales[r0 + ri] = scale;
            for (row_src, 0..) |v, ci| {
                const scaled = std.math.clamp(v * inv, -127.0, 127.0);
                row_dst[ci] = @intFromFloat(@round(scaled));
            }
        }
        r0 += take;
    }

    return try MetalLinearWeight.uploadRawI8(device, q_data, scales, rows, cols, mode);
}

fn streamQ38pF321d(
    allocator: std.mem.Allocator,
    device: *Device,
    reader: *const q38p_io.Q38pReader,
    name: []const u8,
    expected_len: usize,
    mode: StorageMode,
) (DFlash2Error || q38p_io.Q38pError || Io.File.ReadPositionalError)!Buffer {
    const entry = reader.findTensor(name) orelse return error.MissingTensor;
    if (entry.dtype != .f32) return error.TensorDTypeMismatch;
    if (entry.ndim != 1 or entry.shape[0] != expected_len) return error.TensorShapeMismatch;
    const data = try allocator.alloc(f32, expected_len);
    defer allocator.free(data);
    try reader.readTensorAsF32(name, data);
    return try gdn_metal.uploadF32Buffer(device, data, mode);
}

fn streamQ38pConvBase3d(
    allocator: std.mem.Allocator,
    device: *Device,
    reader: *const q38p_io.Q38pReader,
    name: []const u8,
    d: usize,
    mode: StorageMode,
) (DFlash2Error || q38p_io.Q38pError || Io.File.ReadPositionalError)!Buffer {
    const entry = reader.findTensor(name) orelse return error.MissingTensor;
    if (entry.dtype != .f32 and entry.dtype != .f16) return error.TensorDTypeMismatch;
    if (entry.ndim != 3 or entry.shape[0] != 2 or entry.shape[1] != 2 or entry.shape[2] != d) {
        return error.TensorShapeMismatch;
    }
    const data = try allocator.alloc(f32, 4 * d);
    defer allocator.free(data);
    try reader.readTensorAsF32(name, data);
    return try gdn_metal.uploadF32Buffer(device, data, mode);
}

fn streamQ38pLinear2d(
    allocator: std.mem.Allocator,
    device: *Device,
    reader: *const q38p_io.Q38pReader,
    name: []const u8,
    rows: usize,
    cols: usize,
    precision: WeightPrecision,
    mode: StorageMode,
) (DFlash2Error || q38p_io.Q38pError || Io.File.ReadPositionalError)!MetalLinearWeight {
    const entry = reader.findTensor(name) orelse return error.MissingTensor;
    if (entry.dtype != .f16 and entry.dtype != .f32) return error.TensorDTypeMismatch;
    if (entry.ndim != 2 or entry.shape[0] != rows or entry.shape[1] != cols) {
        return error.TensorShapeMismatch;
    }

    if (precision == .f32) {
        const data = try allocator.alloc(f32, rows * cols);
        defer allocator.free(data);
        try reader.readTensorAsF32(name, data);
        return try MetalLinearWeight.upload(allocator, device, data, rows, cols, .f32, mode);
    }

    const q_data = try allocator.alloc(i8, rows * cols);
    defer allocator.free(q_data);
    const scales = try allocator.alloc(f32, rows);
    defer allocator.free(scales);

    const max_chunk_elems: usize = 16 * 1024 * 1024;
    const chunk_rows: usize = @max(@as(usize, 1), @min(rows, max_chunk_elems / @max(cols, @as(usize, 1))));
    const tmp = try allocator.alloc(f32, chunk_rows * cols);
    defer allocator.free(tmp);

    var r0: usize = 0;
    while (r0 < rows) {
        const take: usize = @min(chunk_rows, rows - r0);
        try reader.readTensorSliceAsF32(name, r0 * cols, tmp[0 .. take * cols]);
        for (0..take) |ri| {
            const row_src = tmp[ri * cols ..][0..cols];
            const row_dst = q_data[(r0 + ri) * cols ..][0..cols];
            var amax: f32 = 0.0;
            for (row_src) |v| {
                const av = @abs(v);
                if (av > amax) amax = av;
            }
            const scale: f32 = amax / 127.0;
            const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
            scales[r0 + ri] = scale;
            for (row_src, 0..) |v, ci| {
                const scaled = std.math.clamp(v * inv, -127.0, 127.0);
                row_dst[ci] = @intFromFloat(@round(scaled));
            }
        }
        r0 += take;
    }

    return try MetalLinearWeight.uploadRawI8(device, q_data, scales, rows, cols, mode);
}

// ============================================================================
// 5. Shared Pairwise Candidate Selector Walk (Exact FP64)
// ============================================================================

pub const DFlash2DraftResult = struct {
    tokens: [MAX_DFLASH2_BLOCK]u32 = @splat(0),
    len: usize = 0,
    scores: [MAX_DFLASH2_BLOCK]f32 = @splat(0.0),
    slot_probs: [MAX_DFLASH2_BLOCK]f32 = @splat(0.0),
    top_k: usize = 0,
    topk_ids: [MAX_DFLASH2_BLOCK][MAX_DFLASH2_TOP_K]u32 = @splat(@splat(0)),
    topk_probs: [MAX_DFLASH2_BLOCK][MAX_DFLASH2_TOP_K]f64 = @splat(@splat(0.0)),
    gpu_ns: u64 = 0,
    selector_ns: u64 = 0,

    pub fn slice(self: *const DFlash2DraftResult) []const u32 {
        return self.tokens[0..self.len];
    }

    pub fn slotProbs(self: *const DFlash2DraftResult) []const f32 {
        return self.slot_probs[0..self.len];
    }
};

/// Executes DFlash-2's sequential low-rank pairwise candidate path walk:
/// `S_j(a, b) = U_j(b) + <A(a) ⊙ H(h_j), B(b)>` over the `top_k` candidates at each draft slot `j`,
/// tracing 1 coherent linear chain of `draft_len = B - 1` tokens starting from `anchor_tok`.
pub fn runPairwisePathSelector(
    allocator: std.mem.Allocator,
    anchor_tok: u32,
    draft_len: usize,
    top_k: usize,
    rank: usize,
    topk_ids: []const u32, // [draft_len, top_k]
    topk_vals: []const f32, // [draft_len, top_k]
    sel_h: []const f32, // [draft_len, rank]
    pred_cb: *const CodebookTable,
    succ_cb: *const CodebookTable,
    sampling: ?SamplingConfig,
    rng: ?*SplitMix64,
) DFlash2Error!DFlash2DraftResult {
    if (draft_len == 0 or draft_len > MAX_DFLASH2_BLOCK) return error.InvalidBlockSize;
    if (top_k == 0 or top_k > MAX_DFLASH2_TOP_K) return error.InvalidConfig;
    if (topk_ids.len != draft_len * top_k or topk_vals.len != draft_len * top_k or sel_h.len != draft_len * rank) {
        return error.InvalidShape;
    }
    if (pred_cb.colCount() != rank or succ_cb.colCount() != rank) return error.InvalidShape;
    if (anchor_tok >= pred_cb.rowCount()) return error.InvalidTokenId;
    if (sampling) |sc| try sc.validate();

    var a_stack: [256]f64 = undefined;
    const a_heap: ?[]f64 = if (rank > a_stack.len) try allocator.alloc(f64, rank) else null;
    defer if (a_heap) |h| allocator.free(h);
    const a_vec: []f64 = if (a_heap) |h| h else a_stack[0..rank];

    var out = DFlash2DraftResult{ .len = draft_len };
    var prev_tok: u32 = anchor_tok;

    const stochastic = if (sampling) |sc| (sc.mode == .stochastic and rng != null) else false;
    const inv_temp: f64 = if (sampling) |sc| (if (sc.mode == .stochastic) 1.0 / @as(f64, sc.temperature) else 1.0) else 1.0;

    var step_scores: [MAX_DFLASH2_TOP_K]f64 = undefined;

    for (0..draft_len) |j| {
        pred_cb.readRowF64(prev_tok, a_vec);
        const h_row = sel_h[j * rank ..][0..rank];
        for (0..rank) |d| {
            a_vec[d] *= @as(f64, h_row[d]);
        }

        const ids_row = topk_ids[j * top_k ..][0..top_k];
        const vals_row = topk_vals[j * top_k ..][0..top_k];

        var best_idx: usize = 0;
        var best_score: f64 = -std.math.inf(f64);
        var best_tok: u32 = ids_row[0];

        for (0..top_k) |k| {
            const cand_tok = ids_row[k];
            if (cand_tok >= succ_cb.rowCount() or cand_tok >= pred_cb.rowCount()) return error.InvalidTokenId;
            if (!std.math.isFinite(vals_row[k])) return error.NonFiniteLogits;
            const pair_dot = succ_cb.dotRowF64(cand_tok, a_vec);
            const score = @as(f64, vals_row[k]) + pair_dot;
            step_scores[k] = score;
            if (score > best_score or (score == best_score and cand_tok < best_tok)) {
                best_score = score;
                best_idx = k;
                best_tok = cand_tok;
            }
        }

        if (!stochastic) {
            var denom: f64 = 0.0;
            for (0..top_k) |k| {
                denom += @exp(step_scores[k] - best_score);
            }
            const best_prob: f64 = if (denom > 0.0 and std.math.isFinite(denom)) 1.0 / denom else 0.0;
            out.tokens[j] = best_tok;
            out.scores[j] = @floatCast(best_score);
            out.slot_probs[j] = @floatCast(std.math.clamp(best_prob, 0.0, 1.0));
            prev_tok = best_tok;
        } else {
            const sc = sampling.?;
            const SelCand = struct {
                id: u32,
                score: f64,
                p: f64,
            };
            var cands: [MAX_DFLASH2_TOP_K]SelCand = undefined;
            for (0..top_k) |k| {
                cands[k] = .{
                    .id = ids_row[k],
                    .score = step_scores[k],
                    .p = 0.0,
                };
            }
            // Tiny insertion sort (`top_k <= MAX_DFLASH2_TOP_K`): descending by `(score, lowest id)`.
            for (1..top_k) |k| {
                const cur = cands[k];
                var pos: usize = k;
                while (pos > 0 and (cur.score > cands[pos - 1].score or
                    (cur.score == cands[pos - 1].score and cur.id < cands[pos - 1].id))) : (pos -= 1)
                {
                    cands[pos] = cands[pos - 1];
                }
                cands[pos] = cur;
            }

            // Align candidate support with `top_k`, `min_p`, and `top_p` (always keeping >= top-1).
            var keep_n: usize = if (sc.top_k) |tk| @min(tk, top_k) else top_k;
            if (keep_n == 0) keep_n = 1;

            const max_score = cands[0].score;
            for (0..keep_n) |k| {
                cands[k].p = @exp((cands[k].score - max_score) * inv_temp);
            }

            if (sc.min_p > 0.0 and keep_n > 1) {
                const thresh = @as(f64, @floatCast(sc.min_p)) * cands[0].p;
                var m_keep: usize = 1;
                while (m_keep < keep_n and cands[m_keep].p >= thresh) : (m_keep += 1) {}
                keep_n = m_keep;
            }

            if (sc.top_p < 1.0 and keep_n > 1) {
                var pre_mass: f64 = 0.0;
                for (0..keep_n) |k| pre_mass += cands[k].p;
                const tp = @as(f64, @floatCast(sc.top_p)) * pre_mass;
                var cum_p: f64 = 0.0;
                var p_keep: usize = 0;
                while (p_keep < keep_n) : (p_keep += 1) {
                    cum_p += cands[p_keep].p;
                    if (cum_p >= tp) {
                        p_keep += 1;
                        break;
                    }
                }
                keep_n = @max(@as(usize, 1), @min(p_keep, keep_n));
            }

            var renorm: f64 = 0.0;
            for (0..keep_n) |k| renorm += cands[k].p;
            out.top_k = top_k;
            const inv_renorm: f64 = if (renorm > 0.0) 1.0 / renorm else 0.0;
            for (0..keep_n) |k| {
                out.topk_ids[j][k] = cands[k].id;
                out.topk_probs[j][k] = if (renorm > 0.0)
                    cands[k].p * inv_renorm
                else
                    (if (k == 0) 1.0 else 0.0);
            }
            for (keep_n..top_k) |k| {
                out.topk_ids[j][k] = cands[k].id;
                out.topk_probs[j][k] = 0.0;
            }

            const u = rng.?.nextUnitF64();
            var cum: f64 = 0.0;
            var picked: usize = keep_n - 1;
            for (0..keep_n) |k| {
                cum += out.topk_probs[j][k];
                if (u < cum) {
                    picked = k;
                    break;
                }
            }
            // In stochastic rejection sampling (`min(1, p_t(x) / p_d(x))`), expected acceptance tracks
            // distribution overlap (1 - TV) rather than raw `p_d(picked)`, which drops with temperature
            // even when drafter and target agree closely. Estimate slot acceptance smoothly from the
            // maximum of `p_d(picked)` and unscaled top-1 sharpness with zero artificial floor so
            // low-confidence novel steps can cleanly trigger `K* == 0` early-exit.
            var unscaled_denom: f64 = 0.0;
            for (0..top_k) |k| {
                unscaled_denom += @exp(cands[k].score - max_score);
            }
            const unscaled_top1: f64 = if (unscaled_denom > 0.0 and std.math.isFinite(unscaled_denom))
                1.0 / unscaled_denom
            else
                0.0;
            const stoch_conf: f64 = @max(out.topk_probs[j][picked], unscaled_top1);
            out.tokens[j] = cands[picked].id;
            out.scores[j] = @floatCast(cands[picked].score);
            out.slot_probs[j] = @floatCast(std.math.clamp(stoch_conf, 0.0, 1.0));
            prev_tok = cands[picked].id;
        }
    }

    return out;
}

// ============================================================================
// 6. CPU FP64 Reference Oracle (`DFlash2CpuSession`)
// ============================================================================

const CpuKvRing = struct {
    k_ring: []f32, // [ring_cap, kv_dim]
    v_ring: []f32, // [ring_cap, kv_dim]
    k_backup: []f32, // [max_undo, kv_dim]
    v_backup: []f32, // [max_undo, kv_dim]

    fn init(allocator: std.mem.Allocator, ring_cap: usize, kv_dim: usize, max_undo: usize) std.mem.Allocator.Error!CpuKvRing {
        const k_ring = try allocator.alloc(f32, ring_cap * kv_dim);
        errdefer allocator.free(k_ring);
        @memset(k_ring, 0.0);
        const v_ring = try allocator.alloc(f32, ring_cap * kv_dim);
        errdefer allocator.free(v_ring);
        @memset(v_ring, 0.0);
        const k_backup = try allocator.alloc(f32, max_undo * kv_dim);
        errdefer allocator.free(k_backup);
        @memset(k_backup, 0.0);
        const v_backup = try allocator.alloc(f32, max_undo * kv_dim);
        @memset(v_backup, 0.0);
        return .{
            .k_ring = k_ring,
            .v_ring = v_ring,
            .k_backup = k_backup,
            .v_backup = v_backup,
        };
    }

    fn deinit(self: *CpuKvRing, allocator: std.mem.Allocator) void {
        allocator.free(self.v_backup);
        allocator.free(self.k_backup);
        allocator.free(self.v_ring);
        allocator.free(self.k_ring);
    }

    fn reset(self: *CpuKvRing) void {
        @memset(self.k_ring, 0.0);
        @memset(self.v_ring, 0.0);
    }
};

pub const DFlash2CpuSession = struct {
    allocator: std.mem.Allocator,
    weights: *const DFlash2HostWeights,
    ring_cap: usize,
    ctx_len: usize = 0,
    undo_base_ctx_len: ?usize = null,
    undo_count: usize = 0,
    kv_rings: []CpuKvRing,

    // Reusable scratch for B = block_size forward
    x_buf: []f32, // [B, D]
    normed: []f32, // [B, D]
    conv_delta: []f32, // [B, convProjOutDim]
    conv_pre: []f32, // [B, D]
    q_buf: []f32, // [B, qDim]
    k_noise: []f32, // [B, kvDim]
    v_noise: []f32, // [B, kvDim]
    attn_out: []f32, // [B, qDim]
    sub_out: []f32, // [B, D]
    ffn_gate: []f32, // [B, FF]
    ffn_up: []f32, // [B, FF]
    final_hidden: []f32, // [B, D]
    unary_logits: []f32, // [B - 1, vocab_size]
    topk_ids: []u32, // [B - 1, top_k]
    topk_vals: []f32, // [B - 1, top_k]
    sel_h: []f32, // [B - 1, selector_rank]

    pub fn init(allocator: std.mem.Allocator, weights: *const DFlash2HostWeights) DFlash2Error!DFlash2CpuSession {
        const cfg = weights.config;
        try cfg.validate();

        const b = cfg.block_size;
        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();
        const cproj = cfg.convProjOutDim();
        const dl = cfg.draftLen();

        const kv_rings = try allocator.alloc(CpuKvRing, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (kv_rings[0..built]) |*r| r.deinit(allocator);
            allocator.free(kv_rings);
        }
        for (0..cfg.num_hidden_layers) |li| {
            kv_rings[li] = try CpuKvRing.init(allocator, cfg.sliding_window, kv_dim, b);
            built += 1;
        }

        const x_buf = try allocator.alloc(f32, b * d);
        errdefer allocator.free(x_buf);
        const normed = try allocator.alloc(f32, b * d);
        errdefer allocator.free(normed);
        const conv_delta = try allocator.alloc(f32, b * cproj);
        errdefer allocator.free(conv_delta);
        const conv_pre = try allocator.alloc(f32, b * d);
        errdefer allocator.free(conv_pre);
        const q_buf = try allocator.alloc(f32, b * q_dim);
        errdefer allocator.free(q_buf);
        const k_noise = try allocator.alloc(f32, b * kv_dim);
        errdefer allocator.free(k_noise);
        const v_noise = try allocator.alloc(f32, b * kv_dim);
        errdefer allocator.free(v_noise);
        const attn_out = try allocator.alloc(f32, b * q_dim);
        errdefer allocator.free(attn_out);
        const sub_out = try allocator.alloc(f32, b * d);
        errdefer allocator.free(sub_out);
        const ffn_gate = try allocator.alloc(f32, b * ff);
        errdefer allocator.free(ffn_gate);
        const ffn_up = try allocator.alloc(f32, b * ff);
        errdefer allocator.free(ffn_up);
        const final_hidden = try allocator.alloc(f32, b * d);
        errdefer allocator.free(final_hidden);
        const unary_logits = try allocator.alloc(f32, dl * cfg.vocab_size);
        errdefer allocator.free(unary_logits);
        const topk_ids = try allocator.alloc(u32, dl * cfg.selector_top_k);
        errdefer allocator.free(topk_ids);
        const topk_vals = try allocator.alloc(f32, dl * cfg.selector_top_k);
        errdefer allocator.free(topk_vals);
        const sel_h = try allocator.alloc(f32, dl * cfg.selector_rank);

        return .{
            .allocator = allocator,
            .weights = weights,
            .ring_cap = cfg.sliding_window,
            .kv_rings = kv_rings,
            .x_buf = x_buf,
            .normed = normed,
            .conv_delta = conv_delta,
            .conv_pre = conv_pre,
            .q_buf = q_buf,
            .k_noise = k_noise,
            .v_noise = v_noise,
            .attn_out = attn_out,
            .sub_out = sub_out,
            .ffn_gate = ffn_gate,
            .ffn_up = ffn_up,
            .final_hidden = final_hidden,
            .unary_logits = unary_logits,
            .topk_ids = topk_ids,
            .topk_vals = topk_vals,
            .sel_h = sel_h,
        };
    }

    pub fn deinit(self: *DFlash2CpuSession) void {
        self.allocator.free(self.sel_h);
        self.allocator.free(self.topk_vals);
        self.allocator.free(self.topk_ids);
        self.allocator.free(self.unary_logits);
        self.allocator.free(self.final_hidden);
        self.allocator.free(self.ffn_up);
        self.allocator.free(self.ffn_gate);
        self.allocator.free(self.sub_out);
        self.allocator.free(self.attn_out);
        self.allocator.free(self.v_noise);
        self.allocator.free(self.k_noise);
        self.allocator.free(self.q_buf);
        self.allocator.free(self.conv_pre);
        self.allocator.free(self.conv_delta);
        self.allocator.free(self.normed);
        self.allocator.free(self.x_buf);
        for (self.kv_rings) |*r| r.deinit(self.allocator);
        self.allocator.free(self.kv_rings);
    }

    pub fn reset(self: *DFlash2CpuSession) void {
        self.ctx_len = 0;
        self.undo_base_ctx_len = null;
        self.undo_count = 0;
        for (self.kv_rings) |*r| r.reset();
    }

    /// Ingests `count` newly committed target hidden-state taps `[count, num_taps * D]` into
    /// all 5 draft KV ring buffers (`fc` -> `hidden_norm` -> per-layer `k_proj/v_proj` -> `k_norm` -> RoPE -> ring).
    /// When `save_undo` is true (`count <= block_size`), backs up overwritten ring slots for exact rollback!
    pub fn ingestTargetContext(
        self: *DFlash2CpuSession,
        tapped_hidden: []const f32,
        count: usize,
        save_undo: bool,
    ) DFlash2Error!void {
        if (count == 0) return;
        const cfg = self.weights.config;
        const d = cfg.hidden_size;
        const fc_in = cfg.fcInDim();
        const kv_dim = cfg.kvDim();
        const n_kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;

        if (tapped_hidden.len != count * fc_in) return error.InvalidShape;
        if (save_undo and (count > cfg.block_size or count > self.ring_cap)) return error.InvalidBlockSize;

        if (save_undo) {
            self.undo_base_ctx_len = self.ctx_len;
            self.undo_count = count;
            for (0..cfg.num_hidden_layers) |li| {
                const ring = &self.kv_rings[li];
                for (0..count) |t| {
                    const slot = (self.ctx_len + t) % self.ring_cap;
                    @memcpy(ring.k_backup[t * kv_dim ..][0..kv_dim], ring.k_ring[slot * kv_dim ..][0..kv_dim]);
                    @memcpy(ring.v_backup[t * kv_dim ..][0..kv_dim], ring.v_ring[slot * kv_dim ..][0..kv_dim]);
                }
            }
        } else {
            self.undo_base_ctx_len = null;
            self.undo_count = 0;
        }

        const ctx_proj = try self.allocator.alloc(f32, d);
        defer self.allocator.free(ctx_proj);
        const ctx_norm = try self.allocator.alloc(f32, d);
        defer self.allocator.free(ctx_norm);
        const k_tmp = try self.allocator.alloc(f32, kv_dim);
        defer self.allocator.free(k_tmp);
        const v_tmp = try self.allocator.alloc(f32, kv_dim);
        defer self.allocator.free(v_tmp);

        for (0..count) |t| {
            const tap_row = tapped_hidden[t * fc_in ..][0..fc_in];
            gdn_cpu.matvecF64(tap_row, self.weights.fc, ctx_proj, d, fc_in);
            gdn_cpu.rmsNormF64(ctx_proj, self.weights.hidden_norm, ctx_norm, cfg.rms_norm_eps);

            const pos = self.ctx_len + t;
            const slot = pos % self.ring_cap;

            for (self.weights.layers, 0..) |*lw, li| {
                gdn_cpu.matvecF64(ctx_norm, lw.k_proj, k_tmp, kv_dim, d);
                gdn_cpu.matvecF64(ctx_norm, lw.v_proj, v_tmp, kv_dim, d);
                for (0..n_kv) |h| {
                    gdn_cpu.rmsNormF64(k_tmp[h * hd ..][0..hd], lw.k_norm, k_tmp[h * hd ..][0..hd], cfg.rms_norm_eps);
                }
                gdn_cpu.applyPartialRopeInPlace(k_tmp, n_kv, hd, hd, pos, cfg.rope_theta);

                const ring = &self.kv_rings[li];
                @memcpy(ring.k_ring[slot * kv_dim ..][0..kv_dim], k_tmp);
                @memcpy(ring.v_ring[slot * kv_dim ..][0..kv_dim], v_tmp);
            }
        }

        self.ctx_len += count;
    }

    /// Commits the first `keep_count` tokens (`keep_count in [0..undo_count]`) of the most recent
    /// `save_undo=true` ingestion and restores any overwritten ring slots beyond `base + keep_count`!
    pub fn rollbackToAccepted(self: *DFlash2CpuSession, keep_count: usize) DFlash2Error!void {
        const base = self.undo_base_ctx_len orelse return error.InvalidRollback;
        if (keep_count > self.undo_count) return error.InvalidRollback;

        const kv_dim = self.weights.config.kvDim();
        for (self.kv_rings) |*ring| {
            var t: usize = keep_count;
            while (t < self.undo_count) : (t += 1) {
                const slot = (base + t) % self.ring_cap;
                @memcpy(ring.k_ring[slot * kv_dim ..][0..kv_dim], ring.k_backup[t * kv_dim ..][0..kv_dim]);
                @memcpy(ring.v_ring[slot * kv_dim ..][0..kv_dim], ring.v_backup[t * kv_dim ..][0..kv_dim]);
            }
        }
        self.ctx_len = base + keep_count;
        self.undo_base_ctx_len = null;
        self.undo_count = 0;
    }

    pub fn draftStep(
        self: *DFlash2CpuSession,
        anchor_tok: u32,
        target_embed_f32: []const f32,
        target_lm_head_f32: []const f32,
        sampling: ?SamplingConfig,
        rng: ?*SplitMix64,
    ) DFlash2Error!DFlash2DraftResult {
        const cfg = self.weights.config;
        if (anchor_tok >= cfg.vocab_size) return error.InvalidTokenId;
        const b = cfg.block_size;
        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const n_heads = cfg.num_attention_heads;
        const n_kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();
        const cproj = cfg.convProjOutDim();
        const dl = cfg.draftLen();

        // 1. Embed block [anchor_tok, mask, ..., mask]
        for (0..b) |t| {
            const tok: u32 = if (t == 0) anchor_tok else cfg.mask_token_id;
            @memcpy(self.x_buf[t * d ..][0..d], target_embed_f32[@as(usize, tok) * d ..][0..d]);
        }

        // 2. 5-layer Qwen3 non-causal sliding-window stack with 2-tap grouped dynamic causal conv
        const gqa = n_heads / n_kv;
        const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));
        const win_len: usize = @min(self.ctx_len, self.ring_cap);
        const win_start = self.ctx_len - win_len;
        const total_kv = win_len + b;

        for (self.weights.layers, 0..) |*lw, li| {
            // 2a. input_layernorm -> attention_conv pre
            for (0..b) |t| {
                gdn_cpu.rmsNormF64(self.x_buf[t * d ..][0..d], lw.input_layernorm, self.normed[t * d ..][0..d], cfg.rms_norm_eps);
                gdn_cpu.matvecF64(self.normed[t * d ..][0..d], lw.attn_conv_proj, self.conv_delta[t * cproj ..][0..cproj], cproj, d);
            }
            applyDynConv2Cpu(self.normed, lw.attn_conv_base, self.conv_delta, null, self.conv_pre, b, d, cfg.conv_group_size, 0);

            // 2b. Q/K/V proj + QK-RMSNorm + full-dim RoPE at [ctx_len .. ctx_len + B)
            for (0..b) |t| {
                const xp = self.conv_pre[t * d ..][0..d];
                const q_row = self.q_buf[t * q_dim ..][0..q_dim];
                const k_row = self.k_noise[t * kv_dim ..][0..kv_dim];
                const v_row = self.v_noise[t * kv_dim ..][0..kv_dim];
                gdn_cpu.matvecF64(xp, lw.q_proj, q_row, q_dim, d);
                gdn_cpu.matvecF64(xp, lw.k_proj, k_row, kv_dim, d);
                gdn_cpu.matvecF64(xp, lw.v_proj, v_row, kv_dim, d);
                for (0..n_heads) |h| gdn_cpu.rmsNormF64(q_row[h * hd ..][0..hd], lw.q_norm, q_row[h * hd ..][0..hd], cfg.rms_norm_eps);
                for (0..n_kv) |h| gdn_cpu.rmsNormF64(k_row[h * hd ..][0..hd], lw.k_norm, k_row[h * hd ..][0..hd], cfg.rms_norm_eps);
                gdn_cpu.applyPartialRopeInPlace(q_row, n_heads, hd, hd, self.ctx_len + t, cfg.rope_theta);
                gdn_cpu.applyPartialRopeInPlace(k_row, n_kv, hd, hd, self.ctx_len + t, cfg.rope_theta);
            }

            // 2c. Non-causal GQA SDPA over [ctx_kv_ring, noise_kv]
            const ring = &self.kv_rings[li];
            for (0..b) |q_pos| {
                for (0..n_heads) |h_q| {
                    const h_kv = h_q / gqa;
                    const q_h = self.q_buf[(q_pos * n_heads + h_q) * hd ..][0..hd];
                    const out_h = self.attn_out[(q_pos * n_heads + h_q) * hd ..][0..hd];

                    var max_s: f64 = -std.math.inf(f64);
                    var sum_e: f64 = 0.0;
                    var acc: [256]f64 = undefined;
                    @memset(acc[0..hd], 0.0);

                    for (0..total_kv) |t| {
                        const k_t = if (t < win_len) blk: {
                            const slot = (win_start + t) % self.ring_cap;
                            break :blk ring.k_ring[(slot * n_kv + h_kv) * hd ..][0..hd];
                        } else self.k_noise[((t - win_len) * n_kv + h_kv) * hd ..][0..hd];

                        const v_t = if (t < win_len) blk: {
                            const slot = (win_start + t) % self.ring_cap;
                            break :blk ring.v_ring[(slot * n_kv + h_kv) * hd ..][0..hd];
                        } else self.v_noise[((t - win_len) * n_kv + h_kv) * hd ..][0..hd];

                        var dot: f64 = 0.0;
                        for (0..hd) |i| dot += @as(f64, q_h[i]) * @as(f64, k_t[i]);
                        const s = dot * scale;
                        if (s > max_s) {
                            const corr = if (std.math.isFinite(max_s)) @exp(max_s - s) else 0.0;
                            sum_e = sum_e * corr + 1.0;
                            for (0..hd) |i| acc[i] = acc[i] * corr + @as(f64, v_t[i]);
                            max_s = s;
                        } else {
                            const wt = @exp(s - max_s);
                            sum_e += wt;
                            for (0..hd) |i| acc[i] += wt * @as(f64, v_t[i]);
                        }
                    }
                    const inv_s = 1.0 / sum_e;
                    for (0..hd) |i| out_h[i] = @floatCast(acc[i] * inv_s);
                }
            }

            // 2d. o_proj -> attention_conv post + residual
            for (0..b) |t| {
                gdn_cpu.matvecF64(self.attn_out[t * q_dim ..][0..q_dim], lw.o_proj, self.sub_out[t * d ..][0..d], d, q_dim);
            }
            applyDynConv2Cpu(self.sub_out, lw.attn_conv_base, self.conv_delta, self.x_buf, self.x_buf, b, d, cfg.conv_group_size, 1);

            // 2e. post_attention_layernorm -> mlp_conv pre -> SwiGLU -> mlp_conv post + residual
            for (0..b) |t| {
                gdn_cpu.rmsNormF64(self.x_buf[t * d ..][0..d], lw.post_attention_layernorm, self.normed[t * d ..][0..d], cfg.rms_norm_eps);
                gdn_cpu.matvecF64(self.normed[t * d ..][0..d], lw.mlp_conv_proj, self.conv_delta[t * cproj ..][0..cproj], cproj, d);
            }
            applyDynConv2Cpu(self.normed, lw.mlp_conv_base, self.conv_delta, null, self.conv_pre, b, d, cfg.conv_group_size, 0);

            for (0..b) |t| {
                const xp = self.conv_pre[t * d ..][0..d];
                const fg = self.ffn_gate[t * ff ..][0..ff];
                const fu = self.ffn_up[t * ff ..][0..ff];
                gdn_cpu.matvecF64(xp, lw.gate_proj, fg, ff, d);
                gdn_cpu.matvecF64(xp, lw.up_proj, fu, ff, d);
                for (0..ff) |i| fg[i] = @floatCast(gdn_cpu.siluF64(@as(f64, fg[i])) * @as(f64, fu[i]));
                gdn_cpu.matvecF64(fg, lw.down_proj, self.sub_out[t * d ..][0..d], d, ff);
            }
            applyDynConv2Cpu(self.sub_out, lw.mlp_conv_base, self.conv_delta, self.x_buf, self.x_buf, b, d, cfg.conv_group_size, 1);
        }

        // 3. Final RMSNorm
        for (0..b) |t| {
            gdn_cpu.rmsNormF64(self.x_buf[t * d ..][0..d], self.weights.norm, self.final_hidden[t * d ..][0..d], cfg.rms_norm_eps);
        }

        // 4. Shared lm_head + top_k + selector hidden_projection over noise positions [1..B-1]
        for (0..dl) |j| {
            const h_row = self.final_hidden[(j + 1) * d ..][0..d];
            const log_row = self.unary_logits[j * cfg.vocab_size ..][0..cfg.vocab_size];
            gdn_cpu.matvecF64(h_row, target_lm_head_f32, log_row, cfg.vocab_size, d);
            extractTopKCpu(
                log_row,
                self.topk_ids[j * cfg.selector_top_k ..][0..cfg.selector_top_k],
                self.topk_vals[j * cfg.selector_top_k ..][0..cfg.selector_top_k],
                cfg.selector_top_k,
            );
            gdn_cpu.matvecF64(
                h_row,
                self.weights.selector_hidden_proj,
                self.sel_h[j * cfg.selector_rank ..][0..cfg.selector_rank],
                cfg.selector_rank,
                d,
            );
        }

        // 5. Pairwise path selector walk
        const pred_cb = CodebookTable{ .f32 = .{
            .data = self.weights.predecessor_codebook,
            .rows = cfg.vocab_size,
            .cols = cfg.selector_rank,
        } };
        const succ_cb = CodebookTable{ .f32 = .{
            .data = self.weights.successor_codebook,
            .rows = cfg.vocab_size,
            .cols = cfg.selector_rank,
        } };
        return runPairwisePathSelector(
            self.allocator,
            anchor_tok,
            dl,
            cfg.selector_top_k,
            cfg.selector_rank,
            self.topk_ids,
            self.topk_vals,
            self.sel_h,
            &pred_cb,
            &succ_cb,
            sampling,
            rng,
        );
    }
};

fn applyDynConv2Cpu(
    x: []const f32,
    base_kernel: []const f32,
    delta: []const f32,
    residual: ?[]const f32,
    out: []f32,
    seq_len: usize,
    hidden_size: usize,
    group_size: usize,
    stage: usize,
) void {
    const num_groups = hidden_size / group_size;
    const base_s = stage * 2 * hidden_size;
    // Iterate backwards over t if aliasing `out == residual` (safe since `x` never aliases `out`).
    for (0..seq_len) |t| {
        const delta_s = (t * 4 + stage * 2) * num_groups;
        const row_off = t * hidden_size;
        for (0..hidden_size) |c| {
            const g = c / group_size;
            const w0: f64 = @as(f64, base_kernel[base_s + c]) + @as(f64, delta[delta_s + g]);
            const w1: f64 = @as(f64, base_kernel[base_s + hidden_size + c]) + @as(f64, delta[delta_s + num_groups + g]);
            var acc: f64 = w0 * @as(f64, x[row_off + c]);
            if (t > 0) {
                acc += w1 * @as(f64, x[row_off - hidden_size + c]);
            }
            if (residual) |res| {
                acc += @as(f64, res[row_off + c]);
            }
            out[row_off + c] = @floatCast(acc);
        }
    }
}

fn extractTopKCpu(logits: []const f32, out_ids: []u32, out_vals: []f32, top_k: usize) void {
    for (0..top_k) |i| {
        out_vals[i] = -std.math.inf(f32);
        out_ids[i] = std.math.maxInt(u32);
    }
    for (logits, 0..) |lv, idx| {
        const v: u32 = @intCast(idx);
        const tail_v = out_vals[top_k - 1];
        const tail_id = out_ids[top_k - 1];
        if (lv < tail_v or (lv == tail_v and v >= tail_id)) continue;

        var pos: usize = top_k - 1;
        while (pos > 0) {
            const pv = out_vals[pos - 1];
            const pid = out_ids[pos - 1];
            if (lv > pv or (lv == pv and v < pid)) {
                out_vals[pos] = pv;
                out_ids[pos] = pid;
                pos -= 1;
            } else {
                break;
            }
        }
        out_vals[pos] = lv;
        out_ids[pos] = v;
    }
}

// ============================================================================
// 7. Metal 4 GPU Engine (`DFlash2MetalSession`) — Single-CommandBuffer B = 8
// ============================================================================

pub const TargetEmbedRef = union(enum) {
    f32: BufferSlice,
    f16: BufferSlice,
    affine_u8_g64: struct {
        weight: BufferSlice,
        scales: BufferSlice,
        biases: BufferSlice,
    },
    cpu_fn: struct {
        ctx: *const anyopaque,
        dequant_fn: *const fn (ctx: *const anyopaque, tokens: []const u32, out_f32: []f32) void,
    },
};

pub const TargetSharedRef = struct {
    embed_tokens: TargetEmbedRef,
    lm_head: ?*const MetalLinearWeight,
};

pub const MAX_DFLASH2_PREFIX_CHECKPOINTS: usize = 4;

const MetalKvRing = struct {
    k_ring: Buffer, // [ring_cap, kv_dim] f16 (or f32 in strict parity mode)
    v_ring: Buffer, // [ring_cap, kv_dim] f16 (or f32 in strict parity mode)
    k_backup: Buffer, // [block_size, kv_dim] f16 (or f32 in strict parity mode)
    v_backup: Buffer, // [block_size, kv_dim] f16 (or f32 in strict parity mode)
    k_ckpts: [MAX_DFLASH2_PREFIX_CHECKPOINTS]?Buffer = @splat(null), // lazy prefix checkpoints [ring_cap, kv_dim]
    v_ckpts: [MAX_DFLASH2_PREFIX_CHECKPOINTS]?Buffer = @splat(null), // lazy prefix checkpoints [ring_cap, kv_dim]

    fn init(device: *Device, ring_cap: usize, kv_dim: usize, max_undo: usize, kv_elem_bytes: usize) MetalError!MetalKvRing {
        const ring_bytes = ring_cap * kv_dim * kv_elem_bytes;
        const undo_bytes = max_undo * kv_dim * kv_elem_bytes;
        var k_ring = try device.allocPrivate(ring_bytes);
        errdefer k_ring.deinit();
        var v_ring = try device.allocPrivate(ring_bytes);
        errdefer v_ring.deinit();
        var k_backup = try device.allocPrivate(undo_bytes);
        errdefer k_backup.deinit();
        const v_backup = try device.allocPrivate(undo_bytes);
        return .{
            .k_ring = k_ring,
            .v_ring = v_ring,
            .k_backup = k_backup,
            .v_backup = v_backup,
        };
    }

    fn deinit(self: *MetalKvRing) void {
        for (&self.v_ckpts) |*b| {
            if (b.*) |*buf| buf.deinit();
        }
        for (&self.k_ckpts) |*b| {
            if (b.*) |*buf| buf.deinit();
        }
        self.v_backup.deinit();
        self.k_backup.deinit();
        self.v_ring.deinit();
        self.k_ring.deinit();
    }
};

pub const DFlash2PrefixCheckpoint = struct {
    saved_ctx_len: usize = 0,
    valid: bool = false,
};

/// Active vocabulary subset for DFlash-2's *draft* `lm_head` + GPU `TopK`.
/// Target verification always runs over the full vocabulary, so truncating the draft head
/// is 100% lossless for both greedy and stochastic speculative decoding.
/// When `prefix_len > 0 and prefix_len < vocab_size`, DFlash-2 scores rows `[0 .. prefix_len)`
/// and optionally a compact special-token tail `[tail_start .. vocab_size)` (e.g. EOS/chat/think
/// tags at `247808..248320`) concurrently in the same compute encoder.
pub const DFlash2DraftVocabWindow = struct {
    prefix_len: usize = 0,
    tail_start: usize = 0,

    pub const full: DFlash2DraftVocabWindow = .{};
};

/// 3-tier adaptive draft-vocab controller (`65,536` -> `131,072` -> full `vocab_size`) with a
/// 256-aligned special-token tail (`[247808..248320)` on 248K Qwen3.8/Qwen4 vocabs) so EOS,
/// `<|im_end|>`, `<think>`, `</think>`, and `<tool_call>` remain draftable even in compact mode.
pub const AdaptiveDraftVocabController = struct {
    pub const COMPACT_PREFIX: usize = 65_536;
    pub const MEDIUM_PREFIX: usize = 131_072;
    pub const MIN_SUBSET_VOCAB: usize = 98_304;
    pub const DEFAULT_TAIL_ROWS: usize = 512;
    pub const MAX_TAIL_ROWS: usize = 4_096;
    pub const PROMPT_TAIL_WINDOW: usize = 64;
    pub const SHRINK_STREAK: usize = 24;

    pub const Tier = enum(u8) {
        compact = 0,
        medium = 1,
        full = 2,
    };

    vocab_size: usize,
    compact_prefix: usize,
    medium_prefix: usize,
    tail_start: usize,
    tier: Tier = .full,
    clean_streak: usize = 0,

    pub fn init(vocab_size: usize, special_tokens: []const u32) AdaptiveDraftVocabController {
        if (vocab_size < MIN_SUBSET_VOCAB) {
            return .{
                .vocab_size = vocab_size,
                .compact_prefix = vocab_size,
                .medium_prefix = vocab_size,
                .tail_start = vocab_size,
                .tier = .full,
            };
        }
        const compact_prefix: usize = COMPACT_PREFIX;
        var tail_start: usize = std.mem.alignBackward(usize, vocab_size -| DEFAULT_TAIL_ROWS, 256);
        for (special_tokens) |sp| {
            const sp_u: usize = sp;
            if (sp_u >= compact_prefix and sp_u < vocab_size and (vocab_size - sp_u) <= MAX_TAIL_ROWS) {
                tail_start = @min(tail_start, std.mem.alignBackward(usize, sp_u, 256));
            }
        }
        if (tail_start < compact_prefix or tail_start >= vocab_size or (vocab_size - tail_start) > MAX_TAIL_ROWS) {
            tail_start = vocab_size;
        }
        const medium_prefix: usize = if (MEDIUM_PREFIX < tail_start and MEDIUM_PREFIX + DEFAULT_TAIL_ROWS < vocab_size)
            MEDIUM_PREFIX
        else
            vocab_size;
        return .{
            .vocab_size = vocab_size,
            .compact_prefix = compact_prefix,
            .medium_prefix = medium_prefix,
            .tail_start = tail_start,
            .tier = .compact,
        };
    }

    pub fn observePromptTail(self: *AdaptiveDraftVocabController, prompt: []const u32) void {
        if (self.compact_prefix >= self.vocab_size) return;
        self.tier = .compact;
        self.clean_streak = 0;
        const start = if (prompt.len > PROMPT_TAIL_WINDOW) prompt.len - PROMPT_TAIL_WINDOW else 0;
        for (prompt[start..]) |tok| {
            self.observeToken(tok);
        }
    }

    pub fn observeToken(self: *AdaptiveDraftVocabController, tok: u32) void {
        if (self.compact_prefix >= self.vocab_size) return;
        const t: usize = tok;
        const in_tail = (self.tail_start < self.vocab_size) and (t >= self.tail_start and t < self.vocab_size);
        const in_compact = (t < self.compact_prefix) or in_tail;
        const has_medium = self.medium_prefix < self.vocab_size;
        const in_medium = (t < self.medium_prefix) or in_tail;

        switch (self.tier) {
            .compact => {
                if (in_compact) {
                    self.clean_streak = @min(self.clean_streak + 1, 1024);
                } else if (has_medium and in_medium) {
                    self.tier = .medium;
                    self.clean_streak = 0;
                } else {
                    self.tier = .full;
                    self.clean_streak = 0;
                }
            },
            .medium => {
                if (!in_medium) {
                    self.tier = .full;
                    self.clean_streak = 0;
                } else if (in_compact) {
                    self.clean_streak += 1;
                    if (self.clean_streak >= SHRINK_STREAK) {
                        self.tier = .compact;
                        self.clean_streak = 0;
                    }
                } else {
                    self.clean_streak = 0;
                }
            },
            .full => {
                if (in_compact or (has_medium and in_medium)) {
                    self.clean_streak += 1;
                    if (self.clean_streak >= SHRINK_STREAK) {
                        self.tier = if (has_medium) .medium else .compact;
                        self.clean_streak = 0;
                    }
                } else {
                    self.clean_streak = 0;
                }
            },
        }
    }

    pub fn currentWindow(self: AdaptiveDraftVocabController) DFlash2DraftVocabWindow {
        if (self.compact_prefix >= self.vocab_size) return .full;
        return switch (self.tier) {
            .compact => .{ .prefix_len = self.compact_prefix, .tail_start = self.tail_start },
            .medium => if (self.medium_prefix < self.vocab_size)
                .{ .prefix_len = self.medium_prefix, .tail_start = self.tail_start }
            else
                .full,
            .full => .full,
        };
    }
};

pub const DFlash2SessionOptions = struct {
    /// Override KV ring capacity (defaults to `config.sliding_window`, e.g. `2048`).
    ring_cap_override: ?usize = null,
    /// Override runtime draft block size (`2..MAX_DFLASH2_BLOCK`, defaults to `config.block_size`).
    block_size_override: ?usize = null,
    /// Maximum context tokens processed per GPU chunk in `ingestTargetContext`.
    max_ctx_chunk: usize = 256,
    /// Allocate full `[B - 1, vocab_size]` logits buffer for `draftStep` with target `lm_head`.
    allocate_logits_buffer: bool = true,
    /// Store DFlash-2's KV ring & prefix checkpoint in FP16 (`null` defaults to `true` for `.i8`
    /// production sessions and `false` for strict `.f32` parity tests).
    kv_f16: ?bool = null,
};

pub const DFlash2MetalSession = struct {
    allocator: std.mem.Allocator,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    qwen38_kernels: *const Qwen38KernelLib,
    int8_kernels: ?*const Int8KernelLib,
    dflash2_kernels: *const DFlash2KernelLib,
    weights: *const DFlash2MetalWeights,
    block_size: usize,
    ring_cap: usize,
    max_ctx_chunk: usize,
    kv_f16: bool,
    ctx_len: usize = 0,
    stashed_tap_count: usize = 0,
    in_flight_stash_cmd: ?metal.CommandBuffer = null,
    undo_base_ctx_len: ?usize = null,
    undo_count: usize = 0,
    draft_vocab_window: DFlash2DraftVocabWindow = .full,
    prefix_checkpoints: [MAX_DFLASH2_PREFIX_CHECKPOINTS]DFlash2PrefixCheckpoint = @splat(.{}),

    kv_rings: []MetalKvRing,

    // Context ingestion scratch (for up to `max_ctx_chunk` tokens)
    ctx_taps_buf: Buffer, // shared [max_ctx_chunk, fcInDim] f32
    ctx_taps_f16: ?Buffer, // private [max_ctx_chunk, fcInDim] f16 (NAX W8A16)
    ctx_proj_buf: Buffer, // private [max_ctx_chunk, D] f32
    ctx_norm_buf: Buffer, // private [max_ctx_chunk, D] f32
    ctx_norm_f16: ?Buffer, // private [max_ctx_chunk, D] f16 (NAX W8A16)
    ctx_k_buf: Buffer, // private [max_ctx_chunk, kvDim] f32
    ctx_v_buf: Buffer, // private [max_ctx_chunk, kvDim] f32

    // Draft block B = block_size scratch (shared for small I/O, private for intermediates)
    tok_buf: Buffer, // shared [B] u32
    x_buf: Buffer, // shared [B, D] f32 (also allows direct pre-embedded smoke forward)
    normed_buf: Buffer, // shared [B, D] f32 (final_hidden readable after forward)
    core_f16: ?Buffer, // private [max(16, B), max(D, qDim, FF)] f16 (static-slice NAX W8A16)
    core_ff_f16: ?Buffer, // private [max(16, B), FF] f16 (fused SwiGLU -> down_proj NAX W8A16)
    conv_delta_buf: Buffer, // private [B, convProjOutDim] f32
    conv_pre_buf: Buffer, // private [B, D] f32
    q_buf: Buffer, // private [B, qDim] f32
    k_noise_buf: Buffer, // private [B, kvDim] f32
    v_noise_buf: Buffer, // private [B, kvDim] f32
    attn_out_buf: Buffer, // private [B, qDim] f32
    swa_partial_o: ?Buffer, // private [MAX_DFLASH2_SWA_SPLITS, B, qDim] f32 (NAX Split-KV)
    swa_partial_ml: ?Buffer, // private [MAX_DFLASH2_SWA_SPLITS, B, n_heads, 2] f32 (NAX Split-KV)
    sub_out_buf: Buffer, // private [B, D] f32
    ffn_gate_buf: Buffer, // private [B, FF] f32
    ffn_up_buf: Buffer, // private [B, FF] f32
    logits_buf: ?Buffer, // shared [B - 1, vocab_size] f32 (optional)
    lm_x_rot: ?Buffer, // private [B - 1, D] f32 (pre-rotated HINT8 lm_head scratch)
    lm_x_i8: ?Buffer, // private [align16(B - 1), D] i8 (W8A8 NAX HINT8 lm_head scratch)
    lm_x_scales: ?Buffer, // private [D / 256, align16(B - 1)] f32
    topk_part_ids_buf: Buffer, // private [B - 1, MAX_DFLASH2_TOPK_SPLITS, top_k] u32
    topk_part_vals_buf: Buffer, // private [B - 1, MAX_DFLASH2_TOPK_SPLITS, top_k] f32
    topk_ids_buf: Buffer, // shared [B - 1, top_k] u32
    topk_vals_buf: Buffer, // shared [B - 1, top_k] f32
    sel_h_buf: Buffer, // shared [B - 1, selector_rank] f32

    pub fn init(
        allocator: std.mem.Allocator,
        device: *Device,
        photon_kernels: *const PhotonKernelLib,
        qwen38_kernels: *const Qwen38KernelLib,
        int8_kernels: ?*const Int8KernelLib,
        dflash2_kernels: *const DFlash2KernelLib,
        weights: *const DFlash2MetalWeights,
        opts: DFlash2SessionOptions,
    ) DFlash2Error!DFlash2MetalSession {
        const cfg = weights.config;
        try cfg.validate();

        const b = opts.block_size_override orelse cfg.block_size;
        if (b < 2 or b > MAX_DFLASH2_BLOCK) return error.InvalidBlockSize;
        const ring_cap = opts.ring_cap_override orelse cfg.sliding_window;
        if (ring_cap < b) return error.InvalidConfig;
        const max_ctx_chunk: usize = @min(@max(opts.max_ctx_chunk, b), ring_cap);

        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();
        const cproj = cfg.convProjOutDim();
        const dl = b - 1;

        const kv_f16 = opts.kv_f16 orelse (weights.precision != .f32);
        const kv_elem_bytes: usize = if (kv_f16) @sizeOf(u16) else @sizeOf(f32);

        const kv_rings = try allocator.alloc(MetalKvRing, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (kv_rings[0..built]) |*r| r.deinit();
            allocator.free(kv_rings);
        }
        for (0..cfg.num_hidden_layers) |li| {
            kv_rings[li] = try MetalKvRing.init(device, ring_cap, kv_dim, b, kv_elem_bytes);
            built += 1;
        }

        const use_nax_f16 = weights.precision == .i8 and if (int8_kernels) |ik| ik.hasNaxF16() else false;

        var ctx_taps_buf = try device.allocShared(max_ctx_chunk * cfg.fcInDim() * @sizeOf(f32));
        errdefer ctx_taps_buf.deinit();
        var ctx_taps_f16: ?Buffer = if (use_nax_f16)
            try device.allocPrivate(max_ctx_chunk * cfg.fcInDim() * @sizeOf(u16))
        else
            null;
        errdefer if (ctx_taps_f16) |*buf| buf.deinit();
        var ctx_proj_buf = try device.allocPrivate(max_ctx_chunk * d * @sizeOf(f32));
        errdefer ctx_proj_buf.deinit();
        var ctx_norm_buf = try device.allocPrivate(max_ctx_chunk * d * @sizeOf(f32));
        errdefer ctx_norm_buf.deinit();
        var ctx_norm_f16: ?Buffer = if (use_nax_f16)
            try device.allocPrivate(max_ctx_chunk * d * @sizeOf(u16))
        else
            null;
        errdefer if (ctx_norm_f16) |*buf| buf.deinit();
        var ctx_k_buf = try device.allocPrivate(cfg.num_hidden_layers * max_ctx_chunk * kv_dim * @sizeOf(f32));
        errdefer ctx_k_buf.deinit();
        var ctx_v_buf = try device.allocPrivate(cfg.num_hidden_layers * max_ctx_chunk * kv_dim * @sizeOf(f32));
        errdefer ctx_v_buf.deinit();

        var tok_buf = try device.allocShared(b * @sizeOf(u32));
        errdefer tok_buf.deinit();
        {
            const tok_init = try tok_buf.asSliceMut(u32);
            tok_init[0] = 0;
            for (1..b) |t| tok_init[t] = cfg.mask_token_id;
        }
        var x_buf = try device.allocShared(b * d * @sizeOf(f32));
        errdefer x_buf.deinit();
        var normed_buf = try device.allocShared(b * d * @sizeOf(f32));
        errdefer normed_buf.deinit();
        const core_f16_rows = @max(@as(usize, 16), b);
        var core_f16: ?Buffer = if (use_nax_f16)
            try device.allocPrivate(core_f16_rows * @max(@max(d, q_dim), ff) * @sizeOf(u16))
        else
            null;
        errdefer if (core_f16) |*buf| buf.deinit();
        var core_ff_f16: ?Buffer = if (use_nax_f16)
            try device.allocPrivate(core_f16_rows * ff * @sizeOf(u16))
        else
            null;
        errdefer if (core_ff_f16) |*buf| buf.deinit();
        var conv_delta_buf = try device.allocPrivate(b * cproj * @sizeOf(f32));
        errdefer conv_delta_buf.deinit();
        var conv_pre_buf = try device.allocPrivate(b * d * @sizeOf(f32));
        errdefer conv_pre_buf.deinit();
        var q_buf = try device.allocPrivate(b * q_dim * @sizeOf(f32));
        errdefer q_buf.deinit();
        var k_noise_buf = try device.allocPrivate(b * kv_dim * @sizeOf(f32));
        errdefer k_noise_buf.deinit();
        var v_noise_buf = try device.allocPrivate(b * kv_dim * @sizeOf(f32));
        errdefer v_noise_buf.deinit();
        var attn_out_buf = try device.allocPrivate(b * q_dim * @sizeOf(f32));
        errdefer attn_out_buf.deinit();
        const use_nax_swa = kv_f16 and (cfg.head_dim == 128) and dflash2_kernels.hasNaxSdpa();
        var swa_partial_o: ?Buffer = if (use_nax_swa)
            try device.allocPrivate(MAX_DFLASH2_SWA_SPLITS * b * q_dim * @sizeOf(f32))
        else
            null;
        errdefer if (swa_partial_o) |*buf| buf.deinit();
        var swa_partial_ml: ?Buffer = if (use_nax_swa)
            try device.allocPrivate(MAX_DFLASH2_SWA_SPLITS * b * cfg.num_attention_heads * 2 * @sizeOf(f32))
        else
            null;
        errdefer if (swa_partial_ml) |*buf| buf.deinit();
        var sub_out_buf = try device.allocPrivate(b * d * @sizeOf(f32));
        errdefer sub_out_buf.deinit();
        var ffn_gate_buf = try device.allocPrivate(b * ff * @sizeOf(f32));
        errdefer ffn_gate_buf.deinit();
        var ffn_up_buf = try device.allocPrivate(b * ff * @sizeOf(f32));
        errdefer ffn_up_buf.deinit();

        var logits_buf: ?Buffer = if (opts.allocate_logits_buffer)
            try device.allocShared(dl * cfg.vocab_size * @sizeOf(f32))
        else
            null;
        errdefer if (logits_buf) |*lb| lb.deinit();

        const has_hint8_scratch = opts.allocate_logits_buffer and
            (d % metal.int8_kernels.w8a8_hadamard_block_size) == 0 and
            int8_kernels != null;
        const padded_dl = std.mem.alignForward(usize, dl, 16);
        var lm_x_rot: ?Buffer = if (has_hint8_scratch)
            try device.allocPrivate(dl * d * @sizeOf(f32))
        else
            null;
        errdefer if (lm_x_rot) |*buf| buf.deinit();
        var lm_x_i8: ?Buffer = if (has_hint8_scratch and int8_kernels.?.hasW8A8Nax())
            try device.allocPrivate(padded_dl * d * @sizeOf(i8))
        else
            null;
        errdefer if (lm_x_i8) |*buf| buf.deinit();
        var lm_x_scales: ?Buffer = if (has_hint8_scratch and int8_kernels.?.hasW8A8Nax())
            try device.allocPrivate((d / metal.int8_kernels.w8a8_hadamard_block_size) * padded_dl * @sizeOf(f32))
        else
            null;
        errdefer if (lm_x_scales) |*buf| buf.deinit();

        var topk_part_ids_buf = try device.allocPrivate(dl * MAX_DFLASH2_TOPK_SPLITS * cfg.selector_top_k * @sizeOf(u32));
        errdefer topk_part_ids_buf.deinit();
        var topk_part_vals_buf = try device.allocPrivate(dl * MAX_DFLASH2_TOPK_SPLITS * cfg.selector_top_k * @sizeOf(f32));
        errdefer topk_part_vals_buf.deinit();
        var topk_ids_buf = try device.allocShared(dl * cfg.selector_top_k * @sizeOf(u32));
        errdefer topk_ids_buf.deinit();
        var topk_vals_buf = try device.allocShared(dl * cfg.selector_top_k * @sizeOf(f32));
        errdefer topk_vals_buf.deinit();
        const sel_h_buf = try device.allocShared(dl * cfg.selector_rank * @sizeOf(f32));

        return .{
            .allocator = allocator,
            .device = device,
            .photon_kernels = photon_kernels,
            .qwen38_kernels = qwen38_kernels,
            .int8_kernels = int8_kernels,
            .dflash2_kernels = dflash2_kernels,
            .weights = weights,
            .block_size = b,
            .ring_cap = ring_cap,
            .max_ctx_chunk = max_ctx_chunk,
            .kv_f16 = kv_f16,
            .kv_rings = kv_rings,
            .ctx_taps_buf = ctx_taps_buf,
            .ctx_taps_f16 = ctx_taps_f16,
            .ctx_proj_buf = ctx_proj_buf,
            .ctx_norm_buf = ctx_norm_buf,
            .ctx_norm_f16 = ctx_norm_f16,
            .ctx_k_buf = ctx_k_buf,
            .ctx_v_buf = ctx_v_buf,
            .tok_buf = tok_buf,
            .x_buf = x_buf,
            .normed_buf = normed_buf,
            .core_f16 = core_f16,
            .core_ff_f16 = core_ff_f16,
            .conv_delta_buf = conv_delta_buf,
            .conv_pre_buf = conv_pre_buf,
            .q_buf = q_buf,
            .k_noise_buf = k_noise_buf,
            .v_noise_buf = v_noise_buf,
            .attn_out_buf = attn_out_buf,
            .swa_partial_o = swa_partial_o,
            .swa_partial_ml = swa_partial_ml,
            .sub_out_buf = sub_out_buf,
            .ffn_gate_buf = ffn_gate_buf,
            .ffn_up_buf = ffn_up_buf,
            .logits_buf = logits_buf,
            .lm_x_rot = lm_x_rot,
            .lm_x_i8 = lm_x_i8,
            .lm_x_scales = lm_x_scales,
            .topk_part_ids_buf = topk_part_ids_buf,
            .topk_part_vals_buf = topk_part_vals_buf,
            .topk_ids_buf = topk_ids_buf,
            .topk_vals_buf = topk_vals_buf,
            .sel_h_buf = sel_h_buf,
        };
    }

    pub fn deinit(self: *DFlash2MetalSession) void {
        self.waitInFlightStash() catch {};
        self.sel_h_buf.deinit();
        self.topk_vals_buf.deinit();
        self.topk_ids_buf.deinit();
        self.topk_part_vals_buf.deinit();
        self.topk_part_ids_buf.deinit();
        if (self.lm_x_scales) |*b| b.deinit();
        if (self.lm_x_i8) |*b| b.deinit();
        if (self.lm_x_rot) |*b| b.deinit();
        if (self.logits_buf) |*lb| lb.deinit();
        self.ffn_up_buf.deinit();
        self.ffn_gate_buf.deinit();
        self.sub_out_buf.deinit();
        if (self.swa_partial_ml) |*buf| buf.deinit();
        if (self.swa_partial_o) |*buf| buf.deinit();
        self.attn_out_buf.deinit();
        self.v_noise_buf.deinit();
        self.k_noise_buf.deinit();
        self.q_buf.deinit();
        self.conv_pre_buf.deinit();
        self.conv_delta_buf.deinit();
        if (self.core_ff_f16) |*buf| buf.deinit();
        if (self.core_f16) |*buf| buf.deinit();
        self.normed_buf.deinit();
        self.x_buf.deinit();
        self.tok_buf.deinit();
        self.ctx_v_buf.deinit();
        self.ctx_k_buf.deinit();
        if (self.ctx_norm_f16) |*buf| buf.deinit();
        self.ctx_norm_buf.deinit();
        self.ctx_proj_buf.deinit();
        if (self.ctx_taps_f16) |*buf| buf.deinit();
        self.ctx_taps_buf.deinit();
        for (self.kv_rings) |*r| r.deinit();
        self.allocator.free(self.kv_rings);
    }

    pub fn reset(self: *DFlash2MetalSession) void {
        self.waitInFlightStash() catch {};
        self.ctx_len = 0;
        self.stashed_tap_count = 0;
        self.undo_base_ctx_len = null;
        self.undo_count = 0;
        self.draft_vocab_window = .full;
        for (&self.prefix_checkpoints) |*ckpt| {
            ckpt.valid = false;
            ckpt.saved_ctx_len = 0;
        }
    }

    pub fn setDraftVocabWindow(self: *DFlash2MetalSession, window: DFlash2DraftVocabWindow) void {
        self.draft_vocab_window = window;
    }

    pub fn prefixCheckpointPos(self: *const DFlash2MetalSession) ?usize {
        return self.prefixCheckpointPosAt(0);
    }

    pub fn prefixCheckpointPosAt(self: *const DFlash2MetalSession, slot: usize) ?usize {
        if (slot >= MAX_DFLASH2_PREFIX_CHECKPOINTS) return null;
        if (!self.prefix_checkpoints[slot].valid) return null;
        return self.prefix_checkpoints[slot].saved_ctx_len;
    }

    pub fn savePrefixCheckpoint(self: *DFlash2MetalSession) MetalError!bool {
        return self.savePrefixCheckpointAt(0);
    }

    /// Lazily allocates private backup rings for `slot` (40 MiB in FP16 at 5L x 2048 x 1024)
    /// and blits all layers' live KV rings in ONE GPU command buffer (`< 0.15 ms`).
    pub fn savePrefixCheckpointAt(self: *DFlash2MetalSession, slot: usize) MetalError!bool {
        if (slot >= MAX_DFLASH2_PREFIX_CHECKPOINTS) return false;
        self.prefix_checkpoints[slot].valid = false;
        self.prefix_checkpoints[slot].saved_ctx_len = 0;
        if (self.ctx_len == 0) {
            return false;
        }
        const kv_dim = self.weights.config.kvDim();
        const elem_bytes: usize = if (self.kv_f16) @sizeOf(u16) else @sizeOf(f32);
        const ring_bytes: u64 = @intCast(self.ring_cap * kv_dim * elem_bytes);
        const copy_slots = @min(self.ctx_len, self.ring_cap);
        const copy_bytes: u64 = @intCast(copy_slots * kv_dim * elem_bytes);

        for (self.kv_rings) |*ring| {
            if (ring.k_ckpts[slot] == null) {
                ring.k_ckpts[slot] = try self.device.allocPrivate(ring_bytes);
            }
            if (ring.v_ckpts[slot] == null) {
                ring.v_ckpts[slot] = try self.device.allocPrivate(ring_bytes);
            }
        }

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var blit = try cmd.beginBlitEncoder();
            errdefer blit.end();
            for (self.kv_rings) |*ring| {
                try blit.copy(&ring.k_ring, 0, &ring.k_ckpts[slot].?, 0, copy_bytes);
                try blit.copy(&ring.v_ring, 0, &ring.v_ckpts[slot].?, 0, copy_bytes);
            }
            blit.end();
        }
        _ = try cmd.commitAndWait(null, "dflash2_save_prefix_ckpt");

        self.prefix_checkpoints[slot].saved_ctx_len = self.ctx_len;
        self.prefix_checkpoints[slot].valid = true;
        return true;
    }

    pub fn restorePrefixCheckpoint(self: *DFlash2MetalSession) DFlash2Error!void {
        return self.restorePrefixCheckpointAt(0);
    }

    /// Blits saved KV rings from `slot` back to live rings in ONE GPU command buffer (`< 0.15 ms`),
    /// restoring `self.ctx_len = saved_ctx_len` and clearing any pending undo state.
    pub fn restorePrefixCheckpointAt(self: *DFlash2MetalSession, slot: usize) DFlash2Error!void {
        if (slot >= MAX_DFLASH2_PREFIX_CHECKPOINTS) return error.InvalidConfig;
        if (!self.prefix_checkpoints[slot].valid or self.prefix_checkpoints[slot].saved_ctx_len == 0) {
            return error.InvalidConfig;
        }
        const saved_len = self.prefix_checkpoints[slot].saved_ctx_len;
        const kv_dim = self.weights.config.kvDim();
        const elem_bytes: usize = if (self.kv_f16) @sizeOf(u16) else @sizeOf(f32);
        const copy_slots = @min(saved_len, self.ring_cap);
        const copy_bytes: u64 = @intCast(copy_slots * kv_dim * elem_bytes);

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var blit = try cmd.beginBlitEncoder();
            errdefer blit.end();
            for (self.kv_rings) |*ring| {
                const kc = &(ring.k_ckpts[slot] orelse return error.InvalidConfig);
                const vc = &(ring.v_ckpts[slot] orelse return error.InvalidConfig);
                try blit.copy(kc, 0, &ring.k_ring, 0, copy_bytes);
                try blit.copy(vc, 0, &ring.v_ring, 0, copy_bytes);
            }
            blit.end();
        }
        _ = try cmd.commitAndWait(null, "dflash2_restore_prefix_ckpt");

        self.ctx_len = saved_len;
        self.stashed_tap_count = 0;
        self.undo_base_ctx_len = null;
        self.undo_count = 0;
    }

    fn waitInFlightStash(self: *DFlash2MetalSession) MetalError!void {
        if (self.in_flight_stash_cmd) |*cmd| {
            defer {
                cmd.deinit();
                self.in_flight_stash_cmd = null;
            }
            _ = try cmd.wait(null, "dflash2_stash_taps");
        }
    }

    /// Ensures checkpoint backup rings for `slot` are allocated and encodes KV ring copy blits
    /// onto a caller-owned `BlitEncoder` so target + DFlash-2 saves can share ONE command buffer.
    pub fn encodeSavePrefixCheckpointAt(
        self: *DFlash2MetalSession,
        slot: usize,
        blit: *metal.BlitEncoder,
    ) MetalError!bool {
        if (slot >= MAX_DFLASH2_PREFIX_CHECKPOINTS) return false;
        self.prefix_checkpoints[slot].valid = false;
        self.prefix_checkpoints[slot].saved_ctx_len = 0;
        if (self.ctx_len == 0) return false;
        const kv_dim = self.weights.config.kvDim();
        const elem_bytes: usize = if (self.kv_f16) @sizeOf(u16) else @sizeOf(f32);
        const ring_bytes: u64 = @intCast(self.ring_cap * kv_dim * elem_bytes);
        const copy_slots = @min(self.ctx_len, self.ring_cap);
        const copy_bytes: u64 = @intCast(copy_slots * kv_dim * elem_bytes);

        for (self.kv_rings) |*ring| {
            if (ring.k_ckpts[slot] == null) {
                ring.k_ckpts[slot] = try self.device.allocPrivate(ring_bytes);
            }
            if (ring.v_ckpts[slot] == null) {
                ring.v_ckpts[slot] = try self.device.allocPrivate(ring_bytes);
            }
        }
        for (self.kv_rings) |*ring| {
            try blit.copy(&ring.k_ring, 0, &ring.k_ckpts[slot].?, 0, copy_bytes);
            try blit.copy(&ring.v_ring, 0, &ring.v_ckpts[slot].?, 0, copy_bytes);
        }
        return true;
    }

    pub fn finishSavePrefixCheckpointAt(self: *DFlash2MetalSession, slot: usize) void {
        if (slot >= MAX_DFLASH2_PREFIX_CHECKPOINTS) return;
        self.prefix_checkpoints[slot].saved_ctx_len = self.ctx_len;
        self.prefix_checkpoints[slot].valid = true;
    }

    /// Encodes KV ring restore blits from `slot` onto a caller-owned `BlitEncoder` so target +
    /// DFlash-2 restores can share ONE command buffer.
    pub fn encodeRestorePrefixCheckpointAt(
        self: *DFlash2MetalSession,
        slot: usize,
        blit: *metal.BlitEncoder,
    ) DFlash2Error!void {
        if (slot >= MAX_DFLASH2_PREFIX_CHECKPOINTS) return error.InvalidConfig;
        if (!self.prefix_checkpoints[slot].valid or self.prefix_checkpoints[slot].saved_ctx_len == 0) {
            return error.InvalidConfig;
        }
        const saved_len = self.prefix_checkpoints[slot].saved_ctx_len;
        const kv_dim = self.weights.config.kvDim();
        const elem_bytes: usize = if (self.kv_f16) @sizeOf(u16) else @sizeOf(f32);
        const copy_slots = @min(saved_len, self.ring_cap);
        const copy_bytes: u64 = @intCast(copy_slots * kv_dim * elem_bytes);

        for (self.kv_rings) |*ring| {
            const kc = &(ring.k_ckpts[slot] orelse return error.InvalidConfig);
            const vc = &(ring.v_ckpts[slot] orelse return error.InvalidConfig);
            try blit.copy(kc, 0, &ring.k_ring, 0, copy_bytes);
            try blit.copy(vc, 0, &ring.v_ring, 0, copy_bytes);
        }
    }

    pub fn finishRestorePrefixCheckpointAt(self: *DFlash2MetalSession, slot: usize) void {
        if (slot >= MAX_DFLASH2_PREFIX_CHECKPOINTS) return;
        self.waitInFlightStash() catch {};
        self.ctx_len = self.prefix_checkpoints[slot].saved_ctx_len;
        self.stashed_tap_count = 0;
        self.undo_base_ctx_len = null;
        self.undo_count = 0;
    }

    /// Stashes `count` device-resident tapped target hidden rows into `ctx_taps_buf` via an
    /// asynchronous GPU blit (zero CPU wait!) so Suffix hits and skipped `M=1` steps defer
    /// DFlash-2 KV ring ingestion until DFlash-2 actually runs.
    pub fn stashTargetContextGpu(
        self: *DFlash2MetalSession,
        taps_slice: BufferSlice,
        count: usize,
    ) DFlash2Error!void {
        if (count == 0) return;
        const cfg = self.weights.config;
        const row_bytes: u64 = @intCast(cfg.fcInDim() * @sizeOf(f32));
        if (count > self.max_ctx_chunk or count > self.ring_cap) {
            try self.flushStashedTargetContextGpu();
            try self.ingestTargetContextGpu(taps_slice, count, false);
            return;
        }
        if (self.stashed_tap_count + count > self.max_ctx_chunk or self.stashed_tap_count + count > self.ring_cap) {
            try self.flushStashedTargetContextGpu();
        }
        // Release any prior in-flight stash slot (already completed by the preceding target verify CB).
        try self.waitInFlightStash();
        const dst_off: u64 = @as(u64, @intCast(self.stashed_tap_count)) * row_bytes;
        const copy_bytes: u64 = @as(u64, @intCast(count)) * row_bytes;
        var cmd = try self.device.beginCommandBuffer();
        errdefer cmd.deinit();
        try cmd.encodeBlitCopy(taps_slice.buffer, taps_slice.offset, &self.ctx_taps_buf, dst_off, copy_bytes);
        try cmd.commit();
        self.in_flight_stash_cmd = cmd;
        self.stashed_tap_count += count;
    }

    /// Ingests any stashed target hidden rows into DFlash-2's KV rings in chronological order.
    pub fn flushStashedTargetContextGpu(self: *DFlash2MetalSession) DFlash2Error!void {
        if (self.stashed_tap_count == 0) {
            try self.waitInFlightStash();
            return;
        }
        const n = self.stashed_tap_count;
        self.stashed_tap_count = 0;
        errdefer self.stashed_tap_count = n;
        try self.ingestTargetContextGpu(BufferSlice.whole(&self.ctx_taps_buf), n, false);
        try self.waitInFlightStash();
    }

    /// Advances `ctx_len` past tokens that will be overwritten before the sliding window ends
    /// (used for `prompt.len > ring_cap` prefill so earlier tokens skip tap ingestion cleanly).
    pub fn advanceContextLen(self: *DFlash2MetalSession, skip: usize) void {
        if (skip == 0) return;
        self.ctx_len += skip;
        self.undo_base_ctx_len = null;
        self.undo_count = 0;
    }

    pub fn draftLen(self: *const DFlash2MetalSession) usize {
        return self.block_size - 1;
    }

    /// Ingests host-side tapped target hidden states `[count, num_taps * D]` into the 5-layer GPU KV ring.
    pub fn ingestTargetContextHost(
        self: *DFlash2MetalSession,
        tapped_hidden: []const f32,
        count: usize,
        save_undo: bool,
    ) DFlash2Error!void {
        if (count == 0) return;
        const cfg = self.weights.config;
        const fc_in = cfg.fcInDim();
        if (tapped_hidden.len != count * fc_in) return error.InvalidShape;
        if (save_undo and (count > self.block_size or count > self.ring_cap)) return error.InvalidBlockSize;

        // When not saving undo and count > ring_cap, earlier tokens would be completely overwritten
        // before the sliding window ends; advance ctx_len directly and ingest only the live tail.
        var offset: usize = 0;
        if (!save_undo and count > self.ring_cap) {
            const skip = count - self.ring_cap;
            self.ctx_len += skip;
            self.undo_base_ctx_len = null;
            self.undo_count = 0;
            offset = skip;
        }
        const step_cap: usize = @min(self.max_ctx_chunk, self.ring_cap);
        try self.waitInFlightStash();
        while (offset < count) {
            const take: usize = @min(step_cap, count - offset);
            const dst = try self.ctx_taps_buf.asSliceMut(f32);
            @memcpy(dst[0 .. take * fc_in], tapped_hidden[offset * fc_in .. (offset + take) * fc_in]);
            try self.ingestTargetContextGpu(BufferSlice.whole(&self.ctx_taps_buf), take, save_undo and offset == 0);
            offset += take;
        }
    }

    /// Ingests device-resident tapped target hidden states `[count, num_taps * D]` into the 5-layer KV ring.
    /// Automatically chunks across `min(max_ctx_chunk, ring_cap)` when `save_undo == false` (and skips
    /// evicted prefix rows when `count > ring_cap`) so full prefill chunks ingest in zero-copy GPU passes!
    pub fn ingestTargetContextGpu(
        self: *DFlash2MetalSession,
        taps_slice: BufferSlice,
        count: usize,
        save_undo: bool,
    ) DFlash2Error!void {
        if (count == 0) return;
        const cfg = self.weights.config;
        if (save_undo) {
            if (count > self.block_size or count > self.ring_cap) return error.InvalidBlockSize;
            if (count > self.max_ctx_chunk) return error.InvalidShape;
            return self.ingestTargetContextGpuChunk(taps_slice, count, true);
        }

        const fc_in = cfg.fcInDim();
        const row_bytes: u64 = @intCast(fc_in * @sizeOf(f32));
        var offset: usize = 0;
        if (count > self.ring_cap) {
            const skip = count - self.ring_cap;
            self.advanceContextLen(skip);
            offset = skip;
        }
        const step_cap: usize = @min(self.max_ctx_chunk, self.ring_cap);
        if (offset < count) {
            const prev_ctx_len = self.ctx_len;
            const prev_undo_base = self.undo_base_ctx_len;
            const prev_undo_count = self.undo_count;

            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();
            errdefer {
                self.ctx_len = prev_ctx_len;
                self.undo_base_ctx_len = prev_undo_base;
                self.undo_count = prev_undo_count;
            }

            while (offset < count) {
                const take: usize = @min(step_cap, count - offset);
                const sub_slice = BufferSlice.at(taps_slice.buffer, taps_slice.offset + @as(u64, @intCast(offset)) * row_bytes);
                try self.encodeIngestTargetContextChunk(&enc, sub_slice, take, false);
                self.ctx_len += take;
                offset += take;
            }

            enc.end();
            _ = try cmd.commitAndWait(null, "dflash2_ingest_ctx");
            self.undo_base_ctx_len = null;
            self.undo_count = 0;
        }
    }

    fn encodeIngestLinear(
        self: *const DFlash2MetalSession,
        enc: *ComputeEncoder,
        x: BufferSlice,
        x_f16: ?BufferSlice,
        w: *const MetalLinearWeight,
        out: BufferSlice,
        count: usize,
        n: usize,
        k: usize,
        use_small_m: bool,
    ) MetalError!void {
        if (use_small_m and w.* == .i8 and !w.i8.is_hint8 and w.i8.scheme == .per_row) {
            return self.int8_kernels.?.encodeMatvecPerRowSmallM(
                enc,
                x,
                w.i8.weightsSlice(),
                w.i8.scalesSlice(),
                null,
                out,
                count,
                n,
                k,
            );
        }
        return gdn_metal.encodeLinearDispatch(
            self.photon_kernels,
            self.qwen38_kernels,
            self.int8_kernels,
            enc,
            x,
            x_f16,
            w,
            out,
            count,
            n,
            k,
        );
    }

    const IngestStepper = struct {
        session: *DFlash2MetalSession,
        taps_slice: BufferSlice,
        count: usize,
        save_undo: bool,
        ctx_len_at_ingest: usize,
        use_nax_f16: bool,
        use_small_m: bool,
        stage: u8,

        fn init(
            session: *DFlash2MetalSession,
            taps_slice: BufferSlice,
            count: usize,
            save_undo: bool,
            ctx_len_at_ingest: usize,
        ) DFlash2Error!IngestStepper {
            if (count > session.max_ctx_chunk or count > session.ring_cap) return error.InvalidShape;
            if (save_undo and (count > session.block_size or count > session.ring_cap)) return error.InvalidBlockSize;

            // Use bandwidth-optimal `matvec_i8_per_row_small_m` for M=2..4 (580+ GB/s, zero f16 cast)
            // and NAX FP16 GEMM for M>=5!
            const use_nax_f16 = session.weights.precision == .i8 and
                count >= 5 and
                session.int8_kernels != null and
                session.int8_kernels.?.hasNaxF16() and
                session.ctx_taps_f16 != null and
                session.ctx_norm_f16 != null;
            const use_small_m = session.weights.precision == .i8 and
                !use_nax_f16 and
                count >= 2 and
                count <= 4 and
                session.int8_kernels != null;
            const start_stage: u8 = if (count == 0)
                7
            else if (use_nax_f16 or save_undo)
                0
            else
                1;
            return .{
                .session = session,
                .taps_slice = taps_slice,
                .count = count,
                .save_undo = save_undo,
                .ctx_len_at_ingest = ctx_len_at_ingest,
                .use_nax_f16 = use_nax_f16,
                .use_small_m = use_small_m,
                .stage = start_stage,
            };
        }

        fn layerSlice(self: *const IngestStepper, buf: *const Buffer, li: usize) BufferSlice {
            const kv_dim = self.session.weights.config.kvDim();
            const stride_bytes: u64 = @intCast(self.session.max_ctx_chunk * kv_dim * @sizeOf(f32));
            return BufferSlice.at(buf, @as(u64, @intCast(li)) * stride_bytes);
        }

        /// Encodes one barrier-free concurrent wave of context ingestion and advances `stage`.
        /// Caller emits `enc.memoryBarrier()` after pairing with any disjoint draft dispatches.
        fn encodeOneStage(self: *IngestStepper, enc: *ComputeEncoder) MetalError!bool {
            if (self.stage >= 7) return false;
            const s = self.session;
            const cfg = s.weights.config;
            const d = cfg.hidden_size;
            const fc_in = cfg.fcInDim();
            const kv_dim = cfg.kvDim();
            const n_kv = cfg.num_key_value_heads;
            const hd = cfg.head_dim;
            const ctx_taps_f16_slice: ?BufferSlice = if (self.use_nax_f16) BufferSlice.whole(&s.ctx_taps_f16.?) else null;
            const ctx_norm_f16_slice: ?BufferSlice = if (self.use_nax_f16) BufferSlice.whole(&s.ctx_norm_f16.?) else null;

            switch (self.stage) {
                0 => {
                    if (self.use_nax_f16) {
                        try s.int8_kernels.?.encodeCastF32ToF16(enc, self.taps_slice, ctx_taps_f16_slice.?, self.count * fc_in);
                    }
                    if (self.save_undo) {
                        for (s.kv_rings) |*ring| {
                            if (s.kv_f16) {
                                try s.dflash2_kernels.encodeKvRingOp(
                                    enc,
                                    BufferSlice.whole(&ring.k_ring),
                                    BufferSlice.whole(&ring.v_ring),
                                    BufferSlice.whole(&ring.k_backup),
                                    BufferSlice.whole(&ring.v_backup),
                                    self.count,
                                    n_kv,
                                    hd,
                                    self.ctx_len_at_ingest,
                                    s.ring_cap,
                                    1, // backup f16 ring -> f16 aux
                                );
                            } else {
                                try s.dflash2_kernels.encodeKvRingOpF32(
                                    enc,
                                    BufferSlice.whole(&ring.k_ring),
                                    BufferSlice.whole(&ring.v_ring),
                                    BufferSlice.whole(&ring.k_backup),
                                    BufferSlice.whole(&ring.v_backup),
                                    self.count,
                                    n_kv,
                                    hd,
                                    self.ctx_len_at_ingest,
                                    s.ring_cap,
                                    1,
                                );
                            }
                        }
                    }
                },
                1 => {
                    try s.encodeIngestLinear(
                        enc,
                        self.taps_slice,
                        ctx_taps_f16_slice,
                        &s.weights.fc,
                        BufferSlice.whole(&s.ctx_proj_buf),
                        self.count,
                        d,
                        fc_in,
                        self.use_small_m,
                    );
                },
                2 => {
                    if (self.use_nax_f16) {
                        try s.photon_kernels.encodeRmsNormToF16(
                            enc,
                            BufferSlice.whole(&s.ctx_proj_buf),
                            BufferSlice.whole(&s.weights.hidden_norm),
                            ctx_norm_f16_slice.?,
                            self.count,
                            d,
                            cfg.rms_norm_eps,
                        );
                    } else {
                        try s.photon_kernels.encodeRmsNorm(
                            enc,
                            BufferSlice.whole(&s.ctx_proj_buf),
                            BufferSlice.whole(&s.weights.hidden_norm),
                            BufferSlice.whole(&s.ctx_norm_buf),
                            self.count,
                            d,
                            cfg.rms_norm_eps,
                        );
                    }
                },
                3 => {
                    // All layers' K/V projections execute in parallel into per-layer scratch slices.
                    for (s.weights.layers, 0..) |*lw, li| {
                        try s.encodeIngestLinear(
                            enc,
                            BufferSlice.whole(&s.ctx_norm_buf),
                            ctx_norm_f16_slice,
                            &lw.k_proj,
                            self.layerSlice(&s.ctx_k_buf, li),
                            self.count,
                            kv_dim,
                            d,
                            self.use_small_m,
                        );
                        try s.encodeIngestLinear(
                            enc,
                            BufferSlice.whole(&s.ctx_norm_buf),
                            ctx_norm_f16_slice,
                            &lw.v_proj,
                            self.layerSlice(&s.ctx_v_buf, li),
                            self.count,
                            kv_dim,
                            d,
                            self.use_small_m,
                        );
                    }
                },
                4 => {
                    if (s.kv_f16 and hd <= 256) {
                        for (s.weights.layers, 0..) |*lw, li| {
                            const ring = &s.kv_rings[li];
                            try s.dflash2_kernels.encodeIngestKnormRopeAppendF16(
                                enc,
                                self.layerSlice(&s.ctx_k_buf, li),
                                self.layerSlice(&s.ctx_v_buf, li),
                                BufferSlice.whole(&lw.k_norm),
                                BufferSlice.whole(&ring.k_ring),
                                BufferSlice.whole(&ring.v_ring),
                                self.count,
                                n_kv,
                                hd,
                                self.ctx_len_at_ingest,
                                s.ring_cap,
                                cfg.rms_norm_eps,
                                cfg.rope_theta,
                            );
                        }
                        self.stage = 7;
                        return true;
                    }
                    for (s.weights.layers, 0..) |*lw, li| {
                        const k_sl = self.layerSlice(&s.ctx_k_buf, li);
                        try s.photon_kernels.encodeRmsNorm(
                            enc,
                            k_sl,
                            BufferSlice.whole(&lw.k_norm),
                            k_sl,
                            self.count * n_kv,
                            hd,
                            cfg.rms_norm_eps,
                        );
                    }
                },
                5 => {
                    for (0..s.weights.layers.len) |li| {
                        try s.photon_kernels.encodeRopeInPlace(
                            enc,
                            self.layerSlice(&s.ctx_k_buf, li),
                            self.count,
                            n_kv,
                            hd,
                            self.ctx_len_at_ingest,
                            cfg.rope_theta,
                        );
                    }
                },
                6 => {
                    for (s.kv_rings, 0..) |*ring, li| {
                        const k_sl = self.layerSlice(&s.ctx_k_buf, li);
                        const v_sl = self.layerSlice(&s.ctx_v_buf, li);
                        if (s.kv_f16) {
                            try s.dflash2_kernels.encodeKvRingOp(
                                enc,
                                BufferSlice.whole(&ring.k_ring),
                                BufferSlice.whole(&ring.v_ring),
                                k_sl,
                                v_sl,
                                self.count,
                                n_kv,
                                hd,
                                self.ctx_len_at_ingest,
                                s.ring_cap,
                                0, // append f32 aux -> f16 ring
                            );
                        } else {
                            try s.dflash2_kernels.encodeKvRingOpF32(
                                enc,
                                BufferSlice.whole(&ring.k_ring),
                                BufferSlice.whole(&ring.v_ring),
                                k_sl,
                                v_sl,
                                self.count,
                                n_kv,
                                hd,
                                self.ctx_len_at_ingest,
                                s.ring_cap,
                                0,
                            );
                        }
                    }
                },
                else => return false,
            }
            self.stage += 1;
            return true;
        }

        fn flushRemaining(self: *IngestStepper, enc: *ComputeEncoder) MetalError!void {
            while (try self.encodeOneStage(enc)) {
                enc.memoryBarrier();
            }
        }
    };

    fn encodeIngestTargetContextChunk(
        self: *DFlash2MetalSession,
        enc: *ComputeEncoder,
        taps_slice: BufferSlice,
        count: usize,
        save_undo: bool,
    ) DFlash2Error!void {
        if (count == 0) return;
        var stepper = try IngestStepper.init(self, taps_slice, count, save_undo, self.ctx_len);
        try stepper.flushRemaining(enc);
    }

    fn ingestTargetContextGpuChunk(
        self: *DFlash2MetalSession,
        taps_slice: BufferSlice,
        count: usize,
        save_undo: bool,
    ) DFlash2Error!void {
        if (count == 0) return;

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        errdefer enc.end();

        try self.encodeIngestTargetContextChunk(&enc, taps_slice, count, save_undo);

        enc.end();
        _ = try cmd.commitAndWait(null, "dflash2_ingest_ctx");

        if (save_undo) {
            self.undo_base_ctx_len = self.ctx_len;
            self.undo_count = count;
        } else {
            self.undo_base_ctx_len = null;
            self.undo_count = 0;
        }
        self.ctx_len += count;
    }

    /// Restores KV ring slots beyond `base + keep_count` cleanly on GPU (bit-exact even across wraparound!).
    pub fn rollbackToAccepted(self: *DFlash2MetalSession, keep_count: usize) DFlash2Error!void {
        const base = self.undo_base_ctx_len orelse return error.InvalidRollback;
        if (keep_count > self.undo_count) return error.InvalidRollback;

        const restore_cnt = self.undo_count - keep_count;
        if (restore_cnt > 0) {
            const cfg = self.weights.config;
            const n_kv = cfg.num_key_value_heads;
            const hd = cfg.head_dim;
            const kv_dim = cfg.kvDim();
            const elem_bytes: usize = if (self.kv_f16) @sizeOf(u16) else @sizeOf(f32);
            const backup_byte_off: u64 = @intCast(keep_count * kv_dim * elem_bytes);

            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();

            for (self.kv_rings) |*ring| {
                if (self.kv_f16) {
                    try self.dflash2_kernels.encodeKvRingOp(
                        &enc,
                        BufferSlice.whole(&ring.k_ring),
                        BufferSlice.whole(&ring.v_ring),
                        BufferSlice.at(&ring.k_backup, backup_byte_off),
                        BufferSlice.at(&ring.v_backup, backup_byte_off),
                        restore_cnt,
                        n_kv,
                        hd,
                        base + keep_count,
                        self.ring_cap,
                        2, // restore f16 aux -> f16 ring
                    );
                } else {
                    try self.dflash2_kernels.encodeKvRingOpF32(
                        &enc,
                        BufferSlice.whole(&ring.k_ring),
                        BufferSlice.whole(&ring.v_ring),
                        BufferSlice.at(&ring.k_backup, backup_byte_off),
                        BufferSlice.at(&ring.v_backup, backup_byte_off),
                        restore_cnt,
                        n_kv,
                        hd,
                        base + keep_count,
                        self.ring_cap,
                        2,
                    );
                }
            }

            enc.end();
            _ = try cmd.commitAndWait(null, "dflash2_kv_rollback");
        }

        self.ctx_len = base + keep_count;
        self.undo_base_ctx_len = null;
        self.undo_count = 0;
    }

    /// Encodes the 5-layer DFlash-2 stack + final `norm` + `candidate_selector.hidden_projection`
    /// onto an active `ComputeEncoder` assuming `self.x_buf` holds `[B, D]` initial embeddings.
    /// When `ingest_stepper` is non-null, its disjoint context-ingestion waves execute in lockstep
    /// with Layer 0's pre-SDPA waves (adding zero extra GPU barriers before Layer 0 SDPA).
    fn encodeCoreStack(
        self: *DFlash2MetalSession,
        enc: *ComputeEncoder,
        active_block_size: usize,
        eff_dl: usize,
        ingest_stepper: ?*IngestStepper,
    ) MetalError!void {
        const cfg = self.weights.config;
        const b = active_block_size;
        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const n_heads = cfg.num_attention_heads;
        const n_kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();
        const cproj = cfg.convProjOutDim();

        const dl = @max(@as(usize, 1), @min(eff_dl, b - 1));
        const noise_off: u64 = @intCast(d * @sizeOf(f32));
        const use_nax_f16 = self.weights.precision == .i8 and
            b >= Int8KernelLib.nax_f16_min_m and
            self.int8_kernels != null and
            self.int8_kernels.?.hasNaxF16() and
            self.core_f16 != null;
        const core_f16_slice: ?BufferSlice = if (use_nax_f16) BufferSlice.whole(&self.core_f16.?) else null;
        const core_ff_f16_slice: ?BufferSlice = if (use_nax_f16 and self.core_ff_f16 != null) BufferSlice.whole(&self.core_ff_f16.?) else null;
        const use_noise_f16 = self.weights.precision == .i8 and
            dl >= Int8KernelLib.nax_f16_min_m and
            self.int8_kernels != null and
            self.int8_kernels.?.hasNaxF16() and
            self.core_f16 != null;
        const noise_f16_slice: ?BufferSlice = if (use_noise_f16) BufferSlice.whole(&self.core_f16.?) else null;
        const use_dflash2_nax = use_nax_f16 and
            self.dflash2_kernels.hasNaxM16() and
            b <= 16 and
            (d % 64) == 0 and
            (q_dim % 64) == 0 and
            (kv_dim % 64) == 0 and
            (ff % 64) == 0 and
            (cproj % 32) == 0;

        // Layer 0 input_layernorm (single-pass dual FP32 + optional FP16; subsequent layers fuse into post-MLP conv2!)
        try self.dflash2_kernels.encodeRmsNormDual(
            enc,
            BufferSlice.whole(&self.x_buf),
            BufferSlice.whole(&self.weights.layers[0].input_layernorm),
            BufferSlice.whole(&self.normed_buf),
            core_f16_slice,
            b,
            d,
            cfg.rms_norm_eps,
        );
        if (ingest_stepper) |st| _ = try st.encodeOneStage(enc);
        enc.memoryBarrier();

        for (self.weights.layers, 0..) |*lw, li| {
            const ring = &self.kv_rings[li];

            // 1. attention_conv.kernel_projection -> pre-conv (direct FP16 when NAX is active!)
            if (use_dflash2_nax) {
                try self.dflash2_kernels.encodeNaxM16(
                    enc,
                    core_f16_slice.?,
                    lw.attn_conv_proj.i8.weightsSlice(),
                    lw.attn_conv_proj.i8.scalesSlice(),
                    BufferSlice.whole(&self.conv_delta_buf),
                    b,
                    cproj,
                    d,
                );
            } else {
                try gdn_metal.encodeLinearDispatch(
                    self.photon_kernels,
                    self.qwen38_kernels,
                    self.int8_kernels,
                    enc,
                    BufferSlice.whole(&self.normed_buf),
                    core_f16_slice,
                    &lw.attn_conv_proj,
                    BufferSlice.whole(&self.conv_delta_buf),
                    b,
                    cproj,
                    d,
                );
            }
            if (li == 0) {
                if (ingest_stepper) |st| _ = try st.encodeOneStage(enc);
            }
            enc.memoryBarrier();

            if (use_nax_f16) {
                try self.dflash2_kernels.encodeDynConv2PreF16(
                    enc,
                    BufferSlice.whole(&self.normed_buf),
                    BufferSlice.whole(&lw.attn_conv_base),
                    BufferSlice.whole(&self.conv_delta_buf),
                    core_f16_slice.?,
                    b,
                    d,
                    cfg.conv_group_size,
                );
            } else {
                try self.dflash2_kernels.encodeDynConv2(
                    enc,
                    BufferSlice.whole(&self.normed_buf),
                    BufferSlice.whole(&lw.attn_conv_base),
                    BufferSlice.whole(&self.conv_delta_buf),
                    null,
                    BufferSlice.whole(&self.conv_pre_buf),
                    b,
                    d,
                    cfg.conv_group_size,
                    0,
                );
            }
            if (li == 0) {
                if (ingest_stepper) |st| _ = try st.encodeOneStage(enc);
            }
            enc.memoryBarrier();

            // 2. Q/K/V proj + fused QK-RMSNorm & full-dim RoPE at [ctx_len .. ctx_len + B)
            if (use_dflash2_nax) {
                try self.dflash2_kernels.encodeNaxQkvM16(
                    enc,
                    core_f16_slice.?,
                    lw.q_proj.i8.weightsSlice(),
                    lw.q_proj.i8.scalesSlice(),
                    lw.k_proj.i8.weightsSlice(),
                    lw.k_proj.i8.scalesSlice(),
                    lw.v_proj.i8.weightsSlice(),
                    lw.v_proj.i8.scalesSlice(),
                    BufferSlice.whole(&self.q_buf),
                    BufferSlice.whole(&self.k_noise_buf),
                    BufferSlice.whole(&self.v_noise_buf),
                    b,
                    q_dim,
                    kv_dim,
                    d,
                );
            } else {
                try gdn_metal.encodeLinearDispatch(
                    self.photon_kernels,
                    self.qwen38_kernels,
                    self.int8_kernels,
                    enc,
                    BufferSlice.whole(&self.conv_pre_buf),
                    core_f16_slice,
                    &lw.q_proj,
                    BufferSlice.whole(&self.q_buf),
                    b,
                    q_dim,
                    d,
                );
                try gdn_metal.encodeLinearDispatch(
                    self.photon_kernels,
                    self.qwen38_kernels,
                    self.int8_kernels,
                    enc,
                    BufferSlice.whole(&self.conv_pre_buf),
                    core_f16_slice,
                    &lw.k_proj,
                    BufferSlice.whole(&self.k_noise_buf),
                    b,
                    kv_dim,
                    d,
                );
                try gdn_metal.encodeLinearDispatch(
                    self.photon_kernels,
                    self.qwen38_kernels,
                    self.int8_kernels,
                    enc,
                    BufferSlice.whole(&self.conv_pre_buf),
                    core_f16_slice,
                    &lw.v_proj,
                    BufferSlice.whole(&self.v_noise_buf),
                    b,
                    kv_dim,
                    d,
                );
            }
            if (li == 0) {
                if (ingest_stepper) |st| _ = try st.encodeOneStage(enc);
            }
            enc.memoryBarrier();

            if (hd <= 256) {
                try self.dflash2_kernels.encodeQkRmsNormRope(
                    enc,
                    BufferSlice.whole(&self.q_buf),
                    BufferSlice.whole(&self.k_noise_buf),
                    BufferSlice.whole(&lw.q_norm),
                    BufferSlice.whole(&lw.k_norm),
                    b,
                    n_heads,
                    n_kv,
                    hd,
                    self.ctx_len,
                    cfg.rms_norm_eps,
                    cfg.rope_theta,
                );
                if (li == 0) {
                    if (ingest_stepper) |st| _ = try st.encodeOneStage(enc);
                }
                enc.memoryBarrier();
            } else {
                try self.photon_kernels.encodeRmsNorm(
                    enc,
                    BufferSlice.whole(&self.q_buf),
                    BufferSlice.whole(&lw.q_norm),
                    BufferSlice.whole(&self.q_buf),
                    b * n_heads,
                    hd,
                    cfg.rms_norm_eps,
                );
                try self.photon_kernels.encodeRmsNorm(
                    enc,
                    BufferSlice.whole(&self.k_noise_buf),
                    BufferSlice.whole(&lw.k_norm),
                    BufferSlice.whole(&self.k_noise_buf),
                    b * n_kv,
                    hd,
                    cfg.rms_norm_eps,
                );
                if (li == 0) {
                    if (ingest_stepper) |st| _ = try st.encodeOneStage(enc);
                }
                enc.memoryBarrier();

                try self.photon_kernels.encodeRopeInPlace(
                    enc,
                    BufferSlice.whole(&self.q_buf),
                    b,
                    n_heads,
                    hd,
                    self.ctx_len,
                    cfg.rope_theta,
                );
                try self.photon_kernels.encodeRopeInPlace(
                    enc,
                    BufferSlice.whole(&self.k_noise_buf),
                    b,
                    n_kv,
                    hd,
                    self.ctx_len,
                    cfg.rope_theta,
                );
                if (li == 0) {
                    if (ingest_stepper) |st| _ = try st.encodeOneStage(enc);
                }
                enc.memoryBarrier();
            }

            if (li == 0) {
                if (ingest_stepper) |st| try st.flushRemaining(enc);
            }

            // 3. Non-causal sliding-window SDPA over [ctx_kv_ring, noise_kv] (direct FP16 output when NAX!)
            var sdpa_wrote_f16 = false;
            if (!self.kv_f16) {
                try self.dflash2_kernels.encodeNonCausalSwaSdpaF32(
                    enc,
                    BufferSlice.whole(&self.q_buf),
                    BufferSlice.whole(&ring.k_ring),
                    BufferSlice.whole(&ring.v_ring),
                    BufferSlice.whole(&self.k_noise_buf),
                    BufferSlice.whole(&self.v_noise_buf),
                    BufferSlice.whole(&self.attn_out_buf),
                    b,
                    self.ctx_len,
                    self.ring_cap,
                    n_heads,
                    n_kv,
                    hd,
                );
            } else if (hd == 128 and use_nax_f16 and self.dflash2_kernels.hasNaxSdpaF16Out()) {
                const win_len = @min(self.ctx_len, self.ring_cap);
                const total_kv = win_len + b;
                const req_splits: usize = if (total_kv <= 128) 1 else if (total_kv <= 512) 4 else 16;
                const po_slice: ?BufferSlice = if (self.swa_partial_o) |*buf| BufferSlice.whole(buf) else null;
                const pml_slice: ?BufferSlice = if (self.swa_partial_ml) |*buf| BufferSlice.whole(buf) else null;
                try self.dflash2_kernels.encodeNonCausalSwaSdpaNaxHd128F16Out(
                    enc,
                    BufferSlice.whole(&self.q_buf),
                    BufferSlice.whole(&ring.k_ring),
                    BufferSlice.whole(&ring.v_ring),
                    BufferSlice.whole(&self.k_noise_buf),
                    BufferSlice.whole(&self.v_noise_buf),
                    core_f16_slice.?,
                    po_slice,
                    pml_slice,
                    b,
                    self.ctx_len,
                    self.ring_cap,
                    n_heads,
                    n_kv,
                    req_splits,
                );
                sdpa_wrote_f16 = true;
            } else if (hd == 128 and self.dflash2_kernels.hasNaxSdpa()) {
                const win_len = @min(self.ctx_len, self.ring_cap);
                const total_kv = win_len + b;
                const req_splits: usize = if (total_kv <= 128) 1 else if (total_kv <= 512) 4 else 16;
                const po_slice: ?BufferSlice = if (self.swa_partial_o) |*buf| BufferSlice.whole(buf) else null;
                const pml_slice: ?BufferSlice = if (self.swa_partial_ml) |*buf| BufferSlice.whole(buf) else null;
                try self.dflash2_kernels.encodeNonCausalSwaSdpaNaxHd128(
                    enc,
                    BufferSlice.whole(&self.q_buf),
                    BufferSlice.whole(&ring.k_ring),
                    BufferSlice.whole(&ring.v_ring),
                    BufferSlice.whole(&self.k_noise_buf),
                    BufferSlice.whole(&self.v_noise_buf),
                    BufferSlice.whole(&self.attn_out_buf),
                    po_slice,
                    pml_slice,
                    b,
                    self.ctx_len,
                    self.ring_cap,
                    n_heads,
                    n_kv,
                    req_splits,
                );
            } else {
                try self.dflash2_kernels.encodeNonCausalSwaSdpa(
                    enc,
                    BufferSlice.whole(&self.q_buf),
                    BufferSlice.whole(&ring.k_ring),
                    BufferSlice.whole(&ring.v_ring),
                    BufferSlice.whole(&self.k_noise_buf),
                    BufferSlice.whole(&self.v_noise_buf),
                    BufferSlice.whole(&self.attn_out_buf),
                    b,
                    self.ctx_len,
                    self.ring_cap,
                    n_heads,
                    n_kv,
                    hd,
                );
            }
            enc.memoryBarrier();

            // 4. o_proj -> fused post-attn conv2 + residual + post_attention_layernorm (FP32 + FP16)
            if (use_nax_f16 and !sdpa_wrote_f16) {
                try self.int8_kernels.?.encodeCastF32ToF16(enc, BufferSlice.whole(&self.attn_out_buf), core_f16_slice.?, b * q_dim);
                enc.memoryBarrier();
            }
            if (use_dflash2_nax) {
                try self.dflash2_kernels.encodeNaxM16(
                    enc,
                    core_f16_slice.?,
                    lw.o_proj.i8.weightsSlice(),
                    lw.o_proj.i8.scalesSlice(),
                    BufferSlice.whole(&self.sub_out_buf),
                    b,
                    d,
                    q_dim,
                );
            } else {
                try gdn_metal.encodeLinearDispatch(
                    self.photon_kernels,
                    self.qwen38_kernels,
                    self.int8_kernels,
                    enc,
                    BufferSlice.whole(&self.attn_out_buf),
                    core_f16_slice,
                    &lw.o_proj,
                    BufferSlice.whole(&self.sub_out_buf),
                    b,
                    d,
                    q_dim,
                );
            }
            enc.memoryBarrier();

            try self.dflash2_kernels.encodeDynConv2PostRmsNormDual(
                enc,
                BufferSlice.whole(&self.sub_out_buf),
                BufferSlice.whole(&lw.attn_conv_base),
                BufferSlice.whole(&self.conv_delta_buf),
                BufferSlice.whole(&self.x_buf),
                BufferSlice.whole(&lw.post_attention_layernorm),
                BufferSlice.whole(&self.normed_buf),
                core_f16_slice,
                b,
                d,
                cfg.conv_group_size,
                cfg.rms_norm_eps,
                0,
                b,
            );
            enc.memoryBarrier();

            // 5. mlp_conv_proj -> pre-conv (direct FP16) -> fused SwiGLU -> down_proj -> fused post-MLP conv2 + next norm
            if (use_dflash2_nax) {
                try self.dflash2_kernels.encodeNaxM16(
                    enc,
                    core_f16_slice.?,
                    lw.mlp_conv_proj.i8.weightsSlice(),
                    lw.mlp_conv_proj.i8.scalesSlice(),
                    BufferSlice.whole(&self.conv_delta_buf),
                    b,
                    cproj,
                    d,
                );
            } else {
                try gdn_metal.encodeLinearDispatch(
                    self.photon_kernels,
                    self.qwen38_kernels,
                    self.int8_kernels,
                    enc,
                    BufferSlice.whole(&self.normed_buf),
                    core_f16_slice,
                    &lw.mlp_conv_proj,
                    BufferSlice.whole(&self.conv_delta_buf),
                    b,
                    cproj,
                    d,
                );
            }
            enc.memoryBarrier();

            if (use_nax_f16) {
                try self.dflash2_kernels.encodeDynConv2PreF16(
                    enc,
                    BufferSlice.whole(&self.normed_buf),
                    BufferSlice.whole(&lw.mlp_conv_base),
                    BufferSlice.whole(&self.conv_delta_buf),
                    core_f16_slice.?,
                    b,
                    d,
                    cfg.conv_group_size,
                );
            } else {
                try self.dflash2_kernels.encodeDynConv2(
                    enc,
                    BufferSlice.whole(&self.normed_buf),
                    BufferSlice.whole(&lw.mlp_conv_base),
                    BufferSlice.whole(&self.conv_delta_buf),
                    null,
                    BufferSlice.whole(&self.conv_pre_buf),
                    b,
                    d,
                    cfg.conv_group_size,
                    0,
                );
            }
            enc.memoryBarrier();

            if (use_dflash2_nax and core_ff_f16_slice != null) {
                try self.dflash2_kernels.encodeNaxSwigluM16F16(
                    enc,
                    core_f16_slice.?,
                    lw.gate_proj.i8.weightsSlice(),
                    lw.gate_proj.i8.scalesSlice(),
                    lw.up_proj.i8.weightsSlice(),
                    lw.up_proj.i8.scalesSlice(),
                    core_ff_f16_slice.?,
                    b,
                    ff,
                    d,
                );
                enc.memoryBarrier();

                try self.dflash2_kernels.encodeNaxM16(
                    enc,
                    core_ff_f16_slice.?,
                    lw.down_proj.i8.weightsSlice(),
                    lw.down_proj.i8.scalesSlice(),
                    BufferSlice.whole(&self.sub_out_buf),
                    b,
                    d,
                    ff,
                );
                enc.memoryBarrier();
            } else {
                try gdn_metal.encodeLinearDispatch(
                    self.photon_kernels,
                    self.qwen38_kernels,
                    self.int8_kernels,
                    enc,
                    BufferSlice.whole(&self.conv_pre_buf),
                    core_f16_slice,
                    &lw.gate_proj,
                    BufferSlice.whole(&self.ffn_gate_buf),
                    b,
                    ff,
                    d,
                );
                try gdn_metal.encodeLinearDispatch(
                    self.photon_kernels,
                    self.qwen38_kernels,
                    self.int8_kernels,
                    enc,
                    BufferSlice.whole(&self.conv_pre_buf),
                    core_f16_slice,
                    &lw.up_proj,
                    BufferSlice.whole(&self.ffn_up_buf),
                    b,
                    ff,
                    d,
                );
                enc.memoryBarrier();

                if (use_nax_f16) {
                    try self.photon_kernels.encodeSiluMulToF16(
                        enc,
                        BufferSlice.whole(&self.ffn_gate_buf),
                        BufferSlice.whole(&self.ffn_up_buf),
                        core_f16_slice.?,
                        b * ff,
                    );
                } else {
                    try self.photon_kernels.encodeSiluMul(
                        enc,
                        BufferSlice.whole(&self.ffn_gate_buf),
                        BufferSlice.whole(&self.ffn_up_buf),
                        BufferSlice.whole(&self.ffn_gate_buf),
                        b * ff,
                    );
                }
                enc.memoryBarrier();

                try gdn_metal.encodeLinearDispatch(
                    self.photon_kernels,
                    self.qwen38_kernels,
                    self.int8_kernels,
                    enc,
                    BufferSlice.whole(&self.ffn_gate_buf),
                    core_f16_slice,
                    &lw.down_proj,
                    BufferSlice.whole(&self.sub_out_buf),
                    b,
                    d,
                    ff,
                );
                enc.memoryBarrier();
            }

            if (li + 1 < self.weights.layers.len) {
                try self.dflash2_kernels.encodeDynConv2PostRmsNormDual(
                    enc,
                    BufferSlice.whole(&self.sub_out_buf),
                    BufferSlice.whole(&lw.mlp_conv_base),
                    BufferSlice.whole(&self.conv_delta_buf),
                    BufferSlice.whole(&self.x_buf),
                    BufferSlice.whole(&self.weights.layers[li + 1].input_layernorm),
                    BufferSlice.whole(&self.normed_buf),
                    core_f16_slice,
                    b,
                    d,
                    cfg.conv_group_size,
                    cfg.rms_norm_eps,
                    0,
                    b,
                );
            } else {
                try self.dflash2_kernels.encodeDynConv2PostRmsNormDual(
                    enc,
                    BufferSlice.whole(&self.sub_out_buf),
                    BufferSlice.whole(&lw.mlp_conv_base),
                    BufferSlice.whole(&self.conv_delta_buf),
                    BufferSlice.whole(&self.x_buf),
                    BufferSlice.whole(&self.weights.norm),
                    BufferSlice.whole(&self.normed_buf),
                    noise_f16_slice,
                    b,
                    d,
                    cfg.conv_group_size,
                    cfg.rms_norm_eps,
                    1,
                    dl,
                );
            }
            enc.memoryBarrier();
        }

        if (use_noise_f16 and use_dflash2_nax and (cfg.selector_rank % 32) == 0) {
            try self.dflash2_kernels.encodeNaxM16(
                enc,
                noise_f16_slice.?,
                self.weights.selector_hidden_proj.i8.weightsSlice(),
                self.weights.selector_hidden_proj.i8.scalesSlice(),
                BufferSlice.whole(&self.sel_h_buf),
                dl,
                cfg.selector_rank,
                d,
            );
        } else {
            try gdn_metal.encodeLinearDispatch(
                self.photon_kernels,
                self.qwen38_kernels,
                self.int8_kernels,
                enc,
                BufferSlice.at(&self.normed_buf, noise_off),
                noise_f16_slice,
                &self.weights.selector_hidden_proj,
                BufferSlice.whole(&self.sel_h_buf),
                dl,
                cfg.selector_rank,
                d,
            );
        }
    }

    const ResolvedVocabRange = struct {
        prefix: usize,
        tail_start: usize,
        tail_len: usize,
    };

    fn canSubsetLmHead(target_shared: TargetSharedRef) bool {
        if (target_shared.lm_head) |lm_h| {
            return switch (lm_h.*) {
                .f32 => true,
                // Only per-row scales (`w_scales[row]`) are row-independent; block-256 scales
                // are block-major `[num_blocks, full_N]` and require the full `N` stride.
                .i8 => |qw| qw.scheme == .per_row,
            };
        }
        return target_shared.embed_tokens == .f32;
    }

    fn resolveDraftVocabRange(
        vocab_size: usize,
        top_k: usize,
        d: usize,
        target_shared: TargetSharedRef,
        window: DFlash2DraftVocabWindow,
    ) ResolvedVocabRange {
        if (!canSubsetLmHead(target_shared) or window.prefix_len == 0 or window.prefix_len >= vocab_size or window.prefix_len < top_k) {
            return .{ .prefix = vocab_size, .tail_start = vocab_size, .tail_len = 0 };
        }
        const prefix = window.prefix_len;
        if (window.tail_start >= prefix and window.tail_start < vocab_size) {
            const tail_len = vocab_size - window.tail_start;
            const aligned_offsets = ((prefix % 4) == 0) and ((window.tail_start % 4) == 0) and (((window.tail_start * d) % 16) == 0);
            if (prefix + tail_len < vocab_size and aligned_offsets) {
                return .{ .prefix = prefix, .tail_start = window.tail_start, .tail_len = tail_len };
            }
            if (prefix + tail_len >= vocab_size) {
                return .{ .prefix = vocab_size, .tail_start = vocab_size, .tail_len = 0 };
            }
        }
        return .{ .prefix = prefix, .tail_start = vocab_size, .tail_len = 0 };
    }

    /// Encodes embed lookup -> 5-layer core stack -> batched `lm_head` (`M = eff_dl`) -> GPU `top_k`
    /// onto an active `ComputeEncoder` assuming `self.tok_buf` holds `[anchor_tok, mask, ..., mask]`
    /// and `self.ctx_len` reflects all ingested context tokens.
    fn encodeDraftBody(
        self: *DFlash2MetalSession,
        enc: *ComputeEncoder,
        target_shared: TargetSharedRef,
        logits_b: *const Buffer,
        eff_dl: usize,
        ingest_stepper: ?*IngestStepper,
    ) DFlash2Error!void {
        const cfg = self.weights.config;
        const dl = @max(@as(usize, 1), @min(eff_dl, self.draftLen()));
        // When runtime block size was extended above the trained `cfg.block_size` (e.g. B=16 vs trained B=8),
        // automatically shrink the 5-layer diffusion pass back to `cfg.block_size` whenever `dl < cfg.block_size`!
        const b: usize = if (self.block_size > cfg.block_size and dl < cfg.block_size)
            cfg.block_size
        else
            self.block_size;
        const d = cfg.hidden_size;

        // 1. Target embed_tokens lookup [anchor, mask, ..., mask] (concurrent with ingest stage 0/1)
        switch (target_shared.embed_tokens) {
            .f32 => |emb| try self.photon_kernels.encodeEmbedLookup(
                enc,
                BufferSlice.whole(&self.tok_buf),
                emb,
                BufferSlice.whole(&self.x_buf),
                b,
                cfg.vocab_size,
                d,
            ),
            .f16 => |emb| try self.qwen38_kernels.encodeEmbedLookupF16(
                enc,
                BufferSlice.whole(&self.tok_buf),
                emb,
                BufferSlice.whole(&self.x_buf),
                b,
                cfg.vocab_size,
                d,
            ),
            .affine_u8_g64 => |emb| try self.dflash2_kernels.encodeEmbedLookupA8G64(
                enc,
                BufferSlice.whole(&self.tok_buf),
                emb.weight,
                emb.scales,
                emb.biases,
                BufferSlice.whole(&self.x_buf),
                b,
                d,
            ),
            .cpu_fn => |cf| {
                const toks = self.tok_buf.asSliceConst(u32) catch unreachable;
                const dst = self.x_buf.asSliceMut(f32) catch unreachable;
                cf.dequant_fn(cf.ctx, toks[0..b], dst[0 .. b * d]);
            },
        }
        if (ingest_stepper) |st| _ = try st.encodeOneStage(enc);
        enc.memoryBarrier();

        // 2. 5-layer DFlash-2 core stack + final norm + selector hidden_projection
        try self.encodeCoreStack(enc, b, dl, ingest_stepper);

        // 3. Shared target lm_head batched over B - 1 noise positions + GPU top_k
        //    Supports adaptive frequent-vocab prefix + concurrent special-token tail.
        const v_range = resolveDraftVocabRange(cfg.vocab_size, cfg.selector_top_k, d, target_shared, self.draft_vocab_window);
        const out_prefix = BufferSlice.whole(logits_b);
        const out_tail = BufferSlice.at(logits_b, @as(u64, @intCast(dl * v_range.prefix)) * @sizeOf(f32));
        const noise_off: u64 = @intCast(d * @sizeOf(f32));
        const noise_f16_slice: ?BufferSlice = if (self.weights.precision == .i8 and
            dl >= Int8KernelLib.nax_f16_min_m and
            self.int8_kernels != null and
            self.int8_kernels.?.hasNaxF16() and
            self.core_f16 != null)
            BufferSlice.whole(&self.core_f16.?)
        else
            null;
        if (target_shared.lm_head) |lm_h| {
            if (lm_h.* == .i8 and lm_h.i8.is_hint8) {
                const ik = self.int8_kernels orelse return error.Metal4Unavailable;
                const is_pc = (lm_h.i8.scheme == .per_row);
                // Pin huge-vocab lm_head (N=248320) to pre-rotated GEMV for eff_dl <= 4 (~0.12 ms faster than NAX).
                if (dl > 4 and ik.hasW8A8Nax() and self.lm_x_i8 != null and self.lm_x_scales != null) {
                    if (is_pc) {
                        try ik.encodeFwhtQuantizeI8Pc(
                            enc,
                            BufferSlice.at(&self.normed_buf, noise_off),
                            BufferSlice.whole(&self.lm_x_i8.?),
                            BufferSlice.whole(&self.lm_x_scales.?),
                            dl,
                            d,
                            lm_h.i8.hint8_seed,
                        );
                        enc.memoryBarrier();
                        try ik.encodeMatmulI8W8A8Pc(
                            enc,
                            BufferSlice.whole(&self.lm_x_i8.?),
                            BufferSlice.whole(&self.lm_x_scales.?),
                            lm_h.i8.weightsSlice(),
                            lm_h.i8.scalesSlice(),
                            null,
                            out_prefix,
                            dl,
                            v_range.prefix,
                            d,
                        );
                        if (v_range.tail_len > 0) {
                            const w_tail = BufferSlice.at(&lm_h.i8.weights, lm_h.i8.weights_offset + @as(u64, @intCast(v_range.tail_start * d)));
                            const s_tail = BufferSlice.at(&lm_h.i8.scales, lm_h.i8.scales_offset + @as(u64, @intCast(v_range.tail_start)) * @sizeOf(f32));
                            try ik.encodeMatmulI8W8A8Pc(
                                enc,
                                BufferSlice.whole(&self.lm_x_i8.?),
                                BufferSlice.whole(&self.lm_x_scales.?),
                                w_tail,
                                s_tail,
                                null,
                                out_tail,
                                dl,
                                v_range.tail_len,
                                d,
                            );
                        }
                    } else {
                        try ik.encodeFwhtQuantizeI8B256(
                            enc,
                            BufferSlice.at(&self.normed_buf, noise_off),
                            BufferSlice.whole(&self.lm_x_i8.?),
                            BufferSlice.whole(&self.lm_x_scales.?),
                            dl,
                            d,
                            lm_h.i8.hint8_seed,
                        );
                        enc.memoryBarrier();
                        try ik.encodeMatmulI8W8A8HadamardB256(
                            enc,
                            BufferSlice.whole(&self.lm_x_i8.?),
                            BufferSlice.whole(&self.lm_x_scales.?),
                            lm_h.i8.weightsSlice(),
                            lm_h.i8.scalesSlice(),
                            null,
                            out_prefix,
                            dl,
                            cfg.vocab_size,
                            d,
                        );
                    }
                } else if (ik.hasHint8Decode() and self.lm_x_rot != null) {
                    try ik.encodeRotateHint8B256(
                        enc,
                        BufferSlice.at(&self.normed_buf, noise_off),
                        BufferSlice.whole(&self.lm_x_rot.?),
                        dl,
                        d,
                        lm_h.i8.hint8_seed,
                    );
                    enc.memoryBarrier();
                    if (is_pc) {
                        try ik.encodeGemvHint8PcPreRotated(
                            enc,
                            BufferSlice.whole(&self.lm_x_rot.?),
                            lm_h.i8.weightsSlice(),
                            lm_h.i8.scalesSlice(),
                            null,
                            out_prefix,
                            dl,
                            v_range.prefix,
                            d,
                        );
                        if (v_range.tail_len > 0) {
                            const w_tail = BufferSlice.at(&lm_h.i8.weights, lm_h.i8.weights_offset + @as(u64, @intCast(v_range.tail_start * d)));
                            const s_tail = BufferSlice.at(&lm_h.i8.scales, lm_h.i8.scales_offset + @as(u64, @intCast(v_range.tail_start)) * @sizeOf(f32));
                            try ik.encodeGemvHint8PcPreRotated(
                                enc,
                                BufferSlice.whole(&self.lm_x_rot.?),
                                w_tail,
                                s_tail,
                                null,
                                out_tail,
                                dl,
                                v_range.tail_len,
                                d,
                            );
                        }
                    } else {
                        try ik.encodeGemvHint8PreRotated(
                            enc,
                            BufferSlice.whole(&self.lm_x_rot.?),
                            lm_h.i8.weightsSlice(),
                            lm_h.i8.scalesSlice(),
                            null,
                            out_prefix,
                            dl,
                            cfg.vocab_size,
                            d,
                        );
                    }
                } else {
                    try gdn_metal.encodeLinearDispatch(
                        self.photon_kernels,
                        self.qwen38_kernels,
                        self.int8_kernels,
                        enc,
                        BufferSlice.at(&self.normed_buf, noise_off),
                        noise_f16_slice,
                        lm_h,
                        out_prefix,
                        dl,
                        v_range.prefix,
                        d,
                    );
                    if (v_range.tail_len > 0) {
                        var tail_w = lm_h.*;
                        tail_w.i8.weights_offset += @as(u64, @intCast(v_range.tail_start * d));
                        tail_w.i8.scales_offset += @as(u64, @intCast(v_range.tail_start)) * @sizeOf(f32);
                        tail_w.i8.rows = v_range.tail_len;
                        tail_w.i8.owns_buffers = false;
                        try gdn_metal.encodeLinearDispatch(
                            self.photon_kernels,
                            self.qwen38_kernels,
                            self.int8_kernels,
                            enc,
                            BufferSlice.at(&self.normed_buf, noise_off),
                            noise_f16_slice,
                            &tail_w,
                            out_tail,
                            dl,
                            v_range.tail_len,
                            d,
                        );
                    }
                }
            } else if (noise_f16_slice != null and lm_h.* == .i8 and !lm_h.i8.is_hint8 and lm_h.i8.scheme == .per_row) {
                try self.int8_kernels.?.encodeMatmulNaxPerRowF16(
                    enc,
                    noise_f16_slice.?,
                    lm_h.i8.weightsSlice(),
                    lm_h.i8.scalesSlice(),
                    null,
                    out_prefix,
                    dl,
                    v_range.prefix,
                    d,
                );
                if (v_range.tail_len > 0) {
                    const w_tail = BufferSlice.at(&lm_h.i8.weights, lm_h.i8.weights_offset + @as(u64, @intCast(v_range.tail_start * d)));
                    const s_tail = BufferSlice.at(&lm_h.i8.scales, lm_h.i8.scales_offset + @as(u64, @intCast(v_range.tail_start)) * @sizeOf(f32));
                    try self.int8_kernels.?.encodeMatmulNaxPerRowF16(
                        enc,
                        noise_f16_slice.?,
                        w_tail,
                        s_tail,
                        null,
                        out_tail,
                        dl,
                        v_range.tail_len,
                        d,
                    );
                }
            } else {
                try gdn_metal.encodeLinearDispatch(
                    self.photon_kernels,
                    self.qwen38_kernels,
                    self.int8_kernels,
                    enc,
                    BufferSlice.at(&self.normed_buf, noise_off),
                    noise_f16_slice,
                    lm_h,
                    out_prefix,
                    dl,
                    v_range.prefix,
                    d,
                );
                if (v_range.tail_len > 0) {
                    switch (lm_h.*) {
                        .f32 => |*buf| try self.photon_kernels.encodeLinear(
                            enc,
                            BufferSlice.at(&self.normed_buf, noise_off),
                            BufferSlice.at(buf, @as(u64, @intCast(v_range.tail_start * d)) * @sizeOf(f32)),
                            null,
                            out_tail,
                            dl,
                            v_range.tail_len,
                            d,
                        ),
                        .i8 => {
                            var tail_w = lm_h.*;
                            tail_w.i8.weights_offset += @as(u64, @intCast(v_range.tail_start * d));
                            tail_w.i8.scales_offset += @as(u64, @intCast(v_range.tail_start)) * @sizeOf(f32);
                            tail_w.i8.rows = v_range.tail_len;
                            tail_w.i8.owns_buffers = false;
                            try gdn_metal.encodeLinearDispatch(
                                self.photon_kernels,
                                self.qwen38_kernels,
                                self.int8_kernels,
                                enc,
                                BufferSlice.at(&self.normed_buf, noise_off),
                                noise_f16_slice,
                                &tail_w,
                                out_tail,
                                dl,
                                v_range.tail_len,
                                d,
                            );
                        },
                    }
                }
            }
        } else switch (target_shared.embed_tokens) {
            .f32 => |emb| {
                try self.photon_kernels.encodeLinear(
                    enc,
                    BufferSlice.at(&self.normed_buf, noise_off),
                    emb,
                    null,
                    out_prefix,
                    dl,
                    v_range.prefix,
                    d,
                );
                if (v_range.tail_len > 0) {
                    try self.photon_kernels.encodeLinear(
                        enc,
                        BufferSlice.at(&self.normed_buf, noise_off),
                        BufferSlice.at(emb.buffer, emb.offset + @as(u64, @intCast(v_range.tail_start * d)) * @sizeOf(f32)),
                        null,
                        out_tail,
                        dl,
                        v_range.tail_len,
                        d,
                    );
                }
            },
            .f16, .affine_u8_g64, .cpu_fn => return error.InvalidConfig,
        }
        enc.memoryBarrier();

        if (v_range.prefix >= 4096 and cfg.selector_top_k <= 32) {
            try self.dflash2_kernels.encodeTopKSplitVWithTail(
                enc,
                out_prefix,
                BufferSlice.whole(&self.topk_part_ids_buf),
                BufferSlice.whole(&self.topk_part_vals_buf),
                BufferSlice.whole(&self.topk_ids_buf),
                BufferSlice.whole(&self.topk_vals_buf),
                dl,
                v_range.prefix,
                cfg.selector_top_k,
                v_range.tail_len,
                v_range.tail_start,
            );
        } else {
            try self.dflash2_kernels.encodeTopKWithTail(
                enc,
                out_prefix,
                BufferSlice.whole(&self.topk_ids_buf),
                BufferSlice.whole(&self.topk_vals_buf),
                dl,
                v_range.prefix,
                cfg.selector_top_k,
                v_range.tail_len,
                v_range.tail_start,
            );
        }
    }

    fn finishDraftSelector(
        self: *DFlash2MetalSession,
        anchor_tok: u32,
        eff_dl: usize,
        gpu_ns: u64,
        sampling: ?SamplingConfig,
        rng: ?*SplitMix64,
    ) DFlash2Error!DFlash2DraftResult {
        const cfg = self.weights.config;
        const dl = @max(@as(usize, 1), @min(eff_dl, self.draftLen()));
        const topk_ids = (try self.topk_ids_buf.asSliceConst(u32))[0 .. dl * cfg.selector_top_k];
        const topk_vals = (try self.topk_vals_buf.asSliceConst(f32))[0 .. dl * cfg.selector_top_k];
        const sel_h = (try self.sel_h_buf.asSliceConst(f32))[0 .. dl * cfg.selector_rank];

        const t0_sel = metal.profiler.hostTimeNs();
        var res = try runPairwisePathSelector(
            self.allocator,
            anchor_tok,
            dl,
            cfg.selector_top_k,
            cfg.selector_rank,
            topk_ids,
            topk_vals,
            sel_h,
            &self.weights.predecessor_codebook,
            &self.weights.successor_codebook,
            sampling,
            rng,
        );
        const t1_sel = metal.profiler.hostTimeNs();
        res.gpu_ns = gpu_ns;
        res.selector_ns = if (t1_sel >= t0_sel) t1_sel - t0_sel else 0;
        return res;
    }

    /// Runs ONE single GPU CommandBuffer for the complete DFlash-2 `B = 8` forward pass:
    /// embed -> 5-layer stack -> final norm -> batched `lm_head` (`M = B - 1`) -> GPU `top_k`
    /// -> `candidate_selector.hidden_projection`, followed by the `< 0.05 ms` pairwise path walk!
    pub fn draftStep(
        self: *DFlash2MetalSession,
        anchor_tok: u32,
        target_shared: TargetSharedRef,
        sampling: ?SamplingConfig,
        rng: ?*SplitMix64,
    ) DFlash2Error!DFlash2DraftResult {
        return self.draftStepWithLimit(anchor_tok, target_shared, sampling, rng, self.draftLen());
    }

    /// Like `draftStep`, but limits shared `lm_head` + `TopK` + pairwise path walk to
    /// `eff_dl = clamp(max_draft_len, 1, B - 1)` rows (keeping full `B` core block context).
    pub fn draftStepWithLimit(
        self: *DFlash2MetalSession,
        anchor_tok: u32,
        target_shared: TargetSharedRef,
        sampling: ?SamplingConfig,
        rng: ?*SplitMix64,
        max_draft_len: usize,
    ) DFlash2Error!DFlash2DraftResult {
        if (self.stashed_tap_count > 0) {
            return self.ingestAndDraftStepWithLimit(
                BufferSlice.whole(&self.ctx_taps_buf),
                0,
                anchor_tok,
                target_shared,
                sampling,
                rng,
                max_draft_len,
            );
        }
        const cfg = self.weights.config;
        if (anchor_tok >= cfg.vocab_size) return error.InvalidTokenId;
        const logits_b = &(self.logits_buf orelse return error.InvalidConfig);
        const eff_dl = @max(@as(usize, 1), @min(max_draft_len, self.draftLen()));

        const tok_slice = try self.tok_buf.asSliceMut(u32);
        tok_slice[0] = anchor_tok;

        const t0_gpu = metal.profiler.hostTimeNs();
        {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();

            try self.encodeDraftBody(&enc, target_shared, logits_b, eff_dl, null);

            enc.end();
            _ = try cmd.commitAndWait(null, "dflash2_draft_step");
        }
        const t1_gpu = metal.profiler.hostTimeNs();
        const gpu_ns = if (t1_gpu >= t0_gpu) t1_gpu - t0_gpu else 0;

        return self.finishDraftSelector(anchor_tok, eff_dl, gpu_ns, sampling, rng);
    }

    /// Fuses post-verify `ingestTargetContextGpu(taps_slice, count, false)` + `draftStep()`
    /// into ONE single GPU CommandBuffer with ONE `commitAndWait()` sync!
    pub fn ingestAndDraftStep(
        self: *DFlash2MetalSession,
        taps_slice: BufferSlice,
        count: usize,
        anchor_tok: u32,
        target_shared: TargetSharedRef,
        sampling: ?SamplingConfig,
        rng: ?*SplitMix64,
    ) DFlash2Error!DFlash2DraftResult {
        return self.ingestAndDraftStepWithLimit(
            taps_slice,
            count,
            anchor_tok,
            target_shared,
            sampling,
            rng,
            self.draftLen(),
        );
    }

    /// Like `ingestAndDraftStep`, but limits shared `lm_head` + `TopK` + pairwise path walk to
    /// `eff_dl = clamp(max_draft_len, 1, B - 1)` rows.
    pub fn ingestAndDraftStepWithLimit(
        self: *DFlash2MetalSession,
        taps_slice: BufferSlice,
        count: usize,
        anchor_tok: u32,
        target_shared: TargetSharedRef,
        sampling: ?SamplingConfig,
        rng: ?*SplitMix64,
        max_draft_len: usize,
    ) DFlash2Error!DFlash2DraftResult {
        const cfg = self.weights.config;
        const eff_dl = @max(@as(usize, 1), @min(max_draft_len, self.draftLen()));
        const stashed = self.stashed_tap_count;
        const total_count = stashed + count;
        if (total_count == 0) {
            return self.draftStepWithLimit(anchor_tok, target_shared, sampling, rng, eff_dl);
        }
        if (total_count > self.max_ctx_chunk or total_count > self.ring_cap) {
            if (stashed > 0) try self.flushStashedTargetContextGpu();
            if (count > 0) try self.ingestTargetContextGpu(taps_slice, count, false);
            return self.draftStepWithLimit(anchor_tok, target_shared, sampling, rng, eff_dl);
        }

        if (anchor_tok >= cfg.vocab_size) return error.InvalidTokenId;
        const logits_b = &(self.logits_buf orelse return error.InvalidConfig);

        const tok_slice = try self.tok_buf.asSliceMut(u32);
        tok_slice[0] = anchor_tok;

        const prev_ctx_len = self.ctx_len;
        const prev_undo_base = self.undo_base_ctx_len;
        const prev_undo_count = self.undo_count;

        const eff_taps = if (stashed > 0) BufferSlice.whole(&self.ctx_taps_buf) else taps_slice;
        var ingest_stepper = try IngestStepper.init(self, eff_taps, total_count, false, prev_ctx_len);

        const t0_gpu = metal.profiler.hostTimeNs();
        {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();

            if (stashed > 0 and count > 0) {
                const row_bytes: u64 = @intCast(cfg.fcInDim() * @sizeOf(f32));
                try cmd.encodeBlitCopy(
                    taps_slice.buffer,
                    taps_slice.offset,
                    &self.ctx_taps_buf,
                    @as(u64, @intCast(stashed)) * row_bytes,
                    @as(u64, @intCast(count)) * row_bytes,
                );
            }

            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();

            self.ctx_len = prev_ctx_len + total_count;
            self.stashed_tap_count = 0;
            self.undo_base_ctx_len = null;
            self.undo_count = 0;
            errdefer {
                self.ctx_len = prev_ctx_len;
                self.stashed_tap_count = stashed;
                self.undo_base_ctx_len = prev_undo_base;
                self.undo_count = prev_undo_count;
            }

            try self.encodeDraftBody(&enc, target_shared, logits_b, eff_dl, &ingest_stepper);

            enc.end();
            _ = try cmd.commitAndWait(null, "dflash2_ingest_and_draft_step");
        }
        try self.waitInFlightStash();
        const t1_gpu = metal.profiler.hostTimeNs();
        const gpu_ns = if (t1_gpu >= t0_gpu) t1_gpu - t0_gpu else 0;

        return self.finishDraftSelector(anchor_tok, eff_dl, gpu_ns, sampling, rng);
    }

    /// Standalone single-pass `B = 8` forward from caller-provided `[B, D]` initial block embeddings
    /// (5 layers + convs + SWA SDPA + final norm + `candidate_selector.hidden_projection`), returning GPU time in ns.
    /// Useful for standalone live `incoai/Qwen3.8-27B-DFlash2` benchmarking without loading target's `lm_head`.
    pub fn forwardBlockEmbeddingsOnly(self: *DFlash2MetalSession, block_embeds: []const f32) DFlash2Error!u64 {
        const cfg = self.weights.config;
        const need = self.block_size * cfg.hidden_size;
        if (block_embeds.len != need) return error.InvalidShape;
        @memcpy((try self.x_buf.asSliceMut(f32))[0..need], block_embeds);

        const t0 = metal.profiler.hostTimeNs();
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        errdefer enc.end();

        try self.encodeCoreStack(&enc, self.block_size, self.draftLen(), null);

        enc.end();
        _ = try cmd.commitAndWait(null, "dflash2_core_forward");
        const t1 = metal.profiler.hostTimeNs();
        return if (t1 >= t0) t1 - t0 else 0;
    }

    pub fn finalHiddenConst(self: *const DFlash2MetalSession) (MetalError || CoreError)![]const f32 {
        return self.normed_buf.asSliceConst(f32);
    }

    pub fn unaryLogitsConst(self: *const DFlash2MetalSession) (MetalError || CoreError)!?[]const f32 {
        if (self.logits_buf) |*lb| return try lb.asSliceConst(f32);
        return null;
    }

    pub fn topkIdsConst(self: *const DFlash2MetalSession) (MetalError || CoreError)![]const u32 {
        return self.topk_ids_buf.asSliceConst(u32);
    }

    pub fn topkValsConst(self: *const DFlash2MetalSession) (MetalError || CoreError)![]const f32 {
        return self.topk_vals_buf.asSliceConst(f32);
    }

    pub fn selectorHiddenConst(self: *const DFlash2MetalSession) (MetalError || CoreError)![]const f32 {
        return self.sel_h_buf.asSliceConst(f32);
    }
};

// ============================================================================
// 8. Cascade Drafter (`SuffixThenDFlash2`)
// ============================================================================

pub const CascadeSource = enum {
    suffix,
    dflash2,
};

pub const CascadeProposal = struct {
    source: CascadeSource,
    tokens: [generation.suffix_draft.MAX_SUFFIX_DRAFT]u32 = @splat(0),
    len: usize = 0,
    latency_ns: u64 = 0,

    pub fn slice(self: *const CascadeProposal) []const u32 {
        return self.tokens[0..self.len];
    }
};

pub const CascadeStats = struct {
    suffix_hits: usize = 0,
    dflash2_calls: usize = 0,
    suffix_proposed: usize = 0,
    suffix_accepted: usize = 0,
    dflash2_proposed: usize = 0,
    dflash2_accepted: usize = 0,
};

/// Two-stage Pareto speculative cascade:
/// 1. Try zero-weight `AdaptiveSuffixDrafter` (`< 0.2 ms` CPU); if it returns `>= min_suffix_draft`
///    high-confidence tokens, emit them directly with zero GPU draft cost!
/// 2. Otherwise fall back cleanly to single-pass `DFlash-2` (`B = 8` linear chain on Metal 4).
pub const SuffixThenDFlash2 = struct {
    suffix: *AdaptiveSuffixDrafter,
    dflash2: *DFlash2MetalSession,
    min_suffix_draft: usize = 2,
    max_suffix_draft: usize = 12,
    stats: CascadeStats = .{},

    pub fn propose(
        self: *SuffixThenDFlash2,
        anchor_tok: u32,
        target_shared: TargetSharedRef,
        sampling: ?SamplingConfig,
        rng: ?*SplitMix64,
    ) DFlash2Error!CascadeProposal {
        const sp: SuffixProposal = self.suffix.propose(self.max_suffix_draft);
        if (sp.shouldUse() and sp.len >= self.min_suffix_draft) {
            var out = CascadeProposal{
                .source = .suffix,
                .len = sp.len,
                .latency_ns = sp.query_ns,
            };
            @memcpy(out.tokens[0..sp.len], sp.slice());
            self.stats.suffix_hits += 1;
            self.stats.suffix_proposed += sp.len;
            return out;
        }

        const df = try self.dflash2.draftStep(anchor_tok, target_shared, sampling, rng);
        var out = CascadeProposal{
            .source = .dflash2,
            .len = df.len,
            .latency_ns = df.gpu_ns + df.selector_ns,
        };
        @memcpy(out.tokens[0..df.len], df.slice());
        self.stats.dflash2_calls += 1;
        self.stats.dflash2_proposed += df.len;
        return out;
    }

    pub fn recordOutcome(self: *SuffixThenDFlash2, source: CascadeSource, proposed: usize, accepted: usize) void {
        switch (source) {
            .suffix => {
                self.suffix.recordOutcome(proposed, accepted);
                self.stats.suffix_accepted += @min(accepted, proposed);
            },
            .dflash2 => {
                self.stats.dflash2_accepted += @min(accepted, proposed);
            },
        }
    }
};

test "AdaptiveDraftVocabController tiers, special-token tail, and prompt-tail seeding" {
    const specials = [_]u32{ 248_044, 248_046, 248_070 };
    var ctrl = AdaptiveDraftVocabController.init(248_320, &specials);
    try std.testing.expectEqual(@as(usize, 65_536), ctrl.compact_prefix);
    try std.testing.expectEqual(@as(usize, 131_072), ctrl.medium_prefix);
    try std.testing.expectEqual(@as(usize, 247_808), ctrl.tail_start);
    try std.testing.expectEqual(AdaptiveDraftVocabController.Tier.compact, ctrl.tier);

    // Chat prompt ending in <|im_end|>\n<|im_start|>assistant\n<think> stays compact.
    const chat_en = [_]u32{ 120, 450, 9000, 65535, 248_046, 198, 248_045, 512, 198, 248_068 };
    ctrl.observePromptTail(&chat_en);
    try std.testing.expectEqual(AdaptiveDraftVocabController.Tier.compact, ctrl.tier);
    const w0 = ctrl.currentWindow();
    try std.testing.expectEqual(@as(usize, 65_536), w0.prefix_len);
    try std.testing.expectEqual(@as(usize, 247_808), w0.tail_start);

    // Token in [65536, 131072) escalates immediately to medium, not full.
    ctrl.observeToken(82_000);
    try std.testing.expectEqual(AdaptiveDraftVocabController.Tier.medium, ctrl.tier);
    try std.testing.expectEqual(@as(usize, 131_072), ctrl.currentWindow().prefix_len);

    // Clean streak (including </think> special token) shrinks back to compact.
    for (0..AdaptiveDraftVocabController.SHRINK_STREAK - 1) |i| {
        ctrl.observeToken(if (i == 5) 248_069 else @intCast(100 + i));
        try std.testing.expectEqual(AdaptiveDraftVocabController.Tier.medium, ctrl.tier);
    }
    ctrl.observeToken(42);
    try std.testing.expectEqual(AdaptiveDraftVocabController.Tier.compact, ctrl.tier);

    // CJK/rare token in [131072, 247808) escalates immediately to full.
    ctrl.observeToken(185_000);
    try std.testing.expectEqual(AdaptiveDraftVocabController.Tier.full, ctrl.tier);
    try std.testing.expectEqual(@as(usize, 0), ctrl.currentWindow().prefix_len);

    // Full steps down cleanly through medium -> compact after clean streaks.
    for (0..AdaptiveDraftVocabController.SHRINK_STREAK) |i| {
        ctrl.observeToken(@intCast(500 + i));
    }
    try std.testing.expectEqual(AdaptiveDraftVocabController.Tier.medium, ctrl.tier);
    for (0..AdaptiveDraftVocabController.SHRINK_STREAK) |i| {
        ctrl.observeToken(@intCast(600 + i));
    }
    try std.testing.expectEqual(AdaptiveDraftVocabController.Tier.compact, ctrl.tier);

    // Small vocab stays full (disabled).
    var small = AdaptiveDraftVocabController.init(32_000, &.{});
    try std.testing.expectEqual(AdaptiveDraftVocabController.Tier.full, small.tier);
    small.observeToken(10);
    try std.testing.expectEqual(@as(usize, 0), small.currentWindow().prefix_len);
}

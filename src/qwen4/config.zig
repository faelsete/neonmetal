const std = @import("std");
const Io = std.Io;
const metal = @import("../metal/mod.zig");
const qwen38 = @import("../qwen38/mod.zig");

pub const Qwen4VisionConfig = qwen38.vision.VisionMetadata;

pub const AFFINE_GROUP_SIZE: usize = 64;
pub const HINT8_BLOCK_SIZE: usize = metal.int8_kernels.w8a8_hadamard_block_size;
pub const HINT8_SEED: u32 = metal.int8_kernels.default_hadamard_seed;
pub const HINT4L_NF4_I8 = [16]i8{ -127, -96, -74, -56, -41, -28, -16, -5, 5, 16, 28, 41, 56, 74, 96, 127 };
pub const HINT4L_NF4_MIDPOINTS = [15]f32{ -111.5, -85.0, -65.0, -48.5, -34.5, -22.0, -10.5, 0.0, 10.5, 22.0, 34.5, 48.5, 65.0, 85.0, 111.5 };
pub const MAX_NGRAM_SIZE: usize = 4;
pub const MAX_NGRAM_HEADS: usize = 32;
pub const MAX_HC_COUNT: usize = 8;

pub const Qwen4Error = error{
    InvalidConfig,
    InvalidJson,
    UnsupportedArchitecture,
    UnsupportedQuantization,
    MissingField,
    ContextLengthExceeded,
    EmptyPrompt,
    OutOfMemory,
};

pub const LayerType = enum(u8) {
    linear_attention = 0,
    full_attention = 1,
};

pub const OutputGateType = enum(u8) {
    sigmoid = 0,
    silu = 1,
};

pub fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub fn f32ToBf16(val: f32) u16 {
    const bits: u32 = @bitCast(val);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) {
        return @intCast((bits >> 16) | 0x0040);
    }
    const lsb: u32 = (bits >> 16) & 1;
    const rounding_bias: u32 = 0x7FFF + lsb;
    return @intCast((bits +% rounding_bias) >> 16);
}

pub const Qwen4Config = struct {
    allocator: std.mem.Allocator,

    // Core trunk dimensions
    vocab_size: usize,
    hidden_size: usize,
    num_hidden_layers: usize,
    rms_norm_eps: f32 = 1e-6,
    tie_word_embeddings: bool = false,
    max_position_embeddings: usize = 1_048_576,
    bos_token_id: u32 = 248044,
    eos_token_id: u32 = 248044,
    stop_token_ids: [4]u32 = .{ 248046, 248044, 0, 0 },
    stop_token_count: usize = 2,

    // Full / Qwen Sparse Attention (QSA)
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    rope_theta: f32 = 10_000_000.0,
    partial_rotary_factor: f32 = 0.25,
    mrope_interleaved: bool = true,
    mrope_section: [3]usize = .{ 11, 11, 10 },
    indexer_n_heads: usize = 4,
    indexer_kv_heads: usize = 1,
    indexer_head_dim: usize = 128,
    indexer_compress_ratio: usize = 4,
    indexer_budget: usize = 2048,

    // Gated DeltaNet (linear_attention)
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    linear_key_head_dim: usize,
    linear_value_head_dim: usize,
    linear_conv_kernel_dim: usize = 4,
    output_gate_type: OutputGateType = .sigmoid,
    full_attention_interval: usize = 4,
    layer_types: []LayerType,

    // Sparse MoE + Shared Expert
    num_experts: usize,
    num_experts_per_tok: usize,
    moe_intermediate_size: usize,
    shared_expert_intermediate_size: usize,

    // Multi-stream Hyper-Connections
    hc_count: usize = 4,
    hc_lowrank: usize = 256,

    // Per-Layer N-gram Embedding (PLE / Engram)
    has_ple: bool = true,
    ple_layer_idx: usize = 1, // 0-indexed (config.json ple_layer_ids is 1-indexed, e.g. [2] -> 1)
    ple_embed_dim: usize = 2048,
    ple_conv_kernel_size: usize = 4,
    ngram_size: usize = 3,
    heads_per_ngram: usize = 8,
    ngram_vocab_size_base: u64 = 10_000_000,
    ple_seed: u64 = 1234,

    // Native affine group quantization
    quant_bits: u8 = 8,
    quant_group_size: usize = AFFINE_GROUP_SIZE,

    // Optional native Qwen4 MTP speculative draft head
    has_mtp: bool = false,
    mtp_num_hidden_layers: usize = 1,

    // Optional embedded DFlash-2 speculative drafter
    has_dflash2: bool = false,

    // Optional Qwen3-VL-style vision tower
    has_vision: bool = false,
    vision_config: Qwen4VisionConfig = .{},
    image_token_id: u32 = 248056,
    video_token_id: u32 = 248057,
    vision_start_token_id: u32 = 248053,
    vision_end_token_id: u32 = 248054,

    pub fn deinit(self: *Qwen4Config) void {
        self.allocator.free(self.layer_types);
        self.layer_types = &.{};
    }

    pub fn clone(self: *const Qwen4Config, allocator: std.mem.Allocator) !Qwen4Config {
        var copy = self.*;
        copy.allocator = allocator;
        copy.layer_types = try allocator.dupe(LayerType, self.layer_types);
        return copy;
    }

    pub fn hcDim(self: *const Qwen4Config) usize {
        return self.hc_count * self.hidden_size;
    }

    pub fn hcDownDim(self: *const Qwen4Config) usize {
        return self.hc_lowrank + self.hc_count;
    }

    pub fn rotaryDim(self: *const Qwen4Config) usize {
        const raw: usize = @intFromFloat(@round(@as(f64, @floatFromInt(self.head_dim)) * @as(f64, self.partial_rotary_factor)));
        return raw & ~@as(usize, 1);
    }

    pub fn qDim(self: *const Qwen4Config) usize {
        return self.num_attention_heads * self.head_dim;
    }

    pub fn qProjOutDim(self: *const Qwen4Config) usize {
        return self.qDim() * 2;
    }

    pub fn kvDim(self: *const Qwen4Config) usize {
        return self.num_key_value_heads * self.head_dim;
    }

    pub fn indexerProjOutDim(self: *const Qwen4Config) usize {
        return (self.indexer_n_heads + self.indexer_kv_heads) * self.indexer_head_dim;
    }

    pub fn indexerBlockTopK(self: *const Qwen4Config) usize {
        return self.indexer_budget / self.indexer_compress_ratio;
    }

    pub fn gdnKeyDim(self: *const Qwen4Config) usize {
        return self.linear_num_key_heads * self.linear_key_head_dim;
    }

    pub fn gdnValueDim(self: *const Qwen4Config) usize {
        return self.linear_num_value_heads * self.linear_value_head_dim;
    }

    pub fn gdnConvDim(self: *const Qwen4Config) usize {
        return 2 * self.gdnKeyDim() + self.gdnValueDim();
    }

    pub fn ngramHeads(self: *const Qwen4Config) usize {
        return (self.ngram_size - 1) * self.heads_per_ngram;
    }

    pub fn ngramHeadDim(self: *const Qwen4Config) usize {
        return self.ple_embed_dim / self.ngramHeads();
    }

    pub fn pleConvStateLen(self: *const Qwen4Config) usize {
        return (self.ple_conv_kernel_size - 1) * self.ngram_size;
    }

    pub fn numFullAttnLayers(self: *const Qwen4Config) usize {
        var n: usize = 0;
        for (self.layer_types) |lt| {
            if (lt == .full_attention) n += 1;
        }
        return n;
    }

    pub fn numLinearAttnLayers(self: *const Qwen4Config) usize {
        return self.num_hidden_layers - self.numFullAttnLayers();
    }

    pub fn validate(self: *const Qwen4Config) Qwen4Error!void {
        if (self.vocab_size == 0 or self.hidden_size == 0 or self.num_hidden_layers == 0) return error.InvalidConfig;
        if (self.layer_types.len != self.num_hidden_layers) return error.InvalidConfig;
        if (self.quant_bits != 8 or self.quant_group_size != AFFINE_GROUP_SIZE) return error.UnsupportedQuantization;
        if (self.hidden_size % HINT8_BLOCK_SIZE != 0) return error.InvalidConfig;
        if (self.hc_count == 0 or self.hc_count > MAX_HC_COUNT) return error.InvalidConfig;
        if (self.hc_lowrank == 0 or self.hc_lowrank % HINT8_BLOCK_SIZE != 0) return error.InvalidConfig;
        if (self.num_attention_heads == 0 or self.num_key_value_heads == 0) return error.InvalidConfig;
        if (self.num_attention_heads % self.num_key_value_heads != 0) return error.InvalidConfig;
        if (self.head_dim == 0 or self.head_dim % 2 != 0 or self.head_dim > 256) return error.InvalidConfig;
        if (self.rotaryDim() == 0 or self.rotaryDim() > self.head_dim) return error.InvalidConfig;
        if (self.indexer_n_heads == 0 or self.indexer_kv_heads != 1) return error.InvalidConfig;
        if (self.indexer_head_dim == 0 or self.indexer_head_dim < self.rotaryDim() or self.indexer_head_dim > 256) return error.InvalidConfig;
        if (self.indexer_compress_ratio == 0 or self.indexer_budget == 0) return error.InvalidConfig;
        if (self.indexer_budget % self.indexer_compress_ratio != 0) return error.InvalidConfig;
        if (self.linear_num_key_heads == 0 or self.linear_num_value_heads == 0) return error.InvalidConfig;
        if (self.linear_num_value_heads % self.linear_num_key_heads != 0) return error.InvalidConfig;
        if (self.linear_key_head_dim == 0 or self.linear_value_head_dim == 0) return error.InvalidConfig;
        if (self.linear_conv_kernel_dim < 2 or self.linear_conv_kernel_dim > 8) return error.InvalidConfig;
        if (self.gdnValueDim() % HINT8_BLOCK_SIZE != 0 or self.qDim() % HINT8_BLOCK_SIZE != 0) return error.InvalidConfig;
        if (self.num_experts == 0 or self.num_experts_per_tok == 0 or self.num_experts_per_tok > self.num_experts) return error.InvalidConfig;
        if (self.moe_intermediate_size == 0 or self.moe_intermediate_size % HINT8_BLOCK_SIZE != 0) return error.InvalidConfig;
        if (self.shared_expert_intermediate_size == 0 or self.shared_expert_intermediate_size % HINT8_BLOCK_SIZE != 0) return error.InvalidConfig;
        if (self.has_ple) {
            if (self.ple_layer_idx >= self.num_hidden_layers) return error.InvalidConfig;
            if (self.ngram_size < 2 or self.ngram_size > MAX_NGRAM_SIZE) return error.InvalidConfig;
            if (self.heads_per_ngram == 0 or self.ngramHeads() > MAX_NGRAM_HEADS) return error.InvalidConfig;
            if (self.ple_embed_dim == 0 or self.ple_embed_dim % self.ngramHeads() != 0) return error.InvalidConfig;
            if (self.ple_embed_dim % HINT8_BLOCK_SIZE != 0) return error.InvalidConfig;
            if (self.ngramHeadDim() % AFFINE_GROUP_SIZE != 0) return error.InvalidConfig;
            if (self.ple_conv_kernel_size < 2 or self.ple_conv_kernel_size > 8) return error.InvalidConfig;
        }
        if (self.has_vision) {
            self.vision_config.validate() catch return error.InvalidConfig;
        }
    }

    pub fn parseFromJson(allocator: std.mem.Allocator, json_bytes: []const u8) Qwen4Error!Qwen4Config {
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{}) catch return error.InvalidJson;
        defer parsed.deinit();

        if (parsed.value != .object) return error.InvalidJson;
        const root = parsed.value.object;

        if (root.get("model_type")) |mt| {
            if (mt == .string) {
                if (!std.mem.eql(u8, mt.string, "qwen4_moe") and
                    !std.mem.eql(u8, mt.string, "qwen4_exp") and
                    !std.mem.eql(u8, mt.string, "qwen4_moe_text"))
                {
                    return error.UnsupportedArchitecture;
                }
            }
        }

        const tc = if (root.get("text_config")) |v|
            (if (v == .object) v.object else return error.InvalidJson)
        else
            root;

        const vocab_size = try reqUsize(tc, "vocab_size");
        const hidden_size = try reqUsize(tc, "hidden_size");
        const num_hidden_layers = try reqUsize(tc, "num_hidden_layers");
        const num_attention_heads = try reqUsize(tc, "num_attention_heads");
        const num_key_value_heads = try reqUsize(tc, "num_key_value_heads");
        const head_dim = optUsize(tc, "head_dim") orelse (hidden_size / num_attention_heads);
        const linear_num_key_heads = try reqUsize(tc, "linear_num_key_heads");
        const linear_num_value_heads = try reqUsize(tc, "linear_num_value_heads");
        const linear_key_head_dim = try reqUsize(tc, "linear_key_head_dim");
        const linear_value_head_dim = try reqUsize(tc, "linear_value_head_dim");
        const linear_conv_kernel_dim = optUsize(tc, "linear_conv_kernel_dim") orelse 4;
        const full_attention_interval = optUsize(tc, "full_attention_interval") orelse 4;
        const rms_norm_eps = optF32(tc, "rms_norm_eps") orelse 1e-6;
        const max_position_embeddings = optUsize(tc, "max_position_embeddings") orelse 1_048_576;
        const tie_word_embeddings = optBool(tc, "tie_word_embeddings") orelse optBool(root, "tie_word_embeddings") orelse false;

        // RoPE parameters
        var rope_theta: f32 = optF32(tc, "rope_theta") orelse 10_000_000.0;
        var partial_rotary_factor: f32 = optF32(tc, "partial_rotary_factor") orelse 0.25;
        var mrope_interleaved: bool = true;
        var mrope_section: [3]usize = .{ 11, 11, 10 };
        if (tc.get("rope_parameters")) |rp| {
            if (rp == .object) {
                if (optF32(rp.object, "rope_theta")) |t| rope_theta = t;
                if (optF32(rp.object, "partial_rotary_factor")) |p| partial_rotary_factor = p;
                if (optBool(rp.object, "mrope_interleaved")) |mi| mrope_interleaved = mi;
                if (rp.object.get("mrope_section")) |ms| {
                    if (ms == .array and ms.array.items.len == 3) {
                        for (0..3) |i| {
                            if (ms.array.items[i] == .integer and ms.array.items[i].integer >= 0) {
                                mrope_section[i] = @intCast(ms.array.items[i].integer);
                            }
                        }
                    }
                }
            }
        }

        // Layer types
        const layer_types = blk: {
            if (tc.get("layer_types")) |lt_val| {
                if (lt_val != .array or lt_val.array.items.len != num_hidden_layers) return error.InvalidConfig;
                const arr = try allocator.alloc(LayerType, num_hidden_layers);
                errdefer allocator.free(arr);
                for (lt_val.array.items, 0..) |item, i| {
                    if (item != .string) return error.InvalidConfig;
                    if (std.mem.eql(u8, item.string, "linear_attention")) {
                        arr[i] = .linear_attention;
                    } else if (std.mem.eql(u8, item.string, "full_attention") or
                        std.mem.eql(u8, item.string, "indexed_attention"))
                    {
                        arr[i] = .full_attention;
                    } else {
                        return error.InvalidConfig;
                    }
                }
                break :blk arr;
            }
            break :blk try buildPeriodicLayerTypes(allocator, num_hidden_layers, full_attention_interval);
        };
        errdefer allocator.free(layer_types);

        const output_gate_type: OutputGateType = blk: {
            if (tc.get("output_gate_type")) |og| {
                if (og == .string) {
                    if (std.mem.eql(u8, og.string, "sigmoid")) break :blk .sigmoid;
                    if (std.mem.eql(u8, og.string, "silu")) break :blk .silu;
                }
            }
            break :blk .sigmoid;
        };

        // Stop & EOS token IDs: text_config.eos_token_id governs PLE/Engram padding!
        const bos_token_id: u32 = @intCast(optUsize(tc, "bos_token_id") orelse 248044);
        var eos_token_id: u32 = 248044;
        if (tc.get("eos_token_id")) |ev| {
            if (ev == .integer and ev.integer >= 0) {
                eos_token_id = @intCast(ev.integer);
            } else if (ev == .array and ev.array.items.len > 0 and ev.array.items[0] == .integer) {
                eos_token_id = @intCast(ev.array.items[0].integer);
            }
        }
        var stop_token_ids: [4]u32 = .{ eos_token_id, 0, 0, 0 };
        var stop_token_count: usize = 1;
        if (root.get("eos_token_id")) |rev| {
            if (rev == .array) {
                stop_token_count = 0;
                for (rev.array.items) |item| {
                    if (item == .integer and item.integer >= 0 and stop_token_count < 4) {
                        stop_token_ids[stop_token_count] = @intCast(item.integer);
                        stop_token_count += 1;
                    }
                }
                if (stop_token_count == 0) {
                    stop_token_ids[0] = eos_token_id;
                    stop_token_count = 1;
                }
            } else if (rev == .integer and rev.integer >= 0) {
                stop_token_ids[0] = @intCast(rev.integer);
                stop_token_count = 1;
            }
        }

        // PLE / Engram
        var has_ple: bool = false;
        var ple_layer_idx: usize = 1;
        if (tc.get("ple_layer_ids")) |pl| {
            if (pl == .array and pl.array.items.len > 0) {
                if (pl.array.items[0] != .integer or pl.array.items[0].integer <= 0) return error.InvalidConfig;
                has_ple = true;
                ple_layer_idx = @intCast(pl.array.items[0].integer - 1);
            }
        }

        // Quantization config
        var quant_bits: u8 = 8;
        var quant_group_size: usize = AFFINE_GROUP_SIZE;
        if (root.get("quantization") orelse root.get("quantization_config")) |qv| {
            if (qv == .object) {
                if (optUsize(qv.object, "bits")) |b| quant_bits = @intCast(b);
                if (optUsize(qv.object, "group_size")) |g| quant_group_size = g;
            }
        }

        // MTP
        const mtp_layers = optUsize(tc, "mtp_num_hidden_layers") orelse 0;
        const has_mtp = mtp_layers > 0 or (tc.get("mtp") != null);

        // Vision tower
        var has_vision = false;
        var vision_cfg = Qwen4VisionConfig{};
        if (root.get("vision_config")) |vv| {
            if (vv == .object) {
                const vo = vv.object;
                has_vision = true;
                vision_cfg = .{
                    .depth = optUsize(vo, "depth") orelse 27,
                    .hidden_size = optUsize(vo, "hidden_size") orelse 1152,
                    .intermediate_size = optUsize(vo, "intermediate_size") orelse 4304,
                    .num_heads = optUsize(vo, "num_heads") orelse 16,
                    .in_channels = optUsize(vo, "in_channels") orelse 3,
                    .patch_size = optUsize(vo, "patch_size") orelse 16,
                    .spatial_merge_size = optUsize(vo, "spatial_merge_size") orelse 2,
                    .temporal_patch_size = optUsize(vo, "temporal_patch_size") orelse 2,
                    .out_hidden_size = optUsize(vo, "out_hidden_size") orelse hidden_size,
                    .num_position_embeddings = optUsize(vo, "num_position_embeddings") orelse 2304,
                };
            }
        }

        var cfg = Qwen4Config{
            .allocator = allocator,
            .vocab_size = vocab_size,
            .hidden_size = hidden_size,
            .num_hidden_layers = num_hidden_layers,
            .rms_norm_eps = rms_norm_eps,
            .tie_word_embeddings = tie_word_embeddings,
            .max_position_embeddings = max_position_embeddings,
            .bos_token_id = bos_token_id,
            .eos_token_id = eos_token_id,
            .stop_token_ids = stop_token_ids,
            .stop_token_count = stop_token_count,
            .num_attention_heads = num_attention_heads,
            .num_key_value_heads = num_key_value_heads,
            .head_dim = head_dim,
            .rope_theta = rope_theta,
            .partial_rotary_factor = partial_rotary_factor,
            .mrope_interleaved = mrope_interleaved,
            .mrope_section = mrope_section,
            .indexer_n_heads = optUsize(tc, "indexer_n_heads") orelse 4,
            .indexer_kv_heads = optUsize(tc, "indexer_kv_heads") orelse 1,
            .indexer_head_dim = optUsize(tc, "indexer_head_dim") orelse 128,
            .indexer_compress_ratio = optUsize(tc, "indexer_compress_ratio") orelse 4,
            .indexer_budget = optUsize(tc, "indexer_budget") orelse 2048,
            .linear_num_key_heads = linear_num_key_heads,
            .linear_num_value_heads = linear_num_value_heads,
            .linear_key_head_dim = linear_key_head_dim,
            .linear_value_head_dim = linear_value_head_dim,
            .linear_conv_kernel_dim = linear_conv_kernel_dim,
            .output_gate_type = output_gate_type,
            .full_attention_interval = full_attention_interval,
            .layer_types = layer_types,
            .num_experts = try reqUsize(tc, "num_experts"),
            .num_experts_per_tok = try reqUsize(tc, "num_experts_per_tok"),
            .moe_intermediate_size = try reqUsize(tc, "moe_intermediate_size"),
            .shared_expert_intermediate_size = try reqUsize(tc, "shared_expert_intermediate_size"),
            .hc_count = optUsize(tc, "hc_count") orelse 4,
            .hc_lowrank = optUsize(tc, "hc_lowrank") orelse 256,
            .has_ple = has_ple,
            .ple_layer_idx = ple_layer_idx,
            .ple_embed_dim = optUsize(tc, "ple_embed_dim") orelse hidden_size,
            .ple_conv_kernel_size = optUsize(tc, "ple_conv_kernel_size") orelse 4,
            .ngram_size = optUsize(tc, "ngram_size") orelse 3,
            .heads_per_ngram = optUsize(tc, "heads_per_ngram") orelse 8,
            .ngram_vocab_size_base = optU64(tc, "ngram_vocab_size_base") orelse 10_000_000,
            .ple_seed = optU64(tc, "seed") orelse 1234,
            .quant_bits = quant_bits,
            .quant_group_size = quant_group_size,
            .has_mtp = has_mtp,
            .mtp_num_hidden_layers = if (mtp_layers > 0) mtp_layers else 1,
            .has_dflash2 = false,
            .has_vision = has_vision,
            .vision_config = vision_cfg,
            .image_token_id = @intCast(optUsize(root, "image_token_id") orelse 248056),
            .video_token_id = @intCast(optUsize(root, "video_token_id") orelse 248057),
            .vision_start_token_id = @intCast(optUsize(root, "vision_start_token_id") orelse 248053),
            .vision_end_token_id = @intCast(optUsize(root, "vision_end_token_id") orelse 248054),
        };
        errdefer cfg.deinit();
        try cfg.validate();
        return cfg;
    }

    pub fn parseFromDir(allocator: std.mem.Allocator, dir: Io.Dir, io: Io, dir_path: []const u8) !Qwen4Config {
        const cfg_path = try std.fs.path.join(allocator, &.{ dir_path, "config.json" });
        defer allocator.free(cfg_path);
        const bytes = try dir.readFileAlloc(io, cfg_path, allocator, .limited(4 * 1024 * 1024));
        defer allocator.free(bytes);
        var cfg = try parseFromJson(allocator, bytes);
        errdefer cfg.deinit();

        // Official HF Qwen4 checkpoints place chat stop tokens (`[248046, 248044]`) in
        // `generation_config.json` while keeping `text_config.eos_token_id = 248044` for Engram padding.
        if (cfg.stop_token_count <= 1) {
            const gen_path = try std.fs.path.join(allocator, &.{ dir_path, "generation_config.json" });
            defer allocator.free(gen_path);
            if (dir.readFileAlloc(io, gen_path, allocator, .limited(1024 * 1024))) |gen_bytes| {
                defer allocator.free(gen_bytes);
                if (std.json.parseFromSlice(std.json.Value, allocator, gen_bytes, .{})) |parsed| {
                    defer parsed.deinit();
                    if (parsed.value == .object) {
                        if (parsed.value.object.get("eos_token_id")) |gev| {
                            if (gev == .array) {
                                var count: usize = 0;
                                var ids: [4]u32 = .{ 0, 0, 0, 0 };
                                for (gev.array.items) |item| {
                                    if (item == .integer and item.integer >= 0 and item.integer <= std.math.maxInt(u32) and count < 4) {
                                        ids[count] = @intCast(item.integer);
                                        count += 1;
                                    }
                                }
                                if (count > 0) {
                                    cfg.stop_token_ids = ids;
                                    cfg.stop_token_count = count;
                                }
                            }
                        }
                    }
                } else |_| {}
            } else |_| {}
        }
        return cfg;
    }
};

pub fn buildPeriodicLayerTypes(allocator: std.mem.Allocator, num_layers: usize, interval: usize) ![]LayerType {
    const out = try allocator.alloc(LayerType, num_layers);
    const k = @max(@as(usize, 1), interval);
    for (0..num_layers) |i| {
        out[i] = if ((i + 1) % k == 0) .full_attention else .linear_attention;
    }
    return out;
}

// ============================================================================
// Engram N-gram Hash Engine (splitmix64 + prime table sizes)
// ============================================================================

const SPLITMIX_GAMMA: u64 = 0x9E3779B97F4A7C15;
const SPLITMIX_M1: u64 = 0xBF58476D1CE4E5B9;
const SPLITMIX_M2: u64 = 0x94D049BB133111EB;
const PLE_LAYER_PRIME: u64 = 10007;

pub fn splitmix64(value: u64) u64 {
    var v = value +% SPLITMIX_GAMMA;
    v = (v ^ (v >> 30)) *% SPLITMIX_M1;
    v = (v ^ (v >> 27)) *% SPLITMIX_M2;
    return v ^ (v >> 31);
}

pub fn isPrime(v: u64) bool {
    if (v < 2) return false;
    if (v == 2) return true;
    if ((v & 1) == 0) return false;
    var d: u64 = 3;
    while (d * d <= v) : (d += 2) {
        if (v % d == 0) return false;
    }
    return true;
}

pub fn nthPrimeAfter(start: u64, count: usize) u64 {
    var p = start;
    var remaining = count;
    while (remaining > 0) : (remaining -= 1) {
        p += 1;
        while (!isPrime(p)) : (p += 1) {}
    }
    return p;
}

pub const EngramHashSpec = struct {
    ngram_size: usize,
    heads_per_ngram: usize,
    ngram_heads: usize,
    eos_token_id: u32,
    multipliers: [MAX_NGRAM_SIZE]u64 = @splat(0),
    head_vocab_sizes: [MAX_NGRAM_HEADS]u64 = @splat(0),

    pub fn init(cfg: *const Qwen4Config, ple_layer_index: usize) EngramHashSpec {
        var spec = EngramHashSpec{
            .ngram_size = cfg.ngram_size,
            .heads_per_ngram = cfg.heads_per_ngram,
            .ngram_heads = cfg.ngramHeads(),
            .eos_token_id = cfg.eos_token_id,
        };
        const vocab_u64: u64 = @max(@as(u64, 1), @as(u64, cfg.vocab_size));
        const max_i64: u64 = (@as(u64, 1) << 63) - 1;
        const half: u64 = @max(@as(u64, 1), (max_i64 / vocab_u64) / 2);
        const layer_seed: u64 = cfg.ple_seed +% PLE_LAYER_PRIME *% @as(u64, ple_layer_index);
        for (0..cfg.ngram_size) |i| {
            const h = splitmix64(layer_seed +% SPLITMIX_GAMMA *% @as(u64, i + 1));
            spec.multipliers[i] = 2 * (h % half) + 1;
        }
        const base_start = if (cfg.ngram_vocab_size_base > 0) cfg.ngram_vocab_size_base - 1 else 0;
        var p = base_start;
        // Advance past any earlier PLE layers first
        const skip = ple_layer_index * spec.ngram_heads;
        if (skip > 0) p = nthPrimeAfter(p, skip);
        for (0..spec.ngram_heads) |h| {
            p = nthPrimeAfter(p, 1);
            spec.head_vocab_sizes[h] = p;
        }
        return spec;
    }

    /// Computes per-head row indices for one token given its recent history `prev` (oldest-first,
    /// length `ngram_size - 1`, initialized to `eos_token_id`), matching `_shift_right_ignore_eos`.
    pub fn hashStep(self: *const EngramHashSpec, cur_tok: u32, prev: []const u32, out_rows: []u64) void {
        std.debug.assert(prev.len == self.ngram_size - 1);
        std.debug.assert(out_rows.len == self.ngram_heads);
        const eos = self.eos_token_id;

        var shifted: [MAX_NGRAM_SIZE]u32 = undefined;
        shifted[0] = cur_tok;
        shifted[1] = prev[self.ngram_size - 2];
        var s: usize = 2;
        while (s < self.ngram_size) : (s += 1) {
            const older = prev[self.ngram_size - 1 - s];
            shifted[s] = if (shifted[s - 1] == eos) eos else older;
        }

        // `tok * mult < 2^63`, so XOR stays strictly non-negative in both i64 and u64.
        var mixed: u64 = @as(u64, shifted[0]) * self.multipliers[0];
        var order: usize = 1;
        while (order < self.ngram_size) : (order += 1) {
            mixed ^= @as(u64, shifted[order]) * self.multipliers[order];
            const lo = (order - 1) * self.heads_per_ngram;
            for (0..self.heads_per_ngram) |j| {
                const h = lo + j;
                out_rows[h] = mixed % self.head_vocab_sizes[h];
            }
        }
    }
};

// ============================================================================
// Native Affine U8 Group-64 Host Matrix (Bit-Exact MLX 8-bit Layout)
// ============================================================================

pub const AffineG64HostMatrix = struct {
    rows: usize,
    cols: usize,
    weight: []u8, // [rows, cols] raw uint8 (identical byte layout to MLX U32 [rows, cols/4])
    scales: []u16, // [rows, cols / 64] BF16
    biases: []u16, // [rows, cols / 64] BF16

    pub fn groupsPerRow(self: *const AffineG64HostMatrix) usize {
        return self.cols / AFFINE_GROUP_SIZE;
    }

    pub fn deinit(self: *AffineG64HostMatrix, allocator: std.mem.Allocator) void {
        allocator.free(self.weight);
        allocator.free(self.scales);
        allocator.free(self.biases);
        self.* = .{ .rows = 0, .cols = 0, .weight = &.{}, .scales = &.{}, .biases = &.{} };
    }

    pub fn quantizeFromF32(allocator: std.mem.Allocator, src: []const f32, rows: usize, cols: usize) !AffineG64HostMatrix {
        std.debug.assert(cols % AFFINE_GROUP_SIZE == 0);
        std.debug.assert(src.len == rows * cols);
        const groups = cols / AFFINE_GROUP_SIZE;
        const weight = try allocator.alloc(u8, rows * cols);
        errdefer allocator.free(weight);
        const scales = try allocator.alloc(u16, rows * groups);
        errdefer allocator.free(scales);
        const biases = try allocator.alloc(u16, rows * groups);
        errdefer allocator.free(biases);

        for (0..rows) |r| {
            const row_src = src[r * cols ..][0..cols];
            const row_w = weight[r * cols ..][0..cols];
            for (0..groups) |g| {
                const base = g * AFFINE_GROUP_SIZE;
                var min_v: f32 = row_src[base];
                var max_v: f32 = row_src[base];
                for (1..AFFINE_GROUP_SIZE) |j| {
                    const v = row_src[base + j];
                    if (v < min_v) min_v = v;
                    if (v > max_v) max_v = v;
                }
                const span = max_v - min_v;
                const scale_raw: f32 = if (span > 0.0) span / 255.0 else 0.0;
                const s_bf16 = f32ToBf16(scale_raw);
                const b_bf16 = f32ToBf16(min_v);
                scales[r * groups + g] = s_bf16;
                biases[r * groups + g] = b_bf16;
                const s_f32 = bf16ToF32(s_bf16);
                const b_f32 = bf16ToF32(b_bf16);
                if (s_f32 > 0.0) {
                    const inv_s = 1.0 / s_f32;
                    for (0..AFFINE_GROUP_SIZE) |j| {
                        const qf = @round((row_src[base + j] - b_f32) * inv_s);
                        const qc = std.math.clamp(qf, 0.0, 255.0);
                        row_w[base + j] = @intFromFloat(qc);
                    }
                } else {
                    @memset(row_w[base .. base + AFFINE_GROUP_SIZE], 0);
                }
            }
        }
        return .{
            .rows = rows,
            .cols = cols,
            .weight = weight,
            .scales = scales,
            .biases = biases,
        };
    }

    pub fn dequantizeRow(self: *const AffineG64HostMatrix, row: usize, dst: []f32) void {
        std.debug.assert(dst.len == self.cols);
        const groups = self.groupsPerRow();
        const w_row = self.weight[row * self.cols ..][0..self.cols];
        const s_row = self.scales[row * groups ..][0..groups];
        const b_row = self.biases[row * groups ..][0..groups];
        for (0..groups) |g| {
            const s = bf16ToF32(s_row[g]);
            const b = bf16ToF32(b_row[g]);
            const base = g * AFFINE_GROUP_SIZE;
            for (0..AFFINE_GROUP_SIZE) |j| {
                dst[base + j] = @as(f32, @floatFromInt(w_row[base + j])) * s + b;
            }
        }
    }

    pub fn matvecF64(self: *const AffineG64HostMatrix, x: []const f32, out: []f32) void {
        std.debug.assert(x.len == self.cols);
        std.debug.assert(out.len == self.rows);
        const groups = self.groupsPerRow();
        for (0..self.rows) |r| {
            const w_row = self.weight[r * self.cols ..][0..self.cols];
            const s_row = self.scales[r * groups ..][0..groups];
            const b_row = self.biases[r * groups ..][0..groups];
            var acc: f64 = 0.0;
            for (0..groups) |g| {
                const s: f64 = bf16ToF32(s_row[g]);
                const b: f64 = bf16ToF32(b_row[g]);
                const base = g * AFFINE_GROUP_SIZE;
                for (0..AFFINE_GROUP_SIZE) |j| {
                    const w_val: f64 = @as(f64, @floatFromInt(w_row[base + j])) * s + b;
                    acc += w_val * @as(f64, x[base + j]);
                }
            }
            out[r] = @floatCast(acc);
        }
    }
};

// ============================================================================
// Native HINT8-PC Host Matrix (Signed FWHT-256 INT8 + Per-Channel F32 Scales)
// ============================================================================

/// Canonical Qwen4 quantized linear / MoE expert weight matrix (`HINT8-PC`):
/// - `weight`: `[num_experts * rows_per_expert, cols]` signed `i8` (rotated by `H_256 * D(seed)`)
/// - `scales`: `[num_experts * rows_per_expert]` FP32 (1 per-channel scale per row)
pub const Hint8HostMatrix = struct {
    num_experts: usize,
    rows_per_expert: usize,
    cols: usize,
    weight: []i8,
    scales: []f32,
    seed: u32 = HINT8_SEED,

    pub fn totalRows(self: *const Hint8HostMatrix) usize {
        return self.num_experts * self.rows_per_expert;
    }

    pub fn numBlocks(self: *const Hint8HostMatrix) usize {
        return self.cols / HINT8_BLOCK_SIZE;
    }

    pub fn deinit(self: *Hint8HostMatrix, allocator: std.mem.Allocator) void {
        allocator.free(self.weight);
        allocator.free(self.scales);
        self.* = .{
            .num_experts = 0,
            .rows_per_expert = 0,
            .cols = 0,
            .weight = &.{},
            .scales = &.{},
        };
    }

    pub fn quantizeFromF32(
        allocator: std.mem.Allocator,
        src: []const f32,
        num_experts: usize,
        rows_per_expert: usize,
        cols: usize,
    ) !Hint8HostMatrix {
        std.debug.assert(num_experts > 0 and rows_per_expert > 0 and cols > 0);
        std.debug.assert(cols % HINT8_BLOCK_SIZE == 0);
        const total_rows = num_experts * rows_per_expert;
        std.debug.assert(src.len == total_rows * cols);

        const num_blocks = cols / HINT8_BLOCK_SIZE;
        const weight = try allocator.alloc(i8, total_rows * cols);
        errdefer allocator.free(weight);
        const scales = try allocator.alloc(f32, total_rows);
        errdefer allocator.free(scales);
        const row_rot = try allocator.alloc(f32, cols);
        defer allocator.free(row_rot);

        for (0..num_experts) |e| {
            for (0..rows_per_expert) |r| {
                const abs_row = e * rows_per_expert + r;
                const row_base = abs_row * cols;
                var amax: f32 = 0.0;
                for (0..num_blocks) |g| {
                    const col_base = g * HINT8_BLOCK_SIZE;
                    const blk: *[HINT8_BLOCK_SIZE]f32 = @ptrCast(row_rot[col_base..][0..HINT8_BLOCK_SIZE]);
                    for (0..HINT8_BLOCK_SIZE) |j| {
                        const col_u32: u32 = @intCast(col_base + j);
                        blk[j] = src[row_base + col_base + j] * metal.int8_kernels.hadamardSignF32(col_u32, HINT8_SEED);
                    }
                    metal.int8_kernels.fwht256InPlace(blk);
                    for (blk) |v| {
                        const av = @abs(v);
                        if (av > amax) amax = av;
                    }
                }
                const scale: f32 = amax / 127.0;
                const inv_scale: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
                scales[abs_row] = scale;

                for (0..cols) |j| {
                    const clamped = std.math.clamp(row_rot[j] * inv_scale, -127.0, 127.0);
                    weight[row_base + j] = @intFromFloat(@round(clamped));
                }
            }
        }

        return .{
            .num_experts = num_experts,
            .rows_per_expert = rows_per_expert,
            .cols = cols,
            .weight = weight,
            .scales = scales,
            .seed = HINT8_SEED,
        };
    }

    pub fn matvecExpertF64(self: *const Hint8HostMatrix, expert_idx: usize, x: []const f32, out: []f32) void {
        std.debug.assert(expert_idx < self.num_experts);
        std.debug.assert(x.len == self.cols);
        std.debug.assert(out.len == self.rows_per_expert);
        const num_blocks = self.numBlocks();

        // Pre-rotate `x` once into the HINT8 Hadamard domain
        var x_rot_blocks: [64][HINT8_BLOCK_SIZE]f32 = undefined;
        std.debug.assert(num_blocks <= 64);
        for (0..num_blocks) |g| {
            const col_base = g * HINT8_BLOCK_SIZE;
            for (0..HINT8_BLOCK_SIZE) |j| {
                const col_u32: u32 = @intCast(col_base + j);
                x_rot_blocks[g][j] = x[col_base + j] * metal.int8_kernels.hadamardSignF32(col_u32, self.seed);
            }
            metal.int8_kernels.fwht256InPlace(&x_rot_blocks[g]);
        }

        const w_exp_base = expert_idx * self.rows_per_expert * self.cols;
        const s_exp_base = expert_idx * self.rows_per_expert;
        for (0..self.rows_per_expert) |r| {
            const w_row = self.weight[w_exp_base + r * self.cols ..][0..self.cols];
            const sc: f64 = self.scales[s_exp_base + r];
            var dot: f64 = 0.0;
            for (0..num_blocks) |g| {
                const base = g * HINT8_BLOCK_SIZE;
                for (0..HINT8_BLOCK_SIZE) |j| {
                    dot += @as(f64, @floatFromInt(w_row[base + j])) * @as(f64, x_rot_blocks[g][j]);
                }
            }
            out[r] = @floatCast(dot * sc);
        }
    }

    pub fn matvecF64(self: *const Hint8HostMatrix, x: []const f32, out: []f32) void {
        std.debug.assert(self.num_experts == 1);
        self.matvecExpertF64(0, x, out);
    }
};

// ============================================================================
// Native HINT4L Block-256 Host Matrix (FWHT-256 NF4_I8 4.125 bpw + Block-Major F32 Scales)
// ============================================================================

/// Exact midpoint search mapping normalized rotated value `v` to NF4_I8 nibble `0..15`.
pub inline fn quantizeNf4Nibble(v: f32) u4 {
    var idx: u4 = 0;
    inline for (HINT4L_NF4_MIDPOINTS) |m| {
        if (v > m) idx += 1;
    }
    return idx;
}

/// Routed MoE expert weight matrix (`HINT4L`, `NF4_I8` B256, `4.125 bpw`):
/// - `weight`: `[num_experts * rows_per_expert, cols / 2]` packed `u8` (`lo = col 2*k`, `hi = col 2*k + 1`)
/// - `scales`: `[num_experts, cols / 256, rows_per_expert]` FP32 (per-expert block-major!)
pub const Hint4lHostMatrix = struct {
    num_experts: usize,
    rows_per_expert: usize,
    cols: usize,
    weight: []u8,
    scales: []f32,
    seed: u32 = HINT8_SEED,

    pub fn totalRows(self: *const Hint4lHostMatrix) usize {
        return self.num_experts * self.rows_per_expert;
    }

    pub fn packedCols(self: *const Hint4lHostMatrix) usize {
        return self.cols / 2;
    }

    pub fn numBlocks(self: *const Hint4lHostMatrix) usize {
        return self.cols / HINT8_BLOCK_SIZE;
    }

    pub fn deinit(self: *Hint4lHostMatrix, allocator: std.mem.Allocator) void {
        allocator.free(self.weight);
        allocator.free(self.scales);
        self.* = .{
            .num_experts = 0,
            .rows_per_expert = 0,
            .cols = 0,
            .weight = &.{},
            .scales = &.{},
        };
    }

    pub fn quantizeFromF32(
        allocator: std.mem.Allocator,
        src: []const f32,
        num_experts: usize,
        rows_per_expert: usize,
        cols: usize,
    ) !Hint4lHostMatrix {
        std.debug.assert(num_experts > 0 and rows_per_expert > 0 and cols > 0);
        std.debug.assert(cols % HINT8_BLOCK_SIZE == 0);
        const total_rows = num_experts * rows_per_expert;
        std.debug.assert(src.len == total_rows * cols);

        const packed_cols = cols / 2;
        const num_blocks = cols / HINT8_BLOCK_SIZE;
        const weight = try allocator.alloc(u8, total_rows * packed_cols);
        errdefer allocator.free(weight);
        const scales = try allocator.alloc(f32, num_experts * num_blocks * rows_per_expert);
        errdefer allocator.free(scales);

        var block: [HINT8_BLOCK_SIZE]f32 = undefined;
        for (0..num_experts) |e| {
            const s_exp_base = e * num_blocks * rows_per_expert;
            for (0..rows_per_expert) |r| {
                const abs_row = e * rows_per_expert + r;
                const row_src_base = abs_row * cols;
                const row_dst_base = abs_row * packed_cols;
                for (0..num_blocks) |g| {
                    const col_base = g * HINT8_BLOCK_SIZE;
                    for (0..HINT8_BLOCK_SIZE) |j| {
                        const col_u32: u32 = @intCast(col_base + j);
                        block[j] = src[row_src_base + col_base + j] * metal.int8_kernels.hadamardSignF32(col_u32, HINT8_SEED);
                    }
                    metal.int8_kernels.fwht256InPlace(&block);

                    var amax: f32 = 0.0;
                    for (block) |v| {
                        const av = @abs(v);
                        if (av > amax) amax = av;
                    }
                    const scale: f32 = amax / 127.0;
                    const inv_scale: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
                    scales[s_exp_base + g * rows_per_expert + r] = scale;

                    const dst_blk_base = row_dst_base + g * (HINT8_BLOCK_SIZE / 2);
                    for (0..HINT8_BLOCK_SIZE / 2) |k| {
                        const lo = quantizeNf4Nibble(block[2 * k] * inv_scale);
                        const hi = quantizeNf4Nibble(block[2 * k + 1] * inv_scale);
                        weight[dst_blk_base + k] = @as(u8, lo) | (@as(u8, hi) << 4);
                    }
                }
            }
        }

        return .{
            .num_experts = num_experts,
            .rows_per_expert = rows_per_expert,
            .cols = cols,
            .weight = weight,
            .scales = scales,
            .seed = HINT8_SEED,
        };
    }

    pub fn matvecExpertF64(self: *const Hint4lHostMatrix, expert_idx: usize, x: []const f32, out: []f32) void {
        std.debug.assert(expert_idx < self.num_experts);
        std.debug.assert(x.len == self.cols);
        std.debug.assert(out.len == self.rows_per_expert);
        const num_blocks = self.numBlocks();
        const packed_cols = self.packedCols();

        var x_rot_blocks: [64][HINT8_BLOCK_SIZE]f32 = undefined;
        std.debug.assert(num_blocks <= 64);
        for (0..num_blocks) |g| {
            const col_base = g * HINT8_BLOCK_SIZE;
            for (0..HINT8_BLOCK_SIZE) |j| {
                const col_u32: u32 = @intCast(col_base + j);
                x_rot_blocks[g][j] = x[col_base + j] * metal.int8_kernels.hadamardSignF32(col_u32, self.seed);
            }
            metal.int8_kernels.fwht256InPlace(&x_rot_blocks[g]);
        }

        const w_exp_base = expert_idx * self.rows_per_expert * packed_cols;
        const s_exp_base = expert_idx * num_blocks * self.rows_per_expert;
        for (0..self.rows_per_expert) |r| {
            const w_row = self.weight[w_exp_base + r * packed_cols ..][0..packed_cols];
            var acc: f64 = 0.0;
            for (0..num_blocks) |g| {
                const sc: f64 = self.scales[s_exp_base + g * self.rows_per_expert + r];
                const blk_bytes = w_row[g * (HINT8_BLOCK_SIZE / 2) ..][0 .. HINT8_BLOCK_SIZE / 2];
                var blk_dot: f64 = 0.0;
                for (0..HINT8_BLOCK_SIZE / 2) |k| {
                    const byte = blk_bytes[k];
                    const w_lo: f64 = @floatFromInt(HINT4L_NF4_I8[byte & 0xF]);
                    const w_hi: f64 = @floatFromInt(HINT4L_NF4_I8[byte >> 4]);
                    blk_dot += w_lo * @as(f64, x_rot_blocks[g][2 * k]) + w_hi * @as(f64, x_rot_blocks[g][2 * k + 1]);
                }
                acc += blk_dot * sc;
            }
            out[r] = @floatCast(acc);
        }
    }
};

// ============================================================================
// Synthetic Host Weights for End-to-End CPU Oracle & Metal Parity Tests
// ============================================================================

pub const HcHostWeights = struct {
    hc_norm: []f32, // [hc_dim] (already folded 1+w)
    input_mix_weight_down: Hint8HostMatrix, // [lowrank + (hc if combine else 0), hc_dim]
    input_mix_weight_up: Hint8HostMatrix, // [hc_dim, lowrank]
    use_combine: bool,

    pub fn deinit(self: *HcHostWeights, allocator: std.mem.Allocator) void {
        allocator.free(self.hc_norm);
        self.input_mix_weight_down.deinit(allocator);
        self.input_mix_weight_up.deinit(allocator);
    }
};

pub const GdnHostWeights = struct {
    in_proj_qkv: Hint8HostMatrix, // [conv_dim, D]
    in_proj_z: Hint8HostMatrix, // [val_dim, D]
    in_proj_b: Hint8HostMatrix, // [n_v, D]
    in_proj_a: Hint8HostMatrix, // [n_v, D]
    conv1d_weight: []f32, // [conv_dim, K]
    dt_bias: []f32, // [n_v]
    a_log: []f32, // [n_v]
    norm_weight: []f32, // [dv] (NOT +1 folded)
    out_proj: Hint8HostMatrix, // [D, val_dim]

    pub fn deinit(self: *GdnHostWeights, allocator: std.mem.Allocator) void {
        self.in_proj_qkv.deinit(allocator);
        self.in_proj_z.deinit(allocator);
        self.in_proj_b.deinit(allocator);
        self.in_proj_a.deinit(allocator);
        allocator.free(self.conv1d_weight);
        allocator.free(self.dt_bias);
        allocator.free(self.a_log);
        allocator.free(self.norm_weight);
        self.out_proj.deinit(allocator);
    }
};

pub const QsaAttnHostWeights = struct {
    q_proj: Hint8HostMatrix, // [2 * q_dim, D]
    k_proj: Hint8HostMatrix, // [kv_dim, D]
    v_proj: Hint8HostMatrix, // [kv_dim, D]
    o_proj: Hint8HostMatrix, // [D, q_dim]
    q_norm: []f32, // [hd] (folded 1+w)
    k_norm: []f32, // [hd] (folded 1+w)
    indexer_qk_proj: Hint8HostMatrix, // [(idx_nh + 1) * idx_hd, D]
    indexer_q_norm: []f32, // [idx_hd] (folded 1+w)
    indexer_k_norm: []f32, // [idx_hd] (folded 1+w)

    pub fn deinit(self: *QsaAttnHostWeights, allocator: std.mem.Allocator) void {
        self.q_proj.deinit(allocator);
        self.k_proj.deinit(allocator);
        self.v_proj.deinit(allocator);
        self.o_proj.deinit(allocator);
        allocator.free(self.q_norm);
        allocator.free(self.k_norm);
        self.indexer_qk_proj.deinit(allocator);
        allocator.free(self.indexer_q_norm);
        allocator.free(self.indexer_k_norm);
    }
};

pub const MoeHostWeights = struct {
    router_gate: []f32, // [num_experts, D] (stored BF16 on disk)
    // Stacked [num_experts, out, in] contiguous per-expert HINT8-B256 matrices
    experts_gate: Hint8HostMatrix, // [num_experts, moe_ff, D]
    experts_up: Hint8HostMatrix, // [num_experts, moe_ff, D]
    experts_down: Hint8HostMatrix, // [num_experts, D, moe_ff]
    shared_gate: Hint8HostMatrix, // [shared_ff, D]
    shared_up: Hint8HostMatrix, // [shared_ff, D]
    shared_down: Hint8HostMatrix, // [D, shared_ff]
    shared_expert_gate: []f32, // [D]

    pub fn deinit(self: *MoeHostWeights, allocator: std.mem.Allocator) void {
        allocator.free(self.router_gate);
        self.experts_gate.deinit(allocator);
        self.experts_up.deinit(allocator);
        self.experts_down.deinit(allocator);
        self.shared_gate.deinit(allocator);
        self.shared_up.deinit(allocator);
        self.shared_down.deinit(allocator);
        allocator.free(self.shared_expert_gate);
    }
};

pub const PleHostWeights = struct {
    tables: []AffineG64HostMatrix, // [ngram_heads], each [prime_h, ngram_head_dim]
    key_proj: Hint8HostMatrix, // [hc_dim, ple_embed_dim]
    value_proj: Hint8HostMatrix, // [D, ple_embed_dim]
    norm_key: []f32, // [hc_dim]
    norm_query: []f32, // [hc_dim]
    norm_conv: []f32, // [hc_dim]
    conv1d_weight: []f32, // [hc_dim, ple_conv_kernel_size]

    pub fn deinit(self: *PleHostWeights, allocator: std.mem.Allocator) void {
        for (self.tables) |*t| t.deinit(allocator);
        allocator.free(self.tables);
        self.key_proj.deinit(allocator);
        self.value_proj.deinit(allocator);
        allocator.free(self.norm_key);
        allocator.free(self.norm_query);
        allocator.free(self.norm_conv);
        allocator.free(self.conv1d_weight);
    }
};

pub const LayerAttnHostWeights = union(LayerType) {
    linear_attention: GdnHostWeights,
    full_attention: QsaAttnHostWeights,

    pub fn deinit(self: *LayerAttnHostWeights, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .linear_attention => |*g| g.deinit(allocator),
            .full_attention => |*a| a.deinit(allocator),
        }
    }
};

pub const Qwen4LayerHostWeights = struct {
    attn_hc: HcHostWeights,
    attn: LayerAttnHostWeights,
    mlp_hc: HcHostWeights,
    moe: MoeHostWeights,

    pub fn deinit(self: *Qwen4LayerHostWeights, allocator: std.mem.Allocator) void {
        self.attn_hc.deinit(allocator);
        self.attn.deinit(allocator);
        self.mlp_hc.deinit(allocator);
        self.moe.deinit(allocator);
    }
};

pub const Qwen4MtpHostWeights = struct {
    pre_fc_norm_embedding: []f32, // [D]
    pre_fc_norm_hidden: []f32, // [hc_dim]
    fc_embedding: Hint8HostMatrix, // [D, D]
    fc_hidden: Hint8HostMatrix, // [D, D]
    layer: Qwen4LayerHostWeights, // full_attention + MoE
    hc_mixer: HcHostWeights, // use_combine=false

    pub fn deinit(self: *Qwen4MtpHostWeights, allocator: std.mem.Allocator) void {
        allocator.free(self.pre_fc_norm_embedding);
        allocator.free(self.pre_fc_norm_hidden);
        self.fc_embedding.deinit(allocator);
        self.fc_hidden.deinit(allocator);
        self.layer.deinit(allocator);
        self.hc_mixer.deinit(allocator);
    }
};

pub const Qwen4HostWeights = struct {
    allocator: std.mem.Allocator,
    config: Qwen4Config,
    embed_tokens: AffineG64HostMatrix, // [V, D]
    layers: []Qwen4LayerHostWeights,
    ple: ?PleHostWeights = null,
    hc_mixer: HcHostWeights, // use_combine=false
    lm_head: ?Hint8HostMatrix = null, // [V, D] when !tie_word_embeddings
    mtp: ?Qwen4MtpHostWeights = null,
    vision: ?qwen38.vision.Qwen38VisionHostWeights = null,

    pub fn deinit(self: *Qwen4HostWeights) void {
        self.embed_tokens.deinit(self.allocator);
        for (self.layers) |*l| l.deinit(self.allocator);
        self.allocator.free(self.layers);
        if (self.ple) |*p| p.deinit(self.allocator);
        self.hc_mixer.deinit(self.allocator);
        if (self.lm_head) |*lm| lm.deinit(self.allocator);
        if (self.mtp) |*m| m.deinit(self.allocator);
        if (self.vision) |*v| v.deinit();
        self.config.deinit();
    }

    pub fn initSynthetic(allocator: std.mem.Allocator, cfg_in: Qwen4Config, seed: u64) !Qwen4HostWeights {
        var cfg = try cfg_in.clone(allocator);
        errdefer cfg.deinit();
        try cfg.validate();

        var prng = std.Random.DefaultPrng.init(seed);
        const rand = prng.random();

        const d = cfg.hidden_size;
        const hc_dim = cfg.hcDim();

        var embed_tokens = try randAffineG64(allocator, rand, cfg.vocab_size, d, 0.25);
        errdefer embed_tokens.deinit(allocator);

        const layers = try allocator.alloc(Qwen4LayerHostWeights, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (0..built) |i| layers[i].deinit(allocator);
            allocator.free(layers);
        }

        for (0..cfg.num_hidden_layers) |li| {
            layers[li] = try initSyntheticLayer(allocator, rand, &cfg, cfg.layer_types[li]);
            built += 1;
        }

        var ple: ?PleHostWeights = null;
        errdefer if (ple) |*p| p.deinit(allocator);
        if (cfg.has_ple) {
            const hash_spec = EngramHashSpec.init(&cfg, 0);
            const n_heads = cfg.ngramHeads();
            const hdim = cfg.ngramHeadDim();
            const tables = try allocator.alloc(AffineG64HostMatrix, n_heads);
            var t_built: usize = 0;
            errdefer {
                for (0..t_built) |i| tables[i].deinit(allocator);
                allocator.free(tables);
            }
            for (0..n_heads) |h| {
                const rows: usize = @intCast(hash_spec.head_vocab_sizes[h]);
                tables[h] = try randAffineG64(allocator, rand, rows, hdim, 0.2);
                t_built += 1;
            }
            var kp = try randHint8(allocator, rand, 1, hc_dim, cfg.ple_embed_dim, 0.08);
            errdefer kp.deinit(allocator);
            var vp = try randHint8(allocator, rand, 1, d, cfg.ple_embed_dim, 0.08);
            errdefer vp.deinit(allocator);
            const nk = try randNormF32(allocator, rand, hc_dim);
            errdefer allocator.free(nk);
            const nq = try randNormF32(allocator, rand, hc_dim);
            errdefer allocator.free(nq);
            const nc = try randNormF32(allocator, rand, hc_dim);
            errdefer allocator.free(nc);
            const cw = try randF32(allocator, rand, hc_dim * cfg.ple_conv_kernel_size, 0.15);
            errdefer allocator.free(cw);
            ple = .{
                .tables = tables,
                .key_proj = kp,
                .value_proj = vp,
                .norm_key = nk,
                .norm_query = nq,
                .norm_conv = nc,
                .conv1d_weight = cw,
            };
        }

        var hc_mixer = try initSyntheticHc(allocator, rand, &cfg, false);
        errdefer hc_mixer.deinit(allocator);

        var lm_head: ?Hint8HostMatrix = null;
        errdefer if (lm_head) |*lm| lm.deinit(allocator);
        if (!cfg.tie_word_embeddings) {
            lm_head = try randHint8(allocator, rand, 1, cfg.vocab_size, d, 0.12);
        }

        var mtp: ?Qwen4MtpHostWeights = null;
        errdefer if (mtp) |*m| m.deinit(allocator);
        if (cfg.has_mtp) {
            const pne = try randNormF32(allocator, rand, d);
            errdefer allocator.free(pne);
            const pnh = try randNormF32(allocator, rand, hc_dim);
            errdefer allocator.free(pnh);
            var fe = try randHint8(allocator, rand, 1, d, d, 0.1);
            errdefer fe.deinit(allocator);
            var fh = try randHint8(allocator, rand, 1, d, d, 0.1);
            errdefer fh.deinit(allocator);
            var mtp_layer = try initSyntheticLayer(allocator, rand, &cfg, .full_attention);
            errdefer mtp_layer.deinit(allocator);
            var mtp_mixer = try initSyntheticHc(allocator, rand, &cfg, false);
            errdefer mtp_mixer.deinit(allocator);
            mtp = .{
                .pre_fc_norm_embedding = pne,
                .pre_fc_norm_hidden = pnh,
                .fc_embedding = fe,
                .fc_hidden = fh,
                .layer = mtp_layer,
                .hc_mixer = mtp_mixer,
            };
        }

        var vis: ?qwen38.vision.Qwen38VisionHostWeights = null;
        errdefer if (vis) |*v| v.deinit();
        if (cfg.has_vision) {
            vis = try qwen38.vision.Qwen38VisionHostWeights.initSynthetic(allocator, cfg.vision_config, seed ^ 0x5150_7171);
        }

        return .{
            .allocator = allocator,
            .config = cfg,
            .embed_tokens = embed_tokens,
            .layers = layers,
            .ple = ple,
            .hc_mixer = hc_mixer,
            .lm_head = lm_head,
            .mtp = mtp,
            .vision = vis,
        };
    }
};

fn initSyntheticHc(allocator: std.mem.Allocator, rand: std.Random, cfg: *const Qwen4Config, use_combine: bool) !HcHostWeights {
    const hc_dim = cfg.hcDim();
    const down_rows = cfg.hc_lowrank + (if (use_combine) cfg.hc_count else 0);
    const hc_norm = try randNormF32(allocator, rand, hc_dim);
    errdefer allocator.free(hc_norm);
    var down = try randHint8(allocator, rand, 1, down_rows, hc_dim, 0.08);
    errdefer down.deinit(allocator);
    var up = try randHint8(allocator, rand, 1, hc_dim, cfg.hc_lowrank, 0.08);
    errdefer up.deinit(allocator);
    return .{
        .hc_norm = hc_norm,
        .input_mix_weight_down = down,
        .input_mix_weight_up = up,
        .use_combine = use_combine,
    };
}

fn initSyntheticLayer(allocator: std.mem.Allocator, rand: std.Random, cfg: *const Qwen4Config, lt: LayerType) !Qwen4LayerHostWeights {
    const d = cfg.hidden_size;
    var attn_hc = try initSyntheticHc(allocator, rand, cfg, true);
    errdefer attn_hc.deinit(allocator);

    var attn: LayerAttnHostWeights = switch (lt) {
        .linear_attention => blk: {
            var qkv = try randHint8(allocator, rand, 1, cfg.gdnConvDim(), d, 0.08);
            errdefer qkv.deinit(allocator);
            var z = try randHint8(allocator, rand, 1, cfg.gdnValueDim(), d, 0.08);
            errdefer z.deinit(allocator);
            var b = try randHint8(allocator, rand, 1, cfg.linear_num_value_heads, d, 0.08);
            errdefer b.deinit(allocator);
            var a = try randHint8(allocator, rand, 1, cfg.linear_num_value_heads, d, 0.08);
            errdefer a.deinit(allocator);
            const conv_w = try randF32(allocator, rand, cfg.gdnConvDim() * cfg.linear_conv_kernel_dim, 0.2);
            errdefer allocator.free(conv_w);
            const dt_bias = try randF32(allocator, rand, cfg.linear_num_value_heads, 0.3);
            errdefer allocator.free(dt_bias);
            const a_log = try allocator.alloc(f32, cfg.linear_num_value_heads);
            errdefer allocator.free(a_log);
            for (a_log) |*x| x.* = -1.5 + rand.float(f32) * 1.0;
            const norm_w = try randNormF32(allocator, rand, cfg.linear_value_head_dim);
            errdefer allocator.free(norm_w);
            var out_proj = try randHint8(allocator, rand, 1, d, cfg.gdnValueDim(), 0.08);
            errdefer out_proj.deinit(allocator);
            break :blk .{ .linear_attention = .{
                .in_proj_qkv = qkv,
                .in_proj_z = z,
                .in_proj_b = b,
                .in_proj_a = a,
                .conv1d_weight = conv_w,
                .dt_bias = dt_bias,
                .a_log = a_log,
                .norm_weight = norm_w,
                .out_proj = out_proj,
            } };
        },
        .full_attention => blk: {
            var qp = try randHint8(allocator, rand, 1, cfg.qProjOutDim(), d, 0.08);
            errdefer qp.deinit(allocator);
            var kp = try randHint8(allocator, rand, 1, cfg.kvDim(), d, 0.08);
            errdefer kp.deinit(allocator);
            var vp = try randHint8(allocator, rand, 1, cfg.kvDim(), d, 0.08);
            errdefer vp.deinit(allocator);
            var op = try randHint8(allocator, rand, 1, d, cfg.qDim(), 0.08);
            errdefer op.deinit(allocator);
            const qn = try randNormF32(allocator, rand, cfg.head_dim);
            errdefer allocator.free(qn);
            const kn = try randNormF32(allocator, rand, cfg.head_dim);
            errdefer allocator.free(kn);
            var iqk = try randHint8(allocator, rand, 1, cfg.indexerProjOutDim(), d, 0.12);
            errdefer iqk.deinit(allocator);
            const iqn = try randNormF32(allocator, rand, cfg.indexer_head_dim);
            errdefer allocator.free(iqn);
            const ikn = try randNormF32(allocator, rand, cfg.indexer_head_dim);
            errdefer allocator.free(ikn);
            break :blk .{ .full_attention = .{
                .q_proj = qp,
                .k_proj = kp,
                .v_proj = vp,
                .o_proj = op,
                .q_norm = qn,
                .k_norm = kn,
                .indexer_qk_proj = iqk,
                .indexer_q_norm = iqn,
                .indexer_k_norm = ikn,
            } };
        },
    };
    errdefer attn.deinit(allocator);

    var mlp_hc = try initSyntheticHc(allocator, rand, cfg, true);
    errdefer mlp_hc.deinit(allocator);

    const router_gate = try randF32(allocator, rand, cfg.num_experts * d, 0.2);
    errdefer allocator.free(router_gate);
    var eg = try randHint8(allocator, rand, cfg.num_experts, cfg.moe_intermediate_size, d, 0.08);
    errdefer eg.deinit(allocator);
    var eu = try randHint8(allocator, rand, cfg.num_experts, cfg.moe_intermediate_size, d, 0.08);
    errdefer eu.deinit(allocator);
    var ed = try randHint8(allocator, rand, cfg.num_experts, d, cfg.moe_intermediate_size, 0.08);
    errdefer ed.deinit(allocator);
    var sg = try randHint8(allocator, rand, 1, cfg.shared_expert_intermediate_size, d, 0.08);
    errdefer sg.deinit(allocator);
    var su = try randHint8(allocator, rand, 1, cfg.shared_expert_intermediate_size, d, 0.08);
    errdefer su.deinit(allocator);
    var sd = try randHint8(allocator, rand, 1, d, cfg.shared_expert_intermediate_size, 0.08);
    errdefer sd.deinit(allocator);
    const s_gate = try randF32(allocator, rand, d, 0.15);
    errdefer allocator.free(s_gate);

    return .{
        .attn_hc = attn_hc,
        .attn = attn,
        .mlp_hc = mlp_hc,
        .moe = .{
            .router_gate = router_gate,
            .experts_gate = eg,
            .experts_up = eu,
            .experts_down = ed,
            .shared_gate = sg,
            .shared_up = su,
            .shared_down = sd,
            .shared_expert_gate = s_gate,
        },
    };
}

fn randF32(allocator: std.mem.Allocator, rand: std.Random, n: usize, scale: f32) ![]f32 {
    const out = try allocator.alloc(f32, n);
    for (out) |*x| x.* = bf16ToF32(f32ToBf16((rand.float(f32) * 2.0 - 1.0) * scale));
    return out;
}

fn randNormF32(allocator: std.mem.Allocator, rand: std.Random, n: usize) ![]f32 {
    const out = try allocator.alloc(f32, n);
    for (out) |*x| x.* = bf16ToF32(f32ToBf16(0.85 + rand.float(f32) * 0.3));
    return out;
}

fn randAffineG64(allocator: std.mem.Allocator, rand: std.Random, rows: usize, cols: usize, scale: f32) !AffineG64HostMatrix {
    const tmp = try allocator.alloc(f32, rows * cols);
    defer allocator.free(tmp);
    for (tmp) |*x| x.* = (rand.float(f32) * 2.0 - 1.0) * scale;
    return AffineG64HostMatrix.quantizeFromF32(allocator, tmp, rows, cols);
}

fn randHint8(allocator: std.mem.Allocator, rand: std.Random, num_experts: usize, rows_per_expert: usize, cols: usize, scale: f32) !Hint8HostMatrix {
    const tmp = try allocator.alloc(f32, num_experts * rows_per_expert * cols);
    defer allocator.free(tmp);
    for (tmp) |*x| x.* = (rand.float(f32) * 2.0 - 1.0) * scale;
    return Hint8HostMatrix.quantizeFromF32(allocator, tmp, num_experts, rows_per_expert, cols);
}

fn reqUsize(obj: std.json.ObjectMap, key: []const u8) Qwen4Error!usize {
    return optUsize(obj, key) orelse error.MissingField;
}

fn optUsize(obj: std.json.ObjectMap, key: []const u8) ?usize {
    const v = obj.get(key) orelse return null;
    if (v != .integer or v.integer < 0) return null;
    return @intCast(v.integer);
}

fn optU64(obj: std.json.ObjectMap, key: []const u8) ?u64 {
    const v = obj.get(key) orelse return null;
    if (v != .integer or v.integer < 0) return null;
    return @intCast(v.integer);
}

fn optF32(obj: std.json.ObjectMap, key: []const u8) ?f32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .float => @floatCast(v.float),
        .integer => @floatFromInt(v.integer),
        else => null,
    };
}

fn optBool(obj: std.json.ObjectMap, key: []const u8) ?bool {
    const v = obj.get(key) orelse return null;
    if (v != .bool) return null;
    return v.bool;
}

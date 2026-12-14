const std = @import("std");
const Io = std.Io;
const model = @import("../model/mod.zig");
const qwen38 = @import("../qwen38/mod.zig");
const config_mod = @import("config.zig");

const Sha256 = std.crypto.hash.sha2.Sha256;
const Qwen4Config = config_mod.Qwen4Config;
const LayerType = config_mod.LayerType;
const OutputGateType = config_mod.OutputGateType;
const EngramHashSpec = config_mod.EngramHashSpec;
const Qwen4HostWeights = config_mod.Qwen4HostWeights;
const AffineG64HostMatrix = config_mod.AffineG64HostMatrix;
const Hint8HostMatrix = config_mod.Hint8HostMatrix;
const AFFINE_GROUP_SIZE = config_mod.AFFINE_GROUP_SIZE;
const HINT8_BLOCK_SIZE = config_mod.HINT8_BLOCK_SIZE;

pub const Q4_FORMAT_VERSION: u32 = model.FORMAT_VERSION;
pub const Q4_META_BYTES: usize = 512;
pub const Q4_HEADER_BYTES: usize = model.FIXED_HEADER_SIZE + Q4_META_BYTES; // 640
pub const Q4_ENTRY_BYTES: usize = 128;
pub const Q4_TRAILER_BYTES: usize = 32;
pub const Q4_TENSOR_ALIGN: u64 = 64;
pub const Q4_ZONE_ALIGN: u64 = 4096;
pub const Q4_SPEC_VERSION: []const u8 = "qwen4-moe-1";
pub const Q4_IO_CHUNK_BYTES: usize = 64 * 1024 * 1024;
pub const Q4_MAX_NAME_LEN: usize = 87;

pub const FLAG_Q4_HAS_PLE: u32 = 1 << 0;
pub const FLAG_Q4_HAS_MTP: u32 = 1 << 1;
pub const FLAG_Q4_HAS_VISION: u32 = 1 << 2;
pub const FLAG_Q4_TIED_EMBEDDINGS: u32 = 1 << 3;
const OBSOLETE_FLAG_Q4_HINT8_B256: u32 = 1 << 4;
pub const FLAG_Q4_MOE_HINT4L: u32 = 1 << 5;
pub const FLAG_Q4_HAS_DFLASH2: u32 = 1 << 6;
pub const FLAG_Q4_HINT8_PC: u32 = 1 << 7;
pub const Q4_KNOWN_FLAGS_MASK: u32 =
    FLAG_Q4_HAS_PLE |
    FLAG_Q4_HAS_MTP |
    FLAG_Q4_HAS_VISION |
    FLAG_Q4_TIED_EMBEDDINGS |
    FLAG_Q4_MOE_HINT4L |
    FLAG_Q4_HAS_DFLASH2 |
    FLAG_Q4_HINT8_PC;

pub const Q4IoError = error{
    InvalidMagic,
    UnsupportedVersion,
    UnsupportedFlags,
    ObsoleteCheckpointRequiresReconvert,
    UnsupportedArchitecture,
    TruncatedFile,
    CorruptHeader,
    CorruptTensorTable,
    DuplicateTensorName,
    MissingTensor,
    TensorShapeMismatch,
    TensorDTypeMismatch,
    ChecksumMismatch,
    ByteSizeOverflow,
    MmapFailed,
    WriteError,
};

pub const Q4DType = enum(u8) {
    f32 = 0,
    f16 = 1,
    bf16 = 2,
    u8 = 3,
    i8 = 4,
    u4_nf4 = 5,

    pub fn tensorByteLen(self: Q4DType, numel: u64) Q4IoError!u64 {
        return switch (self) {
            .f32 => std.math.mul(u64, numel, 4) catch return error.ByteSizeOverflow,
            .f16, .bf16 => std.math.mul(u64, numel, 2) catch return error.ByteSizeOverflow,
            .u8, .i8, .u4_nf4 => numel,
        };
    }

    pub fn fromTag(tag: u8) Q4IoError!Q4DType {
        return switch (tag) {
            0 => .f32,
            1 => .f16,
            2 => .bf16,
            3 => .u8,
            4 => .i8,
            5 => .u4_nf4,
            else => error.CorruptTensorTable,
        };
    }
};

pub const Q4Residency = enum(u8) {
    gpu = 0,
    host_mmap = 1,

    pub fn fromTag(tag: u8) Q4IoError!Q4Residency {
        return switch (tag) {
            0 => .gpu,
            1 => .host_mmap,
            else => error.CorruptTensorTable,
        };
    }
};

pub const Q4TensorEntry = struct {
    name_buf: [Q4_MAX_NAME_LEN + 1]u8 = @splat(0),
    name_len: u8 = 0,
    dtype: Q4DType,
    residency: Q4Residency,
    rank: u8,
    dims: [4]u32,
    data_offset: u64,
    byte_len: u64,

    pub fn name(self: *const Q4TensorEntry) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn init(
        tensor_name: []const u8,
        dtype: Q4DType,
        residency: Q4Residency,
        dims_slice: []const usize,
        data_offset: u64,
        byte_len: u64,
    ) Q4IoError!Q4TensorEntry {
        if (tensor_name.len == 0 or tensor_name.len > Q4_MAX_NAME_LEN) return error.CorruptTensorTable;
        if (dims_slice.len == 0 or dims_slice.len > 4) return error.CorruptTensorTable;
        var entry = Q4TensorEntry{
            .dtype = dtype,
            .residency = residency,
            .rank = @intCast(dims_slice.len),
            .dims = .{ 0, 0, 0, 0 },
            .data_offset = data_offset,
            .byte_len = byte_len,
        };
        @memcpy(entry.name_buf[0..tensor_name.len], tensor_name);
        entry.name_len = @intCast(tensor_name.len);
        for (dims_slice, 0..) |d, i| {
            entry.dims[i] = std.math.cast(u32, d) orelse return error.ByteSizeOverflow;
        }
        return entry;
    }

    pub fn encode(self: *const Q4TensorEntry, out: *[Q4_ENTRY_BYTES]u8) void {
        @memset(out, 0);
        @memcpy(out[0..self.name_len], self.name_buf[0..self.name_len]);
        out[88] = @backingInt(self.dtype);
        out[89] = @backingInt(self.residency);
        out[90] = self.rank;
        out[91] = 0;
        for (0..4) |i| {
            std.mem.writeInt(u32, out[92 + i * 4 ..][0..4], self.dims[i], .little);
        }
        std.mem.writeInt(u64, out[112..120], self.data_offset, .little);
        std.mem.writeInt(u64, out[120..128], self.byte_len, .little);
    }

    pub fn decode(raw: *const [Q4_ENTRY_BYTES]u8) Q4IoError!Q4TensorEntry {
        const nlen = std.mem.indexOfScalar(u8, raw[0..88], 0) orelse 88;
        if (nlen == 0 or nlen > Q4_MAX_NAME_LEN) return error.CorruptTensorTable;
        const dtype = try Q4DType.fromTag(raw[88]);
        const residency = try Q4Residency.fromTag(raw[89]);
        const rank = raw[90];
        if (rank == 0 or rank > 4) return error.CorruptTensorTable;
        var entry = Q4TensorEntry{
            .name_len = @intCast(nlen),
            .dtype = dtype,
            .residency = residency,
            .rank = rank,
            .dims = .{ 0, 0, 0, 0 },
            .data_offset = std.mem.readInt(u64, raw[112..120], .little),
            .byte_len = std.mem.readInt(u64, raw[120..128], .little),
        };
        @memcpy(entry.name_buf[0..nlen], raw[0..nlen]);
        var numel: u64 = 1;
        for (0..rank) |i| {
            const d = std.mem.readInt(u32, raw[92 + i * 4 ..][0..4], .little);
            entry.dims[i] = d;
            numel = std.math.mul(u64, numel, d) catch return error.ByteSizeOverflow;
        }
        const expected = try dtype.tensorByteLen(numel);
        if (expected != entry.byte_len) return error.TensorShapeMismatch;
        return entry;
    }
};

pub fn alignUp(val: u64, alignment: u64) u64 {
    return (val + alignment - 1) & ~(alignment - 1);
}

pub fn encodeHeaderAndMeta(
    cfg: *const Qwen4Config,
    flags: u32,
    tensor_count: u64,
    data_offset: u64,
    file_size: u64,
    out: *[Q4_HEADER_BYTES]u8,
) void {
    @memset(out, 0);
    // Fixed 128-byte RFRT v1 header
    @memcpy(out[0..4], &model.MAGIC);
    std.mem.writeInt(u32, out[4..8], Q4_FORMAT_VERSION, .little);
    std.mem.writeInt(u32, out[8..12], flags, .little);
    std.mem.writeInt(u32, out[12..16], Q4_HEADER_BYTES, .little);
    @memcpy(out[16 .. 16 + model.ARCH_TAG_QWEN4_MOE.len], model.ARCH_TAG_QWEN4_MOE);
    @memcpy(out[48 .. 48 + Q4_SPEC_VERSION.len], Q4_SPEC_VERSION);
    std.mem.writeInt(u64, out[64..72], tensor_count, .little);
    std.mem.writeInt(u64, out[72..80], Q4_HEADER_BYTES, .little);
    std.mem.writeInt(u64, out[80..88], data_offset, .little);
    std.mem.writeInt(u64, out[88..96], file_size, .little);

    // 512-byte Qwen4 metadata block at [128..640]
    var m = out[128..640];
    std.mem.writeInt(u32, m[0..4], @intCast(cfg.vocab_size), .little);
    std.mem.writeInt(u32, m[4..8], @intCast(cfg.hidden_size), .little);
    std.mem.writeInt(u32, m[8..12], @intCast(cfg.num_hidden_layers), .little);
    std.mem.writeInt(u32, m[12..16], @bitCast(cfg.rms_norm_eps), .little);
    std.mem.writeInt(u32, m[16..20], @intCast(cfg.max_position_embeddings), .little);
    std.mem.writeInt(u32, m[20..24], cfg.bos_token_id, .little);
    std.mem.writeInt(u32, m[24..28], cfg.eos_token_id, .little);
    std.mem.writeInt(u32, m[28..32], @intCast(cfg.stop_token_count), .little);
    for (0..4) |i| std.mem.writeInt(u32, m[32 + i * 4 ..][0..4], cfg.stop_token_ids[i], .little);

    // Attention + QSA [48..104]
    std.mem.writeInt(u32, m[48..52], @intCast(cfg.num_attention_heads), .little);
    std.mem.writeInt(u32, m[52..56], @intCast(cfg.num_key_value_heads), .little);
    std.mem.writeInt(u32, m[56..60], @intCast(cfg.head_dim), .little);
    std.mem.writeInt(u32, m[60..64], @bitCast(cfg.rope_theta), .little);
    std.mem.writeInt(u32, m[64..68], @bitCast(cfg.partial_rotary_factor), .little);
    m[68] = if (cfg.mrope_interleaved) 1 else 0;
    m[69] = @backingInt(cfg.output_gate_type);
    m[70] = cfg.quant_bits;
    m[71] = @intCast(cfg.quant_group_size);
    for (0..3) |i| std.mem.writeInt(u32, m[72 + i * 4 ..][0..4], @intCast(cfg.mrope_section[i]), .little);
    std.mem.writeInt(u32, m[84..88], @intCast(cfg.indexer_n_heads), .little);
    std.mem.writeInt(u32, m[88..92], @intCast(cfg.indexer_kv_heads), .little);
    std.mem.writeInt(u32, m[92..96], @intCast(cfg.indexer_head_dim), .little);
    std.mem.writeInt(u32, m[96..100], @intCast(cfg.indexer_compress_ratio), .little);
    std.mem.writeInt(u32, m[100..104], @intCast(cfg.indexer_budget), .little);

    // GDN [104..128]
    std.mem.writeInt(u32, m[104..108], @intCast(cfg.linear_num_key_heads), .little);
    std.mem.writeInt(u32, m[108..112], @intCast(cfg.linear_num_value_heads), .little);
    std.mem.writeInt(u32, m[112..116], @intCast(cfg.linear_key_head_dim), .little);
    std.mem.writeInt(u32, m[116..120], @intCast(cfg.linear_value_head_dim), .little);
    std.mem.writeInt(u32, m[120..124], @intCast(cfg.linear_conv_kernel_dim), .little);
    std.mem.writeInt(u32, m[124..128], @intCast(cfg.full_attention_interval), .little);

    // MoE + HC [128..152]
    std.mem.writeInt(u32, m[128..132], @intCast(cfg.num_experts), .little);
    std.mem.writeInt(u32, m[132..136], @intCast(cfg.num_experts_per_tok), .little);
    std.mem.writeInt(u32, m[136..140], @intCast(cfg.moe_intermediate_size), .little);
    std.mem.writeInt(u32, m[140..144], @intCast(cfg.shared_expert_intermediate_size), .little);
    std.mem.writeInt(u32, m[144..148], @intCast(cfg.hc_count), .little);
    std.mem.writeInt(u32, m[148..152], @intCast(cfg.hc_lowrank), .little);

    // PLE / Engram [152..188]
    std.mem.writeInt(u32, m[152..156], @intCast(cfg.ple_layer_idx), .little);
    std.mem.writeInt(u32, m[156..160], @intCast(cfg.ple_embed_dim), .little);
    std.mem.writeInt(u32, m[160..164], @intCast(cfg.ple_conv_kernel_size), .little);
    std.mem.writeInt(u32, m[164..168], @intCast(cfg.ngram_size), .little);
    std.mem.writeInt(u32, m[168..172], @intCast(cfg.heads_per_ngram), .little);
    std.mem.writeInt(u64, m[172..180], cfg.ngram_vocab_size_base, .little);
    std.mem.writeInt(u64, m[180..188], cfg.ple_seed, .little);

    // MTP + Vision [188..248]
    std.mem.writeInt(u32, m[188..192], @intCast(cfg.mtp_num_hidden_layers), .little);
    std.mem.writeInt(u32, m[192..196], @intCast(cfg.vision_config.depth), .little);
    std.mem.writeInt(u32, m[196..200], @intCast(cfg.vision_config.hidden_size), .little);
    std.mem.writeInt(u32, m[200..204], @intCast(cfg.vision_config.intermediate_size), .little);
    std.mem.writeInt(u32, m[204..208], @intCast(cfg.vision_config.num_heads), .little);
    std.mem.writeInt(u32, m[208..212], @intCast(cfg.vision_config.in_channels), .little);
    std.mem.writeInt(u32, m[212..216], @intCast(cfg.vision_config.patch_size), .little);
    std.mem.writeInt(u32, m[216..220], @intCast(cfg.vision_config.spatial_merge_size), .little);
    std.mem.writeInt(u32, m[220..224], @intCast(cfg.vision_config.temporal_patch_size), .little);
    std.mem.writeInt(u32, m[224..228], @intCast(cfg.vision_config.out_hidden_size), .little);
    std.mem.writeInt(u32, m[228..232], @intCast(cfg.vision_config.num_position_embeddings), .little);
    std.mem.writeInt(u32, m[232..236], cfg.image_token_id, .little);
    std.mem.writeInt(u32, m[236..240], cfg.video_token_id, .little);
    std.mem.writeInt(u32, m[240..244], cfg.vision_start_token_id, .little);
    std.mem.writeInt(u32, m[244..248], cfg.vision_end_token_id, .little);

    // Layer types bitmask [256..288] (up to 256 layers; bit i = 1 -> full_attention, 0 -> linear_attention)
    for (cfg.layer_types, 0..) |lt, i| {
        if (i < 256 and lt == .full_attention) {
            m[256 + (i / 8)] |= (@as(u8, 1) << @intCast(i % 8));
        }
    }
}

pub const Q4HeaderInfo = struct {
    flags: u32,
    tensor_count: u64,
    tensor_table_offset: u64,
    data_offset: u64,
    file_size: u64,
    model_fingerprint: u64 = 0,
    config: Qwen4Config,

    pub fn deinit(self: *Q4HeaderInfo) void {
        self.config.deinit();
    }

    pub fn hasMtp(self: *const Q4HeaderInfo) bool {
        return (self.flags & FLAG_Q4_HAS_MTP) != 0;
    }

    pub fn hasDFlash2(self: *const Q4HeaderInfo) bool {
        return (self.flags & FLAG_Q4_HAS_DFLASH2) != 0;
    }

    pub fn hasMoeHint4l(self: *const Q4HeaderInfo) bool {
        return (self.flags & FLAG_Q4_MOE_HINT4L) != 0;
    }
};

pub fn computeModelFingerprint(file_size: u64, raw: *const [Q4_HEADER_BYTES]u8) u64 {
    var h = std.hash.Wyhash.init(0x5246_4B56_3030_3031);
    const sz_le = std.mem.nativeToLittle(u64, file_size);
    h.update(std.mem.asBytes(&sz_le));
    h.update(raw);
    return h.final();
}

pub fn decodeHeaderAndMeta(allocator: std.mem.Allocator, raw: *const [Q4_HEADER_BYTES]u8) (Q4IoError || config_mod.Qwen4Error)!Q4HeaderInfo {
    const kind = model.peekRfrtArchKind(raw[0..128]) catch |err| switch (err) {
        error.InvalidMagic, error.UnsupportedFormatGguf => return error.InvalidMagic,
        error.UnsupportedFormatVersion => return error.UnsupportedVersion,
        error.UnsupportedArchitecture => return error.UnsupportedArchitecture,
        else => return error.CorruptHeader,
    };
    if (kind != .qwen4_moe) return error.UnsupportedArchitecture;

    const flags = std.mem.readInt(u32, raw[8..12], .little);
    if ((flags & FLAG_Q4_HINT8_PC) == 0 or (flags & OBSOLETE_FLAG_Q4_HINT8_B256) != 0) {
        return error.ObsoleteCheckpointRequiresReconvert;
    }
    if ((flags & ~Q4_KNOWN_FLAGS_MASK) != 0) return error.UnsupportedFlags;
    const hdr_bytes = std.mem.readInt(u32, raw[12..16], .little);
    if (hdr_bytes != Q4_HEADER_BYTES) return error.CorruptHeader;

    const tensor_count = std.mem.readInt(u64, raw[64..72], .little);
    const table_off = std.mem.readInt(u64, raw[72..80], .little);
    const data_off = std.mem.readInt(u64, raw[80..88], .little);
    const file_size = std.mem.readInt(u64, raw[88..96], .little);
    if (table_off != Q4_HEADER_BYTES or data_off < table_off) return error.CorruptHeader;

    const m = raw[128..640];
    const num_layers: usize = std.mem.readInt(u32, m[8..12], .little);
    if (num_layers == 0 or num_layers > 256) return error.CorruptHeader;

    const layer_types = try allocator.alloc(LayerType, num_layers);
    errdefer allocator.free(layer_types);
    for (0..num_layers) |i| {
        const bit = (m[256 + (i / 8)] >> @intCast(i % 8)) & 1;
        layer_types[i] = if (bit == 1) .full_attention else .linear_attention;
    }

    var stop_ids: [4]u32 = .{ 0, 0, 0, 0 };
    for (0..4) |i| stop_ids[i] = std.mem.readInt(u32, m[32 + i * 4 ..][0..4], .little);
    var mrope_sec: [3]usize = .{ 11, 11, 10 };
    for (0..3) |i| mrope_sec[i] = std.mem.readInt(u32, m[72 + i * 4 ..][0..4], .little);

    const cfg = Qwen4Config{
        .allocator = allocator,
        .vocab_size = std.mem.readInt(u32, m[0..4], .little),
        .hidden_size = std.mem.readInt(u32, m[4..8], .little),
        .num_hidden_layers = num_layers,
        .rms_norm_eps = @bitCast(std.mem.readInt(u32, m[12..16], .little)),
        .tie_word_embeddings = (flags & FLAG_Q4_TIED_EMBEDDINGS) != 0,
        .max_position_embeddings = std.mem.readInt(u32, m[16..20], .little),
        .bos_token_id = std.mem.readInt(u32, m[20..24], .little),
        .eos_token_id = std.mem.readInt(u32, m[24..28], .little),
        .stop_token_count = @min(@as(usize, 4), std.mem.readInt(u32, m[28..32], .little)),
        .stop_token_ids = stop_ids,
        .num_attention_heads = std.mem.readInt(u32, m[48..52], .little),
        .num_key_value_heads = std.mem.readInt(u32, m[52..56], .little),
        .head_dim = std.mem.readInt(u32, m[56..60], .little),
        .rope_theta = @bitCast(std.mem.readInt(u32, m[60..64], .little)),
        .partial_rotary_factor = @bitCast(std.mem.readInt(u32, m[64..68], .little)),
        .mrope_interleaved = m[68] != 0,
        .output_gate_type = if (m[69] == 0) .sigmoid else .silu,
        .quant_bits = m[70],
        .quant_group_size = m[71],
        .mrope_section = mrope_sec,
        .indexer_n_heads = std.mem.readInt(u32, m[84..88], .little),
        .indexer_kv_heads = std.mem.readInt(u32, m[88..92], .little),
        .indexer_head_dim = std.mem.readInt(u32, m[92..96], .little),
        .indexer_compress_ratio = std.mem.readInt(u32, m[96..100], .little),
        .indexer_budget = std.mem.readInt(u32, m[100..104], .little),
        .linear_num_key_heads = std.mem.readInt(u32, m[104..108], .little),
        .linear_num_value_heads = std.mem.readInt(u32, m[108..112], .little),
        .linear_key_head_dim = std.mem.readInt(u32, m[112..116], .little),
        .linear_value_head_dim = std.mem.readInt(u32, m[116..120], .little),
        .linear_conv_kernel_dim = std.mem.readInt(u32, m[120..124], .little),
        .full_attention_interval = std.mem.readInt(u32, m[124..128], .little),
        .layer_types = layer_types,
        .num_experts = std.mem.readInt(u32, m[128..132], .little),
        .num_experts_per_tok = std.mem.readInt(u32, m[132..136], .little),
        .moe_intermediate_size = std.mem.readInt(u32, m[136..140], .little),
        .shared_expert_intermediate_size = std.mem.readInt(u32, m[140..144], .little),
        .hc_count = std.mem.readInt(u32, m[144..148], .little),
        .hc_lowrank = std.mem.readInt(u32, m[148..152], .little),
        .has_ple = (flags & FLAG_Q4_HAS_PLE) != 0,
        .ple_layer_idx = std.mem.readInt(u32, m[152..156], .little),
        .ple_embed_dim = std.mem.readInt(u32, m[156..160], .little),
        .ple_conv_kernel_size = std.mem.readInt(u32, m[160..164], .little),
        .ngram_size = std.mem.readInt(u32, m[164..168], .little),
        .heads_per_ngram = std.mem.readInt(u32, m[168..172], .little),
        .ngram_vocab_size_base = std.mem.readInt(u64, m[172..180], .little),
        .ple_seed = std.mem.readInt(u64, m[180..188], .little),
        .has_mtp = (flags & FLAG_Q4_HAS_MTP) != 0,
        .mtp_num_hidden_layers = blk: {
            const v: usize = std.mem.readInt(u32, m[188..192], .little);
            break :blk if (v > 0) v else 1;
        },
        .has_dflash2 = (flags & FLAG_Q4_HAS_DFLASH2) != 0,
        .has_vision = (flags & FLAG_Q4_HAS_VISION) != 0,
        .vision_config = .{
            .depth = std.mem.readInt(u32, m[192..196], .little),
            .hidden_size = std.mem.readInt(u32, m[196..200], .little),
            .intermediate_size = std.mem.readInt(u32, m[200..204], .little),
            .num_heads = std.mem.readInt(u32, m[204..208], .little),
            .in_channels = std.mem.readInt(u32, m[208..212], .little),
            .patch_size = std.mem.readInt(u32, m[212..216], .little),
            .spatial_merge_size = std.mem.readInt(u32, m[216..220], .little),
            .temporal_patch_size = std.mem.readInt(u32, m[220..224], .little),
            .out_hidden_size = std.mem.readInt(u32, m[224..228], .little),
            .num_position_embeddings = std.mem.readInt(u32, m[228..232], .little),
        },
        .image_token_id = std.mem.readInt(u32, m[232..236], .little),
        .video_token_id = std.mem.readInt(u32, m[236..240], .little),
        .vision_start_token_id = std.mem.readInt(u32, m[240..244], .little),
        .vision_end_token_id = std.mem.readInt(u32, m[244..248], .little),
    };
    try cfg.validate();

    return .{
        .flags = flags,
        .tensor_count = tensor_count,
        .tensor_table_offset = table_off,
        .data_offset = data_off,
        .file_size = file_size,
        .model_fingerprint = computeModelFingerprint(file_size, raw),
        .config = cfg,
    };
}

pub const Q4RfrtFile = struct {
    allocator: std.mem.Allocator,
    io: Io,
    file: Io.File,
    header: Q4HeaderInfo,
    entries: []Q4TensorEntry,
    index: std.StringHashMap(usize),

    pub fn open(allocator: std.mem.Allocator, dir: Io.Dir, io: Io, path: []const u8) !Q4RfrtFile {
        var file = try dir.openFile(io, path, .{});
        errdefer file.close(io);

        const actual_len = try file.length(io);
        if (actual_len < Q4_HEADER_BYTES + Q4_TRAILER_BYTES) return error.TruncatedFile;

        var hdr_raw: [Q4_HEADER_BYTES]u8 = undefined;
        try readExactAt(&file, io, 0, &hdr_raw);
        var hdr = try decodeHeaderAndMeta(allocator, &hdr_raw);
        errdefer hdr.deinit();

        if (actual_len != hdr.file_size) return error.TruncatedFile;
        const table_bytes = std.math.mul(usize, @intCast(hdr.tensor_count), Q4_ENTRY_BYTES) catch return error.ByteSizeOverflow;
        if (Q4_HEADER_BYTES + table_bytes > hdr.data_offset) return error.CorruptTensorTable;

        const table_raw = try allocator.alloc(u8, table_bytes);
        defer allocator.free(table_raw);
        try readExactAt(&file, io, Q4_HEADER_BYTES, table_raw);

        // Verify SHA-256 of header + tensor table against trailer (instant O(1) integrity check)
        var hasher = Sha256.init(.{});
        hasher.update(&hdr_raw);
        hasher.update(table_raw);
        var expected_digest: [Q4_TRAILER_BYTES]u8 = undefined;
        hasher.final(&expected_digest);

        var file_digest: [Q4_TRAILER_BYTES]u8 = undefined;
        try readExactAt(&file, io, actual_len - Q4_TRAILER_BYTES, &file_digest);
        if (!std.mem.eql(u8, &expected_digest, &file_digest)) return error.ChecksumMismatch;

        const entries = try allocator.alloc(Q4TensorEntry, @intCast(hdr.tensor_count));
        errdefer allocator.free(entries);

        var index = std.StringHashMap(usize).init(allocator);
        errdefer index.deinit();
        try index.ensureTotalCapacity(@intCast(hdr.tensor_count));

        for (0..entries.len) |i| {
            const chunk: *const [Q4_ENTRY_BYTES]u8 = @ptrCast(table_raw[i * Q4_ENTRY_BYTES ..][0..Q4_ENTRY_BYTES]);
            entries[i] = try Q4TensorEntry.decode(chunk);
            if (entries[i].data_offset < hdr.data_offset or
                entries[i].data_offset + entries[i].byte_len > actual_len - Q4_TRAILER_BYTES)
            {
                return error.CorruptTensorTable;
            }
            const gop = try index.getOrPut(entries[i].name());
            if (gop.found_existing) return error.DuplicateTensorName;
            gop.value_ptr.* = i;
        }

        return .{
            .allocator = allocator,
            .io = io,
            .file = file,
            .header = hdr,
            .entries = entries,
            .index = index,
        };
    }

    pub fn deinit(self: *Q4RfrtFile) void {
        self.index.deinit();
        self.allocator.free(self.entries);
        self.header.deinit();
        self.file.close(self.io);
    }

    pub fn find(self: *const Q4RfrtFile, tensor_name: []const u8) ?*const Q4TensorEntry {
        const idx = self.index.get(tensor_name) orelse return null;
        return &self.entries[idx];
    }

    pub fn require(self: *const Q4RfrtFile, tensor_name: []const u8) Q4IoError!*const Q4TensorEntry {
        return self.find(tensor_name) orelse error.MissingTensor;
    }

    pub fn readEntryInto(self: *Q4RfrtFile, entry: *const Q4TensorEntry, dst: []u8) !void {
        if (dst.len != entry.byte_len) return error.TensorShapeMismatch;
        try readExactAt(&self.file, self.io, entry.data_offset, dst);
    }
};

/// CPU-only mmap view of the 20 GB Engram N-gram table zone (0 bytes GPU VRAM, 0 ms load time!).
pub const Qwen4EngramMmap = struct {
    mapping: []align(std.heap.page_size_min) const u8,
    base_file_offset: u64,
    hash_spec: EngramHashSpec,
    head_dim: usize,
    groups_per_row: usize,
    weight_offs: [config_mod.MAX_NGRAM_HEADS]usize = @splat(0),
    scales_offs: [config_mod.MAX_NGRAM_HEADS]usize = @splat(0),
    biases_offs: [config_mod.MAX_NGRAM_HEADS]usize = @splat(0),
    warm_stop: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    warm_thread: ?std.Thread = null,

    pub fn init(rfrt: *const Q4RfrtFile) !Qwen4EngramMmap {
        const cfg = &rfrt.header.config;
        if (!cfg.has_ple) return error.MissingTensor;
        const n_heads = cfg.ngramHeads();
        const hdim = cfg.ngramHeadDim();
        const groups = hdim / AFFINE_GROUP_SIZE;
        const hash_spec = EngramHashSpec.init(cfg, 0);

        var min_off: u64 = std.math.maxInt(u64);
        var max_end: u64 = 0;

        var w_abs: [config_mod.MAX_NGRAM_HEADS]u64 = @splat(0);
        var s_abs: [config_mod.MAX_NGRAM_HEADS]u64 = @splat(0);
        var b_abs: [config_mod.MAX_NGRAM_HEADS]u64 = @splat(0);

        var name_buf: [Q4_MAX_NAME_LEN + 1]u8 = undefined;
        for (0..n_heads) |h| {
            const wn = std.fmt.bufPrint(&name_buf, "ple.ngram.{d}.weight", .{h}) catch unreachable;
            const we = try rfrt.require(wn);
            const sn = std.fmt.bufPrint(&name_buf, "ple.ngram.{d}.scales", .{h}) catch unreachable;
            const se = try rfrt.require(sn);
            const bn = std.fmt.bufPrint(&name_buf, "ple.ngram.{d}.biases", .{h}) catch unreachable;
            const be = try rfrt.require(bn);

            if (we.dtype != .u8 or se.dtype != .bf16 or be.dtype != .bf16) return error.TensorDTypeMismatch;
            const exp_rows: u32 = @intCast(hash_spec.head_vocab_sizes[h]);
            if (we.dims[0] != exp_rows or we.dims[1] != hdim) return error.TensorShapeMismatch;
            if (se.dims[0] != exp_rows or se.dims[1] != groups) return error.TensorShapeMismatch;
            if (be.dims[0] != exp_rows or be.dims[1] != groups) return error.TensorShapeMismatch;

            w_abs[h] = we.data_offset;
            s_abs[h] = se.data_offset;
            b_abs[h] = be.data_offset;

            min_off = @min(min_off, @min(we.data_offset, @min(se.data_offset, be.data_offset)));
            max_end = @max(max_end, @max(we.data_offset + we.byte_len, @max(se.data_offset + se.byte_len, be.data_offset + be.byte_len)));
        }

        const page_size: u64 = std.heap.pageSize();
        const aligned_base: u64 = min_off & ~(page_size - 1);
        const map_len: usize = @intCast(max_end - aligned_base);

        const raw_map = std.posix.mmap(
            null,
            map_len,
            .{ .READ = true },
            .{ .TYPE = .SHARED },
            rfrt.file.handle,
            @intCast(aligned_base),
        ) catch return error.MmapFailed;

        // Disable OS sequential read-ahead on random-access 20 GB Engram tables (prevents APFS page-fault amplification).
        _ = std.c.madvise(@constCast(raw_map.ptr), raw_map.len, std.c.MADV.RANDOM);

        var res = Qwen4EngramMmap{
            .mapping = raw_map,
            .base_file_offset = aligned_base,
            .hash_spec = hash_spec,
            .head_dim = hdim,
            .groups_per_row = groups,
        };
        for (0..n_heads) |h| {
            res.weight_offs[h] = @intCast(w_abs[h] - aligned_base);
            res.scales_offs[h] = @intCast(s_abs[h] - aligned_base);
            res.biases_offs[h] = @intCast(b_abs[h] - aligned_base);
        }
        return res;
    }

    /// Sequentially populates OS page cache for large (`>= 64 MiB`) mmap Engram tables
    /// in a low-priority background thread while the server is already accepting requests.
    /// Caller must ensure `self` sits at a stable heap address until `deinit()`.
    pub fn startBackgroundWarmup(self: *Qwen4EngramMmap) void {
        if (self.mapping.len < 64 * 1024 * 1024 or self.warm_thread != null) return;
        self.warm_stop.store(false, .release);
        self.warm_thread = std.Thread.spawn(.{}, warmWorker, .{self}) catch null;
    }

    pub fn stopBackgroundWarmup(self: *Qwen4EngramMmap) void {
        self.warm_stop.store(true, .release);
        if (self.warm_thread) |t| {
            t.join();
            self.warm_thread = null;
        }
    }

    fn warmWorker(self: *Qwen4EngramMmap) void {
        const len = self.mapping.len;
        const page_sz = std.heap.pageSize();
        // Keep MADV_RANDOM intact on the live mapping; warm in 16 MiB MADV_WILLNEED chunks
        // so concurrent random decode/prefill lookups never trigger sequential read-ahead thrash.
        const chunk_bytes: usize = 16 * 1024 * 1024;
        var sink: u8 = 0;
        var off: usize = 0;
        while (off < len and !self.warm_stop.load(.acquire)) {
            const end = @min(len, off + chunk_bytes);
            _ = std.c.madvise(@ptrCast(@alignCast(@constCast(&self.mapping[off]))), end - off, std.c.MADV.WILLNEED);
            var p = off;
            while (p < end and !self.warm_stop.load(.acquire)) : (p += page_sz) {
                const vp: *const volatile u8 = @ptrCast(&self.mapping[p]);
                sink ^= vp.*;
            }
            off = end;
        }
        std.mem.doNotOptimizeAway(&sink);
    }

    pub fn deinit(self: *Qwen4EngramMmap) void {
        self.stopBackgroundWarmup();
        if (self.mapping.len > 0) {
            std.posix.munmap(self.mapping);
            self.mapping = &.{};
        }
    }

    /// Looks up and dequantizes `tokens` (`[seq_len]`) into `out_f32` (`[seq_len * ple_embed_dim]`),
    /// advancing `prev_tokens` (length `ngram_size - 1`, oldest-first) in place!
    pub fn lookupBatch(
        self: *const Qwen4EngramMmap,
        tokens: []const u32,
        prev_tokens: []u32,
        out_f32: []f32,
    ) void {
        const n_heads = self.hash_spec.ngram_heads;
        const hdim = self.head_dim;
        const ple_dim = n_heads * hdim;
        const hist_len = self.hash_spec.ngram_size - 1;
        std.debug.assert(prev_tokens.len == hist_len);
        std.debug.assert(out_f32.len == tokens.len * ple_dim);

        if (tokens.len == 0) return;

        // Fast single-threaded path for small batches (decode/verify)
        if (tokens.len < 64) {
            var rows: [config_mod.MAX_NGRAM_HEADS]u64 = @splat(0);
            for (tokens, 0..) |tok, ti| {
                self.hash_spec.hashStep(tok, prev_tokens, rows[0..n_heads]);
                for (0..hist_len - 1) |i| prev_tokens[i] = prev_tokens[i + 1];
                prev_tokens[hist_len - 1] = tok;
                self.dequantizeTokenRows(rows[0..n_heads], out_f32[ti * ple_dim ..][0..ple_dim]);
            }
            return;
        }

        // Parallel NVMe/page-cache gather for prefill chunks (>= 64 tokens) using persistent worker pool
        // with dynamic 32-token work-stealing (zero per-chunk OS thread spawn/join overhead!).
        var init_prev: [config_mod.MAX_NGRAM_SIZE]u32 = @splat(0);
        @memcpy(init_prev[0..hist_len], prev_tokens);

        // Advance `prev_tokens` to end-of-batch state now
        if (tokens.len >= hist_len) {
            @memcpy(prev_tokens, tokens[tokens.len - hist_len ..]);
        } else {
            const keep = hist_len - tokens.len;
            for (0..keep) |i| prev_tokens[i] = prev_tokens[i + tokens.len];
            @memcpy(prev_tokens[keep..], tokens);
        }

        engram_pool.runBatch(self, tokens, init_prev[0..hist_len], out_f32);
    }

    fn lookupRange(
        self: *const Qwen4EngramMmap,
        tokens: []const u32,
        init_prev: []const u32,
        out_f32: []f32,
        start: usize,
        end: usize,
    ) void {
        const nh = self.hash_spec.ngram_heads;
        const pd = nh * self.head_dim;
        const hl = self.hash_spec.ngram_size - 1;
        var local_prev: [config_mod.MAX_NGRAM_SIZE]u32 = @splat(0);
        for (0..hl) |i| {
            const offset_from_start = hl - i;
            if (start >= offset_from_start) {
                local_prev[i] = tokens[start - offset_from_start];
            } else {
                local_prev[i] = init_prev[i + start];
            }
        }
        var rows: [config_mod.MAX_NGRAM_HEADS]u64 = @splat(0);
        var ti = start;
        while (ti < end) : (ti += 1) {
            const tok = tokens[ti];
            self.hash_spec.hashStep(tok, local_prev[0..hl], rows[0..nh]);
            for (0..hl - 1) |i| local_prev[i] = local_prev[i + 1];
            local_prev[hl - 1] = tok;
            self.dequantizeTokenRows(rows[0..nh], out_f32[ti * pd ..][0..pd]);
        }
    }

    inline fn dequantizeTokenRows(self: *const Qwen4EngramMmap, rows: []const u64, dst_tok: []f32) void {
        const hdim = self.head_dim;
        const groups = self.groups_per_row;
        const Vec8U8 = @Vector(8, u8);
        const Vec8F32 = @Vector(8, f32);
        for (rows, 0..) |r_u64, h| {
            const row_idx: usize = @intCast(r_u64);
            const w_ptr = self.mapping[self.weight_offs[h] + row_idx * hdim ..][0..hdim];
            const s_bytes = self.mapping[self.scales_offs[h] + row_idx * groups * 2 ..][0 .. groups * 2];
            const b_bytes = self.mapping[self.biases_offs[h] + row_idx * groups * 2 ..][0 .. groups * 2];
            const dst_h = dst_tok[h * hdim ..][0..hdim];

            for (0..groups) |g| {
                const s_u16 = std.mem.readInt(u16, s_bytes[g * 2 ..][0..2], .little);
                const b_u16 = std.mem.readInt(u16, b_bytes[g * 2 ..][0..2], .little);
                const sv: Vec8F32 = @splat(config_mod.bf16ToF32(s_u16));
                const bv: Vec8F32 = @splat(config_mod.bf16ToF32(b_u16));
                const base = g * AFFINE_GROUP_SIZE;
                var j: usize = 0;
                while (j < AFFINE_GROUP_SIZE) : (j += 8) {
                    const wu8: Vec8U8 = w_ptr[base + j ..][0..8].*;
                    const wf: Vec8F32 = @floatFromInt(wu8);
                    dst_h[base + j ..][0..8].* = @mulAdd(Vec8F32, wf, sv, bv);
                }
            }
        }
    }
};

/// Zero-VRAM CPU-only `MAP_SHARED` mmap for Affine-U8-G64 `embed_tokens` (~508 MiB on Qwen4-35B).
/// Eliminates GPU wired VRAM for `embed_tokens` without requiring `.rfrt` reconversion!
pub const Qwen4CpuEmbedMmap = struct {
    mapping: []align(std.heap.page_size_min) const u8,
    vocab_size: usize,
    hidden_size: usize,
    groups_per_row: usize,
    weight_off: usize,
    scales_off: usize,
    biases_off: usize,

    pub fn init(rfrt: *const Q4RfrtFile) !Qwen4CpuEmbedMmap {
        const cfg = &rfrt.header.config;
        const v = cfg.vocab_size;
        const d = cfg.hidden_size;
        const groups = d / AFFINE_GROUP_SIZE;

        const we = try rfrt.require("embed_tokens.weight");
        const se = try rfrt.require("embed_tokens.scales");
        const be = try rfrt.require("embed_tokens.biases");

        if (we.dtype != .u8 or se.dtype != .bf16 or be.dtype != .bf16) return error.TensorDTypeMismatch;
        if (we.dims[0] != v or we.dims[1] != d) return error.TensorShapeMismatch;
        if (se.dims[0] != v or se.dims[1] != groups) return error.TensorShapeMismatch;
        if (be.dims[0] != v or be.dims[1] != groups) return error.TensorShapeMismatch;

        const min_off: u64 = @min(we.data_offset, @min(se.data_offset, be.data_offset));
        const max_end: u64 = @max(we.data_offset + we.byte_len, @max(se.data_offset + se.byte_len, be.data_offset + be.byte_len));

        const page_size: u64 = std.heap.pageSize();
        const aligned_base: u64 = min_off & ~(page_size - 1);
        const map_len: usize = @intCast(max_end - aligned_base);

        const raw_map = std.posix.mmap(
            null,
            map_len,
            .{ .READ = true },
            .{ .TYPE = .SHARED },
            rfrt.file.handle,
            @intCast(aligned_base),
        ) catch return error.MmapFailed;

        _ = std.c.madvise(@constCast(raw_map.ptr), raw_map.len, std.c.MADV.RANDOM);

        return .{
            .mapping = raw_map,
            .vocab_size = v,
            .hidden_size = d,
            .groups_per_row = groups,
            .weight_off = @intCast(we.data_offset - aligned_base),
            .scales_off = @intCast(se.data_offset - aligned_base),
            .biases_off = @intCast(be.data_offset - aligned_base),
        };
    }

    pub fn deinit(self: *Qwen4CpuEmbedMmap) void {
        if (self.mapping.len > 0) {
            std.posix.munmap(self.mapping);
            self.mapping = &.{};
        }
    }

    /// Dequantizes `tokens` (`[seq_len]`) from Affine-U8-G64 into `out_f32` (`[seq_len * hidden_size]`).
    pub fn dequantizeRows(self: *const Qwen4CpuEmbedMmap, tokens: []const u32, out_f32: []f32) void {
        const d = self.hidden_size;
        const groups = self.groups_per_row;
        const Vec8U8 = @Vector(8, u8);
        const Vec8F32 = @Vector(8, f32);

        for (tokens, 0..) |tok_u32, t| {
            const row_idx: usize = @min(@as(usize, tok_u32), self.vocab_size - 1);
            const w_ptr = self.mapping[self.weight_off + row_idx * d ..][0..d];
            const s_bytes = self.mapping[self.scales_off + row_idx * groups * 2 ..][0 .. groups * 2];
            const b_bytes = self.mapping[self.biases_off + row_idx * groups * 2 ..][0 .. groups * 2];
            const dst = out_f32[t * d ..][0..d];

            for (0..groups) |g| {
                const s_u16 = std.mem.readInt(u16, s_bytes[g * 2 ..][0..2], .little);
                const b_u16 = std.mem.readInt(u16, b_bytes[g * 2 ..][0..2], .little);
                const sv: Vec8F32 = @splat(config_mod.bf16ToF32(s_u16));
                const bv: Vec8F32 = @splat(config_mod.bf16ToF32(b_u16));
                const base = g * AFFINE_GROUP_SIZE;
                var j: usize = 0;
                while (j < AFFINE_GROUP_SIZE) : (j += 8) {
                    const wu8: Vec8U8 = w_ptr[base + j ..][0..8].*;
                    const wf: Vec8F32 = @floatFromInt(wu8);
                    dst[base + j ..][0..8].* = @mulAdd(Vec8F32, wf, sv, bv);
                }
            }
        }
    }
};

extern "c" fn pthread_mutex_lock(mutex: *std.c.pthread_mutex_t) c_int;
extern "c" fn pthread_mutex_unlock(mutex: *std.c.pthread_mutex_t) c_int;
extern "c" fn pthread_cond_wait(cond: *std.c.pthread_cond_t, mutex: *std.c.pthread_mutex_t) c_int;
extern "c" fn pthread_cond_signal(cond: *std.c.pthread_cond_t) c_int;
extern "c" fn pthread_cond_broadcast(cond: *std.c.pthread_cond_t) c_int;

const EngramWorkerPool = struct {
    const NUM_WORKERS: usize = 7;
    const STEAL_CHUNK: usize = 32;

    dispatch_mu: std.c.pthread_mutex_t = .{},
    job_mu: std.c.pthread_mutex_t = .{},
    job_cond: std.c.pthread_cond_t = .{},
    done_cond: std.c.pthread_cond_t = .{},

    spawned: usize = 0,
    epoch: u64 = 0,
    active_workers: usize = 0,

    // Active batch descriptor (immutable for workers while `active_workers > 0`)
    mm: ?*const Qwen4EngramMmap = null,
    tokens: []const u32 = &.{},
    init_prev: []const u32 = &.{},
    out_f32: []f32 = &.{},
    next_idx: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),

    fn ensureSpawnedLocked(self: *EngramWorkerPool) void {
        if (self.spawned > 0) return;
        for (0..NUM_WORKERS) |_| {
            if (std.Thread.spawn(.{}, workerMain, .{self})) |t| {
                t.detach();
                self.spawned += 1;
            } else |_| break;
        }
    }

    fn stealLoop(self: *EngramWorkerPool) void {
        const mm = self.mm.?;
        const total = self.tokens.len;
        while (true) {
            const start = self.next_idx.fetchAdd(STEAL_CHUNK, .monotonic);
            if (start >= total) break;
            const end = @min(total, start + STEAL_CHUNK);
            mm.lookupRange(self.tokens, self.init_prev, self.out_f32, start, end);
        }
    }

    fn workerMain(self: *EngramWorkerPool) void {
        var seen_epoch: u64 = 0;
        while (true) {
            _ = pthread_mutex_lock(&self.job_mu);
            while (self.epoch == seen_epoch) {
                _ = pthread_cond_wait(&self.job_cond, &self.job_mu);
            }
            seen_epoch = self.epoch;
            _ = pthread_mutex_unlock(&self.job_mu);

            self.stealLoop();

            _ = pthread_mutex_lock(&self.job_mu);
            self.active_workers -= 1;
            if (self.active_workers == 0) {
                _ = pthread_cond_signal(&self.done_cond);
            }
            _ = pthread_mutex_unlock(&self.job_mu);
        }
    }

    fn runBatch(
        self: *EngramWorkerPool,
        mm: *const Qwen4EngramMmap,
        tokens: []const u32,
        init_prev: []const u32,
        out_f32: []f32,
    ) void {
        _ = pthread_mutex_lock(&self.dispatch_mu);
        defer _ = pthread_mutex_unlock(&self.dispatch_mu);

        _ = pthread_mutex_lock(&self.job_mu);
        self.ensureSpawnedLocked();
        if (self.spawned == 0) {
            _ = pthread_mutex_unlock(&self.job_mu);
            mm.lookupRange(tokens, init_prev, out_f32, 0, tokens.len);
            return;
        }
        self.mm = mm;
        self.tokens = tokens;
        self.init_prev = init_prev;
        self.out_f32 = out_f32;
        self.next_idx.store(0, .release);
        self.active_workers = self.spawned;
        self.epoch +%= 1;
        _ = pthread_cond_broadcast(&self.job_cond);
        _ = pthread_mutex_unlock(&self.job_mu);

        // Calling thread participates in work-stealing (8 total threads)
        self.stealLoop();

        _ = pthread_mutex_lock(&self.job_mu);
        while (self.active_workers > 0) {
            _ = pthread_cond_wait(&self.done_cond, &self.job_mu);
        }
        self.mm = null;
        self.tokens = &.{};
        self.init_prev = &.{};
        self.out_f32 = &.{};
        _ = pthread_mutex_unlock(&self.job_mu);
    }
};

var engram_pool: EngramWorkerPool = .{};

pub fn readExactAt(file: *Io.File, io: Io, offset: u64, dst: []u8) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const want = @min(Q4_IO_CHUNK_BYTES, dst.len - done);
        const got = try file.readPositional(io, &.{dst[done .. done + want]}, offset + done);
        if (got == 0) return error.TruncatedFile;
        done += got;
    }
}

pub fn writeExactAt(file: *Io.File, io: Io, offset: u64, src: []const u8) !void {
    var done: usize = 0;
    while (done < src.len) {
        const want = @min(Q4_IO_CHUNK_BYTES, src.len - done);
        const written = try file.writePositional(io, &.{src[done .. done + want]}, offset + done);
        if (written == 0) return error.WriteError;
        done += written;
    }
}

/// Writes an in-memory `Qwen4HostWeights` fixture to an `.rfrt` v1 file (`arch_tag = "qwen4-moe"`).
pub fn writeHostWeightsToRfrt(
    allocator: std.mem.Allocator,
    dir: Io.Dir,
    io: Io,
    out_path: []const u8,
    weights: *const Qwen4HostWeights,
) !void {
    return writeHostWeightsWithDFlash2ToRfrt(allocator, dir, io, out_path, weights, null);
}

/// Writes an in-memory `Qwen4HostWeights` fixture (with optional embedded pre-quantized INT8
/// `DFlash2HostWeights` + `dflash2.config.json`) to a single canonical `.rfrt` v1 file.
pub fn writeHostWeightsWithDFlash2ToRfrt(
    allocator: std.mem.Allocator,
    dir: Io.Dir,
    io: Io,
    out_path: []const u8,
    weights: *const Qwen4HostWeights,
    dflash2_opt: ?*const qwen38.dflash2.DFlash2HostWeights,
) !void {
    const cfg = &weights.config;

    const PendingTensor = struct {
        entry: Q4TensorEntry,
        bytes: []const u8,
        owned: bool = false,
    };
    var list: std.ArrayList(PendingTensor) = .empty;
    defer {
        for (list.items) |it| {
            if (it.owned) allocator.free(it.bytes);
        }
        list.deinit(allocator);
    }

    const Helper = struct {
        fn addBytes(
            alloc: std.mem.Allocator,
            arr: *std.ArrayList(PendingTensor),
            name: []const u8,
            dtype: Q4DType,
            res: Q4Residency,
            dims: []const usize,
            bytes: []const u8,
            owned: bool,
        ) !void {
            const e = try Q4TensorEntry.init(name, dtype, res, dims, 0, bytes.len);
            try arr.append(alloc, .{ .entry = e, .bytes = bytes, .owned = owned });
        }

        fn addF32AsBf16(
            alloc: std.mem.Allocator,
            arr: *std.ArrayList(PendingTensor),
            name: []const u8,
            res: Q4Residency,
            dims: []const usize,
            vals: []const f32,
        ) !void {
            const buf = try alloc.alloc(u8, vals.len * 2);
            errdefer alloc.free(buf);
            for (vals, 0..) |v, i| {
                std.mem.writeInt(u16, buf[i * 2 ..][0..2], config_mod.f32ToBf16(v), .little);
            }
            try addBytes(alloc, arr, name, .bf16, res, dims, buf, true);
        }

        fn addF32AsF16(
            alloc: std.mem.Allocator,
            arr: *std.ArrayList(PendingTensor),
            name: []const u8,
            res: Q4Residency,
            dims: []const usize,
            vals: []const f32,
        ) !void {
            const buf = try alloc.alloc(u8, vals.len * 2);
            errdefer alloc.free(buf);
            for (vals, 0..) |v, i| {
                const h: f16 = @floatCast(v);
                std.mem.writeInt(u16, buf[i * 2 ..][0..2], @bitCast(h), .little);
            }
            try addBytes(alloc, arr, name, .f16, res, dims, buf, true);
        }

        fn addF32(
            alloc: std.mem.Allocator,
            arr: *std.ArrayList(PendingTensor),
            name: []const u8,
            res: Q4Residency,
            dims: []const usize,
            vals: []const f32,
        ) !void {
            try addBytes(alloc, arr, name, .f32, res, dims, std.mem.sliceAsBytes(vals), false);
        }

        fn addAffine(
            alloc: std.mem.Allocator,
            arr: *std.ArrayList(PendingTensor),
            prefix: []const u8,
            res: Q4Residency,
            mat: *const AffineG64HostMatrix,
        ) !void {
            var nb: [Q4_MAX_NAME_LEN + 1]u8 = undefined;
            const wn = std.fmt.bufPrint(&nb, "{s}.weight", .{prefix}) catch return error.CorruptTensorTable;
            try addBytes(alloc, arr, wn, .u8, res, &.{ mat.rows, mat.cols }, mat.weight, false);
            const sn = std.fmt.bufPrint(&nb, "{s}.scales", .{prefix}) catch return error.CorruptTensorTable;
            try addBytes(alloc, arr, sn, .bf16, res, &.{ mat.rows, mat.groupsPerRow() }, std.mem.sliceAsBytes(mat.scales), false);
            const bn = std.fmt.bufPrint(&nb, "{s}.biases", .{prefix}) catch return error.CorruptTensorTable;
            try addBytes(alloc, arr, bn, .bf16, res, &.{ mat.rows, mat.groupsPerRow() }, std.mem.sliceAsBytes(mat.biases), false);
        }

        fn addHint8(
            alloc: std.mem.Allocator,
            arr: *std.ArrayList(PendingTensor),
            prefix: []const u8,
            mat: *const Hint8HostMatrix,
        ) !void {
            var nb: [Q4_MAX_NAME_LEN + 1]u8 = undefined;
            const wn = std.fmt.bufPrint(&nb, "{s}.weight", .{prefix}) catch return error.CorruptTensorTable;
            try addBytes(alloc, arr, wn, .i8, .gpu, &.{ mat.totalRows(), mat.cols }, std.mem.sliceAsBytes(mat.weight), false);
            const sn = std.fmt.bufPrint(&nb, "{s}.scales", .{prefix}) catch return error.CorruptTensorTable;
            if (mat.num_experts == 1) {
                try addBytes(alloc, arr, sn, .f32, .gpu, &.{mat.rows_per_expert}, std.mem.sliceAsBytes(mat.scales), false);
            } else {
                try addBytes(alloc, arr, sn, .f32, .gpu, &.{ mat.num_experts, mat.rows_per_expert }, std.mem.sliceAsBytes(mat.scales), false);
            }
        }

        fn addDFlash2I8(
            alloc: std.mem.Allocator,
            arr: *std.ArrayList(PendingTensor),
            name: []const u8,
            rows: usize,
            cols: usize,
            vals: []const f32,
        ) !void {
            const q_bytes = try alloc.alloc(u8, rows * cols);
            errdefer alloc.free(q_bytes);
            const s_bytes = try alloc.alloc(u8, rows * @sizeOf(f32));
            errdefer alloc.free(s_bytes);
            const q_slice: []i8 = @ptrCast(q_bytes);
            const s_slice: []f32 = @alignCast(std.mem.bytesAsSlice(f32, s_bytes));
            qwen38.dflash2.quantizeRowsToI8(vals, rows, cols, q_slice, s_slice);
            try addBytes(alloc, arr, name, .i8, .gpu, &.{ rows, cols }, q_bytes, true);
            var sb: [Q4_MAX_NAME_LEN + 1]u8 = undefined;
            const sn = std.fmt.bufPrint(&sb, "{s}.scales", .{name}) catch return error.CorruptTensorTable;
            try addBytes(alloc, arr, sn, .f32, .gpu, &.{rows}, s_bytes, true);
        }

        fn addHc(
            alloc: std.mem.Allocator,
            arr: *std.ArrayList(PendingTensor),
            prefix: []const u8,
            hc: *const config_mod.HcHostWeights,
        ) !void {
            var nb: [Q4_MAX_NAME_LEN + 1]u8 = undefined;
            const nn = std.fmt.bufPrint(&nb, "{s}.hc_norm", .{prefix}) catch return error.CorruptTensorTable;
            try addF32AsBf16(alloc, arr, nn, .gpu, &.{hc.hc_norm.len}, hc.hc_norm);
            const dn = std.fmt.bufPrint(&nb, "{s}.down", .{prefix}) catch return error.CorruptTensorTable;
            try addHint8(alloc, arr, dn, &hc.input_mix_weight_down);
            const un = std.fmt.bufPrint(&nb, "{s}.up", .{prefix}) catch return error.CorruptTensorTable;
            try addHint8(alloc, arr, un, &hc.input_mix_weight_up);
        }

        fn addLayer(
            alloc: std.mem.Allocator,
            arr: *std.ArrayList(PendingTensor),
            prefix: []const u8,
            c: *const Qwen4Config,
            lw: *const config_mod.Qwen4LayerHostWeights,
        ) !void {
            var nb: [Q4_MAX_NAME_LEN + 1]u8 = undefined;
            try addHc(alloc, arr, std.fmt.bufPrint(&nb, "{s}.attn_hc", .{prefix}) catch return error.CorruptTensorTable, &lw.attn_hc);
            switch (lw.attn) {
                .linear_attention => |*gw| {
                    try addHint8(alloc, arr, std.fmt.bufPrint(&nb, "{s}.gdn.qkv", .{prefix}) catch return error.CorruptTensorTable, &gw.in_proj_qkv);
                    try addHint8(alloc, arr, std.fmt.bufPrint(&nb, "{s}.gdn.z", .{prefix}) catch return error.CorruptTensorTable, &gw.in_proj_z);
                    try addHint8(alloc, arr, std.fmt.bufPrint(&nb, "{s}.gdn.b", .{prefix}) catch return error.CorruptTensorTable, &gw.in_proj_b);
                    try addHint8(alloc, arr, std.fmt.bufPrint(&nb, "{s}.gdn.a", .{prefix}) catch return error.CorruptTensorTable, &gw.in_proj_a);
                    try addF32AsBf16(alloc, arr, std.fmt.bufPrint(&nb, "{s}.gdn.conv1d", .{prefix}) catch return error.CorruptTensorTable, .gpu, &.{ c.gdnConvDim(), c.linear_conv_kernel_dim }, gw.conv1d_weight);
                    try addF32AsBf16(alloc, arr, std.fmt.bufPrint(&nb, "{s}.gdn.dt_bias", .{prefix}) catch return error.CorruptTensorTable, .gpu, &.{gw.dt_bias.len}, gw.dt_bias);
                    try addF32AsBf16(alloc, arr, std.fmt.bufPrint(&nb, "{s}.gdn.a_log", .{prefix}) catch return error.CorruptTensorTable, .gpu, &.{gw.a_log.len}, gw.a_log);
                    try addF32AsBf16(alloc, arr, std.fmt.bufPrint(&nb, "{s}.gdn.norm", .{prefix}) catch return error.CorruptTensorTable, .gpu, &.{gw.norm_weight.len}, gw.norm_weight);
                    try addHint8(alloc, arr, std.fmt.bufPrint(&nb, "{s}.gdn.out", .{prefix}) catch return error.CorruptTensorTable, &gw.out_proj);
                },
                .full_attention => |*aw| {
                    try addHint8(alloc, arr, std.fmt.bufPrint(&nb, "{s}.attn.q", .{prefix}) catch return error.CorruptTensorTable, &aw.q_proj);
                    try addHint8(alloc, arr, std.fmt.bufPrint(&nb, "{s}.attn.k", .{prefix}) catch return error.CorruptTensorTable, &aw.k_proj);
                    try addHint8(alloc, arr, std.fmt.bufPrint(&nb, "{s}.attn.v", .{prefix}) catch return error.CorruptTensorTable, &aw.v_proj);
                    try addHint8(alloc, arr, std.fmt.bufPrint(&nb, "{s}.attn.o", .{prefix}) catch return error.CorruptTensorTable, &aw.o_proj);
                    try addF32AsBf16(alloc, arr, std.fmt.bufPrint(&nb, "{s}.attn.q_norm", .{prefix}) catch return error.CorruptTensorTable, .gpu, &.{aw.q_norm.len}, aw.q_norm);
                    try addF32AsBf16(alloc, arr, std.fmt.bufPrint(&nb, "{s}.attn.k_norm", .{prefix}) catch return error.CorruptTensorTable, .gpu, &.{aw.k_norm.len}, aw.k_norm);
                    try addHint8(alloc, arr, std.fmt.bufPrint(&nb, "{s}.attn.idx_qk", .{prefix}) catch return error.CorruptTensorTable, &aw.indexer_qk_proj);
                    try addF32AsBf16(alloc, arr, std.fmt.bufPrint(&nb, "{s}.attn.idx_qn", .{prefix}) catch return error.CorruptTensorTable, .gpu, &.{aw.indexer_q_norm.len}, aw.indexer_q_norm);
                    try addF32AsBf16(alloc, arr, std.fmt.bufPrint(&nb, "{s}.attn.idx_kn", .{prefix}) catch return error.CorruptTensorTable, .gpu, &.{aw.indexer_k_norm.len}, aw.indexer_k_norm);
                },
            }
            try addHc(alloc, arr, std.fmt.bufPrint(&nb, "{s}.mlp_hc", .{prefix}) catch return error.CorruptTensorTable, &lw.mlp_hc);
            try addF32AsBf16(alloc, arr, std.fmt.bufPrint(&nb, "{s}.moe.gate", .{prefix}) catch return error.CorruptTensorTable, .gpu, &.{ c.num_experts, c.hidden_size }, lw.moe.router_gate);
            try addHint8(alloc, arr, std.fmt.bufPrint(&nb, "{s}.moe.exp_gate", .{prefix}) catch return error.CorruptTensorTable, &lw.moe.experts_gate);
            try addHint8(alloc, arr, std.fmt.bufPrint(&nb, "{s}.moe.exp_up", .{prefix}) catch return error.CorruptTensorTable, &lw.moe.experts_up);
            try addHint8(alloc, arr, std.fmt.bufPrint(&nb, "{s}.moe.exp_down", .{prefix}) catch return error.CorruptTensorTable, &lw.moe.experts_down);
            try addHint8(alloc, arr, std.fmt.bufPrint(&nb, "{s}.moe.sh_gate", .{prefix}) catch return error.CorruptTensorTable, &lw.moe.shared_gate);
            try addHint8(alloc, arr, std.fmt.bufPrint(&nb, "{s}.moe.sh_up", .{prefix}) catch return error.CorruptTensorTable, &lw.moe.shared_up);
            try addHint8(alloc, arr, std.fmt.bufPrint(&nb, "{s}.moe.sh_down", .{prefix}) catch return error.CorruptTensorTable, &lw.moe.shared_down);
            try addF32AsBf16(alloc, arr, std.fmt.bufPrint(&nb, "{s}.moe.sh_egate", .{prefix}) catch return error.CorruptTensorTable, .gpu, &.{c.hidden_size}, lw.moe.shared_expert_gate);
        }
    };

    // Zone 0: GPU tensors
    try Helper.addAffine(allocator, &list, "embed_tokens", .gpu, &weights.embed_tokens);
    var pfx_buf: [32]u8 = undefined;
    for (weights.layers, 0..) |*lw, li| {
        const pfx = std.fmt.bufPrint(&pfx_buf, "L{d}", .{li}) catch unreachable;
        try Helper.addLayer(allocator, &list, pfx, cfg, lw);
    }
    if (weights.ple) |*ple| {
        try Helper.addHint8(allocator, &list, "ple.key_proj", &ple.key_proj);
        try Helper.addHint8(allocator, &list, "ple.value_proj", &ple.value_proj);
        try Helper.addF32AsBf16(allocator, &list, "ple.norm_key", .gpu, &.{ple.norm_key.len}, ple.norm_key);
        try Helper.addF32AsBf16(allocator, &list, "ple.norm_query", .gpu, &.{ple.norm_query.len}, ple.norm_query);
        try Helper.addF32AsBf16(allocator, &list, "ple.norm_conv", .gpu, &.{ple.norm_conv.len}, ple.norm_conv);
        try Helper.addF32AsBf16(allocator, &list, "ple.conv1d", .gpu, &.{ cfg.hcDim(), cfg.ple_conv_kernel_size }, ple.conv1d_weight);
    }
    try Helper.addHc(allocator, &list, "hc_mixer", &weights.hc_mixer);
    if (weights.lm_head) |*lm| {
        try Helper.addHint8(allocator, &list, "lm_head", lm);
    }
    if (weights.mtp) |*mtp| {
        try Helper.addF32AsBf16(allocator, &list, "mtp.pre_fc_norm_emb", .gpu, &.{mtp.pre_fc_norm_embedding.len}, mtp.pre_fc_norm_embedding);
        try Helper.addF32AsBf16(allocator, &list, "mtp.pre_fc_norm_hid", .gpu, &.{mtp.pre_fc_norm_hidden.len}, mtp.pre_fc_norm_hidden);
        try Helper.addHint8(allocator, &list, "mtp.fc_emb", &mtp.fc_embedding);
        try Helper.addHint8(allocator, &list, "mtp.fc_hid", &mtp.fc_hidden);
        try Helper.addLayer(allocator, &list, "mtp.L0", cfg, &mtp.layer);
        try Helper.addHc(allocator, &list, "mtp.hc_mixer", &mtp.hc_mixer);
    }
    if (dflash2_opt) |df| {
        const dfc = &df.config;
        try dfc.validate();
        if (dfc.hidden_size != cfg.hidden_size or dfc.vocab_size != cfg.vocab_size) {
            return error.TensorShapeMismatch;
        }
        for (dfc.targetLayers()) |tid| {
            if (tid >= cfg.num_hidden_layers) return error.TensorShapeMismatch;
        }
        const df_json = try dfc.toConfigJson(allocator);
        errdefer allocator.free(df_json);
        try Helper.addBytes(allocator, &list, "dflash2.config.json", .u8, .gpu, &.{df_json.len}, df_json, true);

        const dd = dfc.hidden_size;
        const dff = dfc.intermediate_size;
        const dq_dim = dfc.qDim();
        const dkv_dim = dfc.kvDim();
        const dhd = dfc.head_dim;
        const dr = dfc.selector_rank;
        const dcproj = dfc.convProjOutDim();

        try Helper.addDFlash2I8(allocator, &list, "dflash2.fc.weight", dd, dfc.fcInDim(), df.fc);
        try Helper.addF32(allocator, &list, "dflash2.hidden_norm.weight", .gpu, &.{dd}, df.hidden_norm);
        try Helper.addF32(allocator, &list, "dflash2.norm.weight", .gpu, &.{dd}, df.norm);
        try Helper.addDFlash2I8(allocator, &list, "dflash2.candidate_selector.hidden_projection.weight", dr, dd, df.selector_hidden_proj);
        try Helper.addDFlash2I8(allocator, &list, "dflash2.candidate_selector.predecessor_codebook", dfc.vocab_size, dr, df.predecessor_codebook);
        try Helper.addDFlash2I8(allocator, &list, "dflash2.candidate_selector.successor_codebook", dfc.vocab_size, dr, df.successor_codebook);

        var db: [Q4_MAX_NAME_LEN + 1]u8 = undefined;
        for (df.layers, 0..) |*dl, li| {
            try Helper.addF32(allocator, &list, std.fmt.bufPrint(&db, "dflash2.layers.{d}.input_layernorm.weight", .{li}) catch unreachable, .gpu, &.{dd}, dl.input_layernorm);
            try Helper.addF32(allocator, &list, std.fmt.bufPrint(&db, "dflash2.layers.{d}.post_attention_layernorm.weight", .{li}) catch unreachable, .gpu, &.{dd}, dl.post_attention_layernorm);
            try Helper.addF32(allocator, &list, std.fmt.bufPrint(&db, "dflash2.layers.{d}.attention_conv.base_kernel", .{li}) catch unreachable, .gpu, &.{ 2, 2, dd }, dl.attn_conv_base);
            try Helper.addDFlash2I8(allocator, &list, std.fmt.bufPrint(&db, "dflash2.layers.{d}.attention_conv.kernel_projection.weight", .{li}) catch unreachable, dcproj, dd, dl.attn_conv_proj);
            try Helper.addDFlash2I8(allocator, &list, std.fmt.bufPrint(&db, "dflash2.layers.{d}.self_attn.q_proj.weight", .{li}) catch unreachable, dq_dim, dd, dl.q_proj);
            try Helper.addDFlash2I8(allocator, &list, std.fmt.bufPrint(&db, "dflash2.layers.{d}.self_attn.k_proj.weight", .{li}) catch unreachable, dkv_dim, dd, dl.k_proj);
            try Helper.addDFlash2I8(allocator, &list, std.fmt.bufPrint(&db, "dflash2.layers.{d}.self_attn.v_proj.weight", .{li}) catch unreachable, dkv_dim, dd, dl.v_proj);
            try Helper.addDFlash2I8(allocator, &list, std.fmt.bufPrint(&db, "dflash2.layers.{d}.self_attn.o_proj.weight", .{li}) catch unreachable, dd, dq_dim, dl.o_proj);
            try Helper.addF32(allocator, &list, std.fmt.bufPrint(&db, "dflash2.layers.{d}.self_attn.q_norm.weight", .{li}) catch unreachable, .gpu, &.{dhd}, dl.q_norm);
            try Helper.addF32(allocator, &list, std.fmt.bufPrint(&db, "dflash2.layers.{d}.self_attn.k_norm.weight", .{li}) catch unreachable, .gpu, &.{dhd}, dl.k_norm);
            try Helper.addF32(allocator, &list, std.fmt.bufPrint(&db, "dflash2.layers.{d}.mlp_conv.base_kernel", .{li}) catch unreachable, .gpu, &.{ 2, 2, dd }, dl.mlp_conv_base);
            try Helper.addDFlash2I8(allocator, &list, std.fmt.bufPrint(&db, "dflash2.layers.{d}.mlp_conv.kernel_projection.weight", .{li}) catch unreachable, dcproj, dd, dl.mlp_conv_proj);
            try Helper.addDFlash2I8(allocator, &list, std.fmt.bufPrint(&db, "dflash2.layers.{d}.mlp.gate_proj.weight", .{li}) catch unreachable, dff, dd, dl.gate_proj);
            try Helper.addDFlash2I8(allocator, &list, std.fmt.bufPrint(&db, "dflash2.layers.{d}.mlp.up_proj.weight", .{li}) catch unreachable, dff, dd, dl.up_proj);
            try Helper.addDFlash2I8(allocator, &list, std.fmt.bufPrint(&db, "dflash2.layers.{d}.mlp.down_proj.weight", .{li}) catch unreachable, dd, dff, dl.down_proj);
        }
    }
    if (weights.vision) |*vis| {
        const vc = vis.config;
        const vd = vc.hidden_size;
        const vff = vc.intermediate_size;
        const patch_in = vc.patchInputDim();
        const merge_dim = vc.mergedHiddenSize();
        try Helper.addF32AsF16(allocator, &list, "vision.patch_embed.w", .gpu, &.{ vd, patch_in }, vis.patch_embed_weight);
        try Helper.addF32(allocator, &list, "vision.patch_embed.b", .gpu, &.{vd}, vis.patch_embed_bias);
        try Helper.addF32(allocator, &list, "vision.pos_embed", .gpu, &.{ vc.num_position_embeddings, vd }, vis.pos_embed);
        var vb: [Q4_MAX_NAME_LEN + 1]u8 = undefined;
        for (vis.blocks, 0..) |*blk, bi| {
            try Helper.addF32(allocator, &list, std.fmt.bufPrint(&vb, "vision.B{d}.n1.w", .{bi}) catch unreachable, .gpu, &.{vd}, blk.norm1_weight);
            try Helper.addF32(allocator, &list, std.fmt.bufPrint(&vb, "vision.B{d}.n1.b", .{bi}) catch unreachable, .gpu, &.{vd}, blk.norm1_bias);
            try Helper.addF32AsF16(allocator, &list, std.fmt.bufPrint(&vb, "vision.B{d}.qkv.w", .{bi}) catch unreachable, .gpu, &.{ 3 * vd, vd }, blk.qkv_weight);
            try Helper.addF32(allocator, &list, std.fmt.bufPrint(&vb, "vision.B{d}.qkv.b", .{bi}) catch unreachable, .gpu, &.{3 * vd}, blk.qkv_bias);
            try Helper.addF32AsF16(allocator, &list, std.fmt.bufPrint(&vb, "vision.B{d}.proj.w", .{bi}) catch unreachable, .gpu, &.{ vd, vd }, blk.proj_weight);
            try Helper.addF32(allocator, &list, std.fmt.bufPrint(&vb, "vision.B{d}.proj.b", .{bi}) catch unreachable, .gpu, &.{vd}, blk.proj_bias);
            try Helper.addF32(allocator, &list, std.fmt.bufPrint(&vb, "vision.B{d}.n2.w", .{bi}) catch unreachable, .gpu, &.{vd}, blk.norm2_weight);
            try Helper.addF32(allocator, &list, std.fmt.bufPrint(&vb, "vision.B{d}.n2.b", .{bi}) catch unreachable, .gpu, &.{vd}, blk.norm2_bias);
            try Helper.addF32AsF16(allocator, &list, std.fmt.bufPrint(&vb, "vision.B{d}.fc1.w", .{bi}) catch unreachable, .gpu, &.{ vff, vd }, blk.fc1_weight);
            try Helper.addF32(allocator, &list, std.fmt.bufPrint(&vb, "vision.B{d}.fc1.b", .{bi}) catch unreachable, .gpu, &.{vff}, blk.fc1_bias);
            try Helper.addF32AsF16(allocator, &list, std.fmt.bufPrint(&vb, "vision.B{d}.fc2.w", .{bi}) catch unreachable, .gpu, &.{ vd, vff }, blk.fc2_weight);
            try Helper.addF32(allocator, &list, std.fmt.bufPrint(&vb, "vision.B{d}.fc2.b", .{bi}) catch unreachable, .gpu, &.{vd}, blk.fc2_bias);
        }
        try Helper.addF32(allocator, &list, "vision.merger.norm.w", .gpu, &.{vd}, vis.merger_norm_weight);
        try Helper.addF32(allocator, &list, "vision.merger.norm.b", .gpu, &.{vd}, vis.merger_norm_bias);
        try Helper.addF32AsF16(allocator, &list, "vision.merger.fc1.w", .gpu, &.{ merge_dim, merge_dim }, vis.merger_fc1_weight);
        try Helper.addF32(allocator, &list, "vision.merger.fc1.b", .gpu, &.{merge_dim}, vis.merger_fc1_bias);
        try Helper.addF32AsF16(allocator, &list, "vision.merger.fc2.w", .gpu, &.{ vc.out_hidden_size, merge_dim }, vis.merger_fc2_weight);
        try Helper.addF32(allocator, &list, "vision.merger.fc2.b", .gpu, &.{vc.out_hidden_size}, vis.merger_fc2_bias);
    }

    // Zone 1: CPU-mmap Engram tables (placed at the end of the file, 4KB page aligned!)
    if (weights.ple) |*ple| {
        var nb: [Q4_MAX_NAME_LEN + 1]u8 = undefined;
        for (ple.tables, 0..) |*tbl, h| {
            const p = std.fmt.bufPrint(&nb, "ple.ngram.{d}", .{h}) catch unreachable;
            try Helper.addAffine(allocator, &list, p, .host_mmap, tbl);
        }
    }

    // Assign offsets
    const table_bytes: u64 = @as(u64, list.items.len) * Q4_ENTRY_BYTES;
    const data_offset = alignUp(Q4_HEADER_BYTES + table_bytes, Q4_ZONE_ALIGN);
    var cur_off = data_offset;
    var entered_host_zone = false;
    for (list.items) |*it| {
        if (it.entry.residency == .host_mmap and !entered_host_zone) {
            cur_off = alignUp(cur_off, Q4_ZONE_ALIGN);
            entered_host_zone = true;
        } else {
            cur_off = alignUp(cur_off, Q4_TENSOR_ALIGN);
        }
        it.entry.data_offset = cur_off;
        cur_off += it.entry.byte_len;
    }
    const trailer_offset = alignUp(cur_off, Q4_TENSOR_ALIGN);
    const file_size = trailer_offset + Q4_TRAILER_BYTES;

    var flags: u32 = FLAG_Q4_HINT8_PC;
    if (weights.ple != null) flags |= FLAG_Q4_HAS_PLE;
    if (weights.mtp != null) flags |= FLAG_Q4_HAS_MTP;
    if (weights.vision != null) flags |= FLAG_Q4_HAS_VISION;
    if (cfg.tie_word_embeddings) flags |= FLAG_Q4_TIED_EMBEDDINGS;
    if (dflash2_opt != null) flags |= FLAG_Q4_HAS_DFLASH2;

    var hdr_raw: [Q4_HEADER_BYTES]u8 = undefined;
    encodeHeaderAndMeta(cfg, flags, list.items.len, data_offset, file_size, &hdr_raw);

    const table_raw = try allocator.alloc(u8, @intCast(table_bytes));
    defer allocator.free(table_raw);
    for (list.items, 0..) |it, i| {
        const slot: *[Q4_ENTRY_BYTES]u8 = @ptrCast(table_raw[i * Q4_ENTRY_BYTES ..][0..Q4_ENTRY_BYTES]);
        it.entry.encode(slot);
    }

    var hasher = Sha256.init(.{});
    hasher.update(&hdr_raw);
    hasher.update(table_raw);
    var digest: [Q4_TRAILER_BYTES]u8 = undefined;
    hasher.final(&digest);

    var file = try dir.createFile(io, out_path, .{ .truncate = true });
    defer file.close(io);
    try writeExactAt(&file, io, 0, &hdr_raw);
    try writeExactAt(&file, io, Q4_HEADER_BYTES, table_raw);
    for (list.items) |it| {
        try writeExactAt(&file, io, it.entry.data_offset, it.bytes);
    }
    try writeExactAt(&file, io, trailer_offset, &digest);
}

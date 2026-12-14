const std = @import("std");
const core = @import("../core/mod.zig");
const metal = @import("../metal/mod.zig");
const config_mod = @import("config.zig");

const Device = metal.Device;
const Library = metal.Library;
const Pipeline = metal.Pipeline;
const ComputeEncoder = metal.ComputeEncoder;
const BufferSlice = metal.BufferSlice;
const BytesBinding = metal.BytesBinding;
const MetalError = core.MetalError;

pub const QWEN4_MOE_METALLIB_BYTES: []const u8 = @embedFile("qwen4_moe_metallib");

pub const MropeSpec = struct {
    pos_thw: ?BufferSlice = null,
    interleaved: bool = true,
    section: [3]usize = .{ 11, 11, 10 },
};

const RotateF16Params = extern struct {
    m: u32,
    k: u32,
    num_blocks: u32,
    seed: u32 = config_mod.HINT8_SEED,
};

const ConvertHint8Params = extern struct {
    num_experts: u32,
    rows_per_expert: u32,
    cols: u32,
    num_blocks: u32,
    groups: u32,
    seed: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

const EmbedTileParams = extern struct {
    seq_len: u32,
    d: u32,
    groups: u32,
    hc_count: u32,
};

const GroupRmsNormParams = extern struct {
    seq_len: u32,
    groups: u32,
    group_size: u32,
    eps: f32,
    seed: u32 = config_mod.HINT8_SEED,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

const HcDownMvParams = extern struct {
    down_rows: u32,
    hc_dim: u32,
    num_blocks: u32,
    lowrank: u32,
    hc_count: u32,
    use_combine: u32,
    m: u32 = 1,
    scale_stride: u32 = 0,
};

const HcUpMixMvParams = extern struct {
    d: u32,
    lowrank: u32,
    num_blocks: u32,
    hc_count: u32,
    m: u32 = 1,
    seed: u32 = config_mod.HINT8_SEED,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

const HcDownActParams = extern struct {
    seq_len: u32,
    lowrank: u32,
    hc_count: u32,
    use_combine: u32,
    down_stride: u32,
    _pad: u32 = 0,
};

const HcMixParams = extern struct {
    seq_len: u32,
    d: u32,
    hc_count: u32,
    _pad: u32 = 0,
};

const MvHcInjectParams = extern struct {
    n: u32,
    k: u32,
    num_blocks: u32,
    hc_count: u32,
    m: u32 = 1,
    seed: u32 = config_mod.HINT8_SEED,
};

const MvHcInjectGdnNormParams = extern struct {
    n: u32,
    k: u32,
    num_blocks: u32,
    hc_count: u32,
    gate_mode: u32,
    seed: u32 = config_mod.HINT8_SEED,
    norm_eps: f32,
    _pad0: u32 = 0,
};

const NarrowHcInjectParams = extern struct {
    m: u32,
    n: u32,
    k: u32,
    hc_count: u32,
};

const InlineStackedHint8Params = extern struct {
    m: u32,
    k: u32,
    num_blocks: u32,
    num_slices: u32,
    slice_rows: [4]u32,
    scale_offsets: [4]u32,
    seed: u32 = config_mod.HINT8_SEED,
    _pad0: u32 = 0,
};

const GdnPrefillConvParams = extern struct {
    conv_dim: u32,
    seq_len: u32,
    kernel_size: u32,
    _pad: u32 = 0,
};

const ArgmaxParams = extern struct {
    vocab_size: u32,
    m: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

const PleConvParams = extern struct {
    seq_len: u32,
    hc_dim: u32,
    k_size: u32,
    dilation: u32,
    state_len: u32,
    _pad: u32 = 0,
};

const GdnM2ConvParams = extern struct {
    conv_dim: u32,
    kernel_size: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

const GdnM2StepParams = extern struct {
    num_k_heads: u32,
    num_v_heads: u32,
    key_head_dim: u32,
    val_head_dim: u32,
    eps: f32,
    norm_eps: f32,
    q_scale: f32,
    gate_mode: u32,
};

const GdnMultiStepParams = extern struct {
    seq_len: u32,
    num_k_heads: u32,
    num_v_heads: u32,
    key_head_dim: u32,
    val_head_dim: u32,
    eps: f32,
    norm_eps: f32,
    q_scale: f32,
    gate_mode: u32,
    conv_kernel_size: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

const GdnGateNormParams = extern struct {
    seq_len: u32,
    n_v: u32,
    dv: u32,
    use_silu: u32,
    eps: f32,
};

const AttnGateRotateParams = extern struct {
    seq_len: u32,
    q_dim: u32,
    num_blocks: u32,
    seed: u32 = config_mod.HINT8_SEED,
};

const MoeRouterParams = extern struct {
    m: u32,
    d: u32,
    num_experts: u32,
    top_k: u32,
};

const MoeExpertParams = extern struct {
    m: u32,
    d: u32,
    moe_ff: u32,
    shared_ff: u32,
    top_k: u32,
    num_experts: u32,
    d_blocks: u32,
    ff_blocks: u32,
    sh_ff_blocks: u32,
    hc_count: u32 = 0,
    seed: u32 = config_mod.HINT8_SEED,
    _pad_e: u32 = 0,
};

const QsaPrepParams = extern struct {
    seq_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    pos_offset: u32,
    rope_theta: f32,
    eps: f32,
    use_mrope: u32 = 0,
    mrope_interleaved: u32 = 1,
    mrope_sec_t: u32 = 11,
    mrope_sec_h: u32 = 11,
    mrope_sec_w: u32 = 10,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

const QsaIndexerParams = extern struct {
    seq_len: u32,
    idx_n_heads: u32,
    idx_head_dim: u32,
    rotary_dim: u32,
    compress_ratio: u32,
    block_topk: u32,
    pos_offset: u32,
    kv_len: u32,
    first_blk: u32,
    num_new_blks: u32,
    rope_theta: f32,
    eps: f32,
    rope_pos_offset: u32 = 0,
    use_mrope: u32 = 0,
    mrope_interleaved: u32 = 1,
    mrope_sec_t: u32 = 11,
    mrope_sec_h: u32 = 11,
    mrope_sec_w: u32 = 10,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

const QsaKvWriteParams = extern struct {
    seq_len: u32,
    n_kv_heads: u32,
    head_dim: u32,
    pos_offset: u32,
    max_seq: u32,
    n_groups: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

const QsaPrepKKvWriteParams = extern struct {
    seq_len: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    kv_pos_offset: u32,
    rope_pos_offset: u32,
    max_seq: u32,
    use_mrope: u32 = 0,
    mrope_interleaved: u32 = 1,
    mrope_sec_t: u32 = 11,
    mrope_sec_h: u32 = 11,
    mrope_sec_w: u32 = 10,
    rope_theta: f32,
    eps: f32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

const GatherLastRowsParams = extern struct {
    n_rows: u32,
    row_elems: u32,
    is_f16: u32,
    _pad0: u32 = 0,
    src_rows: [16]u32 = @splat(0),
};

const QsaUnionParams = extern struct {
    q_len: u32,
    max_selected: u32,
    bq: u32,
    max_union: u32,
};

const SharedSwiGluParams = extern struct {
    m: u32,
    n: u32,
    k: u32,
    num_blocks: u32,
};

const SharedSwiGluFwhtParams = extern struct {
    m: u32,
    n: u32,
    k: u32,
    num_blocks: u32,
    seed: u32 = config_mod.HINT8_SEED,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

const QsaSdpaParams = extern struct {
    q_len: u32,
    kv_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    q_pos_offset: u32,
    compress_ratio: u32,
    max_seq: u32,
    max_selected: u32,
    num_splits: u32,
    scale: f32,
    _pad: u32 = 0,
    step_start: u32 = 0,
    step_end: u32 = std.math.maxInt(u32),
    resume_mode: u32 = 0,
    split_start: u32 = 0,
};

pub const MFlashResumeParams = struct {
    step_start: usize = 0,
    step_end: usize = std.math.maxInt(u32),
    resume_mode: u32 = 0,
    split_start: usize = 0,
};

pub const PenEntry = extern struct {
    token_id: u32,
    count_and_prompt: u32,
};

pub const DraftPenEntry = extern struct {
    row: u32,
    token_id: u32,
    count_and_prompt: u32,
    _pad: u32 = 0,
};

const ApplyPenaltiesParams = extern struct {
    m: u32,
    vocab_size: u32,
    num_base: u32,
    num_draft: u32,
    rep_penalty: f32,
    pres_penalty: f32,
    freq_penalty: f32,
    _pad: u32 = 0,
};

const TopKSplitVParams = extern struct {
    m: u32,
    vocab_size: u32,
    top_k: u32,
    num_splits: u32 = 8,
};

const ArgmaxSplitVParams = extern struct {
    vocab_size: u32,
    m: u32,
    num_splits: u32 = 64,
    _pad0: u32 = 0,
};

const TopKSplitVStatsParams = extern struct {
    m: u32,
    vocab_size: u32,
    top_k: u32,
    num_splits: u32 = 8,
    inv_temp: f32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

pub const TOPK_SPLITV_SPLITS: usize = 8;
pub const TOPK_SPLITV_MAX_K: usize = 64;
pub const ARGMAX_SPLITV_SPLITS: usize = 64;
pub const QSA_TOPK_MULTI_SPLITS: usize = 16;

pub const Qwen4KernelLib = struct {
    library: Library,
    rotate_hint8_b256_f16: Pipeline,
    a8g64_to_hint8_pc: Pipeline,
    bf16_to_hint8_pc: Pipeline,
    embed_tile_a8g64: Pipeline,
    embed_tile_a8g64_f16: Pipeline,
    embed_tile_multimodal_a8g64: Pipeline,
    embed_tile_multimodal_a8g64_f16: Pipeline,
    embed_tile_f32: Pipeline,
    embed_tile_f32_f16: Pipeline,
    embed_tile_multimodal_f32: Pipeline,
    embed_tile_multimodal_f32_f16: Pipeline,
    f16_to_f32: Pipeline,
    group_rmsnorm_bf16: Pipeline,
    group_rmsnorm_bf16_f16in: Pipeline,
    group_rmsnorm_rotate_h8_bf16: Pipeline,
    group_rmsnorm_fwht_i8_pc_bf16: Pipeline,
    group_rmsnorm_fwht_i8_pc_bf16_f16: Pipeline,
    hc_down_act_h8_mv: Pipeline,
    hc_down_act_h8_smallm: Pipeline,
    hc_up_mix_h8_mv: Pipeline,
    hc_up_mix_h8_smallm: Pipeline,
    hc_down_act: Pipeline,
    hc_down_act_fwht_i8_b256: Pipeline,
    hc_up_mix_w8a8_nax: ?Pipeline,
    hc_up_mix_w8a8_nax_f16norm: ?Pipeline,
    hc_up_mix_w8a8_nax_narrow: ?Pipeline,
    matmul_i8_w8a8_nax_pc_narrow_hc_inject_16x32: ?Pipeline,
    hc_mix_reduce: Pipeline,
    hc_inject: Pipeline,
    hc_inject_f16: Pipeline,
    gemv_hint8_inline_stacked_m1: Pipeline,
    gemv_hint8_inline_stacked_m2: Pipeline,
    h8_mv_hc_inject_inline: Pipeline,
    h8_mv_hc_inject_gdn_norm_inline: Pipeline,
    h8_m2_hc_inject_inline: Pipeline,
    h8_mv_hc_inject: Pipeline,
    h8_m2_hc_inject: Pipeline,
    h8_smallm_hc_inject: Pipeline,
    ple_gate: Pipeline,
    ple_dilated_conv1d_add: Pipeline,
    ple_dilated_conv1d_add_f16: Pipeline,
    ple_dilated_conv1d_add_m2_pingpong: Pipeline,
    ple_dilated_conv1d_add_pingpong: Pipeline,
    ple_conv_commit_replay: Pipeline,
    gdn_conv1d_silu_m2_pingpong: Pipeline,
    gdn_conv1d_silu_prefill: Pipeline,
    gdn_conv1d_state_update: Pipeline,
    gdn_conv_commit_replay: Pipeline,
    gdn_conv1d_silu_multi_pingpong: Pipeline,
    gdn_conv_step_m1_hd128: Pipeline,
    gdn_conv_step_m1_hd128_dvsplit: Pipeline,
    gdn_conv_step_m1_hd128_fwht: Pipeline,
    gdn_conv_step_m2_pingpong_hd128: Pipeline,
    gdn_conv_step_multi_pingpong_hd128_m3: Pipeline,
    gdn_conv_step_multi_pingpong_hd128_m4: Pipeline,
    gdn_conv_step_multi_pingpong_hd128: Pipeline,
    gdn_conv_step_multi_pingpong_hd128_m9to16: Pipeline,
    gdn_commit_replay_hd128: Pipeline,
    gdn_step_m2_pingpong_hd128: Pipeline,
    gdn_step_m2_pingpong: Pipeline,
    gdn_step_multi_pingpong: Pipeline,
    gdn_commit_replay: Pipeline,
    gdn_rms_norm_gated_bf16: Pipeline,
    gdn_norm_gate_rotate_h8: Pipeline,
    attn_sigmoid_gate: Pipeline,
    attn_sigmoid_gate_rotate_h8: Pipeline,
    attn_sigmoid_gate_fwht_i8_pc: Pipeline,
    moe_router_proj_bf16: Pipeline,
    moe_router_proj_smallm_bf16: Pipeline,
    shared_swiglu_smallm_h8_f32: Pipeline,
    shared_swiglu_fwht_m1to4_h8_f32: Pipeline,
    moe_router_proj_bf16_nax: ?Pipeline,
    moe_router_topk_select: Pipeline,
    moe_router_topk_dedup_smallm: Pipeline,
    moe_gate_up_silu_h8: Pipeline,
    moe_topk_gate_up_silu_h8: Pipeline,
    moe_gate_up_silu_fwht_h8: Pipeline,
    moe_down_inject_h8: Pipeline,
    moe_down_inject_inline_h8: Pipeline,
    moe_gate_up_silu_single_h8: Pipeline,
    moe_gate_up_silu_dedup_h8: Pipeline,
    moe_gate_up_silu_dedup_m2_h8: Pipeline,
    moe_gate_up_silu_single_fwht_h8_f16: Pipeline,
    moe_gate_up_silu_dedup_fwht_h8_f16: Pipeline,
    moe_down_inject_dedup_h8: Pipeline,
    moe_down_inject_dedup_m3to4_h8_f16: Pipeline,
    moe_down_inject_dedup_h8_f16: Pipeline,
    moe_down_inject_dedup_m2_h8: Pipeline,
    moe_down_inject_dedup_m2_inline_h8: Pipeline,
    moe_down_inject_dedup_m2_h8_f16: Pipeline,
    moe_bucket_sort: Pipeline,
    moe_gather_x_i8: Pipeline,
    moe_grouped_gate_up_silu_w8a8_nax: ?Pipeline,
    moe_grouped_gate_up_silu_fwht_i8_w8a8_nax_pc: ?Pipeline,
    moe_grouped_down_w8a8_nax_pc: ?Pipeline,
    moe_grouped_gate_up_silu_h8: Pipeline,
    moe_grouped_down_h8: Pipeline,
    a8g64_to_hint4l_b256: Pipeline,
    bf16_to_hint4l_b256: Pipeline,
    moe_gate_up_silu_h4l: Pipeline,
    moe_topk_gate_up_silu_h4l: Pipeline,
    moe_down_inject_h4l: Pipeline,
    moe_gate_up_silu_single_h4l: Pipeline,
    moe_gate_up_silu_dedup_h4l: Pipeline,
    moe_gate_up_silu_dedup_m2_h4l: Pipeline,
    moe_down_inject_dedup_h4l_f16: Pipeline,
    moe_down_inject_dedup_m3to4_h4l_f16: Pipeline,
    moe_down_inject_dedup_m2_h4l_f16: Pipeline,
    moe_grouped_gate_up_silu_w4a8_nax: ?Pipeline,
    moe_grouped_down_w4a8_nax: ?Pipeline,
    moe_grouped_gate_up_silu_h4l: Pipeline,
    moe_grouped_down_h4l: Pipeline,
    moe_gather_reduce_hc_inject_f16: Pipeline,
    moe_gather_reduce_hc_inject_f16_hyper: Pipeline,
    qsa_prep_q_bf16: Pipeline,
    qsa_prep_k_bf16: Pipeline,
    qsa_indexer_prep: Pipeline,
    qsa_update_block_keys: Pipeline,
    copy_f16_rows: Pipeline,
    qsa_score_blocks: Pipeline,
    qsa_score_blocks_batched_hd128: Pipeline,
    qsa_score_blocks_nax: ?Pipeline,
    qsa_select_topk: Pipeline,
    qsa_select_topk_multi_stage1: Pipeline,
    qsa_select_topk_multi_stage2: Pipeline,
    qsa_kv_write_i8_g64: Pipeline,
    qsa_kv_write_i8_g64_mflash: Pipeline,
    qsa_kv_write_f32_mflash: Pipeline,
    qsa_prep_k_kv_write_i8_g64: Pipeline,
    qsa_prep_k_kv_write_i8_g64_mflash: Pipeline,
    qsa_build_block_union: Pipeline,
    qsa_sdpa_prefill_gqa_nax_f32: ?Pipeline,
    qsa_sdpa_prefill_gqa_nax_i8: ?Pipeline,
    qsa_sdpa_prefill_gqa_nax_f32_mflash: ?Pipeline,
    qsa_sdpa_prefill_gqa_nax_i8_mflash: ?Pipeline,
    qsa_sdpa_prefill_gqa_nax_bq4_f32: ?Pipeline,
    qsa_sdpa_prefill_gqa_nax_bq4_i8: ?Pipeline,
    qsa_sdpa_prefill_gqa_nax_bq4_f32_mflash: ?Pipeline,
    qsa_sdpa_prefill_gqa_nax_bq4_i8_mflash: ?Pipeline,
    qsa_sdpa_dense_prefill_gqa_nax_f32: ?Pipeline,
    qsa_sdpa_dense_prefill_gqa_nax_i8: ?Pipeline,
    qsa_sdpa_dense_prefill_gqa_nax_f32_mflash: ?Pipeline,
    qsa_sdpa_dense_prefill_gqa_nax_i8_mflash: ?Pipeline,
    qsa_sdpa_splitk_f32: Pipeline,
    qsa_sdpa_dense_splitk_f32: Pipeline,
    qsa_sdpa_splitk_i8: Pipeline,
    qsa_sdpa_dense_splitk_i8: Pipeline,
    qsa_sdpa_splitk_f32_mflash: Pipeline,
    qsa_sdpa_dense_splitk_f32_mflash: Pipeline,
    qsa_sdpa_splitk_i8_mflash: Pipeline,
    qsa_sdpa_dense_splitk_i8_mflash: Pipeline,
    qsa_sdpa_splitk_gqa2_i8: Pipeline,
    qsa_sdpa_dense_splitk_gqa2_i8: Pipeline,
    qsa_sdpa_splitk_gqa2_i8_mflash: Pipeline,
    qsa_sdpa_dense_splitk_gqa2_i8_mflash: Pipeline,
    qsa_sdpa_splitk_gqa4_i8: Pipeline,
    qsa_sdpa_dense_splitk_gqa4_i8: Pipeline,
    qsa_sdpa_splitk_gqa4_i8_mflash: Pipeline,
    qsa_sdpa_dense_splitk_gqa4_i8_mflash: Pipeline,
    qsa_sdpa_splitk_gqa8_i8: Pipeline,
    qsa_sdpa_dense_splitk_gqa8_i8: Pipeline,
    qsa_sdpa_splitk_merge: Pipeline,
    qsa_sdpa_splitk_merge_gate_fwht: Pipeline,
    qsa_sdpa_splitk_merge_gate_fwht_i8: Pipeline,
    mtp_combine: Pipeline,
    gather_last_rows_f32: Pipeline,
    argmax_f32: Pipeline,
    argmax_splitv_stage1_f32: Pipeline,
    argmax_splitv_stage2_f32: Pipeline,
    argmax_prob_splitv_stage1_f32: Pipeline,
    argmax_prob_splitv_stage2_f32: Pipeline,
    apply_penalties_verify_f32: Pipeline,
    topk_splitv_stage1_f32: Pipeline,
    topk_splitv_stage2_f32: Pipeline,
    topk_splitv_stats_stage1_f32: Pipeline,
    topk_splitv_stats_stage2_f32: Pipeline,
    has_nax: bool,

    pub fn init(device: *Device) MetalError!Qwen4KernelLib {
        var library = try Library.initFromData(device, QWEN4_MOE_METALLIB_BYTES);
        errdefer library.deinit();

        var rotate_h8_f16 = try Pipeline.init(device, &library, "qwen4_rotate_hint8_b256_f16");
        errdefer rotate_h8_f16.deinit();
        var a8g64_to_hint8 = try Pipeline.init(device, &library, "qwen4_a8g64_to_hint8_pc");
        errdefer a8g64_to_hint8.deinit();
        var bf16_to_hint8 = try Pipeline.init(device, &library, "qwen4_bf16_to_hint8_pc");
        errdefer bf16_to_hint8.deinit();
        var embed_tile = try Pipeline.init(device, &library, "qwen4_embed_tile_a8g64");
        errdefer embed_tile.deinit();
        var embed_tile_f16 = try Pipeline.init(device, &library, "qwen4_embed_tile_a8g64_f16");
        errdefer embed_tile_f16.deinit();
        var embed_tile_mm = try Pipeline.init(device, &library, "qwen4_embed_tile_multimodal_a8g64");
        errdefer embed_tile_mm.deinit();
        var embed_tile_mm_f16 = try Pipeline.init(device, &library, "qwen4_embed_tile_multimodal_a8g64_f16");
        errdefer embed_tile_mm_f16.deinit();
        var embed_tile_f32_p = try Pipeline.init(device, &library, "qwen4_embed_tile_f32");
        errdefer embed_tile_f32_p.deinit();
        var embed_tile_f32_f16_p = try Pipeline.init(device, &library, "qwen4_embed_tile_f32_f16");
        errdefer embed_tile_f32_f16_p.deinit();
        var embed_tile_mm_f32_p = try Pipeline.init(device, &library, "qwen4_embed_tile_multimodal_f32");
        errdefer embed_tile_mm_f32_p.deinit();
        var embed_tile_mm_f32_f16_p = try Pipeline.init(device, &library, "qwen4_embed_tile_multimodal_f32_f16");
        errdefer embed_tile_mm_f32_f16_p.deinit();
        var f16_to_f32_p = try Pipeline.init(device, &library, "qwen4_f16_to_f32");
        errdefer f16_to_f32_p.deinit();
        var group_rms = try Pipeline.init(device, &library, "qwen4_group_rmsnorm_bf16");
        errdefer group_rms.deinit();
        var group_rms_f16in = try Pipeline.init(device, &library, "qwen4_group_rmsnorm_bf16_f16in");
        errdefer group_rms_f16in.deinit();
        var group_rms_rot = try Pipeline.init(device, &library, "qwen4_group_rmsnorm_rotate_h8_bf16");
        errdefer group_rms_rot.deinit();
        var group_rms_i8_pc = try Pipeline.init(device, &library, "qwen4_group_rmsnorm_fwht_i8_pc_bf16");
        errdefer group_rms_i8_pc.deinit();
        var group_rms_i8_pc_f16 = try Pipeline.init(device, &library, "qwen4_group_rmsnorm_fwht_i8_pc_bf16_f16");
        errdefer group_rms_i8_pc_f16.deinit();
        var hc_down_mv = try Pipeline.init(device, &library, "qwen4_hc_down_act_h8_mv_f32");
        errdefer hc_down_mv.deinit();
        var hc_down_sm = try Pipeline.init(device, &library, "qwen4_hc_down_act_h8_smallm_f32");
        errdefer hc_down_sm.deinit();
        var hc_up_mv = try Pipeline.init(device, &library, "qwen4_hc_up_mix_h8_mv_f32");
        errdefer hc_up_mv.deinit();
        var hc_up_sm = try Pipeline.init(device, &library, "qwen4_hc_up_mix_h8_smallm_f32");
        errdefer hc_up_sm.deinit();
        const supports_nax = device.info.supports_apple10 and device.info.supports_metal4;
        var hc_down_act = try Pipeline.init(device, &library, "qwen4_hc_down_act");
        errdefer hc_down_act.deinit();
        var hc_down_act_i8 = try Pipeline.init(device, &library, "qwen4_hc_down_act_fwht_i8_b256");
        errdefer hc_down_act_i8.deinit();
        var hc_up_mix_nax: ?Pipeline = if (supports_nax)
            Pipeline.init(device, &library, "qwen4_hc_up_mix_w8a8_nax") catch null
        else
            null;
        errdefer if (hc_up_mix_nax) |*p| p.deinit();
        var hc_up_mix_nax_f16: ?Pipeline = if (supports_nax)
            Pipeline.init(device, &library, "qwen4_hc_up_mix_w8a8_nax_f16norm") catch null
        else
            null;
        errdefer if (hc_up_mix_nax_f16) |*p| p.deinit();
        var hc_up_mix_nax_narrow: ?Pipeline = if (supports_nax)
            Pipeline.init(device, &library, "qwen4_hc_up_mix_w8a8_nax_narrow") catch null
        else
            null;
        errdefer if (hc_up_mix_nax_narrow) |*p| p.deinit();
        var narrow_hc_inj_nax: ?Pipeline = if (supports_nax)
            Pipeline.init(device, &library, "qwen4_matmul_i8_w8a8_nax_pc_narrow_hc_inject_16x32") catch null
        else
            null;
        errdefer if (narrow_hc_inj_nax) |*p| p.deinit();
        var hc_mix = try Pipeline.init(device, &library, "qwen4_hc_mix_reduce");
        errdefer hc_mix.deinit();
        var hc_inj = try Pipeline.init(device, &library, "qwen4_hc_inject");
        errdefer hc_inj.deinit();
        var hc_inj_f16 = try Pipeline.init(device, &library, "qwen4_hc_inject_f16");
        errdefer hc_inj_f16.deinit();
        var stacked_m1 = try Pipeline.init(device, &library, "qwen4_gemv_hint8_inline_stacked_m1_f32");
        errdefer stacked_m1.deinit();
        var stacked_m2 = try Pipeline.init(device, &library, "qwen4_gemv_hint8_inline_stacked_m2_f32");
        errdefer stacked_m2.deinit();
        var mv_inj_inline = try Pipeline.init(device, &library, "qwen4_h8_mv_hc_inject_inline_f32");
        errdefer mv_inj_inline.deinit();
        var mv_inj_gdn_norm = try Pipeline.init(device, &library, "qwen4_h8_mv_hc_inject_gdn_norm_inline_f32");
        errdefer mv_inj_gdn_norm.deinit();
        var m2_inj_inline = try Pipeline.init(device, &library, "qwen4_h8_m2_hc_inject_inline_f32");
        errdefer m2_inj_inline.deinit();
        var mv_inj = try Pipeline.init(device, &library, "qwen4_h8_mv_hc_inject_f32");
        errdefer mv_inj.deinit();
        var m2_inj = try Pipeline.init(device, &library, "qwen4_h8_m2_hc_inject_f32");
        errdefer m2_inj.deinit();
        var sm_inj = try Pipeline.init(device, &library, "qwen4_h8_smallm_hc_inject_f32");
        errdefer sm_inj.deinit();
        var ple_g = try Pipeline.init(device, &library, "qwen4_ple_gate");
        errdefer ple_g.deinit();
        var ple_c = try Pipeline.init(device, &library, "qwen4_ple_dilated_conv1d_add");
        errdefer ple_c.deinit();
        var ple_c_f16 = try Pipeline.init(device, &library, "qwen4_ple_dilated_conv1d_add_f16");
        errdefer ple_c_f16.deinit();
        var ple_c_m2 = try Pipeline.init(device, &library, "qwen4_ple_dilated_conv1d_add_m2_pingpong");
        errdefer ple_c_m2.deinit();
        var ple_c_pp = try Pipeline.init(device, &library, "qwen4_ple_dilated_conv1d_add_pingpong");
        errdefer ple_c_pp.deinit();
        var ple_c_rep = try Pipeline.init(device, &library, "qwen4_ple_conv_commit_replay");
        errdefer ple_c_rep.deinit();
        var gdn_c_m2 = try Pipeline.init(device, &library, "qwen4_gdn_conv1d_silu_m2_pingpong_f32");
        errdefer gdn_c_m2.deinit();
        var gdn_c_prefill = try Pipeline.init(device, &library, "qwen4_gdn_conv1d_silu_prefill_f32");
        errdefer gdn_c_prefill.deinit();
        var gdn_c_st_upd = try Pipeline.init(device, &library, "qwen4_gdn_conv1d_state_update_f32");
        errdefer gdn_c_st_upd.deinit();
        var gdn_c_rep = try Pipeline.init(device, &library, "qwen4_gdn_conv_commit_replay_f32");
        errdefer gdn_c_rep.deinit();
        var gdn_c_multi = try Pipeline.init(device, &library, "qwen4_gdn_conv1d_silu_multi_pingpong_f32");
        errdefer gdn_c_multi.deinit();
        var gdn_cs_m1 = try Pipeline.init(device, &library, "qwen4_gdn_conv_step_m1_hd128_f32");
        errdefer gdn_cs_m1.deinit();
        var gdn_cs_m1_dv = try Pipeline.init(device, &library, "qwen4_gdn_conv_step_m1_hd128_dvsplit_f32");
        errdefer gdn_cs_m1_dv.deinit();
        var gdn_cs_m1_fwht = try Pipeline.init(device, &library, "qwen4_gdn_conv_step_m1_hd128_fwht_f32");
        errdefer gdn_cs_m1_fwht.deinit();
        var gdn_cs_m2 = try Pipeline.init(device, &library, "qwen4_gdn_conv_step_m2_pingpong_hd128_f32");
        errdefer gdn_cs_m2.deinit();
        var gdn_cs_m3 = try Pipeline.init(device, &library, "qwen4_gdn_conv_step_multi_pingpong_hd128_m3_f32");
        errdefer gdn_cs_m3.deinit();
        var gdn_cs_m4 = try Pipeline.init(device, &library, "qwen4_gdn_conv_step_multi_pingpong_hd128_m4_f32");
        errdefer gdn_cs_m4.deinit();
        var gdn_cs_multi = try Pipeline.init(device, &library, "qwen4_gdn_conv_step_multi_pingpong_hd128_f32");
        errdefer gdn_cs_multi.deinit();
        var gdn_cs_m9to16 = try Pipeline.init(device, &library, "qwen4_gdn_conv_step_multi_pingpong_hd128_m9to16_f32");
        errdefer gdn_cs_m9to16.deinit();
        var gdn_rep_hd128 = try Pipeline.init(device, &library, "qwen4_gdn_commit_replay_hd128_f32");
        errdefer gdn_rep_hd128.deinit();
        var gdn_s_m2_hd128 = try Pipeline.init(device, &library, "qwen4_gdn_step_m2_pingpong_hd128_f32");
        errdefer gdn_s_m2_hd128.deinit();
        var gdn_s_m2 = try Pipeline.init(device, &library, "qwen4_gdn_step_m2_pingpong_f32");
        errdefer gdn_s_m2.deinit();
        var gdn_s_multi = try Pipeline.init(device, &library, "qwen4_gdn_step_multi_pingpong_f32");
        errdefer gdn_s_multi.deinit();
        var gdn_rep = try Pipeline.init(device, &library, "qwen4_gdn_commit_replay_f32");
        errdefer gdn_rep.deinit();
        var gdn_norm = try Pipeline.init(device, &library, "qwen4_gdn_rms_norm_gated_bf16");
        errdefer gdn_norm.deinit();
        var gdn_norm_rot = try Pipeline.init(device, &library, "qwen4_gdn_norm_gate_rotate_h8");
        errdefer gdn_norm_rot.deinit();
        var attn_sg = try Pipeline.init(device, &library, "qwen4_attn_sigmoid_gate");
        errdefer attn_sg.deinit();
        var attn_sgr = try Pipeline.init(device, &library, "qwen4_attn_sigmoid_gate_rotate_h8");
        errdefer attn_sgr.deinit();
        var attn_sgfi8_pc = try Pipeline.init(device, &library, "qwen4_attn_sigmoid_gate_fwht_i8_pc");
        errdefer attn_sgfi8_pc.deinit();
        var moe_rp = try Pipeline.init(device, &library, "qwen4_moe_router_proj_bf16");
        errdefer moe_rp.deinit();
        var moe_rp_sm = try Pipeline.init(device, &library, "qwen4_moe_router_proj_smallm_bf16");
        errdefer moe_rp_sm.deinit();
        var sh_swiglu_sm = try Pipeline.init(device, &library, "qwen4_shared_swiglu_smallm_h8_f32");
        errdefer sh_swiglu_sm.deinit();
        var sh_swiglu_f14 = try Pipeline.init(device, &library, "qwen4_shared_swiglu_fwht_m1to4_h8_f32");
        errdefer sh_swiglu_f14.deinit();
        var moe_rp_nax: ?Pipeline = if (supports_nax)
            Pipeline.init(device, &library, "qwen4_moe_router_proj_bf16_nax") catch null
        else
            null;
        errdefer if (moe_rp_nax) |*p| p.deinit();
        var moe_rt = try Pipeline.init(device, &library, "qwen4_moe_router_topk_select");
        errdefer moe_rt.deinit();
        var moe_rt_dedup = try Pipeline.init(device, &library, "qwen4_moe_router_topk_dedup_smallm");
        errdefer moe_rt_dedup.deinit();
        var moe_gu = try Pipeline.init(device, &library, "qwen4_moe_gate_up_silu_h8");
        errdefer moe_gu.deinit();
        var moe_tgu = try Pipeline.init(device, &library, "qwen4_moe_topk_gate_up_silu_h8");
        errdefer moe_tgu.deinit();
        var moe_gu_fwht = try Pipeline.init(device, &library, "qwen4_moe_gate_up_silu_fwht_h8");
        errdefer moe_gu_fwht.deinit();
        var moe_di = try Pipeline.init(device, &library, "qwen4_moe_down_inject_h8");
        errdefer moe_di.deinit();
        var moe_di_inline = try Pipeline.init(device, &library, "qwen4_moe_down_inject_inline_h8");
        errdefer moe_di_inline.deinit();
        var moe_gu_single = try Pipeline.init(device, &library, "qwen4_moe_gate_up_silu_single_h8");
        errdefer moe_gu_single.deinit();
        var moe_gu_dedup = try Pipeline.init(device, &library, "qwen4_moe_gate_up_silu_dedup_h8");
        errdefer moe_gu_dedup.deinit();
        var moe_gu_dedup_m2 = try Pipeline.init(device, &library, "qwen4_moe_gate_up_silu_dedup_m2_h8");
        errdefer moe_gu_dedup_m2.deinit();
        var moe_gu_single_fwht_f16 = try Pipeline.init(device, &library, "qwen4_moe_gate_up_silu_single_fwht_h8_f16");
        errdefer moe_gu_single_fwht_f16.deinit();
        var moe_gu_dedup_fwht_f16 = try Pipeline.init(device, &library, "qwen4_moe_gate_up_silu_dedup_fwht_h8_f16");
        errdefer moe_gu_dedup_fwht_f16.deinit();
        var moe_di_dedup = try Pipeline.init(device, &library, "qwen4_moe_down_inject_dedup_h8");
        errdefer moe_di_dedup.deinit();
        var moe_di_dedup_m34_f16 = try Pipeline.init(device, &library, "qwen4_moe_down_inject_dedup_m3to4_h8_f16");
        errdefer moe_di_dedup_m34_f16.deinit();
        var moe_di_dedup_f16 = try Pipeline.init(device, &library, "qwen4_moe_down_inject_dedup_h8_f16");
        errdefer moe_di_dedup_f16.deinit();
        var moe_di_dedup_m2 = try Pipeline.init(device, &library, "qwen4_moe_down_inject_dedup_m2_h8");
        errdefer moe_di_dedup_m2.deinit();
        var moe_di_dedup_m2_inline = try Pipeline.init(device, &library, "qwen4_moe_down_inject_dedup_m2_inline_h8");
        errdefer moe_di_dedup_m2_inline.deinit();
        var moe_di_dedup_m2_f16 = try Pipeline.init(device, &library, "qwen4_moe_down_inject_dedup_m2_h8_f16");
        errdefer moe_di_dedup_m2_f16.deinit();
        var moe_bs = try Pipeline.init(device, &library, "qwen4_moe_bucket_sort");
        errdefer moe_bs.deinit();
        var moe_gx = try Pipeline.init(device, &library, "qwen4_moe_gather_x_i8");
        errdefer moe_gx.deinit();

        var moe_grp_gu_nax: ?Pipeline = if (supports_nax)
            Pipeline.init(device, &library, "qwen4_moe_grouped_gate_up_silu_w8a8_nax") catch null
        else
            null;
        errdefer if (moe_grp_gu_nax) |*p| p.deinit();
        var moe_grp_gu_fwht_nax_pc: ?Pipeline = if (supports_nax)
            Pipeline.init(device, &library, "qwen4_moe_grouped_gate_up_silu_fwht_i8_w8a8_nax_pc") catch null
        else
            null;
        errdefer if (moe_grp_gu_fwht_nax_pc) |*p| p.deinit();
        var moe_grp_dn_nax_pc: ?Pipeline = if (supports_nax)
            Pipeline.init(device, &library, "qwen4_moe_grouped_down_w8a8_nax_pc") catch null
        else
            null;
        errdefer if (moe_grp_dn_nax_pc) |*p| p.deinit();

        var moe_grp_gu = try Pipeline.init(device, &library, "qwen4_moe_grouped_gate_up_silu_h8");
        errdefer moe_grp_gu.deinit();
        var moe_grp_dn = try Pipeline.init(device, &library, "qwen4_moe_grouped_down_h8");
        errdefer moe_grp_dn.deinit();

        var a8g64_to_hint4l = try Pipeline.init(device, &library, "qwen4_a8g64_to_hint4l_b256");
        errdefer a8g64_to_hint4l.deinit();
        var bf16_to_hint4l = try Pipeline.init(device, &library, "qwen4_bf16_to_hint4l_b256");
        errdefer bf16_to_hint4l.deinit();
        var moe_gu_h4l = try Pipeline.init(device, &library, "qwen4_moe_gate_up_silu_h4l");
        errdefer moe_gu_h4l.deinit();
        var moe_topk_gu_h4l = try Pipeline.init(device, &library, "qwen4_moe_topk_gate_up_silu_h4l");
        errdefer moe_topk_gu_h4l.deinit();
        var moe_dn_h4l = try Pipeline.init(device, &library, "qwen4_moe_down_inject_h4l");
        errdefer moe_dn_h4l.deinit();
        var moe_gu_single_h4l = try Pipeline.init(device, &library, "qwen4_moe_gate_up_silu_single_h4l");
        errdefer moe_gu_single_h4l.deinit();
        var moe_gu_dedup_h4l = try Pipeline.init(device, &library, "qwen4_moe_gate_up_silu_dedup_h4l");
        errdefer moe_gu_dedup_h4l.deinit();
        var moe_gu_dedup_m2_h4l = try Pipeline.init(device, &library, "qwen4_moe_gate_up_silu_dedup_m2_h4l");
        errdefer moe_gu_dedup_m2_h4l.deinit();
        var moe_dn_dedup_h4l_f16 = try Pipeline.init(device, &library, "qwen4_moe_down_inject_dedup_h4l_f16");
        errdefer moe_dn_dedup_h4l_f16.deinit();
        var moe_dn_dedup_m34_h4l_f16 = try Pipeline.init(device, &library, "qwen4_moe_down_inject_dedup_m3to4_h4l_f16");
        errdefer moe_dn_dedup_m34_h4l_f16.deinit();
        var moe_dn_dedup_m2_h4l_f16 = try Pipeline.init(device, &library, "qwen4_moe_down_inject_dedup_m2_h4l_f16");
        errdefer moe_dn_dedup_m2_h4l_f16.deinit();
        var moe_grp_gu_w4a8_nax: ?Pipeline = if (supports_nax)
            Pipeline.init(device, &library, "qwen4_moe_grouped_gate_up_silu_w4a8_nax") catch null
        else
            null;
        errdefer if (moe_grp_gu_w4a8_nax) |*p| p.deinit();
        var moe_grp_dn_w4a8_nax: ?Pipeline = if (supports_nax)
            Pipeline.init(device, &library, "qwen4_moe_grouped_down_w4a8_nax") catch null
        else
            null;
        errdefer if (moe_grp_dn_w4a8_nax) |*p| p.deinit();
        var moe_grp_gu_h4l = try Pipeline.init(device, &library, "qwen4_moe_grouped_gate_up_silu_h4l");
        errdefer moe_grp_gu_h4l.deinit();
        var moe_grp_dn_h4l = try Pipeline.init(device, &library, "qwen4_moe_grouped_down_h4l");
        errdefer moe_grp_dn_h4l.deinit();

        var moe_gr_inj = try Pipeline.init(device, &library, "qwen4_moe_gather_reduce_hc_inject_f16");
        errdefer moe_gr_inj.deinit();
        var moe_gr_inj_f16 = try Pipeline.init(device, &library, "qwen4_moe_gather_reduce_hc_inject_f16_hyper");
        errdefer moe_gr_inj_f16.deinit();

        var qsa_pq = try Pipeline.init(device, &library, "qwen4_qsa_prep_q_bf16");
        errdefer qsa_pq.deinit();
        var qsa_pk = try Pipeline.init(device, &library, "qwen4_qsa_prep_k_bf16");
        errdefer qsa_pk.deinit();
        var qsa_ip = try Pipeline.init(device, &library, "qwen4_qsa_indexer_prep");
        errdefer qsa_ip.deinit();
        var qsa_ubk = try Pipeline.init(device, &library, "qwen4_qsa_update_block_keys");
        errdefer qsa_ubk.deinit();
        var copy_f16 = try Pipeline.init(device, &library, "qwen4_copy_f16_rows");
        errdefer copy_f16.deinit();
        var qsa_sb = try Pipeline.init(device, &library, "qwen4_qsa_score_blocks");
        errdefer qsa_sb.deinit();
        var qsa_sb_batched = try Pipeline.init(device, &library, "qwen4_qsa_score_blocks_batched_hd128");
        errdefer qsa_sb_batched.deinit();
        var qsa_sb_nax: ?Pipeline = if (supports_nax)
            Pipeline.init(device, &library, "qwen4_qsa_score_blocks_nax") catch null
        else
            null;
        errdefer if (qsa_sb_nax) |*p| p.deinit();
        var qsa_st = try Pipeline.init(device, &library, "qwen4_qsa_select_topk");
        errdefer qsa_st.deinit();
        var qsa_st_m1 = try Pipeline.init(device, &library, "qwen4_qsa_select_topk_multi_stage1");
        errdefer qsa_st_m1.deinit();
        var qsa_st_m2 = try Pipeline.init(device, &library, "qwen4_qsa_select_topk_multi_stage2");
        errdefer qsa_st_m2.deinit();
        var qsa_kv_i8 = try Pipeline.init(device, &library, "qwen4_qsa_kv_write_i8_g64");
        errdefer qsa_kv_i8.deinit();
        var qsa_kv_i8_mf = try Pipeline.init(device, &library, "qwen4_qsa_kv_write_i8_g64_mflash");
        errdefer qsa_kv_i8_mf.deinit();
        var qsa_kv_f32_mf = try Pipeline.init(device, &library, "qwen4_qsa_kv_write_f32_mflash");
        errdefer qsa_kv_f32_mf.deinit();
        var qsa_pk_kv_i8 = try Pipeline.init(device, &library, "qwen4_qsa_prep_k_kv_write_i8_g64");
        errdefer qsa_pk_kv_i8.deinit();
        var qsa_pk_kv_i8_mf = try Pipeline.init(device, &library, "qwen4_qsa_prep_k_kv_write_i8_g64_mflash");
        errdefer qsa_pk_kv_i8_mf.deinit();
        var qsa_union = try Pipeline.init(device, &library, "qwen4_qsa_build_block_union");
        errdefer qsa_union.deinit();
        var qsa_gqa_f32: ?Pipeline = if (supports_nax)
            Pipeline.init(device, &library, "qwen4_qsa_sdpa_prefill_gqa_nax_f32") catch null
        else
            null;
        errdefer if (qsa_gqa_f32) |*p| p.deinit();
        var qsa_gqa_i8: ?Pipeline = if (supports_nax)
            Pipeline.init(device, &library, "qwen4_qsa_sdpa_prefill_gqa_nax_i8") catch null
        else
            null;
        errdefer if (qsa_gqa_i8) |*p| p.deinit();
        var qsa_gqa_f32_mf: ?Pipeline = if (supports_nax)
            Pipeline.init(device, &library, "qwen4_qsa_sdpa_prefill_gqa_nax_f32_mflash") catch null
        else
            null;
        errdefer if (qsa_gqa_f32_mf) |*p| p.deinit();
        var qsa_gqa_i8_mf: ?Pipeline = if (supports_nax)
            Pipeline.init(device, &library, "qwen4_qsa_sdpa_prefill_gqa_nax_i8_mflash") catch null
        else
            null;
        errdefer if (qsa_gqa_i8_mf) |*p| p.deinit();
        var qsa_gqa_bq4_f32: ?Pipeline = if (supports_nax)
            Pipeline.init(device, &library, "qwen4_qsa_sdpa_prefill_gqa_nax_bq4_f32") catch null
        else
            null;
        errdefer if (qsa_gqa_bq4_f32) |*p| p.deinit();
        var qsa_gqa_bq4_i8: ?Pipeline = if (supports_nax)
            Pipeline.init(device, &library, "qwen4_qsa_sdpa_prefill_gqa_nax_bq4_i8") catch null
        else
            null;
        errdefer if (qsa_gqa_bq4_i8) |*p| p.deinit();
        var qsa_gqa_bq4_f32_mf: ?Pipeline = if (supports_nax)
            Pipeline.init(device, &library, "qwen4_qsa_sdpa_prefill_gqa_nax_bq4_f32_mflash") catch null
        else
            null;
        errdefer if (qsa_gqa_bq4_f32_mf) |*p| p.deinit();
        var qsa_gqa_bq4_i8_mf: ?Pipeline = if (supports_nax)
            Pipeline.init(device, &library, "qwen4_qsa_sdpa_prefill_gqa_nax_bq4_i8_mflash") catch null
        else
            null;
        errdefer if (qsa_gqa_bq4_i8_mf) |*p| p.deinit();
        var qsa_dense_f32: ?Pipeline = if (supports_nax)
            Pipeline.init(device, &library, "qwen4_qsa_sdpa_dense_prefill_gqa_nax_f32") catch null
        else
            null;
        errdefer if (qsa_dense_f32) |*p| p.deinit();
        var qsa_dense_i8: ?Pipeline = if (supports_nax)
            Pipeline.init(device, &library, "qwen4_qsa_sdpa_dense_prefill_gqa_nax_i8") catch null
        else
            null;
        errdefer if (qsa_dense_i8) |*p| p.deinit();
        var qsa_dense_f32_mf: ?Pipeline = if (supports_nax)
            Pipeline.init(device, &library, "qwen4_qsa_sdpa_dense_prefill_gqa_nax_f32_mflash") catch null
        else
            null;
        errdefer if (qsa_dense_f32_mf) |*p| p.deinit();
        var qsa_dense_i8_mf: ?Pipeline = if (supports_nax)
            Pipeline.init(device, &library, "qwen4_qsa_sdpa_dense_prefill_gqa_nax_i8_mflash") catch null
        else
            null;
        errdefer if (qsa_dense_i8_mf) |*p| p.deinit();
        var qsa_sf32 = try Pipeline.init(device, &library, "qwen4_qsa_sdpa_splitk_f32");
        errdefer qsa_sf32.deinit();
        var qsa_dsf32 = try Pipeline.init(device, &library, "qwen4_qsa_sdpa_dense_splitk_f32");
        errdefer qsa_dsf32.deinit();
        var qsa_si8 = try Pipeline.init(device, &library, "qwen4_qsa_sdpa_splitk_i8");
        errdefer qsa_si8.deinit();
        var qsa_dsi8 = try Pipeline.init(device, &library, "qwen4_qsa_sdpa_dense_splitk_i8");
        errdefer qsa_dsi8.deinit();
        var qsa_sf32_mf = try Pipeline.init(device, &library, "qwen4_qsa_sdpa_splitk_f32_mflash");
        errdefer qsa_sf32_mf.deinit();
        var qsa_dsf32_mf = try Pipeline.init(device, &library, "qwen4_qsa_sdpa_dense_splitk_f32_mflash");
        errdefer qsa_dsf32_mf.deinit();
        var qsa_si8_mf = try Pipeline.init(device, &library, "qwen4_qsa_sdpa_splitk_i8_mflash");
        errdefer qsa_si8_mf.deinit();
        var qsa_dsi8_mf = try Pipeline.init(device, &library, "qwen4_qsa_sdpa_dense_splitk_i8_mflash");
        errdefer qsa_dsi8_mf.deinit();
        var qsa_sg2i8 = try Pipeline.init(device, &library, "qwen4_qsa_sdpa_splitk_gqa2_i8");
        errdefer qsa_sg2i8.deinit();
        var qsa_dsg2i8 = try Pipeline.init(device, &library, "qwen4_qsa_sdpa_dense_splitk_gqa2_i8");
        errdefer qsa_dsg2i8.deinit();
        var qsa_sg2i8_mf = try Pipeline.init(device, &library, "qwen4_qsa_sdpa_splitk_gqa2_i8_mflash");
        errdefer qsa_sg2i8_mf.deinit();
        var qsa_dsg2i8_mf = try Pipeline.init(device, &library, "qwen4_qsa_sdpa_dense_splitk_gqa2_i8_mflash");
        errdefer qsa_dsg2i8_mf.deinit();
        var qsa_sg4i8 = try Pipeline.init(device, &library, "qwen4_qsa_sdpa_splitk_gqa4_i8");
        errdefer qsa_sg4i8.deinit();
        var qsa_dsg4i8 = try Pipeline.init(device, &library, "qwen4_qsa_sdpa_dense_splitk_gqa4_i8");
        errdefer qsa_dsg4i8.deinit();
        var qsa_sg4i8_mf = try Pipeline.init(device, &library, "qwen4_qsa_sdpa_splitk_gqa4_i8_mflash");
        errdefer qsa_sg4i8_mf.deinit();
        var qsa_dsg4i8_mf = try Pipeline.init(device, &library, "qwen4_qsa_sdpa_dense_splitk_gqa4_i8_mflash");
        errdefer qsa_dsg4i8_mf.deinit();
        var qsa_sg8i8 = try Pipeline.init(device, &library, "qwen4_qsa_sdpa_splitk_gqa8_i8");
        errdefer qsa_sg8i8.deinit();
        var qsa_dsg8i8 = try Pipeline.init(device, &library, "qwen4_qsa_sdpa_dense_splitk_gqa8_i8");
        errdefer qsa_dsg8i8.deinit();
        var qsa_sm = try Pipeline.init(device, &library, "qwen4_qsa_sdpa_splitk_merge");
        errdefer qsa_sm.deinit();
        var qsa_sm_gf = try Pipeline.init(device, &library, "qwen4_qsa_sdpa_splitk_merge_gate_fwht");
        errdefer qsa_sm_gf.deinit();
        var qsa_sm_gfi8 = try Pipeline.init(device, &library, "qwen4_qsa_sdpa_splitk_merge_gate_fwht_i8");
        errdefer qsa_sm_gfi8.deinit();
        var mtp_comb_p = try Pipeline.init(device, &library, "qwen4_mtp_combine");
        errdefer mtp_comb_p.deinit();
        var gather_last_p = try Pipeline.init(device, &library, "qwen4_gather_last_rows_f32");
        errdefer gather_last_p.deinit();
        var argmax_p = try Pipeline.init(device, &library, "qwen4_argmax_f32");
        errdefer argmax_p.deinit();
        var argmax_sv1 = try Pipeline.init(device, &library, "qwen4_argmax_splitv_stage1_f32");
        errdefer argmax_sv1.deinit();
        var argmax_sv2 = try Pipeline.init(device, &library, "qwen4_argmax_splitv_stage2_f32");
        errdefer argmax_sv2.deinit();
        var argmax_psv1 = try Pipeline.init(device, &library, "qwen4_argmax_prob_splitv_stage1_f32");
        errdefer argmax_psv1.deinit();
        var argmax_psv2 = try Pipeline.init(device, &library, "qwen4_argmax_prob_splitv_stage2_f32");
        errdefer argmax_psv2.deinit();
        var apply_pen_p = try Pipeline.init(device, &library, "qwen4_apply_penalties_verify_f32");
        errdefer apply_pen_p.deinit();
        var topk_s1_p = try Pipeline.init(device, &library, "qwen4_topk_splitv_stage1_f32");
        errdefer topk_s1_p.deinit();
        var topk_s2_p = try Pipeline.init(device, &library, "qwen4_topk_splitv_stage2_f32");
        errdefer topk_s2_p.deinit();
        var topk_st1_p = try Pipeline.init(device, &library, "qwen4_topk_splitv_stats_stage1_f32");
        errdefer topk_st1_p.deinit();
        const topk_st2_p = try Pipeline.init(device, &library, "qwen4_topk_splitv_stats_stage2_f32");

        return .{
            .library = library,
            .rotate_hint8_b256_f16 = rotate_h8_f16,
            .a8g64_to_hint8_pc = a8g64_to_hint8,
            .bf16_to_hint8_pc = bf16_to_hint8,
            .embed_tile_a8g64 = embed_tile,
            .embed_tile_a8g64_f16 = embed_tile_f16,
            .embed_tile_multimodal_a8g64 = embed_tile_mm,
            .embed_tile_multimodal_a8g64_f16 = embed_tile_mm_f16,
            .embed_tile_f32 = embed_tile_f32_p,
            .embed_tile_f32_f16 = embed_tile_f32_f16_p,
            .embed_tile_multimodal_f32 = embed_tile_mm_f32_p,
            .embed_tile_multimodal_f32_f16 = embed_tile_mm_f32_f16_p,
            .f16_to_f32 = f16_to_f32_p,
            .group_rmsnorm_bf16 = group_rms,
            .group_rmsnorm_bf16_f16in = group_rms_f16in,
            .group_rmsnorm_rotate_h8_bf16 = group_rms_rot,
            .group_rmsnorm_fwht_i8_pc_bf16 = group_rms_i8_pc,
            .group_rmsnorm_fwht_i8_pc_bf16_f16 = group_rms_i8_pc_f16,
            .hc_down_act_h8_mv = hc_down_mv,
            .hc_down_act_h8_smallm = hc_down_sm,
            .hc_up_mix_h8_mv = hc_up_mv,
            .hc_up_mix_h8_smallm = hc_up_sm,
            .hc_down_act = hc_down_act,
            .hc_down_act_fwht_i8_b256 = hc_down_act_i8,
            .hc_up_mix_w8a8_nax = hc_up_mix_nax,
            .hc_up_mix_w8a8_nax_f16norm = hc_up_mix_nax_f16,
            .hc_up_mix_w8a8_nax_narrow = hc_up_mix_nax_narrow,
            .matmul_i8_w8a8_nax_pc_narrow_hc_inject_16x32 = narrow_hc_inj_nax,
            .hc_mix_reduce = hc_mix,
            .hc_inject = hc_inj,
            .hc_inject_f16 = hc_inj_f16,
            .gemv_hint8_inline_stacked_m1 = stacked_m1,
            .gemv_hint8_inline_stacked_m2 = stacked_m2,
            .h8_mv_hc_inject_inline = mv_inj_inline,
            .h8_mv_hc_inject_gdn_norm_inline = mv_inj_gdn_norm,
            .h8_m2_hc_inject_inline = m2_inj_inline,
            .h8_mv_hc_inject = mv_inj,
            .h8_m2_hc_inject = m2_inj,
            .h8_smallm_hc_inject = sm_inj,
            .ple_gate = ple_g,
            .ple_dilated_conv1d_add = ple_c,
            .ple_dilated_conv1d_add_f16 = ple_c_f16,
            .ple_dilated_conv1d_add_m2_pingpong = ple_c_m2,
            .ple_dilated_conv1d_add_pingpong = ple_c_pp,
            .ple_conv_commit_replay = ple_c_rep,
            .gdn_conv1d_silu_m2_pingpong = gdn_c_m2,
            .gdn_conv1d_silu_prefill = gdn_c_prefill,
            .gdn_conv1d_state_update = gdn_c_st_upd,
            .gdn_conv_commit_replay = gdn_c_rep,
            .gdn_conv1d_silu_multi_pingpong = gdn_c_multi,
            .gdn_conv_step_m1_hd128 = gdn_cs_m1,
            .gdn_conv_step_m1_hd128_dvsplit = gdn_cs_m1_dv,
            .gdn_conv_step_m1_hd128_fwht = gdn_cs_m1_fwht,
            .gdn_conv_step_m2_pingpong_hd128 = gdn_cs_m2,
            .gdn_conv_step_multi_pingpong_hd128_m3 = gdn_cs_m3,
            .gdn_conv_step_multi_pingpong_hd128_m4 = gdn_cs_m4,
            .gdn_conv_step_multi_pingpong_hd128 = gdn_cs_multi,
            .gdn_conv_step_multi_pingpong_hd128_m9to16 = gdn_cs_m9to16,
            .gdn_commit_replay_hd128 = gdn_rep_hd128,
            .gdn_step_m2_pingpong_hd128 = gdn_s_m2_hd128,
            .gdn_step_m2_pingpong = gdn_s_m2,
            .gdn_step_multi_pingpong = gdn_s_multi,
            .gdn_commit_replay = gdn_rep,
            .gdn_rms_norm_gated_bf16 = gdn_norm,
            .gdn_norm_gate_rotate_h8 = gdn_norm_rot,
            .attn_sigmoid_gate = attn_sg,
            .attn_sigmoid_gate_rotate_h8 = attn_sgr,
            .attn_sigmoid_gate_fwht_i8_pc = attn_sgfi8_pc,
            .moe_router_proj_bf16 = moe_rp,
            .moe_router_proj_smallm_bf16 = moe_rp_sm,
            .shared_swiglu_smallm_h8_f32 = sh_swiglu_sm,
            .shared_swiglu_fwht_m1to4_h8_f32 = sh_swiglu_f14,
            .moe_router_proj_bf16_nax = moe_rp_nax,
            .moe_router_topk_select = moe_rt,
            .moe_router_topk_dedup_smallm = moe_rt_dedup,
            .moe_gate_up_silu_h8 = moe_gu,
            .moe_topk_gate_up_silu_h8 = moe_tgu,
            .moe_gate_up_silu_fwht_h8 = moe_gu_fwht,
            .moe_down_inject_h8 = moe_di,
            .moe_down_inject_inline_h8 = moe_di_inline,
            .moe_gate_up_silu_single_h8 = moe_gu_single,
            .moe_gate_up_silu_dedup_h8 = moe_gu_dedup,
            .moe_gate_up_silu_dedup_m2_h8 = moe_gu_dedup_m2,
            .moe_gate_up_silu_single_fwht_h8_f16 = moe_gu_single_fwht_f16,
            .moe_gate_up_silu_dedup_fwht_h8_f16 = moe_gu_dedup_fwht_f16,
            .moe_down_inject_dedup_h8 = moe_di_dedup,
            .moe_down_inject_dedup_m3to4_h8_f16 = moe_di_dedup_m34_f16,
            .moe_down_inject_dedup_h8_f16 = moe_di_dedup_f16,
            .moe_down_inject_dedup_m2_h8 = moe_di_dedup_m2,
            .moe_down_inject_dedup_m2_inline_h8 = moe_di_dedup_m2_inline,
            .moe_down_inject_dedup_m2_h8_f16 = moe_di_dedup_m2_f16,
            .moe_bucket_sort = moe_bs,
            .moe_gather_x_i8 = moe_gx,
            .moe_grouped_gate_up_silu_w8a8_nax = moe_grp_gu_nax,
            .moe_grouped_gate_up_silu_fwht_i8_w8a8_nax_pc = moe_grp_gu_fwht_nax_pc,
            .moe_grouped_down_w8a8_nax_pc = moe_grp_dn_nax_pc,
            .moe_grouped_gate_up_silu_h8 = moe_grp_gu,
            .moe_grouped_down_h8 = moe_grp_dn,
            .a8g64_to_hint4l_b256 = a8g64_to_hint4l,
            .bf16_to_hint4l_b256 = bf16_to_hint4l,
            .moe_gate_up_silu_h4l = moe_gu_h4l,
            .moe_topk_gate_up_silu_h4l = moe_topk_gu_h4l,
            .moe_down_inject_h4l = moe_dn_h4l,
            .moe_gate_up_silu_single_h4l = moe_gu_single_h4l,
            .moe_gate_up_silu_dedup_h4l = moe_gu_dedup_h4l,
            .moe_gate_up_silu_dedup_m2_h4l = moe_gu_dedup_m2_h4l,
            .moe_down_inject_dedup_h4l_f16 = moe_dn_dedup_h4l_f16,
            .moe_down_inject_dedup_m3to4_h4l_f16 = moe_dn_dedup_m34_h4l_f16,
            .moe_down_inject_dedup_m2_h4l_f16 = moe_dn_dedup_m2_h4l_f16,
            .moe_grouped_gate_up_silu_w4a8_nax = moe_grp_gu_w4a8_nax,
            .moe_grouped_down_w4a8_nax = moe_grp_dn_w4a8_nax,
            .moe_grouped_gate_up_silu_h4l = moe_grp_gu_h4l,
            .moe_grouped_down_h4l = moe_grp_dn_h4l,
            .moe_gather_reduce_hc_inject_f16 = moe_gr_inj,
            .moe_gather_reduce_hc_inject_f16_hyper = moe_gr_inj_f16,
            .qsa_prep_q_bf16 = qsa_pq,
            .qsa_prep_k_bf16 = qsa_pk,
            .qsa_indexer_prep = qsa_ip,
            .qsa_update_block_keys = qsa_ubk,
            .copy_f16_rows = copy_f16,
            .qsa_score_blocks = qsa_sb,
            .qsa_score_blocks_batched_hd128 = qsa_sb_batched,
            .qsa_score_blocks_nax = qsa_sb_nax,
            .qsa_select_topk = qsa_st,
            .qsa_select_topk_multi_stage1 = qsa_st_m1,
            .qsa_select_topk_multi_stage2 = qsa_st_m2,
            .qsa_kv_write_i8_g64 = qsa_kv_i8,
            .qsa_kv_write_i8_g64_mflash = qsa_kv_i8_mf,
            .qsa_kv_write_f32_mflash = qsa_kv_f32_mf,
            .qsa_prep_k_kv_write_i8_g64 = qsa_pk_kv_i8,
            .qsa_prep_k_kv_write_i8_g64_mflash = qsa_pk_kv_i8_mf,
            .qsa_build_block_union = qsa_union,
            .qsa_sdpa_prefill_gqa_nax_f32 = qsa_gqa_f32,
            .qsa_sdpa_prefill_gqa_nax_i8 = qsa_gqa_i8,
            .qsa_sdpa_prefill_gqa_nax_f32_mflash = qsa_gqa_f32_mf,
            .qsa_sdpa_prefill_gqa_nax_i8_mflash = qsa_gqa_i8_mf,
            .qsa_sdpa_prefill_gqa_nax_bq4_f32 = qsa_gqa_bq4_f32,
            .qsa_sdpa_prefill_gqa_nax_bq4_i8 = qsa_gqa_bq4_i8,
            .qsa_sdpa_prefill_gqa_nax_bq4_f32_mflash = qsa_gqa_bq4_f32_mf,
            .qsa_sdpa_prefill_gqa_nax_bq4_i8_mflash = qsa_gqa_bq4_i8_mf,
            .qsa_sdpa_dense_prefill_gqa_nax_f32 = qsa_dense_f32,
            .qsa_sdpa_dense_prefill_gqa_nax_i8 = qsa_dense_i8,
            .qsa_sdpa_dense_prefill_gqa_nax_f32_mflash = qsa_dense_f32_mf,
            .qsa_sdpa_dense_prefill_gqa_nax_i8_mflash = qsa_dense_i8_mf,
            .qsa_sdpa_splitk_f32 = qsa_sf32,
            .qsa_sdpa_dense_splitk_f32 = qsa_dsf32,
            .qsa_sdpa_splitk_i8 = qsa_si8,
            .qsa_sdpa_dense_splitk_i8 = qsa_dsi8,
            .qsa_sdpa_splitk_f32_mflash = qsa_sf32_mf,
            .qsa_sdpa_dense_splitk_f32_mflash = qsa_dsf32_mf,
            .qsa_sdpa_splitk_i8_mflash = qsa_si8_mf,
            .qsa_sdpa_dense_splitk_i8_mflash = qsa_dsi8_mf,
            .qsa_sdpa_splitk_gqa2_i8 = qsa_sg2i8,
            .qsa_sdpa_dense_splitk_gqa2_i8 = qsa_dsg2i8,
            .qsa_sdpa_splitk_gqa2_i8_mflash = qsa_sg2i8_mf,
            .qsa_sdpa_dense_splitk_gqa2_i8_mflash = qsa_dsg2i8_mf,
            .qsa_sdpa_splitk_gqa4_i8 = qsa_sg4i8,
            .qsa_sdpa_dense_splitk_gqa4_i8 = qsa_dsg4i8,
            .qsa_sdpa_splitk_gqa4_i8_mflash = qsa_sg4i8_mf,
            .qsa_sdpa_dense_splitk_gqa4_i8_mflash = qsa_dsg4i8_mf,
            .qsa_sdpa_splitk_gqa8_i8 = qsa_sg8i8,
            .qsa_sdpa_dense_splitk_gqa8_i8 = qsa_dsg8i8,
            .qsa_sdpa_splitk_merge = qsa_sm,
            .qsa_sdpa_splitk_merge_gate_fwht = qsa_sm_gf,
            .qsa_sdpa_splitk_merge_gate_fwht_i8 = qsa_sm_gfi8,
            .mtp_combine = mtp_comb_p,
            .gather_last_rows_f32 = gather_last_p,
            .argmax_f32 = argmax_p,
            .argmax_splitv_stage1_f32 = argmax_sv1,
            .argmax_splitv_stage2_f32 = argmax_sv2,
            .argmax_prob_splitv_stage1_f32 = argmax_psv1,
            .argmax_prob_splitv_stage2_f32 = argmax_psv2,
            .apply_penalties_verify_f32 = apply_pen_p,
            .topk_splitv_stage1_f32 = topk_s1_p,
            .topk_splitv_stage2_f32 = topk_s2_p,
            .topk_splitv_stats_stage1_f32 = topk_st1_p,
            .topk_splitv_stats_stage2_f32 = topk_st2_p,
            .has_nax = supports_nax and moe_grp_gu_nax != null and moe_grp_dn_nax_pc != null,
        };
    }

    pub fn hasF16HyperKernels(self: *const Qwen4KernelLib) bool {
        return self.hc_up_mix_w8a8_nax_f16norm != null;
    }

    pub fn deinit(self: *Qwen4KernelLib) void {
        self.topk_splitv_stats_stage2_f32.deinit();
        self.topk_splitv_stats_stage1_f32.deinit();
        self.topk_splitv_stage2_f32.deinit();
        self.topk_splitv_stage1_f32.deinit();
        self.apply_penalties_verify_f32.deinit();
        self.argmax_prob_splitv_stage2_f32.deinit();
        self.argmax_prob_splitv_stage1_f32.deinit();
        self.argmax_splitv_stage2_f32.deinit();
        self.argmax_splitv_stage1_f32.deinit();
        self.argmax_f32.deinit();
        self.gather_last_rows_f32.deinit();
        self.mtp_combine.deinit();
        self.qsa_sdpa_splitk_merge_gate_fwht_i8.deinit();
        self.qsa_sdpa_splitk_merge_gate_fwht.deinit();
        self.qsa_sdpa_splitk_merge.deinit();
        self.qsa_sdpa_dense_splitk_gqa8_i8.deinit();
        self.qsa_sdpa_splitk_gqa8_i8.deinit();
        self.qsa_sdpa_dense_splitk_gqa4_i8_mflash.deinit();
        self.qsa_sdpa_splitk_gqa4_i8_mflash.deinit();
        self.qsa_sdpa_dense_splitk_gqa4_i8.deinit();
        self.qsa_sdpa_splitk_gqa4_i8.deinit();
        self.qsa_sdpa_dense_splitk_gqa2_i8_mflash.deinit();
        self.qsa_sdpa_splitk_gqa2_i8_mflash.deinit();
        self.qsa_sdpa_dense_splitk_gqa2_i8.deinit();
        self.qsa_sdpa_splitk_gqa2_i8.deinit();
        self.qsa_sdpa_dense_splitk_i8_mflash.deinit();
        self.qsa_sdpa_splitk_i8_mflash.deinit();
        self.qsa_sdpa_dense_splitk_f32_mflash.deinit();
        self.qsa_sdpa_splitk_f32_mflash.deinit();
        self.qsa_sdpa_dense_splitk_i8.deinit();
        self.qsa_sdpa_splitk_i8.deinit();
        self.qsa_sdpa_dense_splitk_f32.deinit();
        self.qsa_sdpa_splitk_f32.deinit();
        if (self.qsa_sdpa_dense_prefill_gqa_nax_i8_mflash) |*p| p.deinit();
        if (self.qsa_sdpa_dense_prefill_gqa_nax_f32_mflash) |*p| p.deinit();
        if (self.qsa_sdpa_dense_prefill_gqa_nax_i8) |*p| p.deinit();
        if (self.qsa_sdpa_dense_prefill_gqa_nax_f32) |*p| p.deinit();
        if (self.qsa_sdpa_prefill_gqa_nax_bq4_i8_mflash) |*p| p.deinit();
        if (self.qsa_sdpa_prefill_gqa_nax_bq4_f32_mflash) |*p| p.deinit();
        if (self.qsa_sdpa_prefill_gqa_nax_bq4_i8) |*p| p.deinit();
        if (self.qsa_sdpa_prefill_gqa_nax_bq4_f32) |*p| p.deinit();
        if (self.qsa_sdpa_prefill_gqa_nax_i8_mflash) |*p| p.deinit();
        if (self.qsa_sdpa_prefill_gqa_nax_f32_mflash) |*p| p.deinit();
        if (self.qsa_sdpa_prefill_gqa_nax_i8) |*p| p.deinit();
        if (self.qsa_sdpa_prefill_gqa_nax_f32) |*p| p.deinit();
        self.qsa_build_block_union.deinit();
        self.qsa_prep_k_kv_write_i8_g64_mflash.deinit();
        self.qsa_prep_k_kv_write_i8_g64.deinit();
        self.qsa_kv_write_f32_mflash.deinit();
        self.qsa_kv_write_i8_g64_mflash.deinit();
        self.qsa_kv_write_i8_g64.deinit();
        self.qsa_select_topk_multi_stage2.deinit();
        self.qsa_select_topk_multi_stage1.deinit();
        self.qsa_select_topk.deinit();
        if (self.qsa_score_blocks_nax) |*p| p.deinit();
        self.qsa_score_blocks_batched_hd128.deinit();
        self.qsa_score_blocks.deinit();
        self.copy_f16_rows.deinit();
        self.qsa_update_block_keys.deinit();
        self.qsa_indexer_prep.deinit();
        self.qsa_prep_k_bf16.deinit();
        self.qsa_prep_q_bf16.deinit();
        self.moe_gather_reduce_hc_inject_f16_hyper.deinit();
        self.moe_gather_reduce_hc_inject_f16.deinit();
        self.moe_grouped_down_h4l.deinit();
        self.moe_grouped_gate_up_silu_h4l.deinit();
        if (self.moe_grouped_down_w4a8_nax) |*p| p.deinit();
        if (self.moe_grouped_gate_up_silu_w4a8_nax) |*p| p.deinit();
        self.moe_down_inject_dedup_m2_h4l_f16.deinit();
        self.moe_down_inject_dedup_m3to4_h4l_f16.deinit();
        self.moe_down_inject_dedup_h4l_f16.deinit();
        self.moe_gate_up_silu_dedup_m2_h4l.deinit();
        self.moe_gate_up_silu_dedup_h4l.deinit();
        self.moe_gate_up_silu_single_h4l.deinit();
        self.moe_down_inject_h4l.deinit();
        self.moe_topk_gate_up_silu_h4l.deinit();
        self.moe_gate_up_silu_h4l.deinit();
        self.bf16_to_hint4l_b256.deinit();
        self.a8g64_to_hint4l_b256.deinit();
        self.moe_grouped_down_h8.deinit();
        self.moe_grouped_gate_up_silu_h8.deinit();
        if (self.moe_grouped_down_w8a8_nax_pc) |*p| p.deinit();
        if (self.moe_grouped_gate_up_silu_fwht_i8_w8a8_nax_pc) |*p| p.deinit();
        if (self.moe_grouped_gate_up_silu_w8a8_nax) |*p| p.deinit();
        self.moe_gather_x_i8.deinit();
        self.moe_bucket_sort.deinit();
        self.moe_down_inject_dedup_m2_h8_f16.deinit();
        self.moe_down_inject_dedup_m2_inline_h8.deinit();
        self.moe_down_inject_dedup_m2_h8.deinit();
        self.moe_down_inject_dedup_h8_f16.deinit();
        self.moe_down_inject_dedup_m3to4_h8_f16.deinit();
        self.moe_down_inject_dedup_h8.deinit();
        self.moe_gate_up_silu_dedup_fwht_h8_f16.deinit();
        self.moe_gate_up_silu_single_fwht_h8_f16.deinit();
        self.moe_gate_up_silu_dedup_m2_h8.deinit();
        self.moe_gate_up_silu_dedup_h8.deinit();
        self.moe_gate_up_silu_single_h8.deinit();
        self.moe_down_inject_inline_h8.deinit();
        self.moe_down_inject_h8.deinit();
        self.moe_gate_up_silu_fwht_h8.deinit();
        self.moe_topk_gate_up_silu_h8.deinit();
        self.moe_gate_up_silu_h8.deinit();
        self.moe_router_topk_dedup_smallm.deinit();
        self.moe_router_topk_select.deinit();
        if (self.moe_router_proj_bf16_nax) |*p| p.deinit();
        self.shared_swiglu_fwht_m1to4_h8_f32.deinit();
        self.shared_swiglu_smallm_h8_f32.deinit();
        self.moe_router_proj_smallm_bf16.deinit();
        self.moe_router_proj_bf16.deinit();
        self.attn_sigmoid_gate_fwht_i8_pc.deinit();
        self.attn_sigmoid_gate_rotate_h8.deinit();
        self.attn_sigmoid_gate.deinit();
        self.gdn_norm_gate_rotate_h8.deinit();
        self.gdn_rms_norm_gated_bf16.deinit();
        self.gdn_commit_replay.deinit();
        self.gdn_step_multi_pingpong.deinit();
        self.gdn_step_m2_pingpong.deinit();
        self.gdn_step_m2_pingpong_hd128.deinit();
        self.gdn_commit_replay_hd128.deinit();
        self.gdn_conv_step_multi_pingpong_hd128_m9to16.deinit();
        self.gdn_conv_step_multi_pingpong_hd128.deinit();
        self.gdn_conv_step_multi_pingpong_hd128_m4.deinit();
        self.gdn_conv_step_multi_pingpong_hd128_m3.deinit();
        self.gdn_conv_step_m2_pingpong_hd128.deinit();
        self.gdn_conv_step_m1_hd128_fwht.deinit();
        self.gdn_conv_step_m1_hd128_dvsplit.deinit();
        self.gdn_conv_step_m1_hd128.deinit();
        self.gdn_conv1d_silu_multi_pingpong.deinit();
        self.gdn_conv_commit_replay.deinit();
        self.gdn_conv1d_state_update.deinit();
        self.gdn_conv1d_silu_prefill.deinit();
        self.gdn_conv1d_silu_m2_pingpong.deinit();
        self.ple_conv_commit_replay.deinit();
        self.ple_dilated_conv1d_add_pingpong.deinit();
        self.ple_dilated_conv1d_add_m2_pingpong.deinit();
        self.ple_dilated_conv1d_add_f16.deinit();
        self.ple_dilated_conv1d_add.deinit();
        self.ple_gate.deinit();
        self.h8_smallm_hc_inject.deinit();
        self.h8_m2_hc_inject.deinit();
        self.h8_mv_hc_inject.deinit();
        self.h8_m2_hc_inject_inline.deinit();
        self.h8_mv_hc_inject_gdn_norm_inline.deinit();
        self.h8_mv_hc_inject_inline.deinit();
        self.gemv_hint8_inline_stacked_m2.deinit();
        self.gemv_hint8_inline_stacked_m1.deinit();
        self.hc_inject_f16.deinit();
        self.hc_inject.deinit();
        self.hc_mix_reduce.deinit();
        if (self.matmul_i8_w8a8_nax_pc_narrow_hc_inject_16x32) |*p| p.deinit();
        if (self.hc_up_mix_w8a8_nax_narrow) |*p| p.deinit();
        if (self.hc_up_mix_w8a8_nax_f16norm) |*p| p.deinit();
        if (self.hc_up_mix_w8a8_nax) |*p| p.deinit();
        self.hc_down_act_fwht_i8_b256.deinit();
        self.hc_down_act.deinit();
        self.hc_up_mix_h8_smallm.deinit();
        self.hc_up_mix_h8_mv.deinit();
        self.hc_down_act_h8_smallm.deinit();
        self.hc_down_act_h8_mv.deinit();
        self.group_rmsnorm_fwht_i8_pc_bf16_f16.deinit();
        self.group_rmsnorm_fwht_i8_pc_bf16.deinit();
        self.group_rmsnorm_rotate_h8_bf16.deinit();
        self.group_rmsnorm_bf16_f16in.deinit();
        self.group_rmsnorm_bf16.deinit();
        self.f16_to_f32.deinit();
        self.embed_tile_multimodal_f32_f16.deinit();
        self.embed_tile_multimodal_f32.deinit();
        self.embed_tile_f32_f16.deinit();
        self.embed_tile_f32.deinit();
        self.embed_tile_multimodal_a8g64_f16.deinit();
        self.embed_tile_multimodal_a8g64.deinit();
        self.embed_tile_a8g64_f16.deinit();
        self.embed_tile_a8g64.deinit();
        self.bf16_to_hint8_pc.deinit();
        self.a8g64_to_hint8_pc.deinit();
        self.rotate_hint8_b256_f16.deinit();
        self.library.deinit();
    }

    pub fn encodeRotateHint8B256F16(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        out_rot_f16: BufferSlice,
        m: usize,
        k: usize,
        seed: u32,
    ) MetalError!void {
        const num_blocks = k / config_mod.HINT8_BLOCK_SIZE;
        const params = RotateF16Params{
            .m = @intCast(m),
            .k = @intCast(k),
            .num_blocks = @intCast(num_blocks),
            .seed = seed,
        };
        try enc.dispatchThreadgroups(
            &self.rotate_hint8_b256_f16,
            .{ @intCast(num_blocks), @intCast(m), 1 },
            .{ 32, 1, 1 },
            &.{ x.binding(0), out_rot_f16.binding(1) },
            &.{BytesBinding.fromValue(RotateF16Params, &params, 2)},
        );
    }

    pub fn encodeConvertA8G64ToHint8(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        src_w: BufferSlice,
        src_s: BufferSlice,
        src_b: BufferSlice,
        dst_w: BufferSlice,
        dst_s: BufferSlice,
        num_experts: usize,
        rows_per_expert: usize,
        cols: usize,
    ) MetalError!void {
        const total_rows = num_experts * rows_per_expert;
        const num_blocks = cols / config_mod.HINT8_BLOCK_SIZE;
        const params = ConvertHint8Params{
            .num_experts = @intCast(num_experts),
            .rows_per_expert = @intCast(rows_per_expert),
            .cols = @intCast(cols),
            .num_blocks = @intCast(num_blocks),
            .groups = @intCast(cols / config_mod.AFFINE_GROUP_SIZE),
            .seed = config_mod.HINT8_SEED,
        };
        const tg_sgs: u64 = @min(@as(u64, @intCast(num_blocks)), 8);
        try enc.dispatchThreadgroups(
            &self.a8g64_to_hint8_pc,
            .{ @intCast(total_rows), 1, 1 },
            .{ tg_sgs * 32, 1, 1 },
            &.{ src_w.binding(0), src_s.binding(1), src_b.binding(2), dst_w.binding(3), dst_s.binding(4) },
            &.{BytesBinding.fromValue(ConvertHint8Params, &params, 5)},
        );
    }

    pub fn encodeConvertBf16ToHint8(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        src_bf16: BufferSlice,
        dst_w: BufferSlice,
        dst_s: BufferSlice,
        num_experts: usize,
        rows_per_expert: usize,
        cols: usize,
    ) MetalError!void {
        const total_rows = num_experts * rows_per_expert;
        const num_blocks = cols / config_mod.HINT8_BLOCK_SIZE;
        const params = ConvertHint8Params{
            .num_experts = @intCast(num_experts),
            .rows_per_expert = @intCast(rows_per_expert),
            .cols = @intCast(cols),
            .num_blocks = @intCast(num_blocks),
            .groups = @intCast(cols / config_mod.AFFINE_GROUP_SIZE),
            .seed = config_mod.HINT8_SEED,
        };
        const tg_sgs: u64 = @min(@as(u64, @intCast(num_blocks)), 8);
        try enc.dispatchThreadgroups(
            &self.bf16_to_hint8_pc,
            .{ @intCast(total_rows), 1, 1 },
            .{ tg_sgs * 32, 1, 1 },
            &.{ src_bf16.binding(0), dst_w.binding(1), dst_s.binding(2) },
            &.{BytesBinding.fromValue(ConvertHint8Params, &params, 3)},
        );
    }

    pub fn encodeA8G64ToHint4lB256(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        src_w: BufferSlice,
        src_s: BufferSlice,
        src_b: BufferSlice,
        dst_w: BufferSlice,
        dst_s: BufferSlice,
        num_experts: usize,
        rows_per_expert: usize,
        cols: usize,
    ) MetalError!void {
        const total_rows = num_experts * rows_per_expert;
        const num_blocks = cols / config_mod.HINT8_BLOCK_SIZE;
        const params = ConvertHint8Params{
            .num_experts = @intCast(num_experts),
            .rows_per_expert = @intCast(rows_per_expert),
            .cols = @intCast(cols),
            .num_blocks = @intCast(num_blocks),
            .groups = @intCast(cols / config_mod.AFFINE_GROUP_SIZE),
            .seed = config_mod.HINT8_SEED,
        };
        try enc.dispatchThreadgroups(
            &self.a8g64_to_hint4l_b256,
            .{ @intCast(num_blocks), @intCast((total_rows + 3) / 4), 1 },
            .{ 128, 1, 1 },
            &.{ src_w.binding(0), src_s.binding(1), src_b.binding(2), dst_w.binding(3), dst_s.binding(4) },
            &.{BytesBinding.fromValue(ConvertHint8Params, &params, 5)},
        );
    }

    pub fn encodeBf16ToHint4lB256(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        src_bf16: BufferSlice,
        dst_w: BufferSlice,
        dst_s: BufferSlice,
        num_experts: usize,
        rows_per_expert: usize,
        cols: usize,
    ) MetalError!void {
        const total_rows = num_experts * rows_per_expert;
        const num_blocks = cols / config_mod.HINT8_BLOCK_SIZE;
        const params = ConvertHint8Params{
            .num_experts = @intCast(num_experts),
            .rows_per_expert = @intCast(rows_per_expert),
            .cols = @intCast(cols),
            .num_blocks = @intCast(num_blocks),
            .groups = @intCast(cols / config_mod.AFFINE_GROUP_SIZE),
            .seed = config_mod.HINT8_SEED,
        };
        try enc.dispatchThreadgroups(
            &self.bf16_to_hint4l_b256,
            .{ @intCast(num_blocks), @intCast((total_rows + 3) / 4), 1 },
            .{ 128, 1, 1 },
            &.{ src_bf16.binding(0), dst_w.binding(1), dst_s.binding(2) },
            &.{BytesBinding.fromValue(ConvertHint8Params, &params, 3)},
        );
    }

    pub fn encodeEmbedTile(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        tokens: BufferSlice,
        w: BufferSlice,
        scales: BufferSlice,
        biases: BufferSlice,
        out: BufferSlice,
        seq_len: usize,
        d: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = EmbedTileParams{
            .seq_len = @intCast(seq_len),
            .d = @intCast(d),
            .groups = @intCast(d / config_mod.AFFINE_GROUP_SIZE),
            .hc_count = @intCast(hc_count),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(d)), 256);
        try enc.dispatchThreads(
            &self.embed_tile_a8g64,
            .{ @intCast(d), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ tokens.binding(0), w.binding(1), scales.binding(2), biases.binding(3), out.binding(4) },
            &.{BytesBinding.fromValue(EmbedTileParams, &params, 5)},
        );
    }

    pub fn encodeEmbedTileF16(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        tokens: BufferSlice,
        w: BufferSlice,
        scales: BufferSlice,
        biases: BufferSlice,
        out_f16: BufferSlice,
        seq_len: usize,
        d: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = EmbedTileParams{
            .seq_len = @intCast(seq_len),
            .d = @intCast(d),
            .groups = @intCast(d / config_mod.AFFINE_GROUP_SIZE),
            .hc_count = @intCast(hc_count),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(d)), 256);
        try enc.dispatchThreads(
            &self.embed_tile_a8g64_f16,
            .{ @intCast(d), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ tokens.binding(0), w.binding(1), scales.binding(2), biases.binding(3), out_f16.binding(4) },
            &.{BytesBinding.fromValue(EmbedTileParams, &params, 5)},
        );
    }

    pub fn encodeEmbedTileMultimodalF16(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        tokens: BufferSlice,
        img_slots: BufferSlice,
        img_embeds: BufferSlice,
        w: BufferSlice,
        scales: BufferSlice,
        biases: BufferSlice,
        out_f16: BufferSlice,
        seq_len: usize,
        d: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = EmbedTileParams{
            .seq_len = @intCast(seq_len),
            .d = @intCast(d),
            .groups = @intCast(d / config_mod.AFFINE_GROUP_SIZE),
            .hc_count = @intCast(hc_count),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(d)), 256);
        try enc.dispatchThreads(
            &self.embed_tile_multimodal_a8g64_f16,
            .{ @intCast(d), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{
                tokens.binding(0),
                img_slots.binding(1),
                img_embeds.binding(2),
                w.binding(3),
                scales.binding(4),
                biases.binding(5),
                out_f16.binding(6),
            },
            &.{BytesBinding.fromValue(EmbedTileParams, &params, 7)},
        );
    }

    pub fn encodeF16ToF32(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        src_f16: BufferSlice,
        dst_f32: BufferSlice,
        count: usize,
    ) MetalError!void {
        if (count == 0) return;
        const cnt: u32 = @intCast(count);
        const grid_x: u64 = @intCast((count + 3) / 4);
        const tg_x: u64 = @min(grid_x, 256);
        try enc.dispatchThreads(
            &self.f16_to_f32,
            .{ grid_x, 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ src_f16.binding(0), dst_f32.binding(1) },
            &.{BytesBinding.fromValue(u32, &cnt, 2)},
        );
    }

    pub fn encodeEmbedTileMultimodal(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        tokens: BufferSlice,
        img_slots: BufferSlice,
        img_embeds: BufferSlice,
        w: BufferSlice,
        scales: BufferSlice,
        biases: BufferSlice,
        out: BufferSlice,
        seq_len: usize,
        d: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = EmbedTileParams{
            .seq_len = @intCast(seq_len),
            .d = @intCast(d),
            .groups = @intCast(d / config_mod.AFFINE_GROUP_SIZE),
            .hc_count = @intCast(hc_count),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(d)), 256);
        try enc.dispatchThreads(
            &self.embed_tile_multimodal_a8g64,
            .{ @intCast(d), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{
                tokens.binding(0),
                img_slots.binding(1),
                img_embeds.binding(2),
                w.binding(3),
                scales.binding(4),
                biases.binding(5),
                out.binding(6),
            },
            &.{BytesBinding.fromValue(EmbedTileParams, &params, 7)},
        );
    }

    pub fn encodeEmbedTileF32(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        src_f32: BufferSlice,
        out: BufferSlice,
        seq_len: usize,
        d: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = EmbedTileParams{
            .seq_len = @intCast(seq_len),
            .d = @intCast(d),
            .groups = @intCast(d / config_mod.AFFINE_GROUP_SIZE),
            .hc_count = @intCast(hc_count),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(d)), 256);
        try enc.dispatchThreads(
            &self.embed_tile_f32,
            .{ @intCast(d), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ src_f32.binding(0), out.binding(1) },
            &.{BytesBinding.fromValue(EmbedTileParams, &params, 2)},
        );
    }

    pub fn encodeEmbedTileF32F16(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        src_f32: BufferSlice,
        out_f16: BufferSlice,
        seq_len: usize,
        d: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = EmbedTileParams{
            .seq_len = @intCast(seq_len),
            .d = @intCast(d),
            .groups = @intCast(d / config_mod.AFFINE_GROUP_SIZE),
            .hc_count = @intCast(hc_count),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(d)), 256);
        try enc.dispatchThreads(
            &self.embed_tile_f32_f16,
            .{ @intCast(d), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ src_f32.binding(0), out_f16.binding(1) },
            &.{BytesBinding.fromValue(EmbedTileParams, &params, 2)},
        );
    }

    pub fn encodeEmbedTileMultimodalF32(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        src_f32: BufferSlice,
        img_slots: BufferSlice,
        img_embeds: BufferSlice,
        out: BufferSlice,
        seq_len: usize,
        d: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = EmbedTileParams{
            .seq_len = @intCast(seq_len),
            .d = @intCast(d),
            .groups = @intCast(d / config_mod.AFFINE_GROUP_SIZE),
            .hc_count = @intCast(hc_count),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(d)), 256);
        try enc.dispatchThreads(
            &self.embed_tile_multimodal_f32,
            .{ @intCast(d), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ src_f32.binding(0), img_slots.binding(1), img_embeds.binding(2), out.binding(3) },
            &.{BytesBinding.fromValue(EmbedTileParams, &params, 4)},
        );
    }

    pub fn encodeEmbedTileMultimodalF32F16(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        src_f32: BufferSlice,
        img_slots: BufferSlice,
        img_embeds: BufferSlice,
        out_f16: BufferSlice,
        seq_len: usize,
        d: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = EmbedTileParams{
            .seq_len = @intCast(seq_len),
            .d = @intCast(d),
            .groups = @intCast(d / config_mod.AFFINE_GROUP_SIZE),
            .hc_count = @intCast(hc_count),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(d)), 256);
        try enc.dispatchThreads(
            &self.embed_tile_multimodal_f32_f16,
            .{ @intCast(d), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ src_f32.binding(0), img_slots.binding(1), img_embeds.binding(2), out_f16.binding(3) },
            &.{BytesBinding.fromValue(EmbedTileParams, &params, 4)},
        );
    }

    pub fn encodeGroupRmsNormBf16(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        weight: BufferSlice,
        out: BufferSlice,
        seq_len: usize,
        groups: usize,
        group_size: usize,
        eps: f32,
    ) MetalError!void {
        const params = GroupRmsNormParams{
            .seq_len = @intCast(seq_len),
            .groups = @intCast(groups),
            .group_size = @intCast(group_size),
            .eps = eps,
        };
        const tg_x: u64 = @min(@as(u64, 256), @max(@as(u64, 32), @as(u64, @intCast(group_size / 4))));
        try enc.dispatchThreadgroups(
            &self.group_rmsnorm_bf16,
            .{ @intCast(groups), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ x.binding(0), weight.binding(1), out.binding(2) },
            &.{BytesBinding.fromValue(GroupRmsNormParams, &params, 3)},
        );
    }

    pub fn encodeGroupRmsNormBf16F16In(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x_f16: BufferSlice,
        weight: BufferSlice,
        out: BufferSlice,
        seq_len: usize,
        groups: usize,
        group_size: usize,
        eps: f32,
    ) MetalError!void {
        const params = GroupRmsNormParams{
            .seq_len = @intCast(seq_len),
            .groups = @intCast(groups),
            .group_size = @intCast(group_size),
            .eps = eps,
        };
        const tg_x: u64 = @min(@as(u64, 256), @max(@as(u64, 32), @as(u64, @intCast(group_size / 4))));
        try enc.dispatchThreadgroups(
            &self.group_rmsnorm_bf16_f16in,
            .{ @intCast(groups), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ x_f16.binding(0), weight.binding(1), out.binding(2) },
            &.{BytesBinding.fromValue(GroupRmsNormParams, &params, 3)},
        );
    }

    pub fn encodeGroupRmsNormRotateH8Bf16(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        weight: BufferSlice,
        out_normed: BufferSlice,
        out_rot: BufferSlice,
        seq_len: usize,
        groups: usize,
        group_size: usize,
        eps: f32,
    ) MetalError!void {
        const params = GroupRmsNormParams{
            .seq_len = @intCast(seq_len),
            .groups = @intCast(groups),
            .group_size = @intCast(group_size),
            .eps = eps,
        };
        const blocks = group_size / config_mod.HINT8_BLOCK_SIZE;
        const sgs: u64 = @min(@as(u64, 8), @max(@as(u64, 1), @as(u64, @intCast(blocks))));
        try enc.dispatchThreadgroups(
            &self.group_rmsnorm_rotate_h8_bf16,
            .{ @intCast(groups), @intCast(seq_len), 1 },
            .{ sgs * 32, 1, 1 },
            &.{ x.binding(0), weight.binding(1), out_normed.binding(2), out_rot.binding(3) },
            &.{BytesBinding.fromValue(GroupRmsNormParams, &params, 4)},
        );
    }

    pub fn encodeGroupRmsNormFwhtI8Bf16(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        weight: BufferSlice,
        out_normed: BufferSlice,
        out_i8: BufferSlice,
        out_scales: BufferSlice,
        seq_len: usize,
        groups: usize,
        group_size: usize,
        eps: f32,
    ) MetalError!void {
        const params = GroupRmsNormParams{
            .seq_len = @intCast(seq_len),
            .groups = @intCast(groups),
            .group_size = @intCast(group_size),
            .eps = eps,
        };
        try enc.dispatchThreadgroups(
            &self.group_rmsnorm_fwht_i8_pc_bf16,
            .{ @intCast(seq_len), 1, 1 },
            .{ 256, 1, 1 },
            &.{ x.binding(0), weight.binding(1), out_normed.binding(2), out_i8.binding(3), out_scales.binding(4) },
            &.{BytesBinding.fromValue(GroupRmsNormParams, &params, 5)},
        );
    }

    pub fn encodeGroupRmsNormFwhtI8Bf16F16(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x_f16: BufferSlice,
        weight: BufferSlice,
        out_normed_f16: BufferSlice,
        out_i8: BufferSlice,
        out_scales: BufferSlice,
        seq_len: usize,
        groups: usize,
        group_size: usize,
        eps: f32,
    ) MetalError!void {
        const params = GroupRmsNormParams{
            .seq_len = @intCast(seq_len),
            .groups = @intCast(groups),
            .group_size = @intCast(group_size),
            .eps = eps,
        };
        try enc.dispatchThreadgroups(
            &self.group_rmsnorm_fwht_i8_pc_bf16_f16,
            .{ @intCast(seq_len), 1, 1 },
            .{ 256, 1, 1 },
            &.{ x_f16.binding(0), weight.binding(1), out_normed_f16.binding(2), out_i8.binding(3), out_scales.binding(4) },
            &.{BytesBinding.fromValue(GroupRmsNormParams, &params, 5)},
        );
    }

    pub fn encodeHcDownActH8Mv(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        normed_rot: BufferSlice,
        w: BufferSlice,
        scales: BufferSlice,
        low_out: BufferSlice,
        inject_out: BufferSlice,
        down_rows: usize,
        scale_stride: usize,
        hc_dim: usize,
        lowrank: usize,
        hc_count: usize,
        use_combine: bool,
    ) MetalError!void {
        const params = HcDownMvParams{
            .down_rows = @intCast(down_rows),
            .hc_dim = @intCast(hc_dim),
            .num_blocks = @intCast(hc_dim / config_mod.HINT8_BLOCK_SIZE),
            .lowrank = @intCast(lowrank),
            .hc_count = @intCast(hc_count),
            .use_combine = if (use_combine) 1 else 0,
            .m = 1,
            .scale_stride = @intCast(scale_stride),
        };
        try enc.dispatchThreadgroups(
            &self.hc_down_act_h8_mv,
            .{ @intCast((down_rows + 1) / 2), 1, 1 },
            .{ 128, 1, 1 },
            &.{ normed_rot.binding(0), w.binding(1), scales.binding(2), low_out.binding(3), inject_out.binding(4) },
            &.{BytesBinding.fromValue(HcDownMvParams, &params, 5)},
        );
    }

    pub fn encodeHcDownActH8SmallM(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        normed_rot: BufferSlice,
        w: BufferSlice,
        scales: BufferSlice,
        low_out: BufferSlice,
        inject_out: BufferSlice,
        m: usize,
        down_rows: usize,
        scale_stride: usize,
        hc_dim: usize,
        lowrank: usize,
        hc_count: usize,
        use_combine: bool,
    ) MetalError!void {
        const params = HcDownMvParams{
            .down_rows = @intCast(down_rows),
            .hc_dim = @intCast(hc_dim),
            .num_blocks = @intCast(hc_dim / config_mod.HINT8_BLOCK_SIZE),
            .lowrank = @intCast(lowrank),
            .hc_count = @intCast(hc_count),
            .use_combine = if (use_combine) 1 else 0,
            .m = @intCast(m),
            .scale_stride = @intCast(scale_stride),
        };
        try enc.dispatchThreadgroups(
            &self.hc_down_act_h8_smallm,
            .{ @intCast((down_rows + 1) / 2), 1, 1 },
            .{ 128, 1, 1 },
            &.{ normed_rot.binding(0), w.binding(1), scales.binding(2), low_out.binding(3), inject_out.binding(4) },
            &.{BytesBinding.fromValue(HcDownMvParams, &params, 5)},
        );
    }

    pub fn encodeHcUpMixH8Mv(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        hc_low: BufferSlice,
        w_up: BufferSlice,
        s_up: BufferSlice,
        normed: BufferSlice,
        mixed_out: BufferSlice,
        d: usize,
        lowrank: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = HcUpMixMvParams{
            .d = @intCast(d),
            .lowrank = @intCast(lowrank),
            .num_blocks = @intCast(lowrank / config_mod.HINT8_BLOCK_SIZE),
            .hc_count = @intCast(hc_count),
            .m = 1,
        };
        try enc.dispatchThreadgroups(
            &self.hc_up_mix_h8_mv,
            .{ @intCast((d + 15) / 16), 1, 1 },
            .{ 128, 1, 1 },
            &.{ hc_low.binding(0), w_up.binding(1), s_up.binding(2), normed.binding(3), mixed_out.binding(4) },
            &.{BytesBinding.fromValue(HcUpMixMvParams, &params, 5)},
        );
    }

    pub fn encodeHcUpMixH8SmallM(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        hc_low: BufferSlice,
        w_up: BufferSlice,
        s_up: BufferSlice,
        normed: BufferSlice,
        mixed_out: BufferSlice,
        m: usize,
        d: usize,
        lowrank: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = HcUpMixMvParams{
            .d = @intCast(d),
            .lowrank = @intCast(lowrank),
            .num_blocks = @intCast(lowrank / config_mod.HINT8_BLOCK_SIZE),
            .hc_count = @intCast(hc_count),
            .m = @intCast(m),
        };
        try enc.dispatchThreadgroups(
            &self.hc_up_mix_h8_smallm,
            .{ @intCast((d + 15) / 16), 1, 1 },
            .{ 128, 1, 1 },
            &.{ hc_low.binding(0), w_up.binding(1), s_up.binding(2), normed.binding(3), mixed_out.binding(4) },
            &.{BytesBinding.fromValue(HcUpMixMvParams, &params, 5)},
        );
    }

    pub fn encodeHcDownAct(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        down_in: BufferSlice,
        low_out: BufferSlice,
        inject_out: BufferSlice,
        seq_len: usize,
        lowrank: usize,
        hc_count: usize,
        use_combine: bool,
        down_stride: usize,
    ) MetalError!void {
        const down_dim = lowrank + (if (use_combine) hc_count else 0);
        const params = HcDownActParams{
            .seq_len = @intCast(seq_len),
            .lowrank = @intCast(lowrank),
            .hc_count = @intCast(hc_count),
            .use_combine = if (use_combine) 1 else 0,
            .down_stride = @intCast(down_stride),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(down_dim)), 256);
        try enc.dispatchThreads(
            &self.hc_down_act,
            .{ @intCast(down_dim), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ down_in.binding(0), low_out.binding(1), inject_out.binding(2) },
            &.{BytesBinding.fromValue(HcDownActParams, &params, 3)},
        );
    }

    pub fn encodeHcDownActFwhtI8B256(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        down_in: BufferSlice,
        out_i8: BufferSlice,
        out_scales: BufferSlice,
        inject_out: BufferSlice,
        seq_len: usize,
        hc_count: usize,
        use_combine: bool,
        down_stride: usize,
    ) MetalError!void {
        const params = HcDownActParams{
            .seq_len = @intCast(seq_len),
            .lowrank = 256,
            .hc_count = @intCast(hc_count),
            .use_combine = if (use_combine) 1 else 0,
            .down_stride = @intCast(down_stride),
            ._pad = config_mod.HINT8_SEED,
        };
        try enc.dispatchThreadgroups(
            &self.hc_down_act_fwht_i8_b256,
            .{ @intCast(seq_len), 1, 1 },
            .{ 32, 1, 1 },
            &.{ down_in.binding(0), out_i8.binding(1), out_scales.binding(2), inject_out.binding(3) },
            &.{BytesBinding.fromValue(HcDownActParams, &params, 4)},
        );
    }

    pub fn encodeHcUpMixW8A8Nax(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x_i8: BufferSlice,
        x_scales: BufferSlice,
        w_up: BufferSlice,
        s_up: BufferSlice,
        normed: BufferSlice,
        mixed: BufferSlice,
        seq_len: usize,
        d: usize,
        hc_count: usize,
    ) MetalError!void {
        const pipe = &(self.hc_up_mix_w8a8_nax orelse return error.FunctionNotFound);
        const params = HcMixParams{
            .seq_len = @intCast(seq_len),
            .d = @intCast(d),
            .hc_count = @intCast(hc_count),
        };
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast((d + 127) / 128), @intCast((seq_len + 63) / 64), 1 },
            .{ 128, 1, 1 },
            &.{
                x_i8.binding(0),
                x_scales.binding(1),
                w_up.binding(2),
                s_up.binding(3),
                normed.binding(4),
                mixed.binding(5),
            },
            &.{BytesBinding.fromValue(HcMixParams, &params, 6)},
        );
    }

    pub fn encodeHcUpMixW8A8NaxF16Norm(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x_i8: BufferSlice,
        x_scales: BufferSlice,
        w_up: BufferSlice,
        s_up: BufferSlice,
        normed_f16: BufferSlice,
        mixed: BufferSlice,
        seq_len: usize,
        d: usize,
        hc_count: usize,
    ) MetalError!void {
        const pipe = &(self.hc_up_mix_w8a8_nax_f16norm orelse return error.FunctionNotFound);
        const params = HcMixParams{
            .seq_len = @intCast(seq_len),
            .d = @intCast(d),
            .hc_count = @intCast(hc_count),
        };
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast((d + 127) / 128), @intCast((seq_len + 63) / 64), 1 },
            .{ 128, 1, 1 },
            &.{
                x_i8.binding(0),
                x_scales.binding(1),
                w_up.binding(2),
                s_up.binding(3),
                normed_f16.binding(4),
                mixed.binding(5),
            },
            &.{BytesBinding.fromValue(HcMixParams, &params, 6)},
        );
    }

    pub fn encodeHcUpMixW8A8NaxNarrow(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x_i8: BufferSlice,
        x_scales: BufferSlice,
        w_up: BufferSlice,
        s_up: BufferSlice,
        normed: BufferSlice,
        mixed: BufferSlice,
        seq_len: usize,
        d: usize,
        hc_count: usize,
    ) MetalError!void {
        const pipe = &(self.hc_up_mix_w8a8_nax_narrow orelse return error.FunctionNotFound);
        const params = HcMixParams{
            .seq_len = @intCast(seq_len),
            .d = @intCast(d),
            .hc_count = @intCast(hc_count),
        };
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast((d + 31) / 32), @intCast((seq_len + 15) / 16), 1 },
            .{ 128, 1, 1 },
            &.{
                x_i8.binding(0),
                x_scales.binding(1),
                w_up.binding(2),
                s_up.binding(3),
                normed.binding(4),
                mixed.binding(5),
            },
            &.{BytesBinding.fromValue(HcMixParams, &params, 6)},
        );
    }

    pub fn encodeMatmulI8W8A8NaxNarrowHcInject(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x_i8: BufferSlice,
        x_scales: BufferSlice,
        w_i8: BufferSlice,
        w_scales: BufferSlice,
        hc_inject: BufferSlice,
        hyper: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
        hc_count: usize,
    ) MetalError!void {
        const pipe = &(self.matmul_i8_w8a8_nax_pc_narrow_hc_inject_16x32 orelse return error.FunctionNotFound);
        const params = NarrowHcInjectParams{
            .m = @intCast(m),
            .n = @intCast(n),
            .k = @intCast(k),
            .hc_count = @intCast(hc_count),
        };
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast((n + 31) / 32), @intCast((m + 15) / 16), 1 },
            .{ 256, 1, 1 },
            &.{
                x_i8.binding(0),
                x_scales.binding(1),
                w_i8.binding(2),
                w_scales.binding(3),
                hc_inject.binding(4),
                hyper.binding(5),
            },
            &.{BytesBinding.fromValue(NarrowHcInjectParams, &params, 6)},
        );
    }

    pub fn encodeHcMixReduce(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        normed: BufferSlice,
        up_out: BufferSlice,
        mixed: BufferSlice,
        seq_len: usize,
        d: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = HcMixParams{
            .seq_len = @intCast(seq_len),
            .d = @intCast(d),
            .hc_count = @intCast(hc_count),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(d)), 256);
        try enc.dispatchThreads(
            &self.hc_mix_reduce,
            .{ @intCast(d), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ normed.binding(0), up_out.binding(1), mixed.binding(2) },
            &.{BytesBinding.fromValue(HcMixParams, &params, 3)},
        );
    }

    pub fn encodeHcInject(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        hyper: BufferSlice,
        sub: BufferSlice,
        inject: BufferSlice,
        seq_len: usize,
        d: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = HcMixParams{
            .seq_len = @intCast(seq_len),
            .d = @intCast(d),
            .hc_count = @intCast(hc_count),
        };
        const gx: u64 = @intCast((d + 3) / 4);
        const tg_x: u64 = @min(gx, 256);
        try enc.dispatchThreads(
            &self.hc_inject,
            .{ gx, @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ hyper.binding(0), sub.binding(1), inject.binding(2) },
            &.{BytesBinding.fromValue(HcMixParams, &params, 3)},
        );
    }

    pub fn encodeHcInjectF16(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        hyper_f16: BufferSlice,
        sub: BufferSlice,
        inject: BufferSlice,
        seq_len: usize,
        d: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = HcMixParams{
            .seq_len = @intCast(seq_len),
            .d = @intCast(d),
            .hc_count = @intCast(hc_count),
        };
        const gx: u64 = @intCast((d + 3) / 4);
        const tg_x: u64 = @min(gx, 256);
        try enc.dispatchThreads(
            &self.hc_inject_f16,
            .{ gx, @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ hyper_f16.binding(0), sub.binding(1), inject.binding(2) },
            &.{BytesBinding.fromValue(HcMixParams, &params, 3)},
        );
    }

    pub fn encodeH8MvHcInject(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x_rot: BufferSlice,
        w: BufferSlice,
        scales: BufferSlice,
        hc_inject: BufferSlice,
        hyper: BufferSlice,
        n: usize,
        k: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = MvHcInjectParams{
            .n = @intCast(n),
            .k = @intCast(k),
            .num_blocks = @intCast(k / config_mod.HINT8_BLOCK_SIZE),
            .hc_count = @intCast(hc_count),
            .m = 1,
        };
        try enc.dispatchThreadgroups(
            &self.h8_mv_hc_inject,
            .{ @intCast((n + 7) / 8), 1, 1 },
            .{ 128, 1, 1 },
            &.{ x_rot.binding(0), w.binding(1), scales.binding(2), hc_inject.binding(3), hyper.binding(4) },
            &.{BytesBinding.fromValue(MvHcInjectParams, &params, 5)},
        );
    }

    pub fn encodeH8SmallMHcInject(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x_rot: BufferSlice,
        w: BufferSlice,
        scales: BufferSlice,
        hc_inject: BufferSlice,
        hyper: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = MvHcInjectParams{
            .n = @intCast(n),
            .k = @intCast(k),
            .num_blocks = @intCast(k / config_mod.HINT8_BLOCK_SIZE),
            .hc_count = @intCast(hc_count),
            .m = @intCast(m),
        };
        if (m == 2) {
            try enc.dispatchThreadgroups(
                &self.h8_m2_hc_inject,
                .{ @intCast((n + 7) / 8), 1, 1 },
                .{ 128, 1, 1 },
                &.{ x_rot.binding(0), w.binding(1), scales.binding(2), hc_inject.binding(3), hyper.binding(4) },
                &.{BytesBinding.fromValue(MvHcInjectParams, &params, 5)},
            );
        } else {
            try enc.dispatchThreadgroups(
                &self.h8_smallm_hc_inject,
                .{ @intCast((n + 3) / 4), 1, 1 },
                .{ 128, 1, 1 },
                &.{ x_rot.binding(0), w.binding(1), scales.binding(2), hc_inject.binding(3), hyper.binding(4) },
                &.{BytesBinding.fromValue(MvHcInjectParams, &params, 5)},
            );
        }
    }

    pub fn encodeGemvHint8InlineStacked(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x_unrot: BufferSlice,
        w_stacked: BufferSlice,
        s_stacked: BufferSlice,
        outs: []const BufferSlice,
        slice_rows: []const usize,
        scale_offsets: []const usize,
        m: usize,
        k: usize,
    ) MetalError!void {
        var sr: [4]u32 = .{ 0, 0, 0, 0 };
        var so: [4]u32 = .{ 0, 0, 0, 0 };
        var total_n: usize = 0;
        for (slice_rows, 0..) |r, i| {
            sr[i] = @intCast(r);
            so[i] = @intCast(scale_offsets[i]);
            total_n += r;
        }
        const out0 = outs[0];
        const out1 = if (outs.len > 1) outs[1] else out0;
        const out2 = if (outs.len > 2) outs[2] else out0;
        const out3 = if (outs.len > 3) outs[3] else out0;
        const params = InlineStackedHint8Params{
            .m = @intCast(m),
            .k = @intCast(k),
            .num_blocks = @intCast(k / config_mod.HINT8_BLOCK_SIZE),
            .num_slices = @intCast(outs.len),
            .slice_rows = sr,
            .scale_offsets = so,
        };
        const pipe = if (m == 1) &self.gemv_hint8_inline_stacked_m1 else &self.gemv_hint8_inline_stacked_m2;
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast((total_n + 7) / 8), 1, 1 },
            .{ 128, 1, 1 },
            &.{
                x_unrot.binding(0),
                w_stacked.binding(1),
                s_stacked.binding(2),
                out0.binding(3),
                out1.binding(4),
                out2.binding(5),
                out3.binding(6),
            },
            &.{BytesBinding.fromValue(InlineStackedHint8Params, &params, 7)},
        );
    }

    pub fn encodeH8MvHcInjectInline(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x_unrot: BufferSlice,
        w: BufferSlice,
        scales: BufferSlice,
        hc_inject: BufferSlice,
        hyper: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = MvHcInjectParams{
            .n = @intCast(n),
            .k = @intCast(k),
            .num_blocks = @intCast(k / config_mod.HINT8_BLOCK_SIZE),
            .hc_count = @intCast(hc_count),
            .m = @intCast(m),
        };
        const pipe = if (m == 1) &self.h8_mv_hc_inject_inline else &self.h8_m2_hc_inject_inline;
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast((n + 7) / 8), 1, 1 },
            .{ 128, 1, 1 },
            &.{ x_unrot.binding(0), w.binding(1), scales.binding(2), hc_inject.binding(3), hyper.binding(4) },
            &.{BytesBinding.fromValue(MvHcInjectParams, &params, 5)},
        );
    }

    pub fn encodeH8MvHcInjectGdnNormInline(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        gdn_raw: BufferSlice,
        z_in: BufferSlice,
        norm_w: BufferSlice,
        w: BufferSlice,
        scales: BufferSlice,
        hc_inject: BufferSlice,
        hyper: BufferSlice,
        n: usize,
        k: usize,
        hc_count: usize,
        gate_mode: u32,
        norm_eps: f32,
    ) MetalError!void {
        const params = MvHcInjectGdnNormParams{
            .n = @intCast(n),
            .k = @intCast(k),
            .num_blocks = @intCast(k / config_mod.HINT8_BLOCK_SIZE),
            .hc_count = @intCast(hc_count),
            .gate_mode = gate_mode,
            .norm_eps = norm_eps,
        };
        try enc.dispatchThreadgroups(
            &self.h8_mv_hc_inject_gdn_norm_inline,
            .{ @intCast((n + 7) / 8), 1, 1 },
            .{ 128, 1, 1 },
            &.{
                gdn_raw.binding(0),
                z_in.binding(1),
                norm_w.binding(2),
                w.binding(3),
                scales.binding(4),
                hc_inject.binding(5),
                hyper.binding(6),
            },
            &.{BytesBinding.fromValue(MvHcInjectGdnNormParams, &params, 7)},
        );
    }

    pub fn encodePleGate(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        key_norm: BufferSlice,
        query_norm: BufferSlice,
        value: BufferSlice,
        gated_out: BufferSlice,
        seq_len: usize,
        d: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = HcMixParams{
            .seq_len = @intCast(seq_len),
            .d = @intCast(d),
            .hc_count = @intCast(hc_count),
        };
        const tg_x: u64 = @min(@as(u64, 256), @max(@as(u64, 32), @as(u64, @intCast(d))));
        try enc.dispatchThreadgroups(
            &self.ple_gate,
            .{ @intCast(hc_count), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ key_norm.binding(0), query_norm.binding(1), value.binding(2), gated_out.binding(3) },
            &.{BytesBinding.fromValue(HcMixParams, &params, 4)},
        );
    }

    pub fn encodePleDilatedConv1dAdd(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        hyper: BufferSlice,
        gated: BufferSlice,
        conv_in: BufferSlice,
        conv_w: BufferSlice,
        conv_state: BufferSlice,
        seq_len: usize,
        hc_dim: usize,
        k_size: usize,
        dilation: usize,
    ) MetalError!void {
        const params = PleConvParams{
            .seq_len = @intCast(seq_len),
            .hc_dim = @intCast(hc_dim),
            .k_size = @intCast(k_size),
            .dilation = @intCast(dilation),
            .state_len = @intCast((k_size - 1) * dilation),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(hc_dim)), 256);
        try enc.dispatchThreads(
            &self.ple_dilated_conv1d_add,
            .{ @intCast(hc_dim), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ hyper.binding(0), gated.binding(1), conv_in.binding(2), conv_w.binding(3), conv_state.binding(4) },
            &.{BytesBinding.fromValue(PleConvParams, &params, 5)},
        );
    }

    pub fn encodePleDilatedConv1dAddF16(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        hyper_f16: BufferSlice,
        gated: BufferSlice,
        conv_in: BufferSlice,
        conv_w: BufferSlice,
        conv_state: BufferSlice,
        seq_len: usize,
        hc_dim: usize,
        k_size: usize,
        dilation: usize,
    ) MetalError!void {
        const params = PleConvParams{
            .seq_len = @intCast(seq_len),
            .hc_dim = @intCast(hc_dim),
            .k_size = @intCast(k_size),
            .dilation = @intCast(dilation),
            .state_len = @intCast((k_size - 1) * dilation),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(hc_dim)), 256);
        try enc.dispatchThreads(
            &self.ple_dilated_conv1d_add_f16,
            .{ @intCast(hc_dim), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ hyper_f16.binding(0), gated.binding(1), conv_in.binding(2), conv_w.binding(3), conv_state.binding(4) },
            &.{BytesBinding.fromValue(PleConvParams, &params, 5)},
        );
    }

    pub fn encodePleDilatedConv1dAddM2PingPong(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        hyper: BufferSlice,
        gated: BufferSlice,
        conv_in: BufferSlice,
        conv_w: BufferSlice,
        conv_state_cur: BufferSlice,
        conv_state_alt: BufferSlice,
        hc_dim: usize,
        k_size: usize,
        dilation: usize,
    ) MetalError!void {
        const params = PleConvParams{
            .seq_len = 2,
            .hc_dim = @intCast(hc_dim),
            .k_size = @intCast(k_size),
            .dilation = @intCast(dilation),
            .state_len = @intCast((k_size - 1) * dilation),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(hc_dim)), 256);
        try enc.dispatchThreads(
            &self.ple_dilated_conv1d_add_m2_pingpong,
            .{ @intCast(hc_dim), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{
                hyper.binding(0),
                gated.binding(1),
                conv_in.binding(2),
                conv_w.binding(3),
                conv_state_cur.binding(4),
                conv_state_alt.binding(5),
            },
            &.{BytesBinding.fromValue(PleConvParams, &params, 6)},
        );
    }

    pub fn encodePleDilatedConv1dAddPingPong(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        hyper: BufferSlice,
        gated: BufferSlice,
        conv_in: BufferSlice,
        conv_w: BufferSlice,
        conv_state_base: BufferSlice,
        conv_state_alt: BufferSlice,
        cap_conv_in: BufferSlice,
        seq_len: usize,
        hc_dim: usize,
        k_size: usize,
        dilation: usize,
    ) MetalError!void {
        const params = PleConvParams{
            .seq_len = @intCast(seq_len),
            .hc_dim = @intCast(hc_dim),
            .k_size = @intCast(k_size),
            .dilation = @intCast(dilation),
            .state_len = @intCast((k_size - 1) * dilation),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(hc_dim)), 256);
        try enc.dispatchThreads(
            &self.ple_dilated_conv1d_add_pingpong,
            .{ @intCast(hc_dim), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{
                hyper.binding(0),
                gated.binding(1),
                conv_in.binding(2),
                conv_w.binding(3),
                conv_state_base.binding(4),
                conv_state_alt.binding(5),
                cap_conv_in.binding(6),
            },
            &.{BytesBinding.fromValue(PleConvParams, &params, 7)},
        );
    }

    pub fn encodePleConvCommitReplay(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        cap_conv_in: BufferSlice,
        conv_state_base: BufferSlice,
        conv_state_alt: BufferSlice,
        acc_count: usize,
        hc_dim: usize,
        k_size: usize,
        dilation: usize,
    ) MetalError!void {
        const params = PleConvParams{
            .seq_len = @intCast(acc_count),
            .hc_dim = @intCast(hc_dim),
            .k_size = @intCast(k_size),
            .dilation = @intCast(dilation),
            .state_len = @intCast((k_size - 1) * dilation),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(hc_dim)), 256);
        try enc.dispatchThreads(
            &self.ple_conv_commit_replay,
            .{ @intCast(hc_dim), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ cap_conv_in.binding(0), conv_state_base.binding(1), conv_state_alt.binding(2) },
            &.{BytesBinding.fromValue(PleConvParams, &params, 3)},
        );
    }

    pub fn encodeGdnConv1dSiluM2PingPong(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        qkv_in: BufferSlice,
        conv_w: BufferSlice,
        conv_state_cur: BufferSlice,
        conv_state_alt: BufferSlice,
        qkv_out: BufferSlice,
        conv_dim: usize,
        kernel_size: usize,
    ) MetalError!void {
        const params = GdnM2ConvParams{
            .conv_dim = @intCast(conv_dim),
            .kernel_size = @intCast(kernel_size),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(conv_dim)), 256);
        try enc.dispatchThreads(
            &self.gdn_conv1d_silu_m2_pingpong,
            .{ @intCast(conv_dim), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{
                qkv_in.binding(0),
                conv_w.binding(1),
                conv_state_cur.binding(2),
                conv_state_alt.binding(3),
                qkv_out.binding(4),
            },
            &.{BytesBinding.fromValue(GdnM2ConvParams, &params, 5)},
        );
    }

    pub fn encodeGdnConv1dSiluPrefill(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        qkv_in: BufferSlice,
        conv_w: BufferSlice,
        conv_state: BufferSlice,
        qkv_out: BufferSlice,
        seq_len: usize,
        conv_dim: usize,
        kernel_size: usize,
    ) MetalError!void {
        const params = GdnPrefillConvParams{
            .conv_dim = @intCast(conv_dim),
            .seq_len = @intCast(seq_len),
            .kernel_size = @intCast(kernel_size),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(conv_dim)), 128);
        const t_tiles: u64 = @intCast((seq_len + 15) / 16);
        try enc.dispatchThreads(
            &self.gdn_conv1d_silu_prefill,
            .{ @intCast(conv_dim), t_tiles, 1 },
            .{ tg_x, 1, 1 },
            &.{ qkv_in.binding(0), conv_w.binding(1), conv_state.binding(2), qkv_out.binding(3) },
            &.{BytesBinding.fromValue(GdnPrefillConvParams, &params, 4)},
        );
        enc.memoryBarrier();
        const upd_tg: u64 = @min(@as(u64, @intCast(conv_dim)), 256);
        try enc.dispatchThreads(
            &self.gdn_conv1d_state_update,
            .{ @intCast(conv_dim), 1, 1 },
            .{ upd_tg, 1, 1 },
            &.{ qkv_in.binding(0), conv_state.binding(1) },
            &.{BytesBinding.fromValue(GdnPrefillConvParams, &params, 2)},
        );
    }

    pub fn encodeGdnStepM2PingPong(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        qkv_conv: BufferSlice,
        z_in: BufferSlice,
        a_in: BufferSlice,
        b_in: BufferSlice,
        a_log: BufferSlice,
        dt_bias: BufferSlice,
        norm_w: BufferSlice,
        state_cur: BufferSlice,
        state_alt: BufferSlice,
        out: BufferSlice,
        num_k_heads: usize,
        num_v_heads: usize,
        key_head_dim: usize,
        val_head_dim: usize,
        rms_norm_eps: f32,
        gate_mode: u32,
    ) MetalError!void {
        const params = GdnM2StepParams{
            .num_k_heads = @intCast(num_k_heads),
            .num_v_heads = @intCast(num_v_heads),
            .key_head_dim = @intCast(key_head_dim),
            .val_head_dim = @intCast(val_head_dim),
            .eps = 1e-6,
            .norm_eps = rms_norm_eps,
            .q_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(key_head_dim))),
            .gate_mode = gate_mode,
        };
        const use_hd128 = (key_head_dim == 128 and val_head_dim == 128);
        const pipe = if (use_hd128) &self.gdn_step_m2_pingpong_hd128 else &self.gdn_step_m2_pingpong;
        const tg_x: u64 = if (use_hd128) 128 else @min(@as(u64, 128), @max(@as(u64, 32), @as(u64, @intCast(val_head_dim))));
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(num_v_heads), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{
                qkv_conv.binding(0),
                z_in.binding(1),
                a_in.binding(2),
                b_in.binding(3),
                a_log.binding(4),
                dt_bias.binding(5),
                norm_w.binding(6),
                state_cur.binding(7),
                state_alt.binding(8),
                out.binding(9),
            },
            &.{BytesBinding.fromValue(GdnM2StepParams, &params, 10)},
        );
    }

    pub fn encodeGdnConvStepM1Hd128(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        qkv_in: BufferSlice,
        conv_w: BufferSlice,
        conv_state_in: BufferSlice,
        conv_state_out: BufferSlice,
        z_in: BufferSlice,
        a_in: BufferSlice,
        b_in: BufferSlice,
        a_log: BufferSlice,
        dt_bias: BufferSlice,
        norm_w: BufferSlice,
        state: BufferSlice,
        out: BufferSlice,
        num_k_heads: usize,
        num_v_heads: usize,
        rms_norm_eps: f32,
        gate_mode: u32,
    ) MetalError!void {
        const params = GdnM2StepParams{
            .num_k_heads = @intCast(num_k_heads),
            .num_v_heads = @intCast(num_v_heads),
            .key_head_dim = 128,
            .val_head_dim = 128,
            .eps = 1e-6,
            .norm_eps = rms_norm_eps,
            .q_scale = 1.0 / @sqrt(@as(f32, 128.0)),
            .gate_mode = gate_mode,
        };
        try enc.dispatchThreadgroups(
            &self.gdn_conv_step_m1_hd128,
            .{ @intCast(num_v_heads), 1, 1 },
            .{ 512, 1, 1 },
            &.{
                qkv_in.binding(0),
                conv_w.binding(1),
                conv_state_in.binding(2),
                conv_state_out.binding(3),
                z_in.binding(4),
                a_in.binding(5),
                b_in.binding(6),
                a_log.binding(7),
                dt_bias.binding(8),
                norm_w.binding(9),
                state.binding(10),
                out.binding(11),
            },
            &.{BytesBinding.fromValue(GdnM2StepParams, &params, 12)},
        );
    }

    pub fn encodeGdnConvStepM1Hd128DvSplit(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        qkv_in: BufferSlice,
        conv_w: BufferSlice,
        conv_state_in: BufferSlice,
        conv_state_out: BufferSlice,
        a_in: BufferSlice,
        b_in: BufferSlice,
        a_log: BufferSlice,
        dt_bias: BufferSlice,
        state: BufferSlice,
        raw_out: BufferSlice,
        rep_sk: BufferSlice,
        rep_delta: BufferSlice,
        rep_decay: BufferSlice,
        replay_acc: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        rms_norm_eps: f32,
        gate_mode: u32,
    ) MetalError!void {
        const params = GdnMultiStepParams{
            .seq_len = @intCast(replay_acc),
            .num_k_heads = @intCast(num_k_heads),
            .num_v_heads = @intCast(num_v_heads),
            .key_head_dim = 128,
            .val_head_dim = 128,
            .eps = 1e-6,
            .norm_eps = rms_norm_eps,
            .q_scale = 1.0 / @sqrt(@as(f32, 128.0)),
            .gate_mode = gate_mode,
            .conv_kernel_size = 4,
        };
        try enc.dispatchThreadgroups(
            &self.gdn_conv_step_m1_hd128_dvsplit,
            .{ @intCast(num_v_heads * 4), 1, 1 },
            .{ 128, 1, 1 },
            &.{
                qkv_in.binding(0),
                conv_w.binding(1),
                conv_state_in.binding(2),
                conv_state_out.binding(3),
                a_in.binding(4),
                b_in.binding(5),
                a_log.binding(6),
                dt_bias.binding(7),
                state.binding(8),
                raw_out.binding(9),
                rep_sk.binding(10),
                rep_delta.binding(11),
                rep_decay.binding(12),
            },
            &.{BytesBinding.fromValue(GdnMultiStepParams, &params, 13)},
        );
    }

    pub fn encodeGdnConvStepM2PingPongHd128(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        qkv_in: BufferSlice,
        conv_w: BufferSlice,
        conv_state_in: BufferSlice,
        conv_state_out0: BufferSlice,
        conv_state_out1: BufferSlice,
        z_in: BufferSlice,
        a_in: BufferSlice,
        b_in: BufferSlice,
        a_log: BufferSlice,
        dt_bias: BufferSlice,
        norm_w: BufferSlice,
        state_cur: BufferSlice,
        state_alt: BufferSlice,
        out: BufferSlice,
        num_k_heads: usize,
        num_v_heads: usize,
        rms_norm_eps: f32,
        gate_mode: u32,
    ) MetalError!void {
        const params = GdnM2StepParams{
            .num_k_heads = @intCast(num_k_heads),
            .num_v_heads = @intCast(num_v_heads),
            .key_head_dim = 128,
            .val_head_dim = 128,
            .eps = 1e-6,
            .norm_eps = rms_norm_eps,
            .q_scale = 1.0 / @sqrt(@as(f32, 128.0)),
            .gate_mode = gate_mode,
        };
        try enc.dispatchThreadgroups(
            &self.gdn_conv_step_m2_pingpong_hd128,
            .{ @intCast(num_v_heads), 1, 1 },
            .{ 128, 1, 1 },
            &.{
                qkv_in.binding(0),
                conv_w.binding(1),
                conv_state_in.binding(2),
                conv_state_out0.binding(3),
                conv_state_out1.binding(4),
                z_in.binding(5),
                a_in.binding(6),
                b_in.binding(7),
                a_log.binding(8),
                dt_bias.binding(9),
                norm_w.binding(10),
                state_cur.binding(11),
                state_alt.binding(12),
                out.binding(13),
            },
            &.{BytesBinding.fromValue(GdnM2StepParams, &params, 14)},
        );
    }

    pub fn encodeGdnConvCommitReplay(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        cap_qkv_in: BufferSlice,
        conv_base: BufferSlice,
        conv_alt: BufferSlice,
        acc_count: usize,
        conv_dim: usize,
        kernel_size: usize,
    ) MetalError!void {
        const params = GdnPrefillConvParams{
            .conv_dim = @intCast(conv_dim),
            .seq_len = @intCast(acc_count),
            .kernel_size = @intCast(kernel_size),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(conv_dim)), 256);
        try enc.dispatchThreads(
            &self.gdn_conv_commit_replay,
            .{ @intCast(conv_dim), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ cap_qkv_in.binding(0), conv_base.binding(1), conv_alt.binding(2) },
            &.{BytesBinding.fromValue(GdnPrefillConvParams, &params, 3)},
        );
    }

    pub fn encodeGdnConv1dSiluMultiPingPong(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        qkv_in: BufferSlice,
        conv_w: BufferSlice,
        conv_base: BufferSlice,
        conv_alt: BufferSlice,
        qkv_out: BufferSlice,
        cap_qkv_in: BufferSlice,
        seq_len: usize,
        conv_dim: usize,
        kernel_size: usize,
    ) MetalError!void {
        const params = GdnPrefillConvParams{
            .conv_dim = @intCast(conv_dim),
            .seq_len = @intCast(seq_len),
            .kernel_size = @intCast(kernel_size),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(conv_dim)), 256);
        try enc.dispatchThreads(
            &self.gdn_conv1d_silu_multi_pingpong,
            .{ @intCast(conv_dim), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{
                qkv_in.binding(0),
                conv_w.binding(1),
                conv_base.binding(2),
                conv_alt.binding(3),
                qkv_out.binding(4),
                cap_qkv_in.binding(5),
            },
            &.{BytesBinding.fromValue(GdnPrefillConvParams, &params, 6)},
        );
    }

    pub fn encodeGdnConvStepMultiPingPongHd128(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        qkv_in: BufferSlice,
        conv_w: BufferSlice,
        conv_base: BufferSlice,
        conv_alt: BufferSlice,
        z_in: BufferSlice,
        a_in: BufferSlice,
        b_in: BufferSlice,
        a_log: BufferSlice,
        dt_bias: BufferSlice,
        norm_w: BufferSlice,
        state_base: BufferSlice,
        state_alt: BufferSlice,
        out: BufferSlice,
        cap_qkv_in: BufferSlice,
        cap_sk: BufferSlice,
        cap_delta: BufferSlice,
        cap_decay: BufferSlice,
        seq_len: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        rms_norm_eps: f32,
        gate_mode: u32,
    ) MetalError!void {
        return self.encodeGdnConvStepMultiPingPongHd128WithReplay(
            enc,
            qkv_in,
            conv_w,
            conv_base,
            conv_alt,
            z_in,
            a_in,
            b_in,
            a_log,
            dt_bias,
            norm_w,
            state_base,
            state_alt,
            out,
            cap_qkv_in,
            cap_sk,
            cap_delta,
            cap_decay,
            cap_sk,
            cap_delta,
            cap_decay,
            0,
            seq_len,
            num_k_heads,
            num_v_heads,
            rms_norm_eps,
            gate_mode,
        );
    }

    pub fn encodeGdnConvStepMultiPingPongHd128WithReplay(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        qkv_in: BufferSlice,
        conv_w: BufferSlice,
        conv_base: BufferSlice,
        conv_alt: BufferSlice,
        z_in: BufferSlice,
        a_in: BufferSlice,
        b_in: BufferSlice,
        a_log: BufferSlice,
        dt_bias: BufferSlice,
        norm_w: BufferSlice,
        state_base: BufferSlice,
        state_alt: BufferSlice,
        out: BufferSlice,
        cap_qkv_in: BufferSlice,
        cap_sk: BufferSlice,
        cap_delta: BufferSlice,
        cap_decay: BufferSlice,
        rep_sk: BufferSlice,
        rep_delta: BufferSlice,
        rep_decay: BufferSlice,
        replay_acc: usize,
        seq_len: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        rms_norm_eps: f32,
        gate_mode: u32,
    ) MetalError!void {
        const params = GdnMultiStepParams{
            .seq_len = @intCast(seq_len),
            .num_k_heads = @intCast(num_k_heads),
            .num_v_heads = @intCast(num_v_heads),
            .key_head_dim = 128,
            .val_head_dim = 128,
            .eps = 1e-6,
            .norm_eps = rms_norm_eps,
            .q_scale = 1.0 / @sqrt(@as(f32, 128.0)),
            .gate_mode = gate_mode,
            .conv_kernel_size = 4,
            ._pad0 = @intCast(replay_acc),
        };
        const pipe = if (seq_len >= 9)
            &self.gdn_conv_step_multi_pingpong_hd128_m9to16
        else switch (seq_len) {
            3 => &self.gdn_conv_step_multi_pingpong_hd128_m3,
            4 => &self.gdn_conv_step_multi_pingpong_hd128_m4,
            else => &self.gdn_conv_step_multi_pingpong_hd128,
        };
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(num_v_heads), 1, 1 },
            .{ 512, 1, 1 },
            &.{
                qkv_in.binding(0),
                conv_w.binding(1),
                conv_base.binding(2),
                conv_alt.binding(3),
                z_in.binding(4),
                a_in.binding(5),
                b_in.binding(6),
                a_log.binding(7),
                dt_bias.binding(8),
                norm_w.binding(9),
                state_base.binding(10),
                state_alt.binding(11),
                out.binding(12),
                cap_qkv_in.binding(13),
                cap_sk.binding(14),
                cap_delta.binding(15),
                cap_decay.binding(16),
                rep_sk.binding(17),
                rep_delta.binding(18),
                rep_decay.binding(19),
            },
            &.{BytesBinding.fromValue(GdnMultiStepParams, &params, 20)},
        );
    }

    pub fn encodeGdnConvStepM1Hd128Fwht(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        qkv_in: BufferSlice,
        conv_w: BufferSlice,
        conv_state_in: BufferSlice,
        conv_state_out: BufferSlice,
        z_in: BufferSlice,
        a_in: BufferSlice,
        b_in: BufferSlice,
        a_log: BufferSlice,
        dt_bias: BufferSlice,
        norm_w: BufferSlice,
        state: BufferSlice,
        x_rot_out: BufferSlice,
        num_k_heads: usize,
        num_v_heads: usize,
        rms_norm_eps: f32,
        gate_mode: u32,
    ) MetalError!void {
        const params = GdnMultiStepParams{
            .seq_len = 1,
            .num_k_heads = @intCast(num_k_heads),
            .num_v_heads = @intCast(num_v_heads),
            .key_head_dim = 128,
            .val_head_dim = 128,
            .eps = 1e-6,
            .norm_eps = rms_norm_eps,
            .q_scale = 1.0 / @sqrt(@as(f32, 128.0)),
            .gate_mode = gate_mode,
            .conv_kernel_size = 4,
            ._pad0 = config_mod.HINT8_SEED,
        };
        try enc.dispatchThreadgroups(
            &self.gdn_conv_step_m1_hd128_fwht,
            .{ @intCast(num_v_heads / 2), 1, 1 },
            .{ 512, 1, 1 },
            &.{
                qkv_in.binding(0),
                conv_w.binding(1),
                conv_state_in.binding(2),
                conv_state_out.binding(3),
                z_in.binding(4),
                a_in.binding(5),
                b_in.binding(6),
                a_log.binding(7),
                dt_bias.binding(8),
                norm_w.binding(9),
                state.binding(10),
                x_rot_out.binding(11),
            },
            &.{BytesBinding.fromValue(GdnMultiStepParams, &params, 12)},
        );
    }

    pub fn encodeGdnStepMultiPingPong(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        qkv_conv: BufferSlice,
        z_in: BufferSlice,
        a_in: BufferSlice,
        b_in: BufferSlice,
        a_log: BufferSlice,
        dt_bias: BufferSlice,
        norm_w: BufferSlice,
        state_base: BufferSlice,
        state_alt: BufferSlice,
        out: BufferSlice,
        cap_sk: BufferSlice,
        cap_delta: BufferSlice,
        cap_decay: BufferSlice,
        seq_len: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        key_head_dim: usize,
        val_head_dim: usize,
        rms_norm_eps: f32,
        gate_mode: u32,
    ) MetalError!void {
        const params = GdnMultiStepParams{
            .seq_len = @intCast(seq_len),
            .num_k_heads = @intCast(num_k_heads),
            .num_v_heads = @intCast(num_v_heads),
            .key_head_dim = @intCast(key_head_dim),
            .val_head_dim = @intCast(val_head_dim),
            .eps = 1e-6,
            .norm_eps = rms_norm_eps,
            .q_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(key_head_dim))),
            .gate_mode = gate_mode,
            .conv_kernel_size = 4,
        };
        const tg_x: u64 = @min(@as(u64, 128), @max(@as(u64, 32), @as(u64, @intCast(val_head_dim))));
        try enc.dispatchThreadgroups(
            &self.gdn_step_multi_pingpong,
            .{ @intCast(num_v_heads), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{
                qkv_conv.binding(0),
                z_in.binding(1),
                a_in.binding(2),
                b_in.binding(3),
                a_log.binding(4),
                dt_bias.binding(5),
                norm_w.binding(6),
                state_base.binding(7),
                state_alt.binding(8),
                out.binding(9),
                cap_sk.binding(10),
                cap_delta.binding(11),
                cap_decay.binding(12),
            },
            &.{BytesBinding.fromValue(GdnMultiStepParams, &params, 13)},
        );
    }

    pub fn encodeGdnCommitReplay(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        state_base: BufferSlice,
        state_alt: BufferSlice,
        cap_sk: BufferSlice,
        cap_delta: BufferSlice,
        cap_decay: BufferSlice,
        acc_count: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        key_head_dim: usize,
        val_head_dim: usize,
    ) MetalError!void {
        const params = GdnMultiStepParams{
            .seq_len = @intCast(acc_count),
            .num_k_heads = @intCast(num_k_heads),
            .num_v_heads = @intCast(num_v_heads),
            .key_head_dim = @intCast(key_head_dim),
            .val_head_dim = @intCast(val_head_dim),
            .eps = 1e-6,
            .norm_eps = 1e-6,
            .q_scale = 1.0,
            .gate_mode = 0,
            .conv_kernel_size = 4,
        };
        const use_hd128 = (key_head_dim == 128 and val_head_dim == 128);
        const pipe = if (use_hd128) &self.gdn_commit_replay_hd128 else &self.gdn_commit_replay;
        const grid_x: u64 = if (use_hd128) @intCast(num_v_heads * 4) else @intCast(num_v_heads);
        const tg_x: u64 = if (use_hd128) 128 else @min(@as(u64, 128), @max(@as(u64, 32), @as(u64, @intCast(val_head_dim))));
        try enc.dispatchThreadgroups(
            pipe,
            .{ grid_x, 1, 1 },
            .{ tg_x, 1, 1 },
            &.{
                state_base.binding(0),
                state_alt.binding(1),
                cap_sk.binding(2),
                cap_delta.binding(3),
                cap_decay.binding(4),
            },
            &.{BytesBinding.fromValue(GdnMultiStepParams, &params, 5)},
        );
    }

    pub fn encodeGdnRmsNormGatedBf16(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        z: BufferSlice,
        weight: BufferSlice,
        seq_len: usize,
        n_v: usize,
        dv: usize,
        use_silu: bool,
        eps: f32,
    ) MetalError!void {
        const params = GdnGateNormParams{
            .seq_len = @intCast(seq_len),
            .n_v = @intCast(n_v),
            .dv = @intCast(dv),
            .use_silu = if (use_silu) 1 else 0,
            .eps = eps,
        };
        try enc.dispatchThreadgroups(
            &self.gdn_rms_norm_gated_bf16,
            .{ @intCast(n_v), @intCast(seq_len), 1 },
            .{ 32, 1, 1 },
            &.{ x.binding(0), z.binding(1), weight.binding(2) },
            &.{BytesBinding.fromValue(GdnGateNormParams, &params, 3)},
        );
    }

    pub fn encodeGdnNormGateRotateH8(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        gdn_raw: BufferSlice,
        z_in: BufferSlice,
        norm_w: BufferSlice,
        x_rot_out: BufferSlice,
        val_dim: usize,
        gate_mode: u32,
        norm_eps: f32,
    ) MetalError!void {
        const num_blocks = val_dim / config_mod.HINT8_BLOCK_SIZE;
        const params = MvHcInjectGdnNormParams{
            .n = 0,
            .k = @intCast(val_dim),
            .num_blocks = @intCast(num_blocks),
            .hc_count = 0,
            .gate_mode = gate_mode,
            .norm_eps = norm_eps,
        };
        try enc.dispatchThreadgroups(
            &self.gdn_norm_gate_rotate_h8,
            .{ @intCast(num_blocks), 1, 1 },
            .{ 32, 1, 1 },
            &.{ gdn_raw.binding(0), z_in.binding(1), norm_w.binding(2), x_rot_out.binding(3) },
            &.{BytesBinding.fromValue(MvHcInjectGdnNormParams, &params, 4)},
        );
    }

    pub fn encodeAttnSigmoidGate(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        attn_out: BufferSlice,
        gate: BufferSlice,
        count: usize,
    ) MetalError!void {
        const count_u32: u32 = @intCast(count);
        const tg_x: u64 = @min(@as(u64, @intCast(count)), 256);
        try enc.dispatchThreads(
            &self.attn_sigmoid_gate,
            .{ @intCast(count), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ attn_out.binding(0), gate.binding(1) },
            &.{BytesBinding.fromValue(u32, &count_u32, 2)},
        );
    }

    pub fn encodeAttnSigmoidGateRotateH8(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        attn_out: BufferSlice,
        gate: BufferSlice,
        x_rot_out: BufferSlice,
        seq_len: usize,
        q_dim: usize,
    ) MetalError!void {
        const num_blocks = q_dim / config_mod.HINT8_BLOCK_SIZE;
        const params = AttnGateRotateParams{
            .seq_len = @intCast(seq_len),
            .q_dim = @intCast(q_dim),
            .num_blocks = @intCast(num_blocks),
        };
        try enc.dispatchThreadgroups(
            &self.attn_sigmoid_gate_rotate_h8,
            .{ @intCast(num_blocks), @intCast(seq_len), 1 },
            .{ 32, 1, 1 },
            &.{ attn_out.binding(0), gate.binding(1), x_rot_out.binding(2) },
            &.{BytesBinding.fromValue(AttnGateRotateParams, &params, 3)},
        );
    }

    pub fn encodeAttnSigmoidGateFwhtI8(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        attn_out: BufferSlice,
        gate: BufferSlice,
        x_i8_out: BufferSlice,
        x_scales_out: BufferSlice,
        seq_len: usize,
        q_dim: usize,
    ) MetalError!void {
        const num_blocks = q_dim / config_mod.HINT8_BLOCK_SIZE;
        const params = AttnGateRotateParams{
            .seq_len = @intCast(seq_len),
            .q_dim = @intCast(q_dim),
            .num_blocks = @intCast(num_blocks),
        };
        try enc.dispatchThreadgroups(
            &self.attn_sigmoid_gate_fwht_i8_pc,
            .{ @intCast(seq_len), 1, 1 },
            .{ 256, 1, 1 },
            &.{ attn_out.binding(0), gate.binding(1), x_i8_out.binding(2), x_scales_out.binding(3) },
            &.{BytesBinding.fromValue(AttnGateRotateParams, &params, 4)},
        );
    }

    pub fn encodeMoeRouterProjOnly(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        gate_w: BufferSlice,
        sh_egate_w: BufferSlice,
        router_logits: BufferSlice,
        sh_gate_out: BufferSlice,
        m: usize,
        d: usize,
        num_experts: usize,
        top_k: usize,
    ) MetalError!void {
        const params = MoeRouterParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .num_experts = @intCast(num_experts),
            .top_k = @intCast(top_k),
        };
        if (m >= 2 and m <= 8) {
            try enc.dispatchThreadgroups(
                &self.moe_router_proj_smallm_bf16,
                .{ @intCast((num_experts + 1 + 3) / 4), 1, 1 },
                .{ 128, 1, 1 },
                &.{ x.binding(0), gate_w.binding(1), sh_egate_w.binding(2), router_logits.binding(3), sh_gate_out.binding(4) },
                &.{BytesBinding.fromValue(MoeRouterParams, &params, 5)},
            );
        } else {
            try enc.dispatchThreadgroups(
                &self.moe_router_proj_bf16,
                .{ @intCast((num_experts + 1 + 3) / 4), @intCast(m), 1 },
                .{ 128, 1, 1 },
                &.{ x.binding(0), gate_w.binding(1), sh_egate_w.binding(2), router_logits.binding(3), sh_gate_out.binding(4) },
                &.{BytesBinding.fromValue(MoeRouterParams, &params, 5)},
            );
        }
    }

    pub fn encodeMoeRouterTopkOnly(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        router_logits: BufferSlice,
        topk_idx: BufferSlice,
        topk_w: BufferSlice,
        m: usize,
        d: usize,
        num_experts: usize,
        top_k: usize,
    ) MetalError!void {
        const params = MoeRouterParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .num_experts = @intCast(num_experts),
            .top_k = @intCast(top_k),
        };
        try enc.dispatchThreadgroups(
            &self.moe_router_topk_select,
            .{ @intCast(m), 1, 1 },
            .{ 32, 1, 1 },
            &.{ router_logits.binding(0), topk_idx.binding(1), topk_w.binding(2) },
            &.{BytesBinding.fromValue(MoeRouterParams, &params, 3)},
        );
    }

    pub fn encodeMoeRouterTopkDedupSmallMOnly(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        router_logits: BufferSlice,
        topk_idx: BufferSlice,
        topk_w: BufferSlice,
        unique_meta: BufferSlice,
        unique_masks: BufferSlice,
        m: usize,
        moe_ff: usize,
        num_experts: usize,
        top_k: usize,
    ) MetalError!void {
        const params = MoeRouterParams{
            .m = @intCast(m),
            .d = @intCast(moe_ff),
            .num_experts = @intCast(num_experts),
            .top_k = @intCast(top_k),
        };
        try enc.dispatchThreadgroups(
            &self.moe_router_topk_dedup_smallm,
            .{ 1, 1, 1 },
            .{ @as(u64, @intCast(m)) * 32, 1, 1 },
            &.{
                router_logits.binding(0),
                topk_idx.binding(1),
                topk_w.binding(2),
                unique_meta.binding(3),
                unique_masks.binding(4),
            },
            &.{BytesBinding.fromValue(MoeRouterParams, &params, 5)},
        );
    }

    pub fn encodeSharedSwiGluSmallMH8(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x_rot: BufferSlice,
        w_gate: BufferSlice,
        s_gate: BufferSlice,
        w_up: BufferSlice,
        s_up: BufferSlice,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        const params = SharedSwiGluParams{
            .m = @intCast(m),
            .n = @intCast(n),
            .k = @intCast(k),
            .num_blocks = @intCast(k / config_mod.HINT8_BLOCK_SIZE),
        };
        const gx: u64 = if (m <= 4) @intCast((n + 7) / 8) else @intCast((n + 3) / 4);
        try enc.dispatchThreadgroups(
            &self.shared_swiglu_smallm_h8_f32,
            .{ gx, 1, 1 },
            .{ 128, 1, 1 },
            &.{
                x_rot.binding(0),
                w_gate.binding(1),
                s_gate.binding(2),
                w_up.binding(3),
                s_up.binding(4),
                out.binding(5),
            },
            &.{BytesBinding.fromValue(SharedSwiGluParams, &params, 6)},
        );
    }

    pub fn encodeSharedSwiGluFwhtH8(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x_rot: BufferSlice,
        w_gate: BufferSlice,
        s_gate: BufferSlice,
        w_up: BufferSlice,
        s_up: BufferSlice,
        out_rot: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        const params = SharedSwiGluFwhtParams{
            .m = @intCast(m),
            .n = @intCast(n),
            .k = @intCast(k),
            .num_blocks = @intCast(k / config_mod.HINT8_BLOCK_SIZE),
        };
        const gx: u64 = @intCast(n / config_mod.HINT8_BLOCK_SIZE);
        try enc.dispatchThreadgroups(
            &self.shared_swiglu_fwht_m1to4_h8_f32,
            .{ gx, 1, 1 },
            .{ 512, 1, 1 },
            &.{
                x_rot.binding(0),
                w_gate.binding(1),
                s_gate.binding(2),
                w_up.binding(3),
                s_up.binding(4),
                out_rot.binding(5),
            },
            &.{BytesBinding.fromValue(SharedSwiGluFwhtParams, &params, 6)},
        );
    }

    pub fn encodeMoeRouter(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        gate_w: BufferSlice,
        sh_egate_w: BufferSlice,
        router_logits: BufferSlice,
        topk_idx: BufferSlice,
        topk_w: BufferSlice,
        sh_gate_out: BufferSlice,
        m: usize,
        d: usize,
        num_experts: usize,
        top_k: usize,
    ) MetalError!void {
        const params = MoeRouterParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .num_experts = @intCast(num_experts),
            .top_k = @intCast(top_k),
        };
        if (m >= 32 and (d % 64) == 0) {
            if (self.moe_router_proj_bf16_nax) |*pipe| {
                try enc.dispatchThreadgroups(
                    pipe,
                    .{ @intCast((num_experts + 1 + 63) / 64), @intCast((m + 31) / 32), 1 },
                    .{ 128, 1, 1 },
                    &.{ x.binding(0), gate_w.binding(1), sh_egate_w.binding(2), router_logits.binding(3), sh_gate_out.binding(4) },
                    &.{BytesBinding.fromValue(MoeRouterParams, &params, 5)},
                );
            } else {
                try enc.dispatchThreadgroups(
                    &self.moe_router_proj_bf16,
                    .{ @intCast((num_experts + 1 + 3) / 4), @intCast(m), 1 },
                    .{ 128, 1, 1 },
                    &.{ x.binding(0), gate_w.binding(1), sh_egate_w.binding(2), router_logits.binding(3), sh_gate_out.binding(4) },
                    &.{BytesBinding.fromValue(MoeRouterParams, &params, 5)},
                );
            }
        } else {
            try enc.dispatchThreadgroups(
                &self.moe_router_proj_bf16,
                .{ @intCast((num_experts + 1 + 3) / 4), @intCast(m), 1 },
                .{ 128, 1, 1 },
                &.{ x.binding(0), gate_w.binding(1), sh_egate_w.binding(2), router_logits.binding(3), sh_gate_out.binding(4) },
                &.{BytesBinding.fromValue(MoeRouterParams, &params, 5)},
            );
        }
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.moe_router_topk_select,
            .{ @intCast(m), 1, 1 },
            .{ 32, 1, 1 },
            &.{ router_logits.binding(0), topk_idx.binding(1), topk_w.binding(2) },
            &.{BytesBinding.fromValue(MoeRouterParams, &params, 3)},
        );
    }

    pub fn encodeMoeGateUpSiluH8(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x_rot: BufferSlice,
        topk_idx: BufferSlice,
        gate_w: BufferSlice,
        gate_s: BufferSlice,
        up_w: BufferSlice,
        up_s: BufferSlice,
        act_out: BufferSlice,
        m: usize,
        d: usize,
        moe_ff: usize,
        top_k: usize,
        num_experts: usize,
    ) MetalError!void {
        const params = MoeExpertParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = 0,
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = @intCast(moe_ff / config_mod.HINT8_BLOCK_SIZE),
            .sh_ff_blocks = 0,
        };
        try enc.dispatchThreadgroups(
            &self.moe_gate_up_silu_h8,
            .{ @intCast((moe_ff + 7) / 8), @intCast(top_k), @intCast(m) },
            .{ 128, 1, 1 },
            &.{
                x_rot.binding(0),
                topk_idx.binding(1),
                gate_w.binding(2),
                gate_s.binding(3),
                up_w.binding(4),
                up_s.binding(5),
                act_out.binding(6),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 7)},
        );
    }

    pub fn encodeMoeTopkGateUpSiluH8(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x_rot: BufferSlice,
        router_logits: BufferSlice,
        topk_idx: BufferSlice,
        topk_w: BufferSlice,
        gate_w: BufferSlice,
        gate_s: BufferSlice,
        up_w: BufferSlice,
        up_s: BufferSlice,
        act_out: BufferSlice,
        d: usize,
        moe_ff: usize,
        top_k: usize,
        num_experts: usize,
    ) MetalError!void {
        const params = MoeExpertParams{
            .m = 1,
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = 0,
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = @intCast(moe_ff / config_mod.HINT8_BLOCK_SIZE),
            .sh_ff_blocks = 0,
        };
        try enc.dispatchThreadgroups(
            &self.moe_topk_gate_up_silu_h8,
            .{ @intCast((moe_ff + 7) / 8), @intCast(top_k), 1 },
            .{ 128, 1, 1 },
            &.{
                x_rot.binding(0),
                router_logits.binding(1),
                topk_idx.binding(2),
                topk_w.binding(3),
                gate_w.binding(4),
                gate_s.binding(5),
                up_w.binding(6),
                up_s.binding(7),
                act_out.binding(8),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 9)},
        );
    }

    pub fn encodeMoeGateUpSiluFwhtH8(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x_rot: BufferSlice,
        topk_idx: BufferSlice,
        gate_w: BufferSlice,
        gate_s: BufferSlice,
        up_w: BufferSlice,
        up_s: BufferSlice,
        act_rot_out: BufferSlice,
        m: usize,
        d: usize,
        moe_ff: usize,
        top_k: usize,
        num_experts: usize,
    ) MetalError!void {
        const ff_blocks = moe_ff / config_mod.HINT8_BLOCK_SIZE;
        const params = MoeExpertParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = 0,
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = @intCast(ff_blocks),
            .sh_ff_blocks = 0,
        };
        try enc.dispatchThreadgroups(
            &self.moe_gate_up_silu_fwht_h8,
            .{ @intCast(ff_blocks), @intCast(top_k), @intCast(m) },
            .{ 512, 1, 1 },
            &.{
                x_rot.binding(0),
                topk_idx.binding(1),
                gate_w.binding(2),
                gate_s.binding(3),
                up_w.binding(4),
                up_s.binding(5),
                act_rot_out.binding(6),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 7)},
        );
    }

    pub fn encodeMoeDownInjectH8(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        moe_act_rot: BufferSlice,
        topk_idx: BufferSlice,
        topk_w: BufferSlice,
        down_w: BufferSlice,
        down_s: BufferSlice,
        sh_act_rot: BufferSlice,
        sh_gate: BufferSlice,
        sh_down_w: BufferSlice,
        sh_down_s: BufferSlice,
        hc_inject: BufferSlice,
        hyper: BufferSlice,
        d: usize,
        moe_ff: usize,
        shared_ff: usize,
        top_k: usize,
        num_experts: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = MoeExpertParams{
            .m = 1,
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = @intCast(shared_ff),
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = @intCast(moe_ff / config_mod.HINT8_BLOCK_SIZE),
            .sh_ff_blocks = @intCast(shared_ff / config_mod.HINT8_BLOCK_SIZE),
            .hc_count = @intCast(hc_count),
        };
        try enc.dispatchThreadgroups(
            &self.moe_down_inject_h8,
            .{ @intCast((d + 7) / 8), 1, 1 },
            .{ 128, 1, 1 },
            &.{
                moe_act_rot.binding(0),
                topk_idx.binding(1),
                topk_w.binding(2),
                down_w.binding(3),
                down_s.binding(4),
                sh_act_rot.binding(5),
                sh_gate.binding(6),
                sh_down_w.binding(7),
                sh_down_s.binding(8),
                hc_inject.binding(9),
                hyper.binding(10),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 11)},
        );
    }

    pub fn encodeMoeDownInjectInlineH8(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        moe_act: BufferSlice,
        topk_idx: BufferSlice,
        topk_w: BufferSlice,
        down_w: BufferSlice,
        down_s: BufferSlice,
        sh_act: BufferSlice,
        sh_gate: BufferSlice,
        sh_down_w: BufferSlice,
        sh_down_s: BufferSlice,
        hc_inject: BufferSlice,
        hyper: BufferSlice,
        d: usize,
        moe_ff: usize,
        shared_ff: usize,
        top_k: usize,
        num_experts: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = MoeExpertParams{
            .m = 1,
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = @intCast(shared_ff),
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = @intCast(moe_ff / config_mod.HINT8_BLOCK_SIZE),
            .sh_ff_blocks = @intCast(shared_ff / config_mod.HINT8_BLOCK_SIZE),
            .hc_count = @intCast(hc_count),
        };
        try enc.dispatchThreadgroups(
            &self.moe_down_inject_inline_h8,
            .{ @intCast((d + 7) / 8), 1, 1 },
            .{ 128, 1, 1 },
            &.{
                moe_act.binding(0),
                topk_idx.binding(1),
                topk_w.binding(2),
                down_w.binding(3),
                down_s.binding(4),
                sh_act.binding(5),
                sh_gate.binding(6),
                sh_down_w.binding(7),
                sh_down_s.binding(8),
                hc_inject.binding(9),
                hyper.binding(10),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 11)},
        );
    }

    pub fn encodeMoeGateUpSiluDedupH8(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x_rot: BufferSlice,
        unique_meta: BufferSlice,
        unique_masks: BufferSlice,
        gate_w: BufferSlice,
        gate_s: BufferSlice,
        up_w: BufferSlice,
        up_s: BufferSlice,
        act_out: BufferSlice,
        m: usize,
        d: usize,
        moe_ff: usize,
        top_k: usize,
        num_experts: usize,
    ) MetalError!void {
        const params = MoeExpertParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = 0,
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = @intCast(moe_ff / config_mod.HINT8_BLOCK_SIZE),
            .sh_ff_blocks = 0,
        };
        if (m == 2) {
            try enc.dispatchThreadgroupsIndirect(
                &self.moe_gate_up_silu_dedup_m2_h8,
                unique_meta.buffer,
                unique_meta.offset + 148 * @sizeOf(u32),
                .{ 128, 1, 1 },
                &.{
                    x_rot.binding(0),
                    unique_meta.binding(1),
                    unique_masks.binding(2),
                    gate_w.binding(3),
                    gate_s.binding(4),
                    up_w.binding(5),
                    up_s.binding(6),
                    act_out.binding(7),
                },
                &.{BytesBinding.fromValue(MoeExpertParams, &params, 8)},
            );
            return;
        }
        // Dispatch ultra-lean 2-row/SG single-slot (~80% of experts) CONCURRENTLY with multi-slot!
        try enc.dispatchThreadgroupsIndirect(
            &self.moe_gate_up_silu_single_h8,
            unique_meta.buffer,
            unique_meta.offset + 140 * @sizeOf(u32),
            .{ 128, 1, 1 },
            &.{
                x_rot.binding(0),
                unique_meta.binding(1),
                gate_w.binding(2),
                gate_s.binding(3),
                up_w.binding(4),
                up_s.binding(5),
                act_out.binding(6),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 7)},
        );
        try enc.dispatchThreadgroupsIndirect(
            &self.moe_gate_up_silu_dedup_h8,
            unique_meta.buffer,
            unique_meta.offset + 144 * @sizeOf(u32),
            .{ 128, 1, 1 },
            &.{
                x_rot.binding(0),
                unique_meta.binding(1),
                unique_masks.binding(2),
                gate_w.binding(3),
                gate_s.binding(4),
                up_w.binding(5),
                up_s.binding(6),
                act_out.binding(7),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 8)},
        );
    }

    pub fn encodeMoeGateUpSiluDedupFwhtH8F16(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x_rot: BufferSlice,
        unique_meta: BufferSlice,
        unique_masks: BufferSlice,
        gate_w: BufferSlice,
        gate_s: BufferSlice,
        up_w: BufferSlice,
        up_s: BufferSlice,
        act_rot_out_f16: BufferSlice,
        m: usize,
        d: usize,
        moe_ff: usize,
        top_k: usize,
        num_experts: usize,
    ) MetalError!void {
        const params = MoeExpertParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = 0,
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = @intCast(moe_ff / config_mod.HINT8_BLOCK_SIZE),
            .sh_ff_blocks = 0,
        };
        try enc.dispatchThreadgroupsIndirect(
            &self.moe_gate_up_silu_single_fwht_h8_f16,
            unique_meta.buffer,
            unique_meta.offset + 152 * @sizeOf(u32),
            .{ 512, 1, 1 },
            &.{
                x_rot.binding(0),
                unique_meta.binding(1),
                gate_w.binding(2),
                gate_s.binding(3),
                up_w.binding(4),
                up_s.binding(5),
                act_rot_out_f16.binding(6),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 7)},
        );
        try enc.dispatchThreadgroupsIndirect(
            &self.moe_gate_up_silu_dedup_fwht_h8_f16,
            unique_meta.buffer,
            unique_meta.offset + 156 * @sizeOf(u32),
            .{ 512, 1, 1 },
            &.{
                x_rot.binding(0),
                unique_meta.binding(1),
                unique_masks.binding(2),
                gate_w.binding(3),
                gate_s.binding(4),
                up_w.binding(5),
                up_s.binding(6),
                act_rot_out_f16.binding(7),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 8)},
        );
    }

    pub fn encodeMoeDownInjectDedupM2InlineH8(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        moe_act: BufferSlice,
        unique_meta: BufferSlice,
        unique_masks: BufferSlice,
        topk_w: BufferSlice,
        down_w: BufferSlice,
        down_s: BufferSlice,
        sh_act: BufferSlice,
        sh_gate: BufferSlice,
        sh_down_w: BufferSlice,
        sh_down_s: BufferSlice,
        hc_inject: BufferSlice,
        hyper: BufferSlice,
        d: usize,
        moe_ff: usize,
        shared_ff: usize,
        top_k: usize,
        num_experts: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = MoeExpertParams{
            .m = 2,
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = @intCast(shared_ff),
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = @intCast(moe_ff / config_mod.HINT8_BLOCK_SIZE),
            .sh_ff_blocks = @intCast(shared_ff / config_mod.HINT8_BLOCK_SIZE),
            .hc_count = @intCast(hc_count),
        };
        try enc.dispatchThreadgroups(
            &self.moe_down_inject_dedup_m2_inline_h8,
            .{ @intCast((d + 7) / 8), 1, 1 },
            .{ 128, 1, 1 },
            &.{
                moe_act.binding(0),
                unique_meta.binding(1),
                unique_masks.binding(2),
                topk_w.binding(3),
                down_w.binding(4),
                down_s.binding(5),
                sh_act.binding(6),
                sh_gate.binding(7),
                sh_down_w.binding(8),
                sh_down_s.binding(9),
                hc_inject.binding(10),
                hyper.binding(11),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 12)},
        );
    }

    pub fn encodeMoeDownInjectDedupH8(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        moe_act_rot: BufferSlice,
        unique_meta: BufferSlice,
        unique_masks: BufferSlice,
        topk_w: BufferSlice,
        down_w: BufferSlice,
        down_s: BufferSlice,
        sh_act_rot: BufferSlice,
        sh_gate: BufferSlice,
        sh_down_w: BufferSlice,
        sh_down_s: BufferSlice,
        hc_inject: BufferSlice,
        hyper: BufferSlice,
        m: usize,
        d: usize,
        moe_ff: usize,
        shared_ff: usize,
        top_k: usize,
        num_experts: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = MoeExpertParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = @intCast(shared_ff),
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = @intCast(moe_ff / config_mod.HINT8_BLOCK_SIZE),
            .sh_ff_blocks = @intCast(shared_ff / config_mod.HINT8_BLOCK_SIZE),
            .hc_count = @intCast(hc_count),
        };
        const is_m2 = (m == 2);
        const pipe = if (is_m2) &self.moe_down_inject_dedup_m2_h8 else &self.moe_down_inject_dedup_h8;
        const grid_x: u64 = if (is_m2) @intCast((d + 7) / 8) else @intCast((d + 3) / 4);
        try enc.dispatchThreadgroups(
            pipe,
            .{ grid_x, 1, 1 },
            .{ 128, 1, 1 },
            &.{
                moe_act_rot.binding(0),
                unique_meta.binding(1),
                unique_masks.binding(2),
                topk_w.binding(3),
                down_w.binding(4),
                down_s.binding(5),
                sh_act_rot.binding(6),
                sh_gate.binding(7),
                sh_down_w.binding(8),
                sh_down_s.binding(9),
                hc_inject.binding(10),
                hyper.binding(11),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 12)},
        );
    }

    pub fn encodeMoeDownInjectDedupH8F16(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        moe_act_rot_f16: BufferSlice,
        unique_meta: BufferSlice,
        unique_masks: BufferSlice,
        topk_w: BufferSlice,
        down_w: BufferSlice,
        down_s: BufferSlice,
        sh_act_rot_f16: BufferSlice,
        sh_gate: BufferSlice,
        sh_down_w: BufferSlice,
        sh_down_s: BufferSlice,
        hc_inject: BufferSlice,
        hyper: BufferSlice,
        m: usize,
        d: usize,
        moe_ff: usize,
        shared_ff: usize,
        top_k: usize,
        num_experts: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = MoeExpertParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = @intCast(shared_ff),
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = @intCast(moe_ff / config_mod.HINT8_BLOCK_SIZE),
            .sh_ff_blocks = @intCast(shared_ff / config_mod.HINT8_BLOCK_SIZE),
            .hc_count = @intCast(hc_count),
        };
        const is_m2 = (m == 2);
        const is_m34 = (m == 3 or m == 4);
        const pipe = if (is_m2)
            &self.moe_down_inject_dedup_m2_h8_f16
        else if (is_m34)
            &self.moe_down_inject_dedup_m3to4_h8_f16
        else
            &self.moe_down_inject_dedup_h8_f16;
        const grid_x: u64 = if (is_m2 or is_m34) @intCast((d + 7) / 8) else @intCast((d + 3) / 4);
        try enc.dispatchThreadgroups(
            pipe,
            .{ grid_x, 1, 1 },
            .{ 128, 1, 1 },
            &.{
                moe_act_rot_f16.binding(0),
                unique_meta.binding(1),
                unique_masks.binding(2),
                topk_w.binding(3),
                down_w.binding(4),
                down_s.binding(5),
                sh_act_rot_f16.binding(6),
                sh_gate.binding(7),
                sh_down_w.binding(8),
                sh_down_s.binding(9),
                hc_inject.binding(10),
                hyper.binding(11),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 12)},
        );
    }

    pub fn moeBucketSortIndirectOffset(num_experts: usize, slot: usize) usize {
        const ind_base = (num_experts + 5) & ~@as(usize, 3);
        return (ind_base + slot * 4) * @sizeOf(u32);
    }

    pub fn moeExpOffsetsMinU32s(num_experts: usize) usize {
        const ind_base = (num_experts + 5) & ~@as(usize, 3);
        return ind_base + 12;
    }

    pub fn encodeMoeBucketSort(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        topk_idx: BufferSlice,
        exp_offsets: BufferSlice,
        sorted_slots: BufferSlice,
        slot_to_sorted: BufferSlice,
        worklist: BufferSlice,
        m: usize,
        num_experts: usize,
        top_k: usize,
    ) MetalError!void {
        const params = MoeRouterParams{
            .m = @intCast(m),
            .d = 0,
            .num_experts = @intCast(num_experts),
            .top_k = @intCast(top_k),
        };
        try enc.dispatchThreadgroups(
            &self.moe_bucket_sort,
            .{ 1, 1, 1 },
            .{ 256, 1, 1 },
            &.{ topk_idx.binding(0), exp_offsets.binding(1), sorted_slots.binding(2), slot_to_sorted.binding(3), worklist.binding(4) },
            &.{BytesBinding.fromValue(MoeRouterParams, &params, 5)},
        );
    }

    pub fn encodeMoeBucketSortWithIndirect(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        topk_idx: BufferSlice,
        exp_offsets: BufferSlice,
        sorted_slots: BufferSlice,
        slot_to_sorted: BufferSlice,
        worklist: BufferSlice,
        m: usize,
        d: usize,
        moe_ff: usize,
        num_experts: usize,
        top_k: usize,
    ) MetalError!void {
        const gx_gu_fwht: u32 = 1;
        const gx_gu: u32 = @intCast((moe_ff + 127) / 128);
        const gx_down: u32 = @intCast((d + 255) / 256);
        const packed_gx: u32 = (gx_gu_fwht & 0x3FF) | ((gx_gu & 0x3FF) << 10) | ((gx_down & 0x3FF) << 20);
        const params = MoeRouterParams{
            .m = @intCast(m),
            .d = packed_gx,
            .num_experts = @intCast(num_experts),
            .top_k = @intCast(top_k),
        };
        try enc.dispatchThreadgroups(
            &self.moe_bucket_sort,
            .{ 1, 1, 1 },
            .{ 256, 1, 1 },
            &.{ topk_idx.binding(0), exp_offsets.binding(1), sorted_slots.binding(2), slot_to_sorted.binding(3), worklist.binding(4) },
            &.{BytesBinding.fromValue(MoeRouterParams, &params, 5)},
        );
    }

    pub fn encodeMoeGatherXI8(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x_i8: BufferSlice,
        x_scales: BufferSlice,
        sorted_slots: BufferSlice,
        sorted_x_i8: BufferSlice,
        sorted_x_scales: BufferSlice,
        m: usize,
        d: usize,
        top_k: usize,
        num_experts: usize,
    ) MetalError!void {
        const params = MoeExpertParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .moe_ff = 0,
            .shared_ff = 0,
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = 0,
            .sh_ff_blocks = 0,
        };
        const d16 = d / 16;
        const tg_x: u64 = @min(@as(u64, @intCast(d16)), 128);
        try enc.dispatchThreads(
            &self.moe_gather_x_i8,
            .{ @intCast(d16), @intCast(m * top_k), 1 },
            .{ tg_x, 1, 1 },
            &.{
                x_i8.binding(0),
                x_scales.binding(1),
                sorted_slots.binding(2),
                sorted_x_i8.binding(3),
                sorted_x_scales.binding(4),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 5)},
        );
    }

    pub fn encodeMoeGroupedGateUpSiluW8A8Nax(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        sorted_x_i8: BufferSlice,
        sorted_x_scales: BufferSlice,
        exp_offsets: BufferSlice,
        worklist: BufferSlice,
        gate_w: BufferSlice,
        gate_s: BufferSlice,
        up_w: BufferSlice,
        up_s: BufferSlice,
        sorted_act: BufferSlice,
        m: usize,
        d: usize,
        moe_ff: usize,
        top_k: usize,
        num_experts: usize,
    ) MetalError!void {
        const pipe = &(self.moe_grouped_gate_up_silu_w8a8_nax orelse return error.Metal4Unavailable);
        const params = MoeExpertParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = 0,
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = @intCast(moe_ff / config_mod.HINT8_BLOCK_SIZE),
            .sh_ff_blocks = 0,
        };
        const max_tiles = (m * top_k) / 32 + num_experts;
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast((moe_ff + 127) / 128), @intCast(max_tiles), 1 },
            .{ 128, 1, 1 },
            &.{
                sorted_x_i8.binding(0),
                sorted_x_scales.binding(1),
                exp_offsets.binding(2),
                worklist.binding(3),
                gate_w.binding(4),
                gate_s.binding(5),
                up_w.binding(6),
                up_s.binding(7),
                sorted_act.binding(8),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 9)},
        );
    }

    pub fn encodeMoeGroupedGateUpSiluFwhtI8W8A8Nax(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        sorted_x_i8: BufferSlice,
        sorted_x_scales: BufferSlice,
        exp_offsets: BufferSlice,
        worklist: BufferSlice,
        gate_w: BufferSlice,
        gate_s: BufferSlice,
        up_w: BufferSlice,
        up_s: BufferSlice,
        sorted_act_i8: BufferSlice,
        sorted_act_scales: BufferSlice,
        m: usize,
        d: usize,
        moe_ff: usize,
        top_k: usize,
        num_experts: usize,
    ) MetalError!void {
        std.debug.assert(moe_ff == 512);
        const pipe = &(self.moe_grouped_gate_up_silu_fwht_i8_w8a8_nax_pc orelse return error.Metal4Unavailable);
        const params = MoeExpertParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = 0,
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = @intCast(moe_ff / config_mod.HINT8_BLOCK_SIZE),
            .sh_ff_blocks = 0,
            .seed = config_mod.HINT8_SEED,
        };
        const max_tiles = (m * top_k) / 32 + num_experts;
        try enc.dispatchThreadgroups(
            pipe,
            .{ 1, @intCast(max_tiles), 1 },
            .{ 256, 1, 1 },
            &.{
                sorted_x_i8.binding(0),
                sorted_x_scales.binding(1),
                exp_offsets.binding(2),
                worklist.binding(3),
                gate_w.binding(4),
                gate_s.binding(5),
                up_w.binding(6),
                up_s.binding(7),
                sorted_act_i8.binding(8),
                sorted_act_scales.binding(9),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 10)},
        );
    }

    pub fn encodeMoeGroupedGateUpSiluFwhtI8W8A8NaxIndirect(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        sorted_x_i8: BufferSlice,
        sorted_x_scales: BufferSlice,
        exp_offsets: BufferSlice,
        worklist: BufferSlice,
        gate_w: BufferSlice,
        gate_s: BufferSlice,
        up_w: BufferSlice,
        up_s: BufferSlice,
        sorted_act_i8: BufferSlice,
        sorted_act_scales: BufferSlice,
        m: usize,
        d: usize,
        moe_ff: usize,
        top_k: usize,
        num_experts: usize,
    ) MetalError!void {
        std.debug.assert(moe_ff == 512);
        const pipe = &(self.moe_grouped_gate_up_silu_fwht_i8_w8a8_nax_pc orelse return error.Metal4Unavailable);
        const params = MoeExpertParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = 0,
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = @intCast(moe_ff / config_mod.HINT8_BLOCK_SIZE),
            .sh_ff_blocks = 0,
            .seed = config_mod.HINT8_SEED,
        };
        try enc.dispatchThreadgroupsIndirect(
            pipe,
            exp_offsets.buffer,
            exp_offsets.offset + moeBucketSortIndirectOffset(num_experts, 0),
            .{ 256, 1, 1 },
            &.{
                sorted_x_i8.binding(0),
                sorted_x_scales.binding(1),
                exp_offsets.binding(2),
                worklist.binding(3),
                gate_w.binding(4),
                gate_s.binding(5),
                up_w.binding(6),
                up_s.binding(7),
                sorted_act_i8.binding(8),
                sorted_act_scales.binding(9),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 10)},
        );
    }

    pub fn encodeMoeGroupedGateUpSiluW8A8NaxIndirect(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        sorted_x_i8: BufferSlice,
        sorted_x_scales: BufferSlice,
        exp_offsets: BufferSlice,
        worklist: BufferSlice,
        gate_w: BufferSlice,
        gate_s: BufferSlice,
        up_w: BufferSlice,
        up_s: BufferSlice,
        sorted_act: BufferSlice,
        m: usize,
        d: usize,
        moe_ff: usize,
        top_k: usize,
        num_experts: usize,
    ) MetalError!void {
        const pipe = &(self.moe_grouped_gate_up_silu_w8a8_nax orelse return error.Metal4Unavailable);
        const params = MoeExpertParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = 0,
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = @intCast(moe_ff / config_mod.HINT8_BLOCK_SIZE),
            .sh_ff_blocks = 0,
        };
        try enc.dispatchThreadgroupsIndirect(
            pipe,
            exp_offsets.buffer,
            exp_offsets.offset + moeBucketSortIndirectOffset(num_experts, 1),
            .{ 128, 1, 1 },
            &.{
                sorted_x_i8.binding(0),
                sorted_x_scales.binding(1),
                exp_offsets.binding(2),
                worklist.binding(3),
                gate_w.binding(4),
                gate_s.binding(5),
                up_w.binding(6),
                up_s.binding(7),
                sorted_act.binding(8),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 9)},
        );
    }

    pub fn encodeMoeGroupedDownW8A8NaxIndirect(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        sorted_act_i8: BufferSlice,
        sorted_act_scales: BufferSlice,
        exp_offsets: BufferSlice,
        worklist: BufferSlice,
        down_w: BufferSlice,
        down_s: BufferSlice,
        sorted_down: BufferSlice,
        m: usize,
        d: usize,
        moe_ff: usize,
        top_k: usize,
        num_experts: usize,
    ) MetalError!void {
        const pipe = &(self.moe_grouped_down_w8a8_nax_pc orelse return error.Metal4Unavailable);
        const params = MoeExpertParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = 0,
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = @intCast(moe_ff / config_mod.HINT8_BLOCK_SIZE),
            .sh_ff_blocks = 0,
        };
        try enc.dispatchThreadgroupsIndirect(
            pipe,
            exp_offsets.buffer,
            exp_offsets.offset + moeBucketSortIndirectOffset(num_experts, 2),
            .{ 128, 1, 1 },
            &.{
                sorted_act_i8.binding(0),
                sorted_act_scales.binding(1),
                exp_offsets.binding(2),
                worklist.binding(3),
                down_w.binding(4),
                down_s.binding(5),
                sorted_down.binding(6),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 7)},
        );
    }

    pub fn encodeMoeGroupedDownW8A8Nax(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        sorted_act_i8: BufferSlice,
        sorted_act_scales: BufferSlice,
        exp_offsets: BufferSlice,
        worklist: BufferSlice,
        down_w: BufferSlice,
        down_s: BufferSlice,
        sorted_down: BufferSlice,
        m: usize,
        d: usize,
        moe_ff: usize,
        top_k: usize,
        num_experts: usize,
    ) MetalError!void {
        const pipe = &(self.moe_grouped_down_w8a8_nax_pc orelse return error.Metal4Unavailable);
        const params = MoeExpertParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = 0,
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = @intCast(moe_ff / config_mod.HINT8_BLOCK_SIZE),
            .sh_ff_blocks = 0,
        };
        const max_tiles = (m * top_k) / 32 + num_experts;
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast((d + 255) / 256), @intCast(max_tiles), 1 },
            .{ 128, 1, 1 },
            &.{
                sorted_act_i8.binding(0),
                sorted_act_scales.binding(1),
                exp_offsets.binding(2),
                worklist.binding(3),
                down_w.binding(4),
                down_s.binding(5),
                sorted_down.binding(6),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 7)},
        );
    }

    pub fn encodeMoeGroupedGateUpSiluH8Fallback(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x_rot: BufferSlice,
        exp_offsets: BufferSlice,
        sorted_slots: BufferSlice,
        gate_w: BufferSlice,
        gate_s: BufferSlice,
        up_w: BufferSlice,
        up_s: BufferSlice,
        sorted_act: BufferSlice,
        m: usize,
        d: usize,
        moe_ff: usize,
        top_k: usize,
        num_experts: usize,
    ) MetalError!void {
        const params = MoeExpertParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = 0,
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = @intCast(moe_ff / config_mod.HINT8_BLOCK_SIZE),
            .sh_ff_blocks = 0,
        };
        try enc.dispatchThreadgroups(
            &self.moe_grouped_gate_up_silu_h8,
            .{ @intCast((moe_ff + 3) / 4), @intCast(num_experts), 1 },
            .{ 128, 1, 1 },
            &.{
                x_rot.binding(0),
                exp_offsets.binding(1),
                sorted_slots.binding(2),
                gate_w.binding(3),
                gate_s.binding(4),
                up_w.binding(5),
                up_s.binding(6),
                sorted_act.binding(7),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 8)},
        );
    }

    pub fn encodeMoeGroupedDownH8Fallback(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        sorted_act_rot: BufferSlice,
        exp_offsets: BufferSlice,
        down_w: BufferSlice,
        down_s: BufferSlice,
        sorted_down: BufferSlice,
        m: usize,
        d: usize,
        moe_ff: usize,
        top_k: usize,
        num_experts: usize,
    ) MetalError!void {
        const params = MoeExpertParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = 0,
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = @intCast(moe_ff / config_mod.HINT8_BLOCK_SIZE),
            .sh_ff_blocks = 0,
        };
        try enc.dispatchThreadgroups(
            &self.moe_grouped_down_h8,
            .{ @intCast((d + 3) / 4), @intCast(num_experts), 1 },
            .{ 128, 1, 1 },
            &.{
                sorted_act_rot.binding(0),
                exp_offsets.binding(1),
                down_w.binding(2),
                down_s.binding(3),
                sorted_down.binding(4),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 5)},
        );
    }

    pub fn encodeMoeGateUpSiluH4l(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x_rot: BufferSlice,
        topk_idx: BufferSlice,
        gate_w: BufferSlice,
        gate_s: BufferSlice,
        up_w: BufferSlice,
        up_s: BufferSlice,
        act_out: BufferSlice,
        m: usize,
        d: usize,
        moe_ff: usize,
        top_k: usize,
        num_experts: usize,
    ) MetalError!void {
        const params = MoeExpertParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = 0,
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = @intCast(moe_ff / config_mod.HINT8_BLOCK_SIZE),
            .sh_ff_blocks = 0,
        };
        try enc.dispatchThreadgroups(
            &self.moe_gate_up_silu_h4l,
            .{ @intCast((moe_ff + 7) / 8), @intCast(top_k), @intCast(m) },
            .{ 128, 1, 1 },
            &.{
                x_rot.binding(0),
                topk_idx.binding(1),
                gate_w.binding(2),
                gate_s.binding(3),
                up_w.binding(4),
                up_s.binding(5),
                act_out.binding(6),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 7)},
        );
    }

    pub fn encodeMoeTopkGateUpSiluH4l(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x_rot: BufferSlice,
        router_logits: BufferSlice,
        topk_idx: BufferSlice,
        topk_w: BufferSlice,
        gate_w: BufferSlice,
        gate_s: BufferSlice,
        up_w: BufferSlice,
        up_s: BufferSlice,
        act_out: BufferSlice,
        d: usize,
        moe_ff: usize,
        top_k: usize,
        num_experts: usize,
    ) MetalError!void {
        const params = MoeExpertParams{
            .m = 1,
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = 0,
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = @intCast(moe_ff / config_mod.HINT8_BLOCK_SIZE),
            .sh_ff_blocks = 0,
        };
        try enc.dispatchThreadgroups(
            &self.moe_topk_gate_up_silu_h4l,
            .{ @intCast((moe_ff + 7) / 8), @intCast(top_k), 1 },
            .{ 128, 1, 1 },
            &.{
                x_rot.binding(0),
                router_logits.binding(1),
                topk_idx.binding(2),
                topk_w.binding(3),
                gate_w.binding(4),
                gate_s.binding(5),
                up_w.binding(6),
                up_s.binding(7),
                act_out.binding(8),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 9)},
        );
    }

    pub fn encodeMoeDownInjectH4l(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        moe_act_rot: BufferSlice,
        topk_idx: BufferSlice,
        topk_w: BufferSlice,
        down_w: BufferSlice,
        down_s: BufferSlice,
        sh_act_rot: BufferSlice,
        sh_gate: BufferSlice,
        sh_down_w: BufferSlice,
        sh_down_s: BufferSlice,
        hc_inject: BufferSlice,
        hyper: BufferSlice,
        d: usize,
        moe_ff: usize,
        shared_ff: usize,
        top_k: usize,
        num_experts: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = MoeExpertParams{
            .m = 1,
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = @intCast(shared_ff),
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = @intCast(moe_ff / config_mod.HINT8_BLOCK_SIZE),
            .sh_ff_blocks = @intCast(shared_ff / config_mod.HINT8_BLOCK_SIZE),
            .hc_count = @intCast(hc_count),
        };
        try enc.dispatchThreadgroups(
            &self.moe_down_inject_h4l,
            .{ @intCast((d + 7) / 8), 1, 1 },
            .{ 128, 1, 1 },
            &.{
                moe_act_rot.binding(0),
                topk_idx.binding(1),
                topk_w.binding(2),
                down_w.binding(3),
                down_s.binding(4),
                sh_act_rot.binding(5),
                sh_gate.binding(6),
                sh_down_w.binding(7),
                sh_down_s.binding(8),
                hc_inject.binding(9),
                hyper.binding(10),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 11)},
        );
    }

    pub fn encodeMoeGateUpSiluDedupH4l(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x_rot: BufferSlice,
        unique_meta: BufferSlice,
        unique_masks: BufferSlice,
        gate_w: BufferSlice,
        gate_s: BufferSlice,
        up_w: BufferSlice,
        up_s: BufferSlice,
        act_out: BufferSlice,
        m: usize,
        d: usize,
        moe_ff: usize,
        top_k: usize,
        num_experts: usize,
    ) MetalError!void {
        const params = MoeExpertParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = 0,
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = @intCast(moe_ff / config_mod.HINT8_BLOCK_SIZE),
            .sh_ff_blocks = 0,
        };
        if (m == 2) {
            try enc.dispatchThreadgroupsIndirect(
                &self.moe_gate_up_silu_dedup_m2_h4l,
                unique_meta.buffer,
                unique_meta.offset + 148 * @sizeOf(u32),
                .{ 128, 1, 1 },
                &.{
                    x_rot.binding(0),
                    unique_meta.binding(1),
                    unique_masks.binding(2),
                    gate_w.binding(3),
                    gate_s.binding(4),
                    up_w.binding(5),
                    up_s.binding(6),
                    act_out.binding(7),
                },
                &.{BytesBinding.fromValue(MoeExpertParams, &params, 8)},
            );
            return;
        }
        try enc.dispatchThreadgroupsIndirect(
            &self.moe_gate_up_silu_single_h4l,
            unique_meta.buffer,
            unique_meta.offset + 140 * @sizeOf(u32),
            .{ 128, 1, 1 },
            &.{
                x_rot.binding(0),
                unique_meta.binding(1),
                gate_w.binding(2),
                gate_s.binding(3),
                up_w.binding(4),
                up_s.binding(5),
                act_out.binding(6),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 7)},
        );
        try enc.dispatchThreadgroupsIndirect(
            &self.moe_gate_up_silu_dedup_h4l,
            unique_meta.buffer,
            unique_meta.offset + 144 * @sizeOf(u32),
            .{ 128, 1, 1 },
            &.{
                x_rot.binding(0),
                unique_meta.binding(1),
                unique_masks.binding(2),
                gate_w.binding(3),
                gate_s.binding(4),
                up_w.binding(5),
                up_s.binding(6),
                act_out.binding(7),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 8)},
        );
    }

    pub fn encodeMoeDownInjectDedupH4lF16(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        moe_act_rot_f16: BufferSlice,
        unique_meta: BufferSlice,
        unique_masks: BufferSlice,
        topk_w: BufferSlice,
        down_w: BufferSlice,
        down_s: BufferSlice,
        sh_act_rot_f16: BufferSlice,
        sh_gate: BufferSlice,
        sh_down_w: BufferSlice,
        sh_down_s: BufferSlice,
        hc_inject: BufferSlice,
        hyper: BufferSlice,
        m: usize,
        d: usize,
        moe_ff: usize,
        shared_ff: usize,
        top_k: usize,
        num_experts: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = MoeExpertParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = @intCast(shared_ff),
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = @intCast(moe_ff / config_mod.HINT8_BLOCK_SIZE),
            .sh_ff_blocks = @intCast(shared_ff / config_mod.HINT8_BLOCK_SIZE),
            .hc_count = @intCast(hc_count),
        };
        const is_m2 = (m == 2);
        const is_m34 = (m == 3 or m == 4);
        const pipe = if (is_m2)
            &self.moe_down_inject_dedup_m2_h4l_f16
        else if (is_m34)
            &self.moe_down_inject_dedup_m3to4_h4l_f16
        else
            &self.moe_down_inject_dedup_h4l_f16;
        const grid_x: u64 = if (is_m2 or is_m34) @intCast((d + 7) / 8) else @intCast((d + 3) / 4);
        try enc.dispatchThreadgroups(
            pipe,
            .{ grid_x, 1, 1 },
            .{ 128, 1, 1 },
            &.{
                moe_act_rot_f16.binding(0),
                unique_meta.binding(1),
                unique_masks.binding(2),
                topk_w.binding(3),
                down_w.binding(4),
                down_s.binding(5),
                sh_act_rot_f16.binding(6),
                sh_gate.binding(7),
                sh_down_w.binding(8),
                sh_down_s.binding(9),
                hc_inject.binding(10),
                hyper.binding(11),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 12)},
        );
    }

    pub fn encodeMoeGroupedGateUpSiluW4A8NaxIndirect(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        sorted_x_i8: BufferSlice,
        sorted_x_scales: BufferSlice,
        exp_offsets: BufferSlice,
        worklist: BufferSlice,
        gate_w: BufferSlice,
        gate_s: BufferSlice,
        up_w: BufferSlice,
        up_s: BufferSlice,
        sorted_act: BufferSlice,
        m: usize,
        d: usize,
        moe_ff: usize,
        top_k: usize,
        num_experts: usize,
    ) MetalError!void {
        const pipe = &(self.moe_grouped_gate_up_silu_w4a8_nax orelse return error.Metal4Unavailable);
        const params = MoeExpertParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = 0,
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = @intCast(moe_ff / config_mod.HINT8_BLOCK_SIZE),
            .sh_ff_blocks = 0,
        };
        try enc.dispatchThreadgroupsIndirect(
            pipe,
            exp_offsets.buffer,
            exp_offsets.offset + moeBucketSortIndirectOffset(num_experts, 1),
            .{ 128, 1, 1 },
            &.{
                sorted_x_i8.binding(0),
                sorted_x_scales.binding(1),
                exp_offsets.binding(2),
                worklist.binding(3),
                gate_w.binding(4),
                gate_s.binding(5),
                up_w.binding(6),
                up_s.binding(7),
                sorted_act.binding(8),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 9)},
        );
    }

    pub fn encodeMoeGroupedDownW4A8NaxIndirect(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        sorted_act_i8: BufferSlice,
        sorted_act_scales: BufferSlice,
        exp_offsets: BufferSlice,
        worklist: BufferSlice,
        down_w: BufferSlice,
        down_s: BufferSlice,
        sorted_down: BufferSlice,
        m: usize,
        d: usize,
        moe_ff: usize,
        top_k: usize,
        num_experts: usize,
    ) MetalError!void {
        const pipe = &(self.moe_grouped_down_w4a8_nax orelse return error.Metal4Unavailable);
        const params = MoeExpertParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = 0,
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = @intCast(moe_ff / config_mod.HINT8_BLOCK_SIZE),
            .sh_ff_blocks = 0,
        };
        try enc.dispatchThreadgroupsIndirect(
            pipe,
            exp_offsets.buffer,
            exp_offsets.offset + moeBucketSortIndirectOffset(num_experts, 2),
            .{ 128, 1, 1 },
            &.{
                sorted_act_i8.binding(0),
                sorted_act_scales.binding(1),
                exp_offsets.binding(2),
                worklist.binding(3),
                down_w.binding(4),
                down_s.binding(5),
                sorted_down.binding(6),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 7)},
        );
    }

    pub fn encodeMoeGroupedGateUpSiluH4lFallback(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x_rot: BufferSlice,
        exp_offsets: BufferSlice,
        sorted_slots: BufferSlice,
        gate_w: BufferSlice,
        gate_s: BufferSlice,
        up_w: BufferSlice,
        up_s: BufferSlice,
        sorted_act: BufferSlice,
        m: usize,
        d: usize,
        moe_ff: usize,
        top_k: usize,
        num_experts: usize,
    ) MetalError!void {
        const params = MoeExpertParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = 0,
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = @intCast(moe_ff / config_mod.HINT8_BLOCK_SIZE),
            .sh_ff_blocks = 0,
        };
        try enc.dispatchThreadgroups(
            &self.moe_grouped_gate_up_silu_h4l,
            .{ @intCast((moe_ff + 3) / 4), @intCast(num_experts), 1 },
            .{ 128, 1, 1 },
            &.{
                x_rot.binding(0),
                exp_offsets.binding(1),
                sorted_slots.binding(2),
                gate_w.binding(3),
                gate_s.binding(4),
                up_w.binding(5),
                up_s.binding(6),
                sorted_act.binding(7),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 8)},
        );
    }

    pub fn encodeMoeGroupedDownH4lFallback(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        sorted_act_rot: BufferSlice,
        exp_offsets: BufferSlice,
        down_w: BufferSlice,
        down_s: BufferSlice,
        sorted_down: BufferSlice,
        m: usize,
        d: usize,
        moe_ff: usize,
        top_k: usize,
        num_experts: usize,
    ) MetalError!void {
        const params = MoeExpertParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = 0,
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = @intCast(moe_ff / config_mod.HINT8_BLOCK_SIZE),
            .sh_ff_blocks = 0,
        };
        try enc.dispatchThreadgroups(
            &self.moe_grouped_down_h4l,
            .{ @intCast((d + 3) / 4), @intCast(num_experts), 1 },
            .{ 128, 1, 1 },
            &.{
                sorted_act_rot.binding(0),
                exp_offsets.binding(1),
                down_w.binding(2),
                down_s.binding(3),
                sorted_down.binding(4),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 5)},
        );
    }

    pub fn encodeMoeGatherReduceHcInjectF16(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        sorted_down_f16: BufferSlice,
        slot_to_sorted: BufferSlice,
        topk_w: BufferSlice,
        sh_down_out: BufferSlice,
        sh_gate: BufferSlice,
        hc_inject: BufferSlice,
        hyper: BufferSlice,
        m: usize,
        d: usize,
        top_k: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = MoeExpertParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .moe_ff = 0,
            .shared_ff = 0,
            .top_k = @intCast(top_k),
            .num_experts = 0,
            .d_blocks = 0,
            .ff_blocks = 0,
            .sh_ff_blocks = 0,
            .hc_count = @intCast(hc_count),
        };
        const gx: u64 = @intCast((d + 3) / 4);
        const tg_x: u64 = @min(gx, 256);
        try enc.dispatchThreads(
            &self.moe_gather_reduce_hc_inject_f16,
            .{ gx, @intCast(m), 1 },
            .{ tg_x, 1, 1 },
            &.{
                sorted_down_f16.binding(0),
                slot_to_sorted.binding(1),
                topk_w.binding(2),
                sh_down_out.binding(3),
                sh_gate.binding(4),
                hc_inject.binding(5),
                hyper.binding(6),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 7)},
        );
    }

    pub fn encodeMoeGatherReduceHcInjectF16Hyper(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        sorted_down_f16: BufferSlice,
        slot_to_sorted: BufferSlice,
        topk_w: BufferSlice,
        sh_down_out: BufferSlice,
        sh_gate: BufferSlice,
        hc_inject: BufferSlice,
        hyper_f16: BufferSlice,
        m: usize,
        d: usize,
        top_k: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = MoeExpertParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .moe_ff = 0,
            .shared_ff = 0,
            .top_k = @intCast(top_k),
            .num_experts = 0,
            .d_blocks = 0,
            .ff_blocks = 0,
            .sh_ff_blocks = 0,
            .hc_count = @intCast(hc_count),
        };
        const gx: u64 = @intCast((d + 3) / 4);
        const tg_x: u64 = @min(gx, 256);
        try enc.dispatchThreads(
            &self.moe_gather_reduce_hc_inject_f16_hyper,
            .{ gx, @intCast(m), 1 },
            .{ tg_x, 1, 1 },
            &.{
                sorted_down_f16.binding(0),
                slot_to_sorted.binding(1),
                topk_w.binding(2),
                sh_down_out.binding(3),
                sh_gate.binding(4),
                hc_inject.binding(5),
                hyper_f16.binding(6),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 7)},
        );
    }

    pub fn encodeQsaPrepQ(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        q_gate: BufferSlice,
        q_norm: BufferSlice,
        q_out: BufferSlice,
        gate_out: BufferSlice,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        pos_offset: usize,
        rope_theta: f32,
        eps: f32,
        mrope: MropeSpec,
    ) MetalError!void {
        const params = QsaPrepParams{
            .seq_len = @intCast(seq_len),
            .n_heads = @intCast(n_heads),
            .n_kv_heads = 0,
            .head_dim = @intCast(head_dim),
            .rotary_dim = @intCast(rotary_dim),
            .pos_offset = @intCast(pos_offset),
            .rope_theta = rope_theta,
            .eps = eps,
            .use_mrope = if (mrope.pos_thw != null) 1 else 0,
            .mrope_interleaved = if (mrope.interleaved) 1 else 0,
            .mrope_sec_t = @intCast(mrope.section[0]),
            .mrope_sec_h = @intCast(mrope.section[1]),
            .mrope_sec_w = @intCast(mrope.section[2]),
        };
        const pos_slice = mrope.pos_thw orelse q_out;
        try enc.dispatchThreadgroups(
            &self.qsa_prep_q_bf16,
            .{ @intCast(n_heads), @intCast(seq_len), 1 },
            .{ 32, 1, 1 },
            &.{ q_gate.binding(0), q_norm.binding(1), q_out.binding(2), gate_out.binding(3), pos_slice.binding(4) },
            &.{BytesBinding.fromValue(QsaPrepParams, &params, 5)},
        );
    }

    pub fn encodeQsaPrepK(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        k: BufferSlice,
        k_norm: BufferSlice,
        seq_len: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        pos_offset: usize,
        rope_theta: f32,
        eps: f32,
        mrope: MropeSpec,
    ) MetalError!void {
        const params = QsaPrepParams{
            .seq_len = @intCast(seq_len),
            .n_heads = 0,
            .n_kv_heads = @intCast(n_kv_heads),
            .head_dim = @intCast(head_dim),
            .rotary_dim = @intCast(rotary_dim),
            .pos_offset = @intCast(pos_offset),
            .rope_theta = rope_theta,
            .eps = eps,
            .use_mrope = if (mrope.pos_thw != null) 1 else 0,
            .mrope_interleaved = if (mrope.interleaved) 1 else 0,
            .mrope_sec_t = @intCast(mrope.section[0]),
            .mrope_sec_h = @intCast(mrope.section[1]),
            .mrope_sec_w = @intCast(mrope.section[2]),
        };
        const pos_slice = mrope.pos_thw orelse k;
        try enc.dispatchThreadgroups(
            &self.qsa_prep_k_bf16,
            .{ @intCast(n_kv_heads), @intCast(seq_len), 1 },
            .{ 32, 1, 1 },
            &.{ k.binding(0), k_norm.binding(1), pos_slice.binding(2) },
            &.{BytesBinding.fromValue(QsaPrepParams, &params, 3)},
        );
    }

    pub fn encodeQsaIndexerPrep(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        idx_qk: BufferSlice,
        q_norm: BufferSlice,
        iq_out: BufferSlice,
        raw_k_cache: BufferSlice,
        seq_len: usize,
        idx_n_heads: usize,
        idx_head_dim: usize,
        rotary_dim: usize,
        pos_offset: usize,
        rope_pos_offset: usize,
        rope_theta: f32,
        eps: f32,
        mrope: MropeSpec,
    ) MetalError!void {
        const params = QsaIndexerParams{
            .seq_len = @intCast(seq_len),
            .idx_n_heads = @intCast(idx_n_heads),
            .idx_head_dim = @intCast(idx_head_dim),
            .rotary_dim = @intCast(rotary_dim),
            .compress_ratio = 0,
            .block_topk = 0,
            .pos_offset = @intCast(pos_offset),
            .kv_len = 0,
            .first_blk = 0,
            .num_new_blks = 0,
            .rope_theta = rope_theta,
            .eps = eps,
            .rope_pos_offset = @intCast(rope_pos_offset),
            .use_mrope = if (mrope.pos_thw != null) 1 else 0,
            .mrope_interleaved = if (mrope.interleaved) 1 else 0,
            .mrope_sec_t = @intCast(mrope.section[0]),
            .mrope_sec_h = @intCast(mrope.section[1]),
            .mrope_sec_w = @intCast(mrope.section[2]),
        };
        const pos_slice = mrope.pos_thw orelse iq_out;
        try enc.dispatchThreadgroups(
            &self.qsa_indexer_prep,
            .{ @intCast(idx_n_heads + 1), @intCast(seq_len), 1 },
            .{ 32, 1, 1 },
            &.{ idx_qk.binding(0), q_norm.binding(1), iq_out.binding(2), raw_k_cache.binding(3), pos_slice.binding(4) },
            &.{BytesBinding.fromValue(QsaIndexerParams, &params, 5)},
        );
    }

    pub fn encodeCopyF16Rows(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        src: BufferSlice,
        dst: BufferSlice,
        src_row_off: usize,
        dst_row_off: usize,
        n_rows: usize,
        row_elems: usize,
    ) MetalError!void {
        if (n_rows == 0 or row_elems == 0) return;
        const params = [4]u32{
            @intCast(src_row_off),
            @intCast(dst_row_off),
            @intCast(n_rows),
            @intCast(row_elems),
        };
        try enc.dispatchThreadgroups(
            &self.copy_f16_rows,
            .{ 1, @intCast(n_rows), 1 },
            .{ 32, 1, 1 },
            &.{ src.binding(0), dst.binding(1) },
            &.{BytesBinding.fromValue([4]u32, &params, 2)},
        );
    }

    pub fn encodeQsaUpdateBlockKeys(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        raw_k_cache: BufferSlice,
        k_norm: BufferSlice,
        block_k_cache: BufferSlice,
        idx_head_dim: usize,
        rotary_dim: usize,
        compress_ratio: usize,
        first_blk: usize,
        num_new_blks: usize,
        rope_theta: f32,
        eps: f32,
    ) MetalError!void {
        if (num_new_blks == 0) return;
        const params = QsaIndexerParams{
            .seq_len = 0,
            .idx_n_heads = 0,
            .idx_head_dim = @intCast(idx_head_dim),
            .rotary_dim = @intCast(rotary_dim),
            .compress_ratio = @intCast(compress_ratio),
            .block_topk = 0,
            .pos_offset = 0,
            .kv_len = 0,
            .first_blk = @intCast(first_blk),
            .num_new_blks = @intCast(num_new_blks),
            .rope_theta = rope_theta,
            .eps = eps,
        };
        try enc.dispatchThreadgroups(
            &self.qsa_update_block_keys,
            .{ @intCast(num_new_blks), 1, 1 },
            .{ 32, 1, 1 },
            &.{ raw_k_cache.binding(0), k_norm.binding(1), block_k_cache.binding(2) },
            &.{BytesBinding.fromValue(QsaIndexerParams, &params, 3)},
        );
    }

    pub fn encodeQsaScoreBlocksOnly(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        iq: BufferSlice,
        block_k_cache: BufferSlice,
        scores_buf: BufferSlice,
        seq_len: usize,
        idx_n_heads: usize,
        idx_head_dim: usize,
        compress_ratio: usize,
        block_topk: usize,
        pos_offset: usize,
        kv_len: usize,
    ) MetalError!void {
        const max_complete = kv_len / compress_ratio;
        if (max_complete == 0) return;
        const params = QsaIndexerParams{
            .seq_len = @intCast(seq_len),
            .idx_n_heads = @intCast(idx_n_heads),
            .idx_head_dim = @intCast(idx_head_dim),
            .rotary_dim = 0,
            .compress_ratio = @intCast(compress_ratio),
            .block_topk = @intCast(block_topk),
            .pos_offset = @intCast(pos_offset),
            .kv_len = @intCast(kv_len),
            .first_blk = 0,
            .num_new_blks = 0,
            .rope_theta = 0.0,
            .eps = 0.0,
        };
        if (seq_len >= 8 and max_complete >= 16 and idx_head_dim <= 128 and self.qsa_score_blocks_nax != null) {
            try enc.dispatchThreadgroups(
                &self.qsa_score_blocks_nax.?,
                .{ @intCast((max_complete + 63) / 64), @intCast((seq_len + 31) / 32), 1 },
                .{ 128, 1, 1 },
                &.{ iq.binding(0), block_k_cache.binding(1), scores_buf.binding(2) },
                &.{BytesBinding.fromValue(QsaIndexerParams, &params, 3)},
            );
        } else if (seq_len >= 2 and seq_len <= 8 and idx_head_dim == 128 and idx_n_heads == 4) {
            try enc.dispatchThreadgroups(
                &self.qsa_score_blocks_batched_hd128,
                .{ @intCast((max_complete + 3) / 4), 1, 1 },
                .{ 128, 1, 1 },
                &.{ iq.binding(0), block_k_cache.binding(1), scores_buf.binding(2) },
                &.{BytesBinding.fromValue(QsaIndexerParams, &params, 3)},
            );
        } else {
            try enc.dispatchThreadgroups(
                &self.qsa_score_blocks,
                .{ @intCast((max_complete + 3) / 4), @intCast(seq_len), 1 },
                .{ 128, 1, 1 },
                &.{ iq.binding(0), block_k_cache.binding(1), scores_buf.binding(2) },
                &.{BytesBinding.fromValue(QsaIndexerParams, &params, 3)},
            );
        }
    }

    pub fn encodeQsaSelectTopkOnly(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        scores_buf: BufferSlice,
        sel_blocks: BufferSlice,
        num_selected: BufferSlice,
        seq_len: usize,
        idx_n_heads: usize,
        idx_head_dim: usize,
        compress_ratio: usize,
        block_topk: usize,
        pos_offset: usize,
        kv_len: usize,
    ) MetalError!void {
        const params = QsaIndexerParams{
            .seq_len = @intCast(seq_len),
            .idx_n_heads = @intCast(idx_n_heads),
            .idx_head_dim = @intCast(idx_head_dim),
            .rotary_dim = 0,
            .compress_ratio = @intCast(compress_ratio),
            .block_topk = @intCast(block_topk),
            .pos_offset = @intCast(pos_offset),
            .kv_len = @intCast(kv_len),
            .first_blk = 0,
            .num_new_blks = 0,
            .rope_theta = 0.0,
            .eps = 0.0,
        };
        try enc.dispatchThreadgroups(
            &self.qsa_select_topk,
            .{ @intCast(seq_len), 1, 1 },
            .{ 256, 1, 1 },
            &.{ scores_buf.binding(0), sel_blocks.binding(1), num_selected.binding(2) },
            &.{BytesBinding.fromValue(QsaIndexerParams, &params, 3)},
        );
    }

    pub fn encodeQsaSelectTopkMulti(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        scores_buf: BufferSlice,
        part_blks: BufferSlice,
        part_scores: BufferSlice,
        part_counts: BufferSlice,
        sel_blocks: BufferSlice,
        num_selected: BufferSlice,
        seq_len: usize,
        idx_n_heads: usize,
        idx_head_dim: usize,
        compress_ratio: usize,
        block_topk: usize,
        pos_offset: usize,
        kv_len: usize,
    ) MetalError!void {
        const params = QsaIndexerParams{
            .seq_len = @intCast(seq_len),
            .idx_n_heads = @intCast(idx_n_heads),
            .idx_head_dim = @intCast(idx_head_dim),
            .rotary_dim = 0,
            .compress_ratio = @intCast(compress_ratio),
            .block_topk = @intCast(block_topk),
            .pos_offset = @intCast(pos_offset),
            .kv_len = @intCast(kv_len),
            .first_blk = 0,
            .num_new_blks = 0,
            .rope_theta = 0.0,
            .eps = 0.0,
        };
        try enc.dispatchThreadgroups(
            &self.qsa_select_topk_multi_stage1,
            .{ @intCast(QSA_TOPK_MULTI_SPLITS), @intCast(seq_len), 1 },
            .{ 256, 1, 1 },
            &.{ scores_buf.binding(0), part_blks.binding(1), part_scores.binding(2), part_counts.binding(3) },
            &.{BytesBinding.fromValue(QsaIndexerParams, &params, 4)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.qsa_select_topk_multi_stage2,
            .{ 1, @intCast(seq_len), 1 },
            .{ 256, 1, 1 },
            &.{
                part_blks.binding(0),
                part_scores.binding(1),
                part_counts.binding(2),
                sel_blocks.binding(3),
                num_selected.binding(4),
            },
            &.{BytesBinding.fromValue(QsaIndexerParams, &params, 5)},
        );
    }

    pub fn encodeQsaScoreAndSelect(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        iq: BufferSlice,
        block_k_cache: BufferSlice,
        scores_buf: BufferSlice,
        sel_blocks: BufferSlice,
        num_selected: BufferSlice,
        seq_len: usize,
        idx_n_heads: usize,
        idx_head_dim: usize,
        compress_ratio: usize,
        block_topk: usize,
        pos_offset: usize,
        kv_len: usize,
    ) MetalError!void {
        const max_complete = kv_len / compress_ratio;
        if (max_complete > 0) {
            try self.encodeQsaScoreBlocksOnly(
                enc,
                iq,
                block_k_cache,
                scores_buf,
                seq_len,
                idx_n_heads,
                idx_head_dim,
                compress_ratio,
                block_topk,
                pos_offset,
                kv_len,
            );
            enc.memoryBarrier();
        }
        try self.encodeQsaSelectTopkOnly(
            enc,
            scores_buf,
            sel_blocks,
            num_selected,
            seq_len,
            idx_n_heads,
            idx_head_dim,
            compress_ratio,
            block_topk,
            pos_offset,
            kv_len,
        );
    }

    pub fn encodeQsaKvWriteI8G64(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        k_in: BufferSlice,
        v_in: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        seq_len: usize,
        n_kv_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        max_seq: usize,
    ) MetalError!void {
        const n_groups: usize = (head_dim + 63) / 64;
        const params = QsaKvWriteParams{
            .seq_len = @intCast(seq_len),
            .n_kv_heads = @intCast(n_kv_heads),
            .head_dim = @intCast(head_dim),
            .pos_offset = @intCast(pos_offset),
            .max_seq = @intCast(max_seq),
            .n_groups = @intCast(n_groups),
        };
        try enc.dispatchThreadgroups(
            &self.qsa_kv_write_i8_g64,
            .{ @intCast(n_kv_heads), @intCast(seq_len), 1 },
            .{ @as(u64, @intCast(n_groups)) * 32, 1, 1 },
            &.{
                k_in.binding(0),
                v_in.binding(1),
                k_cache.binding(2),
                v_cache.binding(3),
                k_scales.binding(4),
                v_scales.binding(5),
            },
            &.{BytesBinding.fromValue(QsaKvWriteParams, &params, 6)},
        );
    }

    pub fn encodeQsaKvWriteI8G64MFlash(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        k_in: BufferSlice,
        v_in: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        blk_to_slot: BufferSlice,
        seq_len: usize,
        n_kv_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        hot_seq_cap: usize,
    ) MetalError!void {
        const n_groups: usize = (head_dim + 63) / 64;
        const params = QsaKvWriteParams{
            .seq_len = @intCast(seq_len),
            .n_kv_heads = @intCast(n_kv_heads),
            .head_dim = @intCast(head_dim),
            .pos_offset = @intCast(pos_offset),
            .max_seq = @intCast(hot_seq_cap),
            .n_groups = @intCast(n_groups),
        };
        try enc.dispatchThreadgroups(
            &self.qsa_kv_write_i8_g64_mflash,
            .{ @intCast(n_kv_heads), @intCast(seq_len), 1 },
            .{ @as(u64, @intCast(n_groups)) * 32, 1, 1 },
            &.{
                k_in.binding(0),
                v_in.binding(1),
                k_cache.binding(2),
                v_cache.binding(3),
                k_scales.binding(4),
                v_scales.binding(5),
                blk_to_slot.binding(6),
            },
            &.{BytesBinding.fromValue(QsaKvWriteParams, &params, 7)},
        );
    }

    pub fn encodeQsaKvWriteF32MFlash(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        k_in: BufferSlice,
        v_in: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        blk_to_slot: BufferSlice,
        seq_len: usize,
        n_kv_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        hot_seq_cap: usize,
    ) MetalError!void {
        const params = QsaKvWriteParams{
            .seq_len = @intCast(seq_len),
            .n_kv_heads = @intCast(n_kv_heads),
            .head_dim = @intCast(head_dim),
            .pos_offset = @intCast(pos_offset),
            .max_seq = @intCast(hot_seq_cap),
            .n_groups = 1,
        };
        try enc.dispatchThreadgroups(
            &self.qsa_kv_write_f32_mflash,
            .{ @intCast(n_kv_heads), @intCast(seq_len), 1 },
            .{ 32, 1, 1 },
            &.{
                k_in.binding(0),
                v_in.binding(1),
                k_cache.binding(2),
                v_cache.binding(3),
                blk_to_slot.binding(4),
            },
            &.{BytesBinding.fromValue(QsaKvWriteParams, &params, 5)},
        );
    }

    pub fn encodeQsaPrepKKvWriteI8G64(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        k_in: BufferSlice,
        v_in: BufferSlice,
        k_norm: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        seq_len: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        kv_pos_offset: usize,
        rope_pos_offset: usize,
        max_seq: usize,
        rope_theta: f32,
        eps: f32,
        mrope: MropeSpec,
    ) MetalError!void {
        const params = QsaPrepKKvWriteParams{
            .seq_len = @intCast(seq_len),
            .n_kv_heads = @intCast(n_kv_heads),
            .head_dim = @intCast(head_dim),
            .rotary_dim = @intCast(rotary_dim),
            .kv_pos_offset = @intCast(kv_pos_offset),
            .rope_pos_offset = @intCast(rope_pos_offset),
            .max_seq = @intCast(max_seq),
            .use_mrope = if (mrope.pos_thw != null) 1 else 0,
            .mrope_interleaved = if (mrope.interleaved) 1 else 0,
            .mrope_sec_t = @intCast(mrope.section[0]),
            .mrope_sec_h = @intCast(mrope.section[1]),
            .mrope_sec_w = @intCast(mrope.section[2]),
            .rope_theta = rope_theta,
            .eps = eps,
        };
        const pos_slice = mrope.pos_thw orelse k_in;
        try enc.dispatchThreadgroups(
            &self.qsa_prep_k_kv_write_i8_g64,
            .{ @intCast(n_kv_heads), @intCast(seq_len), 1 },
            .{ 128, 1, 1 },
            &.{
                k_in.binding(0),
                v_in.binding(1),
                k_norm.binding(2),
                k_cache.binding(3),
                v_cache.binding(4),
                k_scales.binding(5),
                v_scales.binding(6),
                pos_slice.binding(7),
            },
            &.{BytesBinding.fromValue(QsaPrepKKvWriteParams, &params, 8)},
        );
    }

    pub fn encodeQsaPrepKKvWriteI8G64MFlash(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        k_in: BufferSlice,
        v_in: BufferSlice,
        k_norm: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        blk_to_slot: BufferSlice,
        seq_len: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        kv_pos_offset: usize,
        rope_pos_offset: usize,
        hot_seq_cap: usize,
        rope_theta: f32,
        eps: f32,
        mrope: MropeSpec,
    ) MetalError!void {
        const params = QsaPrepKKvWriteParams{
            .seq_len = @intCast(seq_len),
            .n_kv_heads = @intCast(n_kv_heads),
            .head_dim = @intCast(head_dim),
            .rotary_dim = @intCast(rotary_dim),
            .kv_pos_offset = @intCast(kv_pos_offset),
            .rope_pos_offset = @intCast(rope_pos_offset),
            .max_seq = @intCast(hot_seq_cap),
            .use_mrope = if (mrope.pos_thw != null) 1 else 0,
            .mrope_interleaved = if (mrope.interleaved) 1 else 0,
            .mrope_sec_t = @intCast(mrope.section[0]),
            .mrope_sec_h = @intCast(mrope.section[1]),
            .mrope_sec_w = @intCast(mrope.section[2]),
            .rope_theta = rope_theta,
            .eps = eps,
        };
        const pos_slice = mrope.pos_thw orelse k_in;
        try enc.dispatchThreadgroups(
            &self.qsa_prep_k_kv_write_i8_g64_mflash,
            .{ @intCast(n_kv_heads), @intCast(seq_len), 1 },
            .{ 128, 1, 1 },
            &.{
                k_in.binding(0),
                v_in.binding(1),
                k_norm.binding(2),
                k_cache.binding(3),
                v_cache.binding(4),
                k_scales.binding(5),
                v_scales.binding(6),
                pos_slice.binding(7),
                blk_to_slot.binding(8),
            },
            &.{BytesBinding.fromValue(QsaPrepKKvWriteParams, &params, 9)},
        );
    }

    pub fn encodeQsaBuildBlockUnion(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        sel_blocks: BufferSlice,
        num_selected: BufferSlice,
        union_blks: BufferSlice,
        union_counts: BufferSlice,
        q_len: usize,
        max_selected: usize,
        bq: usize,
    ) MetalError!void {
        const params = QsaUnionParams{
            .q_len = @intCast(q_len),
            .max_selected = @intCast(max_selected),
            .bq = @intCast(bq),
            .max_union = @intCast(bq * max_selected),
        };
        const num_groups = (q_len + bq - 1) / bq;
        try enc.dispatchThreadgroups(
            &self.qsa_build_block_union,
            .{ @intCast(num_groups), 1, 1 },
            .{ 128, 1, 1 },
            &.{
                sel_blocks.binding(0),
                num_selected.binding(1),
                union_blks.binding(2),
                union_counts.binding(3),
            },
            &.{BytesBinding.fromValue(QsaUnionParams, &params, 4)},
        );
    }

    pub fn qsaBatchedQFactor(n_heads: usize, n_kv_heads: usize) usize {
        if (n_kv_heads == 0 or (n_heads % n_kv_heads) != 0) return 0;
        const gqa = n_heads / n_kv_heads;
        if (gqa == 0 or gqa > 16) return 0;
        return @min(@as(usize, 4), 32 / gqa);
    }

    pub fn canUseQsaSdpaPrefillGqaNaxBq4(
        self: *const Qwen4KernelLib,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        compress_ratio: usize,
        max_selected: usize,
        is_i8: bool,
    ) bool {
        const bq = qsaBatchedQFactor(n_heads, n_kv_heads);
        if (bq < 2 or head_dim == 0 or head_dim > 256) return false;
        if (compress_ratio == 0 or compress_ratio > 16 or (16 % compress_ratio) != 0) return false;
        if (bq * max_selected > 2056) return false;
        return if (is_i8) self.qsa_sdpa_prefill_gqa_nax_bq4_i8 != null else self.qsa_sdpa_prefill_gqa_nax_bq4_f32 != null;
    }

    pub fn canUseQsaSdpaPrefillGqaNaxBq4MFlash(
        self: *const Qwen4KernelLib,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        compress_ratio: usize,
        max_selected: usize,
        is_i8: bool,
    ) bool {
        const bq = qsaBatchedQFactor(n_heads, n_kv_heads);
        if (bq < 2 or head_dim == 0 or head_dim > 256) return false;
        if (compress_ratio == 0 or compress_ratio > 16 or (16 % compress_ratio) != 0) return false;
        if (bq * max_selected > 2056) return false;
        return if (is_i8) self.qsa_sdpa_prefill_gqa_nax_bq4_i8_mflash != null else self.qsa_sdpa_prefill_gqa_nax_bq4_f32_mflash != null;
    }

    pub fn canUseQsaSdpaDensePrefillGqaNax(
        self: *const Qwen4KernelLib,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        is_i8: bool,
    ) bool {
        const bq = qsaBatchedQFactor(n_heads, n_kv_heads);
        if (bq < 1 or head_dim == 0 or head_dim > 256) return false;
        return if (is_i8) self.qsa_sdpa_dense_prefill_gqa_nax_i8 != null else self.qsa_sdpa_dense_prefill_gqa_nax_f32 != null;
    }

    pub fn canUseQsaSdpaDensePrefillGqaNaxMFlash(
        self: *const Qwen4KernelLib,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        is_i8: bool,
    ) bool {
        const bq = qsaBatchedQFactor(n_heads, n_kv_heads);
        if (bq < 1 or head_dim == 0 or head_dim > 256) return false;
        return if (is_i8) self.qsa_sdpa_dense_prefill_gqa_nax_i8_mflash != null else self.qsa_sdpa_dense_prefill_gqa_nax_f32_mflash != null;
    }

    pub fn encodeQsaSdpaPrefillGqaNaxBq4(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        k_scales: ?BufferSlice,
        v_scales: ?BufferSlice,
        union_blks: BufferSlice,
        union_counts: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        compress_ratio: usize,
        max_seq: usize,
        max_union: usize,
        bq: usize,
    ) MetalError!void {
        const params = QsaSdpaParams{
            .q_len = @intCast(q_len),
            .kv_len = @intCast(kv_len),
            .n_heads = @intCast(n_heads),
            .n_kv_heads = @intCast(n_kv_heads),
            .head_dim = @intCast(head_dim),
            .q_pos_offset = @intCast(q_pos_offset),
            .compress_ratio = @intCast(compress_ratio),
            .max_seq = @intCast(max_seq),
            .max_selected = @intCast(max_union),
            .num_splits = 1,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
            ._pad = @intCast(bq),
        };
        const num_groups = (q_len + bq - 1) / bq;
        if (k_scales != null and v_scales != null) {
            const pipe = &(self.qsa_sdpa_prefill_gqa_nax_bq4_i8 orelse return error.Metal4Unavailable);
            try enc.dispatchThreadgroups(
                pipe,
                .{ @intCast(n_kv_heads), @intCast(num_groups), 1 },
                .{ 128, 1, 1 },
                &.{
                    q.binding(0),
                    k_cache.binding(1),
                    v_cache.binding(2),
                    k_scales.?.binding(3),
                    v_scales.?.binding(4),
                    union_blks.binding(5),
                    union_counts.binding(6),
                    out.binding(7),
                },
                &.{BytesBinding.fromValue(QsaSdpaParams, &params, 8)},
            );
        } else {
            const pipe = &(self.qsa_sdpa_prefill_gqa_nax_bq4_f32 orelse return error.Metal4Unavailable);
            try enc.dispatchThreadgroups(
                pipe,
                .{ @intCast(n_kv_heads), @intCast(num_groups), 1 },
                .{ 128, 1, 1 },
                &.{
                    q.binding(0),
                    k_cache.binding(1),
                    v_cache.binding(2),
                    union_blks.binding(3),
                    union_counts.binding(4),
                    out.binding(5),
                },
                &.{BytesBinding.fromValue(QsaSdpaParams, &params, 6)},
            );
        }
    }

    pub fn encodeQsaSdpaPrefillGqaNaxBq4MFlash(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        k_scales: ?BufferSlice,
        v_scales: ?BufferSlice,
        union_blks: BufferSlice,
        union_counts: BufferSlice,
        out: BufferSlice,
        blk_to_slot: BufferSlice,
        resume_ml: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        compress_ratio: usize,
        hot_seq_cap: usize,
        max_union: usize,
        bq: usize,
        grp_count: usize,
        resume_params: MFlashResumeParams,
    ) MetalError!void {
        const params = QsaSdpaParams{
            .q_len = @intCast(q_len),
            .kv_len = @intCast(kv_len),
            .n_heads = @intCast(n_heads),
            .n_kv_heads = @intCast(n_kv_heads),
            .head_dim = @intCast(head_dim),
            .q_pos_offset = @intCast(q_pos_offset),
            .compress_ratio = @intCast(compress_ratio),
            .max_seq = @intCast(hot_seq_cap),
            .max_selected = @intCast(max_union),
            .num_splits = 1,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
            ._pad = @intCast(bq),
            .step_start = @intCast(resume_params.step_start),
            .step_end = @intCast(resume_params.step_end),
            .resume_mode = resume_params.resume_mode,
            .split_start = @intCast(resume_params.split_start),
        };
        if (k_scales != null and v_scales != null) {
            const pipe = &(self.qsa_sdpa_prefill_gqa_nax_bq4_i8_mflash orelse return error.Metal4Unavailable);
            try enc.dispatchThreadgroups(
                pipe,
                .{ @intCast(n_kv_heads), @intCast(grp_count), 1 },
                .{ 128, 1, 1 },
                &.{
                    q.binding(0),
                    k_cache.binding(1),
                    v_cache.binding(2),
                    k_scales.?.binding(3),
                    v_scales.?.binding(4),
                    union_blks.binding(5),
                    union_counts.binding(6),
                    out.binding(7),
                    blk_to_slot.binding(8),
                    resume_ml.binding(9),
                },
                &.{BytesBinding.fromValue(QsaSdpaParams, &params, 10)},
            );
        } else {
            const pipe = &(self.qsa_sdpa_prefill_gqa_nax_bq4_f32_mflash orelse return error.Metal4Unavailable);
            try enc.dispatchThreadgroups(
                pipe,
                .{ @intCast(n_kv_heads), @intCast(grp_count), 1 },
                .{ 128, 1, 1 },
                &.{
                    q.binding(0),
                    k_cache.binding(1),
                    v_cache.binding(2),
                    union_blks.binding(3),
                    union_counts.binding(4),
                    out.binding(5),
                    blk_to_slot.binding(6),
                    resume_ml.binding(7),
                },
                &.{BytesBinding.fromValue(QsaSdpaParams, &params, 8)},
            );
        }
    }

    pub fn encodeQsaSdpaDensePrefillGqaNax(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        k_scales: ?BufferSlice,
        v_scales: ?BufferSlice,
        out: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        max_seq: usize,
        bq: usize,
    ) MetalError!void {
        const params = QsaSdpaParams{
            .q_len = @intCast(q_len),
            .kv_len = @intCast(kv_len),
            .n_heads = @intCast(n_heads),
            .n_kv_heads = @intCast(n_kv_heads),
            .head_dim = @intCast(head_dim),
            .q_pos_offset = @intCast(q_pos_offset),
            .compress_ratio = 1,
            .max_seq = @intCast(max_seq),
            .max_selected = 0,
            .num_splits = 1,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
            ._pad = @intCast(bq),
        };
        const num_groups = (q_len + bq - 1) / bq;
        if (k_scales != null and v_scales != null) {
            const pipe = &(self.qsa_sdpa_dense_prefill_gqa_nax_i8 orelse return error.Metal4Unavailable);
            try enc.dispatchThreadgroups(
                pipe,
                .{ @intCast(n_kv_heads), @intCast(num_groups), 1 },
                .{ 128, 1, 1 },
                &.{
                    q.binding(0),
                    k_cache.binding(1),
                    v_cache.binding(2),
                    k_scales.?.binding(3),
                    v_scales.?.binding(4),
                    out.binding(5),
                },
                &.{BytesBinding.fromValue(QsaSdpaParams, &params, 6)},
            );
        } else {
            const pipe = &(self.qsa_sdpa_dense_prefill_gqa_nax_f32 orelse return error.Metal4Unavailable);
            try enc.dispatchThreadgroups(
                pipe,
                .{ @intCast(n_kv_heads), @intCast(num_groups), 1 },
                .{ 128, 1, 1 },
                &.{
                    q.binding(0),
                    k_cache.binding(1),
                    v_cache.binding(2),
                    out.binding(3),
                },
                &.{BytesBinding.fromValue(QsaSdpaParams, &params, 4)},
            );
        }
    }

    pub fn encodeQsaSdpaDensePrefillGqaNaxMFlash(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        k_scales: ?BufferSlice,
        v_scales: ?BufferSlice,
        out: BufferSlice,
        blk_to_slot: BufferSlice,
        resume_ml: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        hot_seq_cap: usize,
        bq: usize,
        grp_count: usize,
        resume_params: MFlashResumeParams,
    ) MetalError!void {
        const params = QsaSdpaParams{
            .q_len = @intCast(q_len),
            .kv_len = @intCast(kv_len),
            .n_heads = @intCast(n_heads),
            .n_kv_heads = @intCast(n_kv_heads),
            .head_dim = @intCast(head_dim),
            .q_pos_offset = @intCast(q_pos_offset),
            .compress_ratio = 1,
            .max_seq = @intCast(hot_seq_cap),
            .max_selected = 0,
            .num_splits = 1,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
            ._pad = @intCast(bq),
            .step_start = @intCast(resume_params.step_start),
            .step_end = @intCast(resume_params.step_end),
            .resume_mode = resume_params.resume_mode,
            .split_start = @intCast(resume_params.split_start),
        };
        if (k_scales != null and v_scales != null) {
            const pipe = &(self.qsa_sdpa_dense_prefill_gqa_nax_i8_mflash orelse return error.Metal4Unavailable);
            try enc.dispatchThreadgroups(
                pipe,
                .{ @intCast(n_kv_heads), @intCast(grp_count), 1 },
                .{ 128, 1, 1 },
                &.{
                    q.binding(0),
                    k_cache.binding(1),
                    v_cache.binding(2),
                    k_scales.?.binding(3),
                    v_scales.?.binding(4),
                    out.binding(5),
                    blk_to_slot.binding(6),
                    resume_ml.binding(7),
                },
                &.{BytesBinding.fromValue(QsaSdpaParams, &params, 8)},
            );
        } else {
            const pipe = &(self.qsa_sdpa_dense_prefill_gqa_nax_f32_mflash orelse return error.Metal4Unavailable);
            try enc.dispatchThreadgroups(
                pipe,
                .{ @intCast(n_kv_heads), @intCast(grp_count), 1 },
                .{ 128, 1, 1 },
                &.{
                    q.binding(0),
                    k_cache.binding(1),
                    v_cache.binding(2),
                    out.binding(3),
                    blk_to_slot.binding(4),
                    resume_ml.binding(5),
                },
                &.{BytesBinding.fromValue(QsaSdpaParams, &params, 6)},
            );
        }
    }

    pub fn encodeQsaSdpaDenseSplitKF32Stage1(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        partial_out: BufferSlice,
        partial_ml: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        max_seq: usize,
        num_splits: usize,
    ) MetalError!void {
        const params = QsaSdpaParams{
            .q_len = @intCast(q_len),
            .kv_len = @intCast(kv_len),
            .n_heads = @intCast(n_heads),
            .n_kv_heads = @intCast(n_kv_heads),
            .head_dim = @intCast(head_dim),
            .q_pos_offset = @intCast(q_pos_offset),
            .compress_ratio = 1,
            .max_seq = @intCast(max_seq),
            .max_selected = 0,
            .num_splits = @intCast(num_splits),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
        };
        const dst_buf = if (num_splits == 1) out else partial_out;
        try enc.dispatchThreadgroups(
            &self.qsa_sdpa_dense_splitk_f32,
            .{ @intCast(n_heads), @intCast(num_splits), @intCast(q_len) },
            .{ 128, 1, 1 },
            &.{
                q.binding(0),
                k_cache.binding(1),
                v_cache.binding(2),
                dst_buf.binding(3),
                partial_ml.binding(4),
            },
            &.{BytesBinding.fromValue(QsaSdpaParams, &params, 5)},
        );
    }

    pub fn encodeQsaSdpaDenseSplitKF32MFlashStage1(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        partial_out: BufferSlice,
        partial_ml: BufferSlice,
        out: BufferSlice,
        blk_to_slot: BufferSlice,
        sg_scratch: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        hot_seq_cap: usize,
        num_splits: usize,
        dispatch_splits: usize,
        resume_params: MFlashResumeParams,
    ) MetalError!void {
        const params = QsaSdpaParams{
            .q_len = @intCast(q_len),
            .kv_len = @intCast(kv_len),
            .n_heads = @intCast(n_heads),
            .n_kv_heads = @intCast(n_kv_heads),
            .head_dim = @intCast(head_dim),
            .q_pos_offset = @intCast(q_pos_offset),
            .compress_ratio = 1,
            .max_seq = @intCast(hot_seq_cap),
            .max_selected = 0,
            .num_splits = @intCast(num_splits),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
            .step_start = @intCast(resume_params.step_start),
            .step_end = @intCast(resume_params.step_end),
            .resume_mode = resume_params.resume_mode,
            .split_start = @intCast(resume_params.split_start),
        };
        const dst_buf = if (num_splits == 1) out else partial_out;
        try enc.dispatchThreadgroups(
            &self.qsa_sdpa_dense_splitk_f32_mflash,
            .{ @intCast(n_heads), @intCast(dispatch_splits), @intCast(q_len) },
            .{ 128, 1, 1 },
            &.{
                q.binding(0),
                k_cache.binding(1),
                v_cache.binding(2),
                dst_buf.binding(3),
                partial_ml.binding(4),
                blk_to_slot.binding(5),
                sg_scratch.binding(6),
            },
            &.{BytesBinding.fromValue(QsaSdpaParams, &params, 7)},
        );
    }

    pub fn encodeQsaSdpaDenseSplitKI8Stage1(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        partial_out: BufferSlice,
        partial_ml: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        max_seq: usize,
        num_splits: usize,
    ) MetalError!void {
        const params = QsaSdpaParams{
            .q_len = @intCast(q_len),
            .kv_len = @intCast(kv_len),
            .n_heads = @intCast(n_heads),
            .n_kv_heads = @intCast(n_kv_heads),
            .head_dim = @intCast(head_dim),
            .q_pos_offset = @intCast(q_pos_offset),
            .compress_ratio = 1,
            .max_seq = @intCast(max_seq),
            .max_selected = 0,
            .num_splits = @intCast(num_splits),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
        };
        const dst_buf = if (num_splits == 1) out else partial_out;
        try enc.dispatchThreadgroups(
            &self.qsa_sdpa_dense_splitk_i8,
            .{ @intCast(n_heads), @intCast(num_splits), @intCast(q_len) },
            .{ 128, 1, 1 },
            &.{
                q.binding(0),
                k_cache.binding(1),
                v_cache.binding(2),
                k_scales.binding(3),
                v_scales.binding(4),
                dst_buf.binding(5),
                partial_ml.binding(6),
            },
            &.{BytesBinding.fromValue(QsaSdpaParams, &params, 7)},
        );
    }

    pub fn encodeQsaSdpaDenseSplitKI8MFlashStage1(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        partial_out: BufferSlice,
        partial_ml: BufferSlice,
        out: BufferSlice,
        blk_to_slot: BufferSlice,
        sg_scratch: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        hot_seq_cap: usize,
        num_splits: usize,
        dispatch_splits: usize,
        resume_params: MFlashResumeParams,
    ) MetalError!void {
        const params = QsaSdpaParams{
            .q_len = @intCast(q_len),
            .kv_len = @intCast(kv_len),
            .n_heads = @intCast(n_heads),
            .n_kv_heads = @intCast(n_kv_heads),
            .head_dim = @intCast(head_dim),
            .q_pos_offset = @intCast(q_pos_offset),
            .compress_ratio = 1,
            .max_seq = @intCast(hot_seq_cap),
            .max_selected = 0,
            .num_splits = @intCast(num_splits),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
            .step_start = @intCast(resume_params.step_start),
            .step_end = @intCast(resume_params.step_end),
            .resume_mode = resume_params.resume_mode,
            .split_start = @intCast(resume_params.split_start),
        };
        const dst_buf = if (num_splits == 1) out else partial_out;
        try enc.dispatchThreadgroups(
            &self.qsa_sdpa_dense_splitk_i8_mflash,
            .{ @intCast(n_heads), @intCast(dispatch_splits), @intCast(q_len) },
            .{ 128, 1, 1 },
            &.{
                q.binding(0),
                k_cache.binding(1),
                v_cache.binding(2),
                k_scales.binding(3),
                v_scales.binding(4),
                dst_buf.binding(5),
                partial_ml.binding(6),
                blk_to_slot.binding(7),
                sg_scratch.binding(8),
            },
            &.{BytesBinding.fromValue(QsaSdpaParams, &params, 9)},
        );
    }

    pub fn encodeQsaSdpaSplitKMerge(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        partial_out: BufferSlice,
        partial_ml: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        n_heads: usize,
        head_dim: usize,
        num_splits: usize,
    ) MetalError!void {
        const params = QsaSdpaParams{
            .q_len = @intCast(q_len),
            .kv_len = 0,
            .n_heads = @intCast(n_heads),
            .n_kv_heads = 0,
            .head_dim = @intCast(head_dim),
            .q_pos_offset = 0,
            .compress_ratio = 1,
            .max_seq = 0,
            .max_selected = 0,
            .num_splits = @intCast(num_splits),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
        };
        try enc.dispatchThreadgroups(
            &self.qsa_sdpa_splitk_merge,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ 32, 1, 1 },
            &.{ partial_out.binding(0), partial_ml.binding(1), out.binding(2) },
            &.{BytesBinding.fromValue(QsaSdpaParams, &params, 3)},
        );
    }

    pub fn encodeQsaSdpaSplitKMergeGateFwht(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        partial_out: BufferSlice,
        partial_ml: BufferSlice,
        gate: BufferSlice,
        x_rot_out: BufferSlice,
        q_len: usize,
        n_heads: usize,
        head_dim: usize,
        num_splits: usize,
    ) MetalError!void {
        const params = QsaSdpaParams{
            .q_len = @intCast(q_len),
            .kv_len = 0,
            .n_heads = @intCast(n_heads),
            .n_kv_heads = 0,
            .head_dim = @intCast(head_dim),
            .q_pos_offset = 0,
            .compress_ratio = config_mod.HINT8_SEED,
            .max_seq = 0,
            .max_selected = 0,
            .num_splits = @intCast(num_splits),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
        };
        try enc.dispatchThreadgroups(
            &self.qsa_sdpa_splitk_merge_gate_fwht,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ 32, 1, 1 },
            &.{ partial_out.binding(0), partial_ml.binding(1), gate.binding(2), x_rot_out.binding(3) },
            &.{BytesBinding.fromValue(QsaSdpaParams, &params, 4)},
        );
    }

    pub fn canUseQsaSdpaSplitKMergeGateFwhtI8(
        self: *const Qwen4KernelLib,
        n_heads: usize,
        head_dim: usize,
    ) bool {
        if (head_dim != 256 or n_heads == 0 or n_heads > 32) return false;
        return (@as(u64, @intCast(n_heads)) * 32) <= self.qsa_sdpa_splitk_merge_gate_fwht_i8.max_total_threads_per_threadgroup;
    }

    pub fn encodeQsaSdpaSplitKMergeGateFwhtI8(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        partial_out: BufferSlice,
        partial_ml: BufferSlice,
        gate: BufferSlice,
        x_i8_out: BufferSlice,
        x_scales_out: BufferSlice,
        q_len: usize,
        n_heads: usize,
        head_dim: usize,
        num_splits: usize,
    ) MetalError!void {
        const params = QsaSdpaParams{
            .q_len = @intCast(q_len),
            .kv_len = 0,
            .n_heads = @intCast(n_heads),
            .n_kv_heads = 0,
            .head_dim = @intCast(head_dim),
            .q_pos_offset = 0,
            .compress_ratio = config_mod.HINT8_SEED,
            .max_seq = 0,
            .max_selected = 0,
            .num_splits = @intCast(num_splits),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
        };
        try enc.dispatchThreadgroups(
            &self.qsa_sdpa_splitk_merge_gate_fwht_i8,
            .{ @intCast(q_len), 1, 1 },
            .{ @as(u64, @intCast(n_heads)) * 32, 1, 1 },
            &.{
                partial_out.binding(0),
                partial_ml.binding(1),
                gate.binding(2),
                x_i8_out.binding(3),
                x_scales_out.binding(4),
            },
            &.{BytesBinding.fromValue(QsaSdpaParams, &params, 5)},
        );
    }

    pub fn encodeQsaSdpaDenseSplitKI8(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        partial_out: BufferSlice,
        partial_ml: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        max_seq: usize,
        num_splits: usize,
    ) MetalError!void {
        try self.encodeQsaSdpaDenseSplitKI8Stage1(
            enc,
            q,
            k_cache,
            v_cache,
            k_scales,
            v_scales,
            partial_out,
            partial_ml,
            out,
            q_len,
            kv_len,
            n_heads,
            n_kv_heads,
            head_dim,
            q_pos_offset,
            max_seq,
            num_splits,
        );
        if (num_splits > 1) {
            enc.memoryBarrier();
            try self.encodeQsaSdpaSplitKMerge(enc, partial_out, partial_ml, out, q_len, n_heads, head_dim, num_splits);
        }
    }

    pub fn canUseQsaSdpaPrefillGqaNax(
        self: *const Qwen4KernelLib,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        compress_ratio: usize,
        is_i8: bool,
    ) bool {
        if (n_kv_heads == 0 or (n_heads % n_kv_heads) != 0) return false;
        const gqa = n_heads / n_kv_heads;
        if (gqa == 0 or gqa > 16 or head_dim == 0 or head_dim > 256) return false;
        if (compress_ratio == 0 or compress_ratio > 32 or (32 % compress_ratio) != 0) return false;
        return if (is_i8) self.qsa_sdpa_prefill_gqa_nax_i8 != null else self.qsa_sdpa_prefill_gqa_nax_f32 != null;
    }

    pub fn encodeQsaSdpaPrefillGqaNax(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        k_scales: ?BufferSlice,
        v_scales: ?BufferSlice,
        sel_blocks: BufferSlice,
        num_selected: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        compress_ratio: usize,
        max_seq: usize,
        max_selected: usize,
    ) MetalError!void {
        const params = QsaSdpaParams{
            .q_len = @intCast(q_len),
            .kv_len = @intCast(kv_len),
            .n_heads = @intCast(n_heads),
            .n_kv_heads = @intCast(n_kv_heads),
            .head_dim = @intCast(head_dim),
            .q_pos_offset = @intCast(q_pos_offset),
            .compress_ratio = @intCast(compress_ratio),
            .max_seq = @intCast(max_seq),
            .max_selected = @intCast(max_selected),
            .num_splits = 1,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
        };
        if (k_scales != null and v_scales != null) {
            const pipe = &(self.qsa_sdpa_prefill_gqa_nax_i8 orelse return error.Metal4Unavailable);
            try enc.dispatchThreadgroups(
                pipe,
                .{ @intCast(n_kv_heads), @intCast(q_len), 1 },
                .{ 128, 1, 1 },
                &.{
                    q.binding(0),
                    k_cache.binding(1),
                    v_cache.binding(2),
                    k_scales.?.binding(3),
                    v_scales.?.binding(4),
                    sel_blocks.binding(5),
                    num_selected.binding(6),
                    out.binding(7),
                },
                &.{BytesBinding.fromValue(QsaSdpaParams, &params, 8)},
            );
        } else {
            const pipe = &(self.qsa_sdpa_prefill_gqa_nax_f32 orelse return error.Metal4Unavailable);
            try enc.dispatchThreadgroups(
                pipe,
                .{ @intCast(n_kv_heads), @intCast(q_len), 1 },
                .{ 128, 1, 1 },
                &.{
                    q.binding(0),
                    k_cache.binding(1),
                    v_cache.binding(2),
                    sel_blocks.binding(3),
                    num_selected.binding(4),
                    out.binding(5),
                },
                &.{BytesBinding.fromValue(QsaSdpaParams, &params, 6)},
            );
        }
    }

    pub fn canUseQsaSdpaPrefillGqaNaxMFlash(
        self: *const Qwen4KernelLib,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        compress_ratio: usize,
        is_i8: bool,
    ) bool {
        if (n_kv_heads == 0 or (n_heads % n_kv_heads) != 0) return false;
        const gqa = n_heads / n_kv_heads;
        if (gqa == 0 or gqa > 16 or head_dim == 0 or head_dim > 256) return false;
        if (compress_ratio == 0 or compress_ratio > 32 or (32 % compress_ratio) != 0) return false;
        return if (is_i8) self.qsa_sdpa_prefill_gqa_nax_i8_mflash != null else self.qsa_sdpa_prefill_gqa_nax_f32_mflash != null;
    }

    pub fn encodeQsaSdpaPrefillGqaNaxMFlash(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        k_scales: ?BufferSlice,
        v_scales: ?BufferSlice,
        sel_blocks: BufferSlice,
        num_selected: BufferSlice,
        out: BufferSlice,
        blk_to_slot: BufferSlice,
        resume_ml: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        compress_ratio: usize,
        hot_seq_cap: usize,
        max_selected: usize,
        q_cnt_dispatch: usize,
        resume_params: MFlashResumeParams,
    ) MetalError!void {
        const params = QsaSdpaParams{
            .q_len = @intCast(q_len),
            .kv_len = @intCast(kv_len),
            .n_heads = @intCast(n_heads),
            .n_kv_heads = @intCast(n_kv_heads),
            .head_dim = @intCast(head_dim),
            .q_pos_offset = @intCast(q_pos_offset),
            .compress_ratio = @intCast(compress_ratio),
            .max_seq = @intCast(hot_seq_cap),
            .max_selected = @intCast(max_selected),
            .num_splits = 1,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
            .step_start = @intCast(resume_params.step_start),
            .step_end = @intCast(resume_params.step_end),
            .resume_mode = resume_params.resume_mode,
            .split_start = @intCast(resume_params.split_start),
        };
        if (k_scales != null and v_scales != null) {
            const pipe = &(self.qsa_sdpa_prefill_gqa_nax_i8_mflash orelse return error.Metal4Unavailable);
            try enc.dispatchThreadgroups(
                pipe,
                .{ @intCast(n_kv_heads), @intCast(q_cnt_dispatch), 1 },
                .{ 128, 1, 1 },
                &.{
                    q.binding(0),
                    k_cache.binding(1),
                    v_cache.binding(2),
                    k_scales.?.binding(3),
                    v_scales.?.binding(4),
                    sel_blocks.binding(5),
                    num_selected.binding(6),
                    out.binding(7),
                    blk_to_slot.binding(8),
                    resume_ml.binding(9),
                },
                &.{BytesBinding.fromValue(QsaSdpaParams, &params, 10)},
            );
        } else {
            const pipe = &(self.qsa_sdpa_prefill_gqa_nax_f32_mflash orelse return error.Metal4Unavailable);
            try enc.dispatchThreadgroups(
                pipe,
                .{ @intCast(n_kv_heads), @intCast(q_cnt_dispatch), 1 },
                .{ 128, 1, 1 },
                &.{
                    q.binding(0),
                    k_cache.binding(1),
                    v_cache.binding(2),
                    sel_blocks.binding(3),
                    num_selected.binding(4),
                    out.binding(5),
                    blk_to_slot.binding(6),
                    resume_ml.binding(7),
                },
                &.{BytesBinding.fromValue(QsaSdpaParams, &params, 8)},
            );
        }
    }

    pub fn canUseQsaSdpaSplitKGqa2I8(
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        is_i8: bool,
    ) bool {
        if (!is_i8 or head_dim != 256 or n_kv_heads == 0) return false;
        if ((n_heads % n_kv_heads) != 0) return false;
        const gqa = n_heads / n_kv_heads;
        return (gqa >= 2) and ((gqa % 2) == 0);
    }

    pub fn encodeQsaSdpaSplitKGqaI8Stage1(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        sel_blocks: BufferSlice,
        num_selected: BufferSlice,
        partial_out: BufferSlice,
        partial_ml: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        compress_ratio: usize,
        max_seq: usize,
        max_selected: usize,
        num_splits: usize,
    ) MetalError!void {
        const params = QsaSdpaParams{
            .q_len = @intCast(q_len),
            .kv_len = @intCast(kv_len),
            .n_heads = @intCast(n_heads),
            .n_kv_heads = @intCast(n_kv_heads),
            .head_dim = @intCast(head_dim),
            .q_pos_offset = @intCast(q_pos_offset),
            .compress_ratio = @intCast(compress_ratio),
            .max_seq = @intCast(max_seq),
            .max_selected = @intCast(max_selected),
            .num_splits = @intCast(num_splits),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
        };
        const gqa = n_heads / n_kv_heads;
        const use_gqa4 = (gqa >= 4) and ((gqa % 4) == 0) and ((n_heads / 4) * num_splits * q_len >= 32);
        const pipe = if (use_gqa4) &self.qsa_sdpa_splitk_gqa4_i8 else &self.qsa_sdpa_splitk_gqa2_i8;
        const gx: u64 = @intCast(if (use_gqa4) n_heads / 4 else n_heads / 2);
        const dst_buf = if (num_splits == 1) out else partial_out;
        try enc.dispatchThreadgroups(
            pipe,
            .{ gx, @intCast(num_splits), @intCast(q_len) },
            .{ 128, 1, 1 },
            &.{
                q.binding(0),
                k_cache.binding(1),
                v_cache.binding(2),
                k_scales.binding(3),
                v_scales.binding(4),
                sel_blocks.binding(5),
                num_selected.binding(6),
                dst_buf.binding(7),
                partial_ml.binding(8),
            },
            &.{BytesBinding.fromValue(QsaSdpaParams, &params, 9)},
        );
    }

    pub fn encodeQsaSdpaSplitKGqaI8MFlashStage1(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        sel_blocks: BufferSlice,
        num_selected: BufferSlice,
        partial_out: BufferSlice,
        partial_ml: BufferSlice,
        out: BufferSlice,
        blk_to_slot: BufferSlice,
        sg_scratch: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        compress_ratio: usize,
        hot_seq_cap: usize,
        max_selected: usize,
        num_splits: usize,
        dispatch_splits: usize,
        orig_q_len: usize,
        resume_params: MFlashResumeParams,
    ) MetalError!void {
        const params = QsaSdpaParams{
            .q_len = @intCast(q_len),
            .kv_len = @intCast(kv_len),
            .n_heads = @intCast(n_heads),
            .n_kv_heads = @intCast(n_kv_heads),
            .head_dim = @intCast(head_dim),
            .q_pos_offset = @intCast(q_pos_offset),
            .compress_ratio = @intCast(compress_ratio),
            .max_seq = @intCast(hot_seq_cap),
            .max_selected = @intCast(max_selected),
            .num_splits = @intCast(num_splits),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
            .step_start = @intCast(resume_params.step_start),
            .step_end = @intCast(resume_params.step_end),
            .resume_mode = resume_params.resume_mode,
            .split_start = @intCast(resume_params.split_start),
        };
        const gqa = n_heads / n_kv_heads;
        const use_gqa4 = (gqa >= 4) and ((gqa % 4) == 0) and ((n_heads / 4) * num_splits * orig_q_len >= 32);
        const pipe = if (use_gqa4) &self.qsa_sdpa_splitk_gqa4_i8_mflash else &self.qsa_sdpa_splitk_gqa2_i8_mflash;
        const gx: u64 = @intCast(if (use_gqa4) n_heads / 4 else n_heads / 2);
        const dst_buf = if (num_splits == 1) out else partial_out;
        try enc.dispatchThreadgroups(
            pipe,
            .{ gx, @intCast(dispatch_splits), @intCast(q_len) },
            .{ 128, 1, 1 },
            &.{
                q.binding(0),
                k_cache.binding(1),
                v_cache.binding(2),
                k_scales.binding(3),
                v_scales.binding(4),
                sel_blocks.binding(5),
                num_selected.binding(6),
                dst_buf.binding(7),
                partial_ml.binding(8),
                blk_to_slot.binding(9),
                sg_scratch.binding(10),
            },
            &.{BytesBinding.fromValue(QsaSdpaParams, &params, 11)},
        );
    }

    pub fn encodeQsaSdpaSplitKGqa2I8(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        sel_blocks: BufferSlice,
        num_selected: BufferSlice,
        partial_out: BufferSlice,
        partial_ml: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        compress_ratio: usize,
        max_seq: usize,
        max_selected: usize,
        num_splits: usize,
    ) MetalError!void {
        try self.encodeQsaSdpaSplitKGqaI8Stage1(
            enc,
            q,
            k_cache,
            v_cache,
            k_scales,
            v_scales,
            sel_blocks,
            num_selected,
            partial_out,
            partial_ml,
            out,
            q_len,
            kv_len,
            n_heads,
            n_kv_heads,
            head_dim,
            q_pos_offset,
            compress_ratio,
            max_seq,
            max_selected,
            num_splits,
        );
        if (num_splits > 1) {
            enc.memoryBarrier();
            try self.encodeQsaSdpaSplitKMerge(enc, partial_out, partial_ml, out, q_len, n_heads, head_dim, num_splits);
        }
    }

    pub fn encodeQsaSdpaDenseSplitKGqaI8Stage1(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        partial_out: BufferSlice,
        partial_ml: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        max_seq: usize,
        num_splits: usize,
    ) MetalError!void {
        const params = QsaSdpaParams{
            .q_len = @intCast(q_len),
            .kv_len = @intCast(kv_len),
            .n_heads = @intCast(n_heads),
            .n_kv_heads = @intCast(n_kv_heads),
            .head_dim = @intCast(head_dim),
            .q_pos_offset = @intCast(q_pos_offset),
            .compress_ratio = 1,
            .max_seq = @intCast(max_seq),
            .max_selected = 0,
            .num_splits = @intCast(num_splits),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
        };
        const gqa = n_heads / n_kv_heads;
        const use_gqa4 = (gqa >= 4) and ((gqa % 4) == 0) and ((n_heads / 4) * num_splits * q_len >= 32);
        const pipe = if (use_gqa4) &self.qsa_sdpa_dense_splitk_gqa4_i8 else &self.qsa_sdpa_dense_splitk_gqa2_i8;
        const gx: u64 = @intCast(if (use_gqa4) n_heads / 4 else n_heads / 2);
        const dst_buf = if (num_splits == 1) out else partial_out;
        try enc.dispatchThreadgroups(
            pipe,
            .{ gx, @intCast(num_splits), @intCast(q_len) },
            .{ 128, 1, 1 },
            &.{
                q.binding(0),
                k_cache.binding(1),
                v_cache.binding(2),
                k_scales.binding(3),
                v_scales.binding(4),
                dst_buf.binding(5),
                partial_ml.binding(6),
            },
            &.{BytesBinding.fromValue(QsaSdpaParams, &params, 7)},
        );
    }

    pub fn encodeQsaSdpaDenseSplitKGqaI8MFlashStage1(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        partial_out: BufferSlice,
        partial_ml: BufferSlice,
        out: BufferSlice,
        blk_to_slot: BufferSlice,
        sg_scratch: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        hot_seq_cap: usize,
        num_splits: usize,
        dispatch_splits: usize,
        orig_q_len: usize,
        resume_params: MFlashResumeParams,
    ) MetalError!void {
        const params = QsaSdpaParams{
            .q_len = @intCast(q_len),
            .kv_len = @intCast(kv_len),
            .n_heads = @intCast(n_heads),
            .n_kv_heads = @intCast(n_kv_heads),
            .head_dim = @intCast(head_dim),
            .q_pos_offset = @intCast(q_pos_offset),
            .compress_ratio = 1,
            .max_seq = @intCast(hot_seq_cap),
            .max_selected = 0,
            .num_splits = @intCast(num_splits),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
            .step_start = @intCast(resume_params.step_start),
            .step_end = @intCast(resume_params.step_end),
            .resume_mode = resume_params.resume_mode,
            .split_start = @intCast(resume_params.split_start),
        };
        const gqa = n_heads / n_kv_heads;
        const use_gqa4 = (gqa >= 4) and ((gqa % 4) == 0) and ((n_heads / 4) * num_splits * orig_q_len >= 32);
        const pipe = if (use_gqa4) &self.qsa_sdpa_dense_splitk_gqa4_i8_mflash else &self.qsa_sdpa_dense_splitk_gqa2_i8_mflash;
        const gx: u64 = @intCast(if (use_gqa4) n_heads / 4 else n_heads / 2);
        const dst_buf = if (num_splits == 1) out else partial_out;
        try enc.dispatchThreadgroups(
            pipe,
            .{ gx, @intCast(dispatch_splits), @intCast(q_len) },
            .{ 128, 1, 1 },
            &.{
                q.binding(0),
                k_cache.binding(1),
                v_cache.binding(2),
                k_scales.binding(3),
                v_scales.binding(4),
                dst_buf.binding(5),
                partial_ml.binding(6),
                blk_to_slot.binding(7),
                sg_scratch.binding(8),
            },
            &.{BytesBinding.fromValue(QsaSdpaParams, &params, 9)},
        );
    }

    pub fn encodeQsaSdpaDenseSplitKGqa2I8(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        partial_out: BufferSlice,
        partial_ml: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        max_seq: usize,
        num_splits: usize,
    ) MetalError!void {
        try self.encodeQsaSdpaDenseSplitKGqaI8Stage1(
            enc,
            q,
            k_cache,
            v_cache,
            k_scales,
            v_scales,
            partial_out,
            partial_ml,
            out,
            q_len,
            kv_len,
            n_heads,
            n_kv_heads,
            head_dim,
            q_pos_offset,
            max_seq,
            num_splits,
        );
        if (num_splits > 1) {
            enc.memoryBarrier();
            try self.encodeQsaSdpaSplitKMerge(enc, partial_out, partial_ml, out, q_len, n_heads, head_dim, num_splits);
        }
    }

    pub fn encodeQsaSdpaSplitKStage1(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        k_scales: ?BufferSlice,
        v_scales: ?BufferSlice,
        sel_blocks: BufferSlice,
        num_selected: BufferSlice,
        partial_out: BufferSlice,
        partial_ml: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        compress_ratio: usize,
        max_seq: usize,
        max_selected: usize,
        num_splits: usize,
    ) MetalError!void {
        const params = QsaSdpaParams{
            .q_len = @intCast(q_len),
            .kv_len = @intCast(kv_len),
            .n_heads = @intCast(n_heads),
            .n_kv_heads = @intCast(n_kv_heads),
            .head_dim = @intCast(head_dim),
            .q_pos_offset = @intCast(q_pos_offset),
            .compress_ratio = @intCast(compress_ratio),
            .max_seq = @intCast(max_seq),
            .max_selected = @intCast(max_selected),
            .num_splits = @intCast(num_splits),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
        };
        // When `num_splits == 1`, kernel writes normalized output directly into `out` (zero merge pass!).
        const dst_buf = if (num_splits == 1) out else partial_out;
        if (k_scales != null and v_scales != null) {
            try enc.dispatchThreadgroups(
                &self.qsa_sdpa_splitk_i8,
                .{ @intCast(n_heads), @intCast(num_splits), @intCast(q_len) },
                .{ 128, 1, 1 },
                &.{
                    q.binding(0),
                    k_cache.binding(1),
                    v_cache.binding(2),
                    k_scales.?.binding(3),
                    v_scales.?.binding(4),
                    sel_blocks.binding(5),
                    num_selected.binding(6),
                    dst_buf.binding(7),
                    partial_ml.binding(8),
                },
                &.{BytesBinding.fromValue(QsaSdpaParams, &params, 9)},
            );
        } else {
            try enc.dispatchThreadgroups(
                &self.qsa_sdpa_splitk_f32,
                .{ @intCast(n_heads), @intCast(num_splits), @intCast(q_len) },
                .{ 128, 1, 1 },
                &.{
                    q.binding(0),
                    k_cache.binding(1),
                    v_cache.binding(2),
                    sel_blocks.binding(3),
                    num_selected.binding(4),
                    dst_buf.binding(5),
                    partial_ml.binding(6),
                },
                &.{BytesBinding.fromValue(QsaSdpaParams, &params, 7)},
            );
        }
    }

    pub fn encodeQsaSdpaSplitKMFlashStage1(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        k_scales: ?BufferSlice,
        v_scales: ?BufferSlice,
        sel_blocks: BufferSlice,
        num_selected: BufferSlice,
        partial_out: BufferSlice,
        partial_ml: BufferSlice,
        out: BufferSlice,
        blk_to_slot: BufferSlice,
        sg_scratch: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        compress_ratio: usize,
        hot_seq_cap: usize,
        max_selected: usize,
        num_splits: usize,
        dispatch_splits: usize,
        resume_params: MFlashResumeParams,
    ) MetalError!void {
        const params = QsaSdpaParams{
            .q_len = @intCast(q_len),
            .kv_len = @intCast(kv_len),
            .n_heads = @intCast(n_heads),
            .n_kv_heads = @intCast(n_kv_heads),
            .head_dim = @intCast(head_dim),
            .q_pos_offset = @intCast(q_pos_offset),
            .compress_ratio = @intCast(compress_ratio),
            .max_seq = @intCast(hot_seq_cap),
            .max_selected = @intCast(max_selected),
            .num_splits = @intCast(num_splits),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
            .step_start = @intCast(resume_params.step_start),
            .step_end = @intCast(resume_params.step_end),
            .resume_mode = resume_params.resume_mode,
            .split_start = @intCast(resume_params.split_start),
        };
        const dst_buf = if (num_splits == 1) out else partial_out;
        if (k_scales != null and v_scales != null) {
            try enc.dispatchThreadgroups(
                &self.qsa_sdpa_splitk_i8_mflash,
                .{ @intCast(n_heads), @intCast(dispatch_splits), @intCast(q_len) },
                .{ 128, 1, 1 },
                &.{
                    q.binding(0),
                    k_cache.binding(1),
                    v_cache.binding(2),
                    k_scales.?.binding(3),
                    v_scales.?.binding(4),
                    sel_blocks.binding(5),
                    num_selected.binding(6),
                    dst_buf.binding(7),
                    partial_ml.binding(8),
                    blk_to_slot.binding(9),
                    sg_scratch.binding(10),
                },
                &.{BytesBinding.fromValue(QsaSdpaParams, &params, 11)},
            );
        } else {
            try enc.dispatchThreadgroups(
                &self.qsa_sdpa_splitk_f32_mflash,
                .{ @intCast(n_heads), @intCast(dispatch_splits), @intCast(q_len) },
                .{ 128, 1, 1 },
                &.{
                    q.binding(0),
                    k_cache.binding(1),
                    v_cache.binding(2),
                    sel_blocks.binding(3),
                    num_selected.binding(4),
                    dst_buf.binding(5),
                    partial_ml.binding(6),
                    blk_to_slot.binding(7),
                    sg_scratch.binding(8),
                },
                &.{BytesBinding.fromValue(QsaSdpaParams, &params, 9)},
            );
        }
    }

    pub fn encodeQsaSdpaSplitK(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        k_scales: ?BufferSlice,
        v_scales: ?BufferSlice,
        sel_blocks: BufferSlice,
        num_selected: BufferSlice,
        partial_out: BufferSlice,
        partial_ml: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        compress_ratio: usize,
        max_seq: usize,
        max_selected: usize,
        num_splits: usize,
    ) MetalError!void {
        try self.encodeQsaSdpaSplitKStage1(
            enc,
            q,
            k_cache,
            v_cache,
            k_scales,
            v_scales,
            sel_blocks,
            num_selected,
            partial_out,
            partial_ml,
            out,
            q_len,
            kv_len,
            n_heads,
            n_kv_heads,
            head_dim,
            q_pos_offset,
            compress_ratio,
            max_seq,
            max_selected,
            num_splits,
        );
        if (num_splits > 1) {
            enc.memoryBarrier();
            try self.encodeQsaSdpaSplitKMerge(enc, partial_out, partial_ml, out, q_len, n_heads, head_dim, num_splits);
        }
    }

    pub fn encodeArgmaxF32(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        logits: BufferSlice,
        out_tokens: BufferSlice,
        vocab_size: usize,
        m: usize,
    ) MetalError!void {
        const params = ArgmaxParams{
            .vocab_size = @intCast(vocab_size),
            .m = @intCast(m),
        };
        try enc.dispatchThreadgroups(
            &self.argmax_f32,
            .{ @intCast(m), 1, 1 },
            .{ 256, 1, 1 },
            &.{ logits.binding(0), out_tokens.binding(1) },
            &.{BytesBinding.fromValue(ArgmaxParams, &params, 2)},
        );
    }

    pub fn encodeApplyPenaltiesVerifyF32(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        logits: BufferSlice,
        base_entries: BufferSlice,
        draft_entries: BufferSlice,
        m: usize,
        vocab_size: usize,
        num_base: usize,
        num_draft: usize,
        rep_penalty: f32,
        pres_penalty: f32,
        freq_penalty: f32,
    ) MetalError!void {
        const work = @max(num_base * m, num_draft);
        if (work == 0) return;
        const params = ApplyPenaltiesParams{
            .m = @intCast(m),
            .vocab_size = @intCast(vocab_size),
            .num_base = @intCast(num_base),
            .num_draft = @intCast(num_draft),
            .rep_penalty = rep_penalty,
            .pres_penalty = pres_penalty,
            .freq_penalty = freq_penalty,
        };
        const tg_x: u64 = @min(@as(u64, @intCast(work)), 256);
        try enc.dispatchThreads(
            &self.apply_penalties_verify_f32,
            .{ @intCast(work), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ logits.binding(0), base_entries.binding(1), draft_entries.binding(2) },
            &.{BytesBinding.fromValue(ApplyPenaltiesParams, &params, 3)},
        );
    }

    pub fn encodeTopkSplitVF32(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        logits: BufferSlice,
        part_ids: BufferSlice,
        part_vals: BufferSlice,
        part_flags: BufferSlice,
        out_ids: BufferSlice,
        out_vals: BufferSlice,
        out_flags: BufferSlice,
        m: usize,
        vocab_size: usize,
        top_k: usize,
    ) MetalError!void {
        if (m == 0 or top_k == 0 or top_k > TOPK_SPLITV_MAX_K) return error.InvalidThreadgroupSize;
        const params = TopKSplitVParams{
            .m = @intCast(m),
            .vocab_size = @intCast(vocab_size),
            .top_k = @intCast(top_k),
            .num_splits = @intCast(TOPK_SPLITV_SPLITS),
        };
        try enc.dispatchThreadgroups(
            &self.topk_splitv_stage1_f32,
            .{ @intCast(TOPK_SPLITV_SPLITS), @intCast(m), 1 },
            .{ 256, 1, 1 },
            &.{ logits.binding(0), part_ids.binding(1), part_vals.binding(2), part_flags.binding(3) },
            &.{BytesBinding.fromValue(TopKSplitVParams, &params, 4)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.topk_splitv_stage2_f32,
            .{ 1, @intCast(m), 1 },
            .{ 256, 1, 1 },
            &.{
                part_ids.binding(0),
                part_vals.binding(1),
                part_flags.binding(2),
                out_ids.binding(3),
                out_vals.binding(4),
                out_flags.binding(5),
            },
            &.{BytesBinding.fromValue(TopKSplitVParams, &params, 6)},
        );
    }

    pub fn encodeMtpCombine(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        fc_hid: BufferSlice,
        fc_emb: BufferSlice,
        hyper_out: BufferSlice,
        seq_len: usize,
        d: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = HcMixParams{
            .seq_len = @intCast(seq_len),
            .d = @intCast(d),
            .hc_count = @intCast(hc_count),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(d)), 256);
        try enc.dispatchThreads(
            &self.mtp_combine,
            .{ @intCast(d), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ fc_hid.binding(0), fc_emb.binding(1), hyper_out.binding(2) },
            &.{BytesBinding.fromValue(HcMixParams, &params, 3)},
        );
    }

    pub fn encodeGatherLastRowsF32(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        src_raw: BufferSlice,
        dst_f32: BufferSlice,
        src_rows: []const u32,
        row_elems: usize,
        is_f16: bool,
    ) MetalError!void {
        if (src_rows.len == 0 or src_rows.len > 16) return error.InvalidThreadgroupSize;
        var params = GatherLastRowsParams{
            .n_rows = @intCast(src_rows.len),
            .row_elems = @intCast(row_elems),
            .is_f16 = if (is_f16) 1 else 0,
        };
        for (src_rows, 0..) |r, i| params.src_rows[i] = r;
        const tg_x: u64 = @min(@as(u64, @intCast(row_elems)), 256);
        try enc.dispatchThreads(
            &self.gather_last_rows_f32,
            .{ @intCast(row_elems), @intCast(src_rows.len), 1 },
            .{ tg_x, 1, 1 },
            &.{ src_raw.binding(0), dst_f32.binding(1) },
            &.{BytesBinding.fromValue(GatherLastRowsParams, &params, 2)},
        );
    }

    pub fn encodeArgmaxSplitVF32(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        logits: BufferSlice,
        part_vals: BufferSlice,
        part_ids: BufferSlice,
        out_tokens: BufferSlice,
        vocab_size: usize,
        m: usize,
    ) MetalError!void {
        if (m == 0) return;
        const params = ArgmaxSplitVParams{
            .vocab_size = @intCast(vocab_size),
            .m = @intCast(m),
            .num_splits = @intCast(ARGMAX_SPLITV_SPLITS),
        };
        try enc.dispatchThreadgroups(
            &self.argmax_splitv_stage1_f32,
            .{ @intCast(ARGMAX_SPLITV_SPLITS), @intCast(m), 1 },
            .{ 256, 1, 1 },
            &.{ logits.binding(0), part_vals.binding(1), part_ids.binding(2) },
            &.{BytesBinding.fromValue(ArgmaxSplitVParams, &params, 3)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.argmax_splitv_stage2_f32,
            .{ @intCast(m), 1, 1 },
            .{ 64, 1, 1 },
            &.{ part_vals.binding(0), part_ids.binding(1), out_tokens.binding(2) },
            &.{BytesBinding.fromValue(ArgmaxSplitVParams, &params, 3)},
        );
    }

    pub fn encodeArgmaxProbSplitVF32(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        logits: BufferSlice,
        part_vals: BufferSlice,
        part_ids: BufferSlice,
        part_sums: BufferSlice,
        out_tokens: BufferSlice,
        out_probs: BufferSlice,
        vocab_size: usize,
        m: usize,
    ) MetalError!void {
        if (m == 0) return;
        const params = ArgmaxSplitVParams{
            .vocab_size = @intCast(vocab_size),
            .m = @intCast(m),
            .num_splits = @intCast(ARGMAX_SPLITV_SPLITS),
        };
        try enc.dispatchThreadgroups(
            &self.argmax_prob_splitv_stage1_f32,
            .{ @intCast(ARGMAX_SPLITV_SPLITS), @intCast(m), 1 },
            .{ 256, 1, 1 },
            &.{ logits.binding(0), part_vals.binding(1), part_ids.binding(2), part_sums.binding(3) },
            &.{BytesBinding.fromValue(ArgmaxSplitVParams, &params, 4)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.argmax_prob_splitv_stage2_f32,
            .{ @intCast(m), 1, 1 },
            .{ 64, 1, 1 },
            &.{ part_vals.binding(0), part_ids.binding(1), part_sums.binding(2), out_tokens.binding(3), out_probs.binding(4) },
            &.{BytesBinding.fromValue(ArgmaxSplitVParams, &params, 5)},
        );
    }

    pub fn encodeTopkSplitVStatsF32(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        logits: BufferSlice,
        part_ids: BufferSlice,
        part_vals: BufferSlice,
        part_flags: BufferSlice,
        part_max: BufferSlice,
        part_sum_exp: BufferSlice,
        out_ids: BufferSlice,
        out_vals: BufferSlice,
        out_flags: BufferSlice,
        out_sum_exp: BufferSlice,
        m: usize,
        vocab_size: usize,
        top_k: usize,
        inv_temp: f32,
    ) MetalError!void {
        if (m == 0 or top_k == 0 or top_k > TOPK_SPLITV_MAX_K) return error.InvalidThreadgroupSize;
        const params = TopKSplitVStatsParams{
            .m = @intCast(m),
            .vocab_size = @intCast(vocab_size),
            .top_k = @intCast(top_k),
            .num_splits = @intCast(TOPK_SPLITV_SPLITS),
            .inv_temp = inv_temp,
        };
        try enc.dispatchThreadgroups(
            &self.topk_splitv_stats_stage1_f32,
            .{ @intCast(TOPK_SPLITV_SPLITS), @intCast(m), 1 },
            .{ 256, 1, 1 },
            &.{
                logits.binding(0),
                part_ids.binding(1),
                part_vals.binding(2),
                part_flags.binding(3),
                part_max.binding(4),
                part_sum_exp.binding(5),
            },
            &.{BytesBinding.fromValue(TopKSplitVStatsParams, &params, 6)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.topk_splitv_stats_stage2_f32,
            .{ 1, @intCast(m), 1 },
            .{ 256, 1, 1 },
            &.{
                part_ids.binding(0),
                part_vals.binding(1),
                part_flags.binding(2),
                part_max.binding(3),
                part_sum_exp.binding(4),
                out_ids.binding(5),
                out_vals.binding(6),
                out_flags.binding(7),
                out_sum_exp.binding(8),
            },
            &.{BytesBinding.fromValue(TopKSplitVStatsParams, &params, 9)},
        );
    }
};

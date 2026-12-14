const std = @import("std");
const core = @import("../core/mod.zig");
const metal = @import("../metal/mod.zig");
const qwen38 = @import("../qwen38/mod.zig");
const config_mod = @import("config.zig");
const metal_kernels = @import("metal_kernels.zig");
const metal_weights = @import("metal_weights.zig");
const mflash_kv = @import("mflash_kv.zig");

const Device = metal.Device;
const Buffer = metal.Buffer;
const BufferSlice = metal.BufferSlice;
const ComputeEncoder = metal.ComputeEncoder;
const KvPrecision = metal.KvPrecision;
const Int8KernelLib = metal.int8_kernels.Int8KernelLib;
const MetalError = core.MetalError;
const MFlashKvStore = mflash_kv.MFlashKvStore;
const Qwen4Config = config_mod.Qwen4Config;
const Qwen4KernelLib = metal_kernels.Qwen4KernelLib;
const MropeSpec = metal_kernels.MropeSpec;
const Qwen4MetalWeights = metal_weights.Qwen4MetalWeights;
const MetalLayerWeights = metal_weights.MetalLayerWeights;
const MetalQsaWeights = metal_weights.MetalQsaWeights;
const MetalHcWeights = metal_weights.MetalHcWeights;
const MetalHint8Weight = metal_weights.MetalHint8Weight;
const StackedHint8Bank = metal_weights.StackedHint8Bank;
const Qwen38KernelLib = qwen38.Qwen38KernelLib;
const Qwen38FastKernelLib = qwen38.Qwen38FastKernelLib;

pub const DEFAULT_PREFILL_CHUNK: usize = 4096;
pub const INITIAL_QSA_KV_CAP: usize = 32768;
pub const BATCH_INITIAL_QSA_KV_CAP: usize = 4096;
pub const MAX_BATCH_SLOTS: usize = 8;
pub const MAX_VERIFY_TOKENS: usize = 16;
pub const MAX_PREFIX_CHECKPOINTS: usize = 4;
pub const MAX_TAP_LAYERS: usize = qwen38.dflash2.MAX_DFLASH2_TAPS;
const QSA_DECODE_SPLITS: usize = 8;
const QSA_BATCH_MAX_SPLITS: usize = 16;
const QSA_TOPK_MULTI_MAX_M: usize = 8;
const QSA_SCORE_TILE: usize = 256;
const HINT8_SEED: u32 = config_mod.HINT8_SEED;
const HINT8_BLOCK_SIZE: usize = config_mod.HINT8_BLOCK_SIZE;

fn nextQsaScoreTileLen(remaining: usize, tile_cap: usize) usize {
    if (remaining <= tile_cap) return remaining;
    if (remaining < tile_cap + 8 and tile_cap > 32) return tile_cap - 32;
    return tile_cap;
}

const VerifyMode = enum {
    none,
    ping_pong_m2,
    ping_pong_multi,
};

pub const Qwen4SessionConfig = struct {
    max_seq: usize = 32768,
    initial_kv_cap: ?usize = null,
    max_prefill_chunk: usize = DEFAULT_PREFILL_CHUNK,
    max_verify_tokens: usize = MAX_VERIFY_TOKENS,
    kv_precision: KvPrecision = .i8,
    use_wy64_prefill: bool = true,
    kv_hot_tokens: usize = 0,
};

pub fn computeEffectiveHotTokens(requested_hot: usize, max_seq: usize) usize {
    if (requested_hot == 0) return 0;
    const req_aligned = mflash_kv.alignHotTokens(requested_hot);
    const max_aligned = mflash_kv.alignHotTokens(@max(max_seq, mflash_kv.BLOCK_TOKENS));
    return @min(req_aligned, max_aligned);
}

const ActiveCmdEnc = struct {
    device: *Device,
    cmd: metal.CommandBuffer,
    cmd_owned: bool = true,
    enc: ComputeEncoder,
    enc_active: bool = true,

    fn initInPlace(self: *ActiveCmdEnc, device: *Device) MetalError!void {
        self.* = .{
            .device = device,
            .cmd = try device.beginCommandBuffer(),
            .cmd_owned = true,
            .enc = undefined,
            .enc_active = false,
        };
        errdefer {
            self.cmd.deinit();
            self.cmd_owned = false;
        }
        self.enc = try self.cmd.beginComputeEncoderConcurrent();
        self.enc_active = true;
    }

    fn initWithCmdInPlace(self: *ActiveCmdEnc, device: *Device, cmd: metal.CommandBuffer, owned_flag: *bool) MetalError!void {
        self.* = .{
            .device = device,
            .cmd = cmd,
            .cmd_owned = true,
            .enc = undefined,
            .enc_active = false,
        };
        owned_flag.* = false;
        errdefer {
            self.cmd.deinit();
            self.cmd_owned = false;
        }
        self.enc = try self.cmd.beginComputeEncoderConcurrent();
        self.enc_active = true;
    }

    fn deinit(self: *ActiveCmdEnc) void {
        if (self.enc_active) {
            self.enc.end();
            self.enc_active = false;
        }
        if (self.cmd_owned) {
            self.cmd.deinit();
            self.cmd_owned = false;
        }
    }

    fn endEncoder(self: *ActiveCmdEnc) void {
        if (self.enc_active) {
            self.enc.end();
            self.enc_active = false;
        }
    }

    fn reopenEncoder(self: *ActiveCmdEnc) MetalError!void {
        if (!self.enc_active) {
            self.enc = try self.cmd.beginComputeEncoderConcurrent();
            self.enc_active = true;
        }
    }

    fn syncAndReopen(self: *ActiveCmdEnc, label: []const u8) MetalError!void {
        if (self.enc_active) {
            self.enc.end();
            self.enc_active = false;
        }
        if (self.cmd_owned) {
            _ = try self.cmd.commitAndWait(null, label);
            self.cmd.deinit();
            self.cmd_owned = false;
        }
        self.cmd = try self.device.beginCommandBuffer();
        self.cmd_owned = true;
        self.enc = try self.cmd.beginComputeEncoderConcurrent();
        self.enc_active = true;
    }
};

const MFlashLayerRef = struct {
    store: *MFlashKvStore,
    layer_idx: usize,
    cmd_ctx: ?*ActiveCmdEnc,
};

const MultimodalChunkSpec = struct {
    img_slots: BufferSlice,
    img_embeds: BufferSlice,
    pos_thw: BufferSlice,
    mtp_img_slots: ?BufferSlice = null,
    mtp_pos_thw: ?BufferSlice = null,
};

pub const GdnLayerState = struct {
    conv_state: [3]Buffer, // triple-buffered [(K-1), conv_dim] f32 for race-free fused conv+step on M=1 & M=2 ping-pong
    ssm_state: [2]Buffer, // double-buffered [n_v, dk, dv] f32
    conv_active: u8 = 0,
    ssm_active: u1 = 0,

    fn init(device: *Device, cfg: *const Qwen4Config) MetalError!GdnLayerState {
        const conv_bytes = cfg.linear_conv_kernel_dim * cfg.gdnConvDim() * @sizeOf(f32);
        const ssm_bytes = cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim * @sizeOf(f32);
        var cs0 = try device.allocShared(conv_bytes);
        errdefer cs0.deinit();
        var cs1 = try device.allocShared(conv_bytes);
        errdefer cs1.deinit();
        var cs2 = try device.allocShared(conv_bytes);
        errdefer cs2.deinit();
        var ss0 = try device.allocShared(ssm_bytes);
        errdefer ss0.deinit();
        const ss1 = try device.allocShared(ssm_bytes);
        return .{ .conv_state = .{ cs0, cs1, cs2 }, .ssm_state = .{ ss0, ss1 }, .conv_active = 0, .ssm_active = 0 };
    }

    pub inline fn curConv(self: *GdnLayerState) *Buffer {
        return &self.conv_state[self.conv_active];
    }

    inline fn nextConv1(self: *GdnLayerState) *Buffer {
        return &self.conv_state[(self.conv_active + 1) % 3];
    }

    inline fn nextConv2(self: *GdnLayerState) *Buffer {
        return &self.conv_state[(self.conv_active + 2) % 3];
    }

    pub inline fn curSsm(self: *GdnLayerState) *Buffer {
        return &self.ssm_state[self.ssm_active];
    }

    inline fn altSsm(self: *GdnLayerState) *Buffer {
        return &self.ssm_state[1 - self.ssm_active];
    }

    fn deinit(self: *GdnLayerState) void {
        self.ssm_state[1].deinit();
        self.ssm_state[0].deinit();
        self.conv_state[2].deinit();
        self.conv_state[1].deinit();
        self.conv_state[0].deinit();
    }
};

pub const QsaLayerState = struct {
    kv_precision: KvPrecision,
    padded_seq: usize,
    hot_tokens: usize = 0,
    max_blocks: usize,
    k_cache: Buffer, // [n_kv, kvStrideSeq(), hd] f32 or i8
    v_cache: Buffer,
    k_scales: ?Buffer = null, // [n_kv, kvStrideSeq(), n_groups] f16 (i8 only, Group-64)
    v_scales: ?Buffer = null,
    blk_to_slot: ?Buffer = null, // [ceil(padded_seq / 16)] u32 shared (MFlash only)
    idx_raw_k_tail: [2]Buffer, // double-buffered [max(1, compress_ratio - 1), idx_hd] f16
    tail_active: u1 = 0,
    idx_block_k: Buffer, // [max_blocks, idx_hd] f16

    pub inline fn kvStrideSeq(self: *const QsaLayerState) usize {
        return if (self.hot_tokens > 0) self.hot_tokens else self.padded_seq;
    }

    fn init(device: *Device, cfg: *const Qwen4Config, max_seq: usize, kv_precision: KvPrecision, hot_tokens_in: usize) MetalError!QsaLayerState {
        const padded_seq = ((max_seq + 31) / 32) * 32;
        const hot_tokens = mflash_kv.alignHotTokens(hot_tokens_in);
        const kv_seq_cap = if (hot_tokens > 0) hot_tokens else padded_seq;
        const max_blocks = @max(@as(usize, 1), (padded_seq + cfg.indexer_compress_ratio - 1) / cfg.indexer_compress_ratio);
        const elem_bytes: usize = if (kv_precision == .i8) 1 else @sizeOf(f32);
        const kv_bytes = cfg.num_key_value_heads * kv_seq_cap * cfg.head_dim * elem_bytes;

        var kc = if (hot_tokens > 0) try device.allocShared(kv_bytes) else try device.allocPrivate(kv_bytes);
        errdefer kc.deinit();
        var vc = if (hot_tokens > 0) try device.allocShared(kv_bytes) else try device.allocPrivate(kv_bytes);
        errdefer vc.deinit();

        var ks: ?Buffer = null;
        errdefer if (ks) |*b| b.deinit();
        var vs: ?Buffer = null;
        errdefer if (vs) |*b| b.deinit();
        if (kv_precision == .i8) {
            const n_groups: usize = (cfg.head_dim + 63) / 64;
            const scale_bytes = cfg.num_key_value_heads * kv_seq_cap * n_groups * @sizeOf(f16);
            ks = if (hot_tokens > 0) try device.allocShared(scale_bytes) else try device.allocPrivate(scale_bytes);
            vs = if (hot_tokens > 0) try device.allocShared(scale_bytes) else try device.allocPrivate(scale_bytes);
        }

        var b2s: ?Buffer = null;
        errdefer if (b2s) |*b| b.deinit();
        if (hot_tokens > 0) {
            const mflash_blks = @max(@as(usize, 1), (padded_seq + mflash_kv.BLOCK_TOKENS - 1) / mflash_kv.BLOCK_TOKENS);
            b2s = try device.allocShared(mflash_blks * @sizeOf(u32));
        }

        const tail_rows = @max(@as(usize, 1), cfg.indexer_compress_ratio -| 1);
        const tail_bytes = tail_rows * cfg.indexer_head_dim * @sizeOf(f16);
        var rk_tail0 = try device.allocPrivate(tail_bytes);
        errdefer rk_tail0.deinit();
        var rk_tail1 = try device.allocPrivate(tail_bytes);
        errdefer rk_tail1.deinit();
        const bk = try device.allocPrivate(max_blocks * cfg.indexer_head_dim * @sizeOf(f16));

        return .{
            .kv_precision = kv_precision,
            .padded_seq = padded_seq,
            .hot_tokens = hot_tokens,
            .max_blocks = max_blocks,
            .k_cache = kc,
            .v_cache = vc,
            .k_scales = ks,
            .v_scales = vs,
            .blk_to_slot = b2s,
            .idx_raw_k_tail = .{ rk_tail0, rk_tail1 },
            .tail_active = 0,
            .idx_block_k = bk,
        };
    }

    fn toMFlashTarget(self: *QsaLayerState) MetalError!mflash_kv.LayerTarget {
        const k_bytes = self.k_cache.asBytesMut() catch return MetalError.PrivateBufferNotCpuAccessible;
        const v_bytes = self.v_cache.asBytesMut() catch return MetalError.PrivateBufferNotCpuAccessible;
        const ks_bytes: ?[*]u8 = if (self.k_scales) |*b| (b.asBytesMut() catch return MetalError.PrivateBufferNotCpuAccessible).ptr else null;
        const vs_bytes: ?[*]u8 = if (self.v_scales) |*b| (b.asBytesMut() catch return MetalError.PrivateBufferNotCpuAccessible).ptr else null;
        const b2s_slice = self.blk_to_slot.?.asSliceMut(u32) catch return MetalError.PrivateBufferNotCpuAccessible;
        return .{
            .k_ptr = k_bytes.ptr,
            .v_ptr = v_bytes.ptr,
            .ks_ptr = ks_bytes,
            .vs_ptr = vs_bytes,
            .blk_to_slot_ptr = b2s_slice.ptr,
            .blk_to_slot_cap = b2s_slice.len,
        };
    }

    pub inline fn curTail(self: *QsaLayerState) *Buffer {
        return &self.idx_raw_k_tail[self.tail_active];
    }

    pub inline fn curTailConst(self: *const QsaLayerState) *const Buffer {
        return &self.idx_raw_k_tail[self.tail_active];
    }

    inline fn altTail(self: *QsaLayerState) *Buffer {
        return &self.idx_raw_k_tail[1 - self.tail_active];
    }

    fn deinit(self: *QsaLayerState) void {
        self.idx_block_k.deinit();
        self.idx_raw_k_tail[1].deinit();
        self.idx_raw_k_tail[0].deinit();
        if (self.blk_to_slot) |*b| b.deinit();
        if (self.v_scales) |*b| b.deinit();
        if (self.k_scales) |*b| b.deinit();
        self.v_cache.deinit();
        self.k_cache.deinit();
    }
};

pub const LayerState = union(config_mod.LayerType) {
    linear_attention: GdnLayerState,
    full_attention: QsaLayerState,

    fn deinit(self: *LayerState) void {
        switch (self.*) {
            .linear_attention => |*g| g.deinit(),
            .full_attention => |*q| q.deinit(),
        }
    }
};

const BatchGdnLayerState = struct {
    conv_state: [2]Buffer, // double-buffered [(K-1), conv_dim] f32 for race-free M=1 fused conv+step
    ssm_state: Buffer, // single-buffered [n_v, dk, dv] f32 (updated in-place, half RAM of verify double-buffer)
    conv_active: u1 = 0,

    fn init(device: *Device, cfg: *const Qwen4Config) MetalError!BatchGdnLayerState {
        const conv_bytes = cfg.linear_conv_kernel_dim * cfg.gdnConvDim() * @sizeOf(f32);
        const ssm_bytes = cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim * @sizeOf(f32);
        var cs0 = try device.allocShared(conv_bytes);
        errdefer cs0.deinit();
        var cs1 = try device.allocShared(conv_bytes);
        errdefer cs1.deinit();
        const ss = try device.allocShared(ssm_bytes);
        return .{ .conv_state = .{ cs0, cs1 }, .ssm_state = ss, .conv_active = 0 };
    }

    inline fn curConv(self: *BatchGdnLayerState) *Buffer {
        return &self.conv_state[self.conv_active];
    }

    inline fn nextConv1(self: *BatchGdnLayerState) *Buffer {
        return &self.conv_state[1 - self.conv_active];
    }

    inline fn curSsm(self: *BatchGdnLayerState) *Buffer {
        return &self.ssm_state;
    }

    fn reset(self: *BatchGdnLayerState) MetalError!void {
        self.conv_active = 0;
        @memset(try self.conv_state[0].asBytesMut(), 0);
        @memset(try self.conv_state[1].asBytesMut(), 0);
        @memset(try self.ssm_state.asBytesMut(), 0);
    }

    fn deinit(self: *BatchGdnLayerState) void {
        self.ssm_state.deinit();
        self.conv_state[1].deinit();
        self.conv_state[0].deinit();
    }
};

const BatchLayerState = union(config_mod.LayerType) {
    linear_attention: BatchGdnLayerState,
    full_attention: QsaLayerState,

    fn deinit(self: *BatchLayerState) void {
        switch (self.*) {
            .linear_attention => |*g| g.deinit(),
            .full_attention => |*q| q.deinit(),
        }
    }
};

const BatchSlotState = struct {
    layer_states: []BatchLayerState,
    mflash_kv: ?MFlashKvStore = null,
    ple_conv_state: ?Buffer = null, // [state_len, hc_dim] f32 shared
    ple_prev: [config_mod.MAX_NGRAM_SIZE]u32 = @splat(0),
    pos: usize = 0,
    kv_cap: usize = 0,
    active: bool = false,

    fn init(
        allocator: std.mem.Allocator,
        device: *Device,
        cfg: *const Qwen4Config,
        init_kv_cap: usize,
        kv_precision: KvPrecision,
        hot_tokens: usize,
    ) !BatchSlotState {
        const layer_states = try allocator.alloc(BatchLayerState, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (0..built) |i| layer_states[i].deinit();
            allocator.free(layer_states);
        }
        for (0..cfg.num_hidden_layers) |li| {
            layer_states[li] = switch (cfg.layer_types[li]) {
                .linear_attention => .{ .linear_attention = try BatchGdnLayerState.init(device, cfg) },
                .full_attention => .{ .full_attention = try QsaLayerState.init(device, cfg, init_kv_cap, kv_precision, hot_tokens) },
            };
            built += 1;
        }
        var mflash_store: ?MFlashKvStore = null;
        errdefer if (mflash_store) |*mf| mf.deinit();
        if (hot_tokens > 0) {
            const num_qsa = cfg.numFullAttnLayers();
            if (num_qsa > 0) {
                const targets = try allocator.alloc(mflash_kv.LayerTarget, num_qsa);
                defer allocator.free(targets);
                var qi: usize = 0;
                for (layer_states) |*st| {
                    if (st.* == .full_attention) {
                        targets[qi] = try st.full_attention.toMFlashTarget();
                        qi += 1;
                    }
                }
                mflash_store = try MFlashKvStore.init(allocator, cfg, num_qsa, kv_precision, hot_tokens, init_kv_cap, targets);
            }
        }
        var ple_conv: ?Buffer = null;
        if (cfg.has_ple) {
            const pbytes = cfg.pleConvStateLen() * cfg.hcDim() * @sizeOf(f32);
            ple_conv = try device.allocShared(pbytes);
        }
        var slot = BatchSlotState{
            .layer_states = layer_states,
            .mflash_kv = mflash_store,
            .ple_conv_state = ple_conv,
            .kv_cap = init_kv_cap,
            .active = false,
        };
        @memset(&slot.ple_prev, cfg.eos_token_id);
        return slot;
    }

    fn reset(self: *BatchSlotState, cfg: *const Qwen4Config) MetalError!void {
        const had_state = (self.pos > 0);
        self.pos = 0;
        @memset(&self.ple_prev, cfg.eos_token_id);
        if (!had_state) return;
        for (self.layer_states) |*st| {
            switch (st.*) {
                .linear_attention => |*g| try g.reset(),
                .full_attention => |*q| q.tail_active = 0,
            }
        }
        if (self.mflash_kv) |*mf| mf.reset();
        if (self.ple_conv_state) |*p| {
            @memset(try p.asBytesMut(), 0);
        }
    }

    fn deinit(self: *BatchSlotState, allocator: std.mem.Allocator) void {
        if (self.mflash_kv) |*mf| mf.deinit();
        if (self.ple_conv_state) |*p| p.deinit();
        for (self.layer_states) |*st| st.deinit();
        allocator.free(self.layer_states);
    }
};

const LayerStateView = union(config_mod.LayerType) {
    linear_attention: struct {
        cur_conv: *Buffer,
        next_conv1: *Buffer,
        next_conv2: ?*Buffer,
        cur_ssm: *Buffer,
        alt_ssm: ?*Buffer,
        main_gdn: ?*GdnLayerState = null,
        batch_gdn: ?*BatchGdnLayerState = null,

        inline fn advanceConv(self: *@This()) void {
            if (self.main_gdn) |g| {
                g.conv_active = (g.conv_active + 1) % 3;
            } else if (self.batch_gdn) |bg| {
                bg.conv_active ^= 1;
            }
        }
    },
    full_attention: *QsaLayerState,

    fn fromMain(st: *LayerState) LayerStateView {
        return switch (st.*) {
            .linear_attention => |*g| .{ .linear_attention = .{
                .cur_conv = g.curConv(),
                .next_conv1 = g.nextConv1(),
                .next_conv2 = g.nextConv2(),
                .cur_ssm = g.curSsm(),
                .alt_ssm = g.altSsm(),
                .main_gdn = g,
            } },
            .full_attention => |*q| .{ .full_attention = q },
        };
    }

    fn fromBatch(st: *BatchLayerState) LayerStateView {
        return switch (st.*) {
            .linear_attention => |*g| .{ .linear_attention = .{
                .cur_conv = g.curConv(),
                .next_conv1 = g.nextConv1(),
                .next_conv2 = null,
                .cur_ssm = g.curSsm(),
                .alt_ssm = null,
                .batch_gdn = g,
            } },
            .full_attention => |*q| .{ .full_attention = q },
        };
    }
};

const VerifySnapshot = struct {
    allocator: std.mem.Allocator,
    num_gdn: usize,
    num_qsa: usize,
    layer_to_gdn: []?usize,
    layer_to_qsa: []?usize,
    capture_qkv_in: []Buffer, // [max_verify, conv_dim] f32
    // Double-buffered (sk, delta, decay) so fused in-register pending SSM replay on step N+1
    // can read slot `1 - cap_active` while step N+1 writes its own captures to `cap_active`!
    capture_sk: [2][]Buffer, // 2 x [max_verify, n_k, dk] f32
    capture_delta: [2][]Buffer, // 2 x [max_verify, n_v, dv] f32
    capture_decay: [2][]Buffer, // 2 x [max_verify, n_v] f32
    capture_idx_raw_k: []Buffer, // [max_verify, idx_hd] f16 per QSA layer
    cap_active: u1 = 0,
    capture_ple_conv_in: ?Buffer = null,
    saved_ple_prev: [config_mod.MAX_NGRAM_SIZE]u32 = @splat(0),
    verify_tokens: [MAX_VERIFY_TOKENS]u32 = @splat(0),
    saved_pos: usize = 0,
    last_verify_m: usize = 0,
    valid: bool = false,
    ping_pong_m2: bool = false,
    ping_pong_multi: bool = false,

    fn init(allocator: std.mem.Allocator, device: *Device, cfg: *const Qwen4Config, max_verify: usize) !VerifySnapshot {
        const map = try allocator.alloc(?usize, cfg.num_hidden_layers);
        errdefer allocator.free(map);
        const qsa_map = try allocator.alloc(?usize, cfg.num_hidden_layers);
        errdefer allocator.free(qsa_map);
        var num_gdn: usize = 0;
        var num_qsa: usize = 0;
        for (cfg.layer_types, 0..) |lt, li| {
            if (lt == .linear_attention) {
                map[li] = num_gdn;
                qsa_map[li] = null;
                num_gdn += 1;
            } else {
                map[li] = null;
                qsa_map[li] = num_qsa;
                num_qsa += 1;
            }
        }

        const cap_qkv_in = try allocator.alloc(Buffer, num_gdn);
        errdefer allocator.free(cap_qkv_in);
        const cap_sk0 = try allocator.alloc(Buffer, num_gdn);
        errdefer allocator.free(cap_sk0);
        const cap_sk1 = try allocator.alloc(Buffer, num_gdn);
        errdefer allocator.free(cap_sk1);
        const cap_delta0 = try allocator.alloc(Buffer, num_gdn);
        errdefer allocator.free(cap_delta0);
        const cap_delta1 = try allocator.alloc(Buffer, num_gdn);
        errdefer allocator.free(cap_delta1);
        const cap_decay0 = try allocator.alloc(Buffer, num_gdn);
        errdefer allocator.free(cap_decay0);
        const cap_decay1 = try allocator.alloc(Buffer, num_gdn);
        errdefer allocator.free(cap_decay1);
        const cap_raw_k = try allocator.alloc(Buffer, num_qsa);
        errdefer allocator.free(cap_raw_k);

        var built: usize = 0;
        errdefer {
            for (0..built) |i| {
                cap_decay1[i].deinit();
                cap_decay0[i].deinit();
                cap_delta1[i].deinit();
                cap_delta0[i].deinit();
                cap_sk1[i].deinit();
                cap_sk0[i].deinit();
                cap_qkv_in[i].deinit();
            }
        }

        const qkv_bytes = max_verify * cfg.gdnConvDim() * @sizeOf(f32);
        const sk_bytes = max_verify * cfg.gdnKeyDim() * @sizeOf(f32);
        const delta_bytes = max_verify * cfg.gdnValueDim() * @sizeOf(f32);
        const decay_bytes = max_verify * cfg.linear_num_value_heads * @sizeOf(f32);

        for (0..num_gdn) |i| {
            cap_qkv_in[i] = try device.allocPrivate(qkv_bytes);
            errdefer cap_qkv_in[i].deinit();
            cap_sk0[i] = try device.allocPrivate(sk_bytes);
            errdefer cap_sk0[i].deinit();
            cap_sk1[i] = try device.allocPrivate(sk_bytes);
            errdefer cap_sk1[i].deinit();
            cap_delta0[i] = try device.allocPrivate(delta_bytes);
            errdefer cap_delta0[i].deinit();
            cap_delta1[i] = try device.allocPrivate(delta_bytes);
            errdefer cap_delta1[i].deinit();
            cap_decay0[i] = try device.allocPrivate(decay_bytes);
            errdefer cap_decay0[i].deinit();
            cap_decay1[i] = try device.allocPrivate(decay_bytes);
            built += 1;
        }

        var built_qsa: usize = 0;
        errdefer {
            for (0..built_qsa) |i| cap_raw_k[i].deinit();
        }
        const raw_k_cap_bytes = max_verify * cfg.indexer_head_dim * @sizeOf(f16);
        for (0..num_qsa) |i| {
            cap_raw_k[i] = try device.allocPrivate(raw_k_cap_bytes);
            built_qsa += 1;
        }

        var cap_ple_in: ?Buffer = null;
        if (cfg.has_ple) {
            cap_ple_in = try device.allocPrivate(max_verify * cfg.hcDim() * @sizeOf(f32));
        }

        return .{
            .allocator = allocator,
            .num_gdn = num_gdn,
            .num_qsa = num_qsa,
            .layer_to_gdn = map,
            .layer_to_qsa = qsa_map,
            .capture_qkv_in = cap_qkv_in,
            .capture_sk = .{ cap_sk0, cap_sk1 },
            .capture_delta = .{ cap_delta0, cap_delta1 },
            .capture_decay = .{ cap_decay0, cap_decay1 },
            .capture_idx_raw_k = cap_raw_k,
            .cap_active = 0,
            .capture_ple_conv_in = cap_ple_in,
        };
    }

    fn deinit(self: *VerifySnapshot) void {
        if (self.capture_ple_conv_in) |*b| b.deinit();
        for (0..self.num_qsa) |i| {
            self.capture_idx_raw_k[i].deinit();
        }
        for (0..self.num_gdn) |i| {
            self.capture_decay[1][i].deinit();
            self.capture_decay[0][i].deinit();
            self.capture_delta[1][i].deinit();
            self.capture_delta[0][i].deinit();
            self.capture_sk[1][i].deinit();
            self.capture_sk[0][i].deinit();
            self.capture_qkv_in[i].deinit();
        }
        self.allocator.free(self.capture_idx_raw_k);
        self.allocator.free(self.capture_decay[1]);
        self.allocator.free(self.capture_decay[0]);
        self.allocator.free(self.capture_delta[1]);
        self.allocator.free(self.capture_delta[0]);
        self.allocator.free(self.capture_sk[1]);
        self.allocator.free(self.capture_sk[0]);
        self.allocator.free(self.capture_qkv_in);
        self.allocator.free(self.layer_to_qsa);
        self.allocator.free(self.layer_to_gdn);
    }
};

const PrefixCheckpoint = struct {
    saved_conv: []Buffer,
    saved_ssm: []Buffer,
    saved_idx_raw_k_tail: []Buffer,
    saved_mtp_idx_raw_k_tail: ?Buffer = null,
    saved_last_hyper: ?Buffer = null,
    saved_ple_conv: ?Buffer = null,
    saved_ple_prev: [config_mod.MAX_NGRAM_SIZE]u32 = @splat(0),
    saved_pos: usize = 0,
    saved_mtp_pos: usize = 0,
    saved_mrope_pos_offset: i64 = 0,
    valid: bool = false,

    fn init(allocator: std.mem.Allocator, device: *Device, cfg: *const Qwen4Config, num_gdn: usize, num_qsa: usize, has_mtp: bool) !PrefixCheckpoint {
        const sc = try allocator.alloc(Buffer, num_gdn);
        errdefer allocator.free(sc);
        const ss = try allocator.alloc(Buffer, num_gdn);
        errdefer allocator.free(ss);
        const st = try allocator.alloc(Buffer, num_qsa);
        errdefer allocator.free(st);
        var built: usize = 0;
        errdefer {
            for (0..built) |i| {
                ss[i].deinit();
                sc[i].deinit();
            }
        }
        const conv_bytes = cfg.linear_conv_kernel_dim * cfg.gdnConvDim() * @sizeOf(f32);
        const ssm_bytes = cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim * @sizeOf(f32);
        for (0..num_gdn) |i| {
            sc[i] = try device.allocPrivate(conv_bytes);
            errdefer sc[i].deinit();
            ss[i] = try device.allocPrivate(ssm_bytes);
            built += 1;
        }
        var built_qsa: usize = 0;
        errdefer {
            for (0..built_qsa) |i| st[i].deinit();
        }
        const tail_rows = @max(@as(usize, 1), cfg.indexer_compress_ratio -| 1);
        const tail_bytes = tail_rows * cfg.indexer_head_dim * @sizeOf(f16);
        for (0..num_qsa) |i| {
            st[i] = try device.allocPrivate(tail_bytes);
            built_qsa += 1;
        }
        var smt: ?Buffer = null;
        errdefer if (smt) |*b| b.deinit();
        var slh: ?Buffer = null;
        errdefer if (slh) |*b| b.deinit();
        if (has_mtp) {
            smt = try device.allocPrivate(tail_bytes);
            slh = try device.allocPrivate(cfg.hcDim() * @sizeOf(f32));
        }
        var sp: ?Buffer = null;
        if (cfg.has_ple) {
            sp = try device.allocPrivate(cfg.pleConvStateLen() * cfg.hcDim() * @sizeOf(f32));
        }
        return .{
            .saved_conv = sc,
            .saved_ssm = ss,
            .saved_idx_raw_k_tail = st,
            .saved_mtp_idx_raw_k_tail = smt,
            .saved_last_hyper = slh,
            .saved_ple_conv = sp,
        };
    }

    fn deinit(self: *PrefixCheckpoint, allocator: std.mem.Allocator) void {
        if (self.saved_ple_conv) |*b| b.deinit();
        if (self.saved_last_hyper) |*b| b.deinit();
        if (self.saved_mtp_idx_raw_k_tail) |*b| b.deinit();
        for (self.saved_idx_raw_k_tail) |*b| b.deinit();
        for (self.saved_ssm) |*b| b.deinit();
        for (self.saved_conv) |*b| b.deinit();
        allocator.free(self.saved_idx_raw_k_tail);
        allocator.free(self.saved_ssm);
        allocator.free(self.saved_conv);
    }
};

const PendingCommitReplay = struct {
    accepted_count: usize,
    cap_slot: u1 = 0,
};

pub const MAX_GPU_PENALTY_BASE: usize = 8192;
pub const MAX_GPU_PENALTY_DRAFT: usize = 256;

pub const VerifyPenaltySpec = struct {
    base_entries: []const metal_kernels.PenEntry,
    draft_entries: []const metal_kernels.DraftPenEntry,
    rep_penalty: f32,
    pres_penalty: f32,
    freq_penalty: f32,
};

pub const VerifyTopKResult = struct {
    ids: []const u32,
    vals: []const f32,
    flags: []const u32,
    logits: []const f32,
    top_k: usize,
};

pub const VerifyTopKStatsResult = struct {
    ids: []const u32,
    vals: []const f32,
    flags: []const u32,
    sum_exp: []const f32,
    logits: []const f32,
    top_k: usize,
};

pub const MtpDraftStepGreedyResult = struct {
    token_id: u32,
    prob: f32,
};

pub const MtpDraftStepTopKResult = struct {
    ids: []const u32,
    vals: []const f32,
    flags: []const u32,
    top_k: usize,
};

const PostVerifyOp = union(enum) {
    none,
    argmax,
    topk: struct {
        top_k: usize,
        apply_penalties: bool,
        num_base_pen: usize,
        num_draft_pen: usize,
        rep_penalty: f32,
        pres_penalty: f32,
        freq_penalty: f32,
    },
    topk_stats: struct {
        top_k: usize,
        inv_temp: f32,
        apply_penalties: bool,
        num_base_pen: usize,
        num_draft_pen: usize,
        rep_penalty: f32,
        pres_penalty: f32,
        freq_penalty: f32,
    },
};

const VerifyTopKBuffers = struct {
    part_ids: Buffer,
    part_vals: Buffer,
    part_flags: Buffer,
    part_max: Buffer,
    part_sum_exp: Buffer,
    out_ids: Buffer,
    out_vals: Buffer,
    out_flags: Buffer,
    out_sum_exp: Buffer,
    pen_base: Buffer,
    pen_draft: Buffer,

    fn init(device: *Device, m_cap: usize) MetalError!VerifyTopKBuffers {
        const splits = metal_kernels.TOPK_SPLITV_SPLITS;
        const max_k = metal_kernels.TOPK_SPLITV_MAX_K;
        var part_ids = try device.allocPrivate(m_cap * splits * max_k * @sizeOf(u32));
        errdefer part_ids.deinit();
        var part_vals = try device.allocPrivate(m_cap * splits * max_k * @sizeOf(f32));
        errdefer part_vals.deinit();
        var part_flags = try device.allocPrivate(m_cap * splits * @sizeOf(u32));
        errdefer part_flags.deinit();
        var part_max = try device.allocPrivate(m_cap * splits * @sizeOf(f32));
        errdefer part_max.deinit();
        var part_sum_exp = try device.allocPrivate(m_cap * splits * @sizeOf(f32));
        errdefer part_sum_exp.deinit();
        var out_ids = try device.allocShared(m_cap * max_k * @sizeOf(u32));
        errdefer out_ids.deinit();
        var out_vals = try device.allocShared(m_cap * max_k * @sizeOf(f32));
        errdefer out_vals.deinit();
        var out_flags = try device.allocShared(m_cap * @sizeOf(u32));
        errdefer out_flags.deinit();
        var out_sum_exp = try device.allocShared(m_cap * @sizeOf(f32));
        errdefer out_sum_exp.deinit();
        var pen_base = try device.allocShared(MAX_GPU_PENALTY_BASE * @sizeOf(metal_kernels.PenEntry));
        errdefer pen_base.deinit();
        const pen_draft = try device.allocShared(MAX_GPU_PENALTY_DRAFT * @sizeOf(metal_kernels.DraftPenEntry));
        return .{
            .part_ids = part_ids,
            .part_vals = part_vals,
            .part_flags = part_flags,
            .part_max = part_max,
            .part_sum_exp = part_sum_exp,
            .out_ids = out_ids,
            .out_vals = out_vals,
            .out_flags = out_flags,
            .out_sum_exp = out_sum_exp,
            .pen_base = pen_base,
            .pen_draft = pen_draft,
        };
    }

    fn deinit(self: *VerifyTopKBuffers) void {
        self.pen_draft.deinit();
        self.pen_base.deinit();
        self.out_sum_exp.deinit();
        self.out_flags.deinit();
        self.out_vals.deinit();
        self.out_ids.deinit();
        self.part_sum_exp.deinit();
        self.part_max.deinit();
        self.part_flags.deinit();
        self.part_vals.deinit();
        self.part_ids.deinit();
    }
};

pub const Qwen4MetalSession = struct {
    allocator: std.mem.Allocator,
    device: *Device,
    qwen4_kernels: *const Qwen4KernelLib,
    qwen38_kernels: *const Qwen38KernelLib,
    fast_kernels: Qwen38FastKernelLib,
    int8_kernels: Int8KernelLib,
    weights: *const Qwen4MetalWeights,
    scfg: Qwen4SessionConfig,

    pos: usize = 0,
    mtp_pos: usize = 0,
    mtp_enabled: bool = false,
    kv_cap: usize = 0,
    initial_kv_cap: usize = 0,
    effective_hot_tokens: usize = 0,
    idx_scores_max_blocks: usize = 0,
    mrope_pos_offset: i64 = 0,
    ple_prev: [config_mod.MAX_NGRAM_SIZE]u32 = @splat(0),

    layer_states: []LayerState,
    qsa_layer_index: []?usize,
    batch_slots: [MAX_BATCH_SLOTS]?BatchSlotState = @splat(null),
    ple_conv_state: ?[2]Buffer = null, // double-buffered [state_len, hc_dim] f32 for zero-blit M=2 ping-pong
    ple_active: u1 = 0,
    mtp_qsa_state: ?QsaLayerState = null,
    mflash_kv: ?MFlashKvStore = null,
    mtp_mflash_kv: ?MFlashKvStore = null,
    mflash_sg_scratch: ?Buffer = null,
    mflash_resume_ml: ?Buffer = null,
    last_pre_mixer_hyper: ?Buffer = null, // [hc_dim] f32 (allocated only when weights.mtp != null)
    verify_pre_mixer_hyper: ?Buffer = null, // [max_verify, hc_dim] f32 (allocated only when weights.mtp != null)
    last_hyper_override_row0: bool = false, // true after O(1) ping-pong restoreStateTo(1)
    final_hyper_f32: Buffer, // [hc_dim] f32 scratch for final FP16->FP32 hc_mixer row

    // Scratch buffers sized for `max_batch = @max(max_prefill_chunk, max_verify_tokens)`
    max_batch: usize,
    tok_bufs: [2]Buffer, // double-buffered [max_batch] u32 shared for async pipelined prefill
    tok_buf_idx: u1 = 0,
    cpu_embed_stage_bufs: ?[2]Buffer = null, // double-buffered [max_batch, D] f32 shared when `--cpu-embed` is enabled
    mtp_cpu_embed_stage_buf: ?Buffer = null, // [max_batch, D] f32 shared for MTP when `--cpu-embed` is enabled
    in_flight_prefill_cmd: ?metal.CommandBuffer = null,
    hyper_buf: Buffer, // [max_batch, hc_dim] f32
    hc_normed: Buffer, // [max_batch, hc_dim] f32
    hc_down: Buffer, // [max_batch, hc_lowrank + hc_count] f32
    hc_low: Buffer, // [max_batch, hc_lowrank] f32
    hc_inject: Buffer, // [max_batch, hc_count] f32
    hc_up: Buffer, // [max_batch, hc_dim] f32
    mixed_buf: Buffer, // [max_batch, D] f32
    sub_out: Buffer, // [max_batch, D] f32

    // Shared HINT8-PC activation rotation / W8A8 NAX quantization scratch
    x_rot_buf: Buffer, // [rot_rows, max_k_lin] f32
    x_i8_buf: Buffer, // [padded_rows, max_k_lin] i8
    x_scales_buf: Buffer, // [max_rows] f32 (per-row HINT8-PC)

    // Lazy multimodal upload buffers (only allocated if `prefillMultimodal` is invoked)
    mm_pos_thw_buf: ?Buffer = null, // [3 * expanded_len] u32 shared
    mm_img_slots_buf: ?Buffer = null, // [expanded_len] i32 shared
    mm_img_embeds_buf: ?Buffer = null, // [total_img_tokens, D] f32 shared

    // PLE scratch (double-buffered `ple_emb_buf` for async CPU/GPU prefill overlap!)
    ple_emb_buf: ?[2]Buffer = null, // 2 x [max_batch, ple_embed_dim] f32 shared
    ple_emb_idx: u1 = 0,
    ple_key_raw: ?Buffer = null, // [max_batch, hc_dim] f32
    ple_key_norm: ?Buffer = null,
    ple_query_norm: ?Buffer = null,
    ple_value: ?Buffer = null, // [max_batch, D] f32
    ple_gated: ?Buffer = null, // [max_batch, hc_dim] f32
    ple_conv_in: ?Buffer = null, // [max_batch, hc_dim] f32

    // GDN scratch
    gdn_qkv: Buffer, // [max_batch, conv_dim] f32
    gdn_qkv_conv: Buffer, // [max_batch, conv_dim] f32
    gdn_z: Buffer, // [max_batch, val_dim] f32
    gdn_a: Buffer, // [max_batch, n_v] f32
    gdn_b: Buffer, // [max_batch, n_v] f32
    gdn_out: Buffer, // [max_batch, val_dim] f32

    // QSA scratch
    q_gate_buf: Buffer, // [max_batch, 2 * q_dim] f32
    q_buf: Buffer, // [max_batch, q_dim] f32
    gate_buf: Buffer, // [max_batch, q_dim] f32
    k_buf: Buffer, // [max_batch, kv_dim] f32
    v_buf: Buffer, // [max_batch, kv_dim] f32
    attn_out: Buffer, // [max_batch, q_dim] f32
    idx_qk_buf: Buffer, // [max_batch, (idx_nh+1)*idx_hd] f32
    idx_q_buf: Buffer, // [max_batch, idx_nh*idx_hd] f32
    idx_raw_k_scratch: Buffer, // [max_batch + max(r, MAX_BATCH_SLOTS*r), idx_hd] f16 shared across layers
    idx_scores_buf: Buffer, // [min(max_batch, QSA_SCORE_TILE), max_blocks] f32
    idx_sel_buf: Buffer, // [max_batch, block_topk + 1] u32
    idx_num_sel_buf: Buffer, // [max_batch] u32
    qsa_union_blks: Buffer, // [ceil(max_batch / bq) + MAX_BATCH_SLOTS, bq * max_sel] u32 packed (qmask << 28) | blk
    qsa_union_counts: Buffer, // [ceil(max_batch / bq) + MAX_BATCH_SLOTS] u32
    qsa_topk_part_blks: Buffer, // [QSA_TOPK_MULTI_MAX_M, QSA_TOPK_MULTI_SPLITS, block_topk] u32
    qsa_topk_part_scores: Buffer, // [QSA_TOPK_MULTI_MAX_M, QSA_TOPK_MULTI_SPLITS, block_topk] f32
    qsa_topk_part_counts: Buffer, // [QSA_TOPK_MULTI_MAX_M, QSA_TOPK_MULTI_SPLITS] u32
    sdpa_partial_out: Buffer, // [max_batch_or_splits, n_heads, hd] f32
    sdpa_partial_ml: Buffer,

    // MoE scratch (decode pre-rotated + W8A8 NAX grouped prefill)
    moe_router_logits: Buffer, // [max_batch, num_experts] f32
    moe_topk_idx: Buffer, // [max_batch, top_k] u32
    moe_topk_w: Buffer, // [max_batch, top_k] f32
    moe_sh_gate: Buffer, // [max_batch] f32
    moe_act: Buffer, // [max_batch * top_k, moe_ff] f32
    moe_act_rot: Buffer, // [moe_rot_rows, moe_ff] f32
    moe_sh_act: Buffer, // [max_batch, shared_ff] f32
    moe_sh_up_tmp: Buffer, // [max_batch, shared_ff] f32
    moe_sh_act_rot: Buffer, // [min(max_batch, 8), shared_ff] f32
    moe_sh_act_i8: Buffer, // [align16(max_batch), shared_ff] i8
    moe_sh_act_scales: Buffer, // [max_batch] f32 (per-row HINT8-PC)
    moe_exp_offsets: Buffer, // [max(num_experts + 2, 1 + 8 * top_k)] u32
    moe_worklist: Buffer, // [(max_batch * top_k)/32 + num_experts + 1] uint2
    moe_sorted_slots: Buffer, // max(max_batch * top_k * u32, 8 * top_k * u64) for sorted slots / dedup masks
    moe_slot_to_sorted: Buffer, // [max_batch * top_k] u32
    moe_sorted_x_i8: Buffer, // [max_batch * top_k + 32, D] i8
    moe_sorted_x_scales: Buffer, // [max_batch * top_k + 32] f32 (per-row HINT8-PC)
    moe_sorted_act_i8: Buffer, // [max_batch * top_k + 32, moe_ff] i8
    moe_sorted_act_scales: Buffer, // [max_batch * top_k + 32] f32 (per-row HINT8-PC)
    moe_sorted_down: Buffer, // [max_batch * top_k, D] f16!
    moe_sh_down: Buffer, // [max_batch, D] f32

    // Output logits & GPU argmax / top-K readback
    logits_buf: Buffer, // [1, V] f32 shared
    verify_logits_buf: ?Buffer = null, // [max_verify, V] f32 shared
    argmax_buf: Buffer, // [MAX_VERIFY_TOKENS] u32 shared (up to 16 verify rows)
    argmax_prob_buf: Buffer, // [MAX_VERIFY_TOKENS] f32 shared (Split-V argmax+prob for MTP)
    argmax_part_vals: Buffer, // [MAX_VERIFY_TOKENS * ARGMAX_SPLITV_SPLITS] f32 private
    argmax_part_ids: Buffer, // [MAX_VERIFY_TOKENS * ARGMAX_SPLITV_SPLITS] u32 private
    argmax_part_sums: Buffer, // [MAX_VERIFY_TOKENS * ARGMAX_SPLITV_SPLITS] f32 private
    verify_topk_bufs: ?VerifyTopKBuffers = null,

    // Optional MTP scratch (allocated ONLY when `weights.mtp != null`)
    mtp_emb_buf: ?Buffer = null, // [max_batch, D] f32
    mtp_norm_emb: ?Buffer = null, // [max_batch, D] f32
    mtp_fc_emb: ?Buffer = null, // [max_batch, D] f32
    mtp_fc_hid: ?Buffer = null, // [max_batch, hc_dim] f32
    mtp_prev_hyper: ?Buffer = null, // [hc_dim] f32
    mtp_in_hyper: ?Buffer = null, // [max_batch, hc_dim] f32

    // Speculative & prefix state
    verify_snap: ?VerifySnapshot = null,
    pending_commit_replay: ?PendingCommitReplay = null,
    prefix_ckpts: [MAX_PREFIX_CHECKPOINTS]?PrefixCheckpoint = @splat(null),

    // DFlash-2 hidden-state tap capture (lazily allocated via `setHiddenTapLayers`)
    // Captures `self.mixed_buf` right after `next_layer.attn_hc` (`tap_next_layer_hc == true`)
    // — NEVER `hyper_buf.mean()`!
    tap_hidden_buf: ?Buffer = null, // private [max_batch, num_taps * D] f32
    tap_buf_num_taps: usize = 0,
    tap_layers: [MAX_TAP_LAYERS]u16 = @splat(0),
    num_tap_layers: usize = 0,
    tap_last_rows: usize = 0,
    tap_next_layer_hc: bool = true,

    pub fn init(
        allocator: std.mem.Allocator,
        device: *Device,
        qwen4_kernels: *const Qwen4KernelLib,
        qwen38_kernels: *const Qwen38KernelLib,
        weights: *const Qwen4MetalWeights,
        scfg: Qwen4SessionConfig,
    ) !Qwen4MetalSession {
        const cfg = &weights.config;
        const max_batch = @max(@as(usize, 1), @max(scfg.max_prefill_chunk, scfg.max_verify_tokens));
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;
        const hc_dim = cfg.hcDim();

        var fast_kernels = try Qwen38FastKernelLib.init(device);
        errdefer fast_kernels.deinit();

        var int8_kernels = try Int8KernelLib.init(device);
        errdefer int8_kernels.deinit();

        const init_raw = @min(scfg.max_seq, scfg.initial_kv_cap orelse INITIAL_QSA_KV_CAP);
        const init_kv_cap = @max(@as(usize, 32), ((init_raw + 31) / 32) * 32);
        const effective_hot = computeEffectiveHotTokens(scfg.kv_hot_tokens, scfg.max_seq);

        const qsa_layer_index = try allocator.alloc(?usize, cfg.num_hidden_layers);
        errdefer allocator.free(qsa_layer_index);
        var qsa_cnt: usize = 0;
        for (0..cfg.num_hidden_layers) |li| {
            if (cfg.layer_types[li] == .full_attention) {
                qsa_layer_index[li] = qsa_cnt;
                qsa_cnt += 1;
            } else {
                qsa_layer_index[li] = null;
            }
        }

        const layer_states = try allocator.alloc(LayerState, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (0..built) |i| layer_states[i].deinit();
            allocator.free(layer_states);
        }
        for (0..cfg.num_hidden_layers) |li| {
            layer_states[li] = switch (cfg.layer_types[li]) {
                .linear_attention => .{ .linear_attention = try GdnLayerState.init(device, cfg) },
                .full_attention => .{ .full_attention = try QsaLayerState.init(device, cfg, init_kv_cap, scfg.kv_precision, effective_hot) },
            };
            built += 1;
        }

        var ple_conv_state: ?[2]Buffer = null;
        errdefer if (ple_conv_state) |*arr| {
            arr[1].deinit();
            arr[0].deinit();
        };
        if (cfg.has_ple) {
            const pbytes = cfg.pleConvStateLen() * hc_dim * @sizeOf(f32);
            var p0 = try device.allocShared(pbytes);
            errdefer p0.deinit();
            const p1 = try device.allocShared(pbytes);
            ple_conv_state = .{ p0, p1 };
        }

        var mtp_qsa_state: ?QsaLayerState = null;
        errdefer if (mtp_qsa_state) |*q| q.deinit();
        var last_pre_mixer_hyper: ?Buffer = null;
        errdefer if (last_pre_mixer_hyper) |*b| b.deinit();
        if (weights.mtp != null) {
            mtp_qsa_state = try QsaLayerState.init(device, cfg, init_kv_cap, scfg.kv_precision, effective_hot);
            last_pre_mixer_hyper = try device.allocPrivate(hc_dim * @sizeOf(f32));
        }

        var mflash_store: ?MFlashKvStore = null;
        errdefer if (mflash_store) |*mf| mf.deinit();
        var mtp_mflash_kv: ?MFlashKvStore = null;
        errdefer if (mtp_mflash_kv) |*mf| mf.deinit();
        var mflash_sg_scratch: ?Buffer = null;
        errdefer if (mflash_sg_scratch) |*b| b.deinit();
        var mflash_resume_ml: ?Buffer = null;
        errdefer if (mflash_resume_ml) |*b| b.deinit();
        if (effective_hot > 0) {
            if (qsa_cnt > 0) {
                const targets = try allocator.alloc(mflash_kv.LayerTarget, qsa_cnt);
                defer allocator.free(targets);
                var qi: usize = 0;
                for (layer_states) |*st| {
                    if (st.* == .full_attention) {
                        targets[qi] = try st.full_attention.toMFlashTarget();
                        qi += 1;
                    }
                }
                mflash_store = try MFlashKvStore.init(allocator, cfg, qsa_cnt, scfg.kv_precision, effective_hot, init_kv_cap, targets);
            }
            if (mtp_qsa_state) |*mq| {
                const mtp_target = [_]mflash_kv.LayerTarget{try mq.toMFlashTarget()};
                mtp_mflash_kv = try MFlashKvStore.init(allocator, cfg, 1, scfg.kv_precision, effective_hot, init_kv_cap, &mtp_target);
            }
            mflash_sg_scratch = try device.allocPrivate(cfg.num_attention_heads * 4 * (cfg.head_dim + 4) * @sizeOf(f32));
            mflash_resume_ml = try device.allocPrivate(max_batch * cfg.num_attention_heads * 2 * @sizeOf(f32));
        }

        var final_hyper_f32 = try device.allocPrivate(hc_dim * @sizeOf(f32));
        errdefer final_hyper_f32.deinit();

        var tok_buf0 = try device.allocShared(max_batch * @sizeOf(u32));
        errdefer tok_buf0.deinit();
        var tok_buf1 = try device.allocShared(max_batch * @sizeOf(u32));
        errdefer tok_buf1.deinit();
        const tok_bufs: [2]Buffer = .{ tok_buf0, tok_buf1 };
        var cpu_embed_stage_bufs: ?[2]Buffer = null;
        errdefer if (cpu_embed_stage_bufs) |*bs| {
            bs[1].deinit();
            bs[0].deinit();
        };
        var mtp_cpu_embed_stage_buf: ?Buffer = null;
        errdefer if (mtp_cpu_embed_stage_buf) |*b| b.deinit();
        if (weights.cpu_embed != null) {
            var s0 = try device.allocShared(max_batch * d * @sizeOf(f32));
            errdefer s0.deinit();
            var s1 = try device.allocShared(max_batch * d * @sizeOf(f32));
            errdefer s1.deinit();
            cpu_embed_stage_bufs = .{ s0, s1 };
            if (weights.mtp != null) {
                mtp_cpu_embed_stage_buf = try device.allocShared(max_batch * d * @sizeOf(f32));
            }
        }
        var hyper_buf = try device.allocPrivate(max_batch * hc_dim * @sizeOf(f32));
        errdefer hyper_buf.deinit();
        var hc_normed = try device.allocPrivate(max_batch * hc_dim * @sizeOf(f32));
        errdefer hc_normed.deinit();
        const padded_hc_down_dim = std.mem.alignForward(usize, cfg.hcDownDim(), 64);
        var hc_down = try device.allocPrivate(max_batch * padded_hc_down_dim * @sizeOf(f32));
        errdefer hc_down.deinit();
        var hc_low = try device.allocPrivate(max_batch * cfg.hc_lowrank * @sizeOf(f32));
        errdefer hc_low.deinit();
        var hc_inject = try device.allocPrivate(max_batch * hc * @sizeOf(f32));
        errdefer hc_inject.deinit();
        var hc_up = try device.allocPrivate(max_batch * hc_dim * @sizeOf(f32));
        errdefer hc_up.deinit();
        var mixed_buf = try device.allocPrivate(max_batch * d * @sizeOf(f32));
        errdefer mixed_buf.deinit();
        var sub_out = try device.allocPrivate(max_batch * d * @sizeOf(f32));
        errdefer sub_out.deinit();

        // HINT8 shared scratch buffers
        const max_k_lin = @max(
            hc_dim,
            @max(
                d,
                @max(
                    cfg.gdnValueDim(),
                    @max(
                        cfg.qDim(),
                        @max(
                            cfg.moe_intermediate_size,
                            @max(cfg.shared_expert_intermediate_size, cfg.ple_embed_dim),
                        ),
                    ),
                ),
            ),
        );
        const has_w8a8 = int8_kernels.hasW8A8Nax();
        const rot_rows: usize = if (has_w8a8) @min(max_batch, @as(usize, 16)) else max_batch;
        const rot_elems: usize = @max(rot_rows * max_k_lin, @min(max_batch, @as(usize, 16)) * hc * d);
        var x_rot_buf = try device.allocPrivate(rot_elems * @sizeOf(f32));
        errdefer x_rot_buf.deinit();

        const x_i8_bytes: usize = @max(
            std.mem.alignForward(usize, max_batch, 32) * max_k_lin,
            std.mem.alignForward(usize, max_batch * hc, 32) * d,
        );
        var x_i8_buf = try device.allocPrivate(x_i8_bytes);
        errdefer x_i8_buf.deinit();

        const x_scales_elems: usize = @max(max_batch, max_batch * hc);
        var x_scales_buf = try device.allocPrivate(x_scales_elems * @sizeOf(f32));
        errdefer x_scales_buf.deinit();

        var ple_emb_buf: ?[2]Buffer = null;
        errdefer if (ple_emb_buf) |*arr| {
            arr[1].deinit();
            arr[0].deinit();
        };
        var ple_key_raw: ?Buffer = null;
        errdefer if (ple_key_raw) |*b| b.deinit();
        var ple_key_norm: ?Buffer = null;
        errdefer if (ple_key_norm) |*b| b.deinit();
        var ple_query_norm: ?Buffer = null;
        errdefer if (ple_query_norm) |*b| b.deinit();
        var ple_value: ?Buffer = null;
        errdefer if (ple_value) |*b| b.deinit();
        var ple_gated: ?Buffer = null;
        errdefer if (ple_gated) |*b| b.deinit();
        var ple_conv_in: ?Buffer = null;
        errdefer if (ple_conv_in) |*b| b.deinit();
        if (cfg.has_ple) {
            const emb_bytes = max_batch * cfg.ple_embed_dim * @sizeOf(f32);
            var pe0 = try device.allocShared(emb_bytes);
            errdefer pe0.deinit();
            const pe1 = try device.allocShared(emb_bytes);
            ple_emb_buf = .{ pe0, pe1 };
            ple_key_raw = try device.allocPrivate(max_batch * hc_dim * @sizeOf(f32));
            ple_key_norm = try device.allocPrivate(max_batch * hc_dim * @sizeOf(f32));
            ple_query_norm = try device.allocPrivate(max_batch * hc_dim * @sizeOf(f32));
            ple_value = try device.allocPrivate(max_batch * d * @sizeOf(f32));
            ple_gated = try device.allocPrivate(max_batch * hc_dim * @sizeOf(f32));
            ple_conv_in = try device.allocPrivate(max_batch * hc_dim * @sizeOf(f32));
        }

        var gdn_qkv = try device.allocPrivate(max_batch * cfg.gdnConvDim() * @sizeOf(f32));
        errdefer gdn_qkv.deinit();
        var gdn_qkv_conv = try device.allocPrivate(max_batch * cfg.gdnConvDim() * @sizeOf(f32));
        errdefer gdn_qkv_conv.deinit();
        var gdn_z = try device.allocPrivate(max_batch * cfg.gdnValueDim() * @sizeOf(f32));
        errdefer gdn_z.deinit();
        var gdn_a = try device.allocPrivate(max_batch * cfg.linear_num_value_heads * @sizeOf(f32));
        errdefer gdn_a.deinit();
        var gdn_b = try device.allocPrivate(max_batch * cfg.linear_num_value_heads * @sizeOf(f32));
        errdefer gdn_b.deinit();
        var gdn_out = try device.allocPrivate(max_batch * cfg.gdnValueDim() * @sizeOf(f32));
        errdefer gdn_out.deinit();

        const padded_seq = init_kv_cap;
        const max_blocks = @max(@as(usize, 1), (padded_seq + cfg.indexer_compress_ratio - 1) / cfg.indexer_compress_ratio);
        const max_sel = cfg.indexerBlockTopK() + 1;

        var q_gate_buf = try device.allocPrivate(max_batch * cfg.qProjOutDim() * @sizeOf(f32));
        errdefer q_gate_buf.deinit();
        var q_buf = try device.allocPrivate(max_batch * cfg.qDim() * @sizeOf(f32));
        errdefer q_buf.deinit();
        var gate_buf = try device.allocPrivate(max_batch * cfg.qDim() * @sizeOf(f32));
        errdefer gate_buf.deinit();
        var k_buf = try device.allocPrivate(max_batch * cfg.kvDim() * @sizeOf(f32));
        errdefer k_buf.deinit();
        var v_buf = try device.allocPrivate(max_batch * cfg.kvDim() * @sizeOf(f32));
        errdefer v_buf.deinit();
        var attn_out = try device.allocPrivate(max_batch * cfg.qDim() * @sizeOf(f32));
        errdefer attn_out.deinit();
        var idx_qk_buf = try device.allocPrivate(max_batch * cfg.indexerProjOutDim() * @sizeOf(f32));
        errdefer idx_qk_buf.deinit();
        var idx_q_buf = try device.allocPrivate(max_batch * cfg.indexer_n_heads * cfg.indexer_head_dim * @sizeOf(f32));
        errdefer idx_q_buf.deinit();
        const raw_k_scratch_rows = max_batch + @max(cfg.indexer_compress_ratio, MAX_BATCH_SLOTS * cfg.indexer_compress_ratio);
        var idx_raw_k_scratch = try device.allocPrivate(raw_k_scratch_rows * cfg.indexer_head_dim * @sizeOf(f16));
        errdefer idx_raw_k_scratch.deinit();
        const score_tile_cap = @min(max_batch, QSA_SCORE_TILE);
        var idx_scores_buf = try device.allocPrivate(score_tile_cap * max_blocks * @sizeOf(f32));
        errdefer idx_scores_buf.deinit();
        var idx_sel_buf = if (effective_hot > 0)
            try device.allocShared(max_batch * max_sel * @sizeOf(u32))
        else
            try device.allocPrivate(max_batch * max_sel * @sizeOf(u32));
        errdefer idx_sel_buf.deinit();
        var idx_num_sel_buf = if (effective_hot > 0)
            try device.allocShared(max_batch * @sizeOf(u32))
        else
            try device.allocPrivate(max_batch * @sizeOf(u32));
        errdefer idx_num_sel_buf.deinit();

        const qsa_bq = Qwen4KernelLib.qsaBatchedQFactor(cfg.num_attention_heads, cfg.num_key_value_heads);
        const max_union_groups: usize = (if (qsa_bq >= 2) (max_batch + qsa_bq - 1) / qsa_bq else 1) + MAX_BATCH_SLOTS;
        const max_union_per_group: usize = if (qsa_bq >= 2) qsa_bq * max_sel else 1;
        var qsa_union_blks = if (effective_hot > 0)
            try device.allocShared(@max(@as(usize, 16), max_union_groups * max_union_per_group) * @sizeOf(u32))
        else
            try device.allocPrivate(@max(@as(usize, 16), max_union_groups * max_union_per_group) * @sizeOf(u32));
        errdefer qsa_union_blks.deinit();
        var qsa_union_counts = if (effective_hot > 0)
            try device.allocShared(@max(@as(usize, 16), max_union_groups) * @sizeOf(u32))
        else
            try device.allocPrivate(@max(@as(usize, 16), max_union_groups) * @sizeOf(u32));
        errdefer qsa_union_counts.deinit();

        const topk_multi_elems = QSA_TOPK_MULTI_MAX_M * metal_kernels.QSA_TOPK_MULTI_SPLITS * @max(@as(usize, 1), cfg.indexerBlockTopK());
        var qsa_topk_part_blks = try device.allocPrivate(topk_multi_elems * @sizeOf(u32));
        errdefer qsa_topk_part_blks.deinit();
        var qsa_topk_part_scores = try device.allocPrivate(topk_multi_elems * @sizeOf(f32));
        errdefer qsa_topk_part_scores.deinit();
        var qsa_topk_part_counts = try device.allocPrivate(QSA_TOPK_MULTI_MAX_M * metal_kernels.QSA_TOPK_MULTI_SPLITS * @sizeOf(u32));
        errdefer qsa_topk_part_counts.deinit();

        const sdpa_slots = @max(max_batch, @max(scfg.max_verify_tokens, @as(usize, 16)) * 16);
        var sdpa_partial_out = try device.allocPrivate(sdpa_slots * cfg.num_attention_heads * cfg.head_dim * @sizeOf(f32));
        errdefer sdpa_partial_out.deinit();
        var sdpa_partial_ml = try device.allocPrivate(sdpa_slots * cfg.num_attention_heads * 2 * @sizeOf(f32));
        errdefer sdpa_partial_ml.deinit();

        const max_pairs = max_batch * cfg.num_experts_per_tok;
        const moe_rot_rows: usize = (if (qwen4_kernels.has_nax and has_w8a8) @min(max_batch, @as(usize, 8)) else max_batch) * cfg.num_experts_per_tok;
        const sh_rot_rows: usize = if (qwen4_kernels.has_nax and has_w8a8) @min(max_batch, @as(usize, 8)) else max_batch;

        const use_expert_cache = weights.expert_cache != null;
        var moe_router_logits = try device.allocPrivate(max_batch * cfg.num_experts * @sizeOf(f32));
        errdefer moe_router_logits.deinit();
        var moe_topk_idx = if (use_expert_cache)
            try device.allocShared(max_pairs * @sizeOf(u32))
        else
            try device.allocPrivate(max_pairs * @sizeOf(u32));
        errdefer moe_topk_idx.deinit();
        var moe_topk_w = try device.allocPrivate(max_pairs * @sizeOf(f32));
        errdefer moe_topk_w.deinit();
        var moe_sh_gate = try device.allocPrivate(max_batch * @sizeOf(f32));
        errdefer moe_sh_gate.deinit();
        var moe_act = try device.allocPrivate(max_pairs * cfg.moe_intermediate_size * @sizeOf(f32));
        errdefer moe_act.deinit();
        var moe_act_rot = try device.allocPrivate(moe_rot_rows * cfg.moe_intermediate_size * @sizeOf(f32));
        errdefer moe_act_rot.deinit();
        var moe_sh_act = try device.allocPrivate(max_batch * cfg.shared_expert_intermediate_size * @sizeOf(f32));
        errdefer moe_sh_act.deinit();
        var moe_sh_up_tmp = try device.allocPrivate(max_batch * cfg.shared_expert_intermediate_size * @sizeOf(f32));
        errdefer moe_sh_up_tmp.deinit();
        var moe_sh_act_rot = try device.allocPrivate(sh_rot_rows * cfg.shared_expert_intermediate_size * @sizeOf(f32));
        errdefer moe_sh_act_rot.deinit();
        var moe_sh_act_i8 = try device.allocPrivate(std.mem.alignForward(usize, max_batch, 16) * cfg.shared_expert_intermediate_size);
        errdefer moe_sh_act_i8.deinit();
        var moe_sh_act_scales = try device.allocPrivate(max_batch * @sizeOf(f32));
        errdefer moe_sh_act_scales.deinit();
        const exp_off_len = @max(metal_kernels.Qwen4KernelLib.moeExpOffsetsMinU32s(cfg.num_experts), @max(@as(usize, 160), 1 + 8 * cfg.num_experts_per_tok));
        var moe_exp_offsets = if (use_expert_cache)
            try device.allocShared(exp_off_len * @sizeOf(u32))
        else
            try device.allocPrivate(exp_off_len * @sizeOf(u32));
        errdefer moe_exp_offsets.deinit();
        const max_moe_tiles = (max_pairs / 32) + cfg.num_experts + 1;
        var moe_worklist = try device.allocPrivate(max_moe_tiles * 2 * @sizeOf(u32));
        errdefer moe_worklist.deinit();
        const sorted_slots_bytes = @max(max_pairs * @sizeOf(u32), 8 * cfg.num_experts_per_tok * @sizeOf(u64));
        var moe_sorted_slots = try device.allocPrivate(sorted_slots_bytes);
        errdefer moe_sorted_slots.deinit();
        var moe_slot_to_sorted = try device.allocPrivate(max_pairs * @sizeOf(u32));
        errdefer moe_slot_to_sorted.deinit();
        var moe_sorted_x_i8 = try device.allocPrivate((max_pairs + 32) * d);
        errdefer moe_sorted_x_i8.deinit();
        var moe_sorted_x_scales = try device.allocPrivate((max_pairs + 32) * @sizeOf(f32));
        errdefer moe_sorted_x_scales.deinit();
        var moe_sorted_act_i8 = try device.allocPrivate((max_pairs + 32) * cfg.moe_intermediate_size);
        errdefer moe_sorted_act_i8.deinit();
        var moe_sorted_act_scales = try device.allocPrivate((max_pairs + 32) * @sizeOf(f32));
        errdefer moe_sorted_act_scales.deinit();
        var moe_sorted_down = try device.allocPrivate(max_pairs * d * @sizeOf(f16));
        errdefer moe_sorted_down.deinit();
        var moe_sh_down = try device.allocPrivate(max_batch * d * @sizeOf(f32));
        errdefer moe_sh_down.deinit();

        var logits_buf = try device.allocShared(cfg.vocab_size * @sizeOf(f32));
        errdefer logits_buf.deinit();
        const argmax_rows = @max(MAX_VERIFY_TOKENS, scfg.max_verify_tokens);
        var argmax_buf = try device.allocShared(argmax_rows * @sizeOf(u32));
        errdefer argmax_buf.deinit();
        var argmax_prob_buf = try device.allocShared(argmax_rows * @sizeOf(f32));
        errdefer argmax_prob_buf.deinit();
        const argmax_part_elems = argmax_rows * metal_kernels.ARGMAX_SPLITV_SPLITS;
        var argmax_part_vals = try device.allocPrivate(argmax_part_elems * @sizeOf(f32));
        errdefer argmax_part_vals.deinit();
        var argmax_part_ids = try device.allocPrivate(argmax_part_elems * @sizeOf(u32));
        errdefer argmax_part_ids.deinit();
        var argmax_part_sums = try device.allocPrivate(argmax_part_elems * @sizeOf(f32));
        errdefer argmax_part_sums.deinit();

        var mtp_emb_buf: ?Buffer = null;
        errdefer if (mtp_emb_buf) |*b| b.deinit();
        var mtp_norm_emb: ?Buffer = null;
        errdefer if (mtp_norm_emb) |*b| b.deinit();
        var mtp_fc_emb: ?Buffer = null;
        errdefer if (mtp_fc_emb) |*b| b.deinit();
        var mtp_fc_hid: ?Buffer = null;
        errdefer if (mtp_fc_hid) |*b| b.deinit();
        var mtp_prev_hyper: ?Buffer = null;
        errdefer if (mtp_prev_hyper) |*b| b.deinit();
        var mtp_in_hyper: ?Buffer = null;
        errdefer if (mtp_in_hyper) |*b| b.deinit();
        if (weights.mtp != null) {
            mtp_emb_buf = try device.allocPrivate(max_batch * d * @sizeOf(f32));
            mtp_norm_emb = try device.allocPrivate(max_batch * d * @sizeOf(f32));
            mtp_fc_emb = try device.allocPrivate(max_batch * d * @sizeOf(f32));
            mtp_fc_hid = try device.allocPrivate(max_batch * hc_dim * @sizeOf(f32));
            mtp_prev_hyper = try device.allocPrivate(hc_dim * @sizeOf(f32));
            mtp_in_hyper = try device.allocPrivate(max_batch * hc_dim * @sizeOf(f32));
        }

        var sess = Qwen4MetalSession{
            .allocator = allocator,
            .device = device,
            .qwen4_kernels = qwen4_kernels,
            .qwen38_kernels = qwen38_kernels,
            .fast_kernels = fast_kernels,
            .int8_kernels = int8_kernels,
            .weights = weights,
            .scfg = scfg,
            .mtp_enabled = (weights.mtp != null),
            .kv_cap = init_kv_cap,
            .initial_kv_cap = init_kv_cap,
            .effective_hot_tokens = effective_hot,
            .idx_scores_max_blocks = max_blocks,
            .layer_states = layer_states,
            .qsa_layer_index = qsa_layer_index,
            .ple_conv_state = ple_conv_state,
            .mtp_qsa_state = mtp_qsa_state,
            .mflash_kv = mflash_store,
            .mtp_mflash_kv = mtp_mflash_kv,
            .mflash_sg_scratch = mflash_sg_scratch,
            .mflash_resume_ml = mflash_resume_ml,
            .last_pre_mixer_hyper = last_pre_mixer_hyper,
            .final_hyper_f32 = final_hyper_f32,
            .max_batch = max_batch,
            .tok_bufs = tok_bufs,
            .cpu_embed_stage_bufs = cpu_embed_stage_bufs,
            .mtp_cpu_embed_stage_buf = mtp_cpu_embed_stage_buf,
            .hyper_buf = hyper_buf,
            .hc_normed = hc_normed,
            .hc_down = hc_down,
            .hc_low = hc_low,
            .hc_inject = hc_inject,
            .hc_up = hc_up,
            .mixed_buf = mixed_buf,
            .sub_out = sub_out,
            .x_rot_buf = x_rot_buf,
            .x_i8_buf = x_i8_buf,
            .x_scales_buf = x_scales_buf,
            .ple_emb_buf = ple_emb_buf,
            .ple_key_raw = ple_key_raw,
            .ple_key_norm = ple_key_norm,
            .ple_query_norm = ple_query_norm,
            .ple_value = ple_value,
            .ple_gated = ple_gated,
            .ple_conv_in = ple_conv_in,
            .gdn_qkv = gdn_qkv,
            .gdn_qkv_conv = gdn_qkv_conv,
            .gdn_z = gdn_z,
            .gdn_a = gdn_a,
            .gdn_b = gdn_b,
            .gdn_out = gdn_out,
            .q_gate_buf = q_gate_buf,
            .q_buf = q_buf,
            .gate_buf = gate_buf,
            .k_buf = k_buf,
            .v_buf = v_buf,
            .attn_out = attn_out,
            .idx_qk_buf = idx_qk_buf,
            .idx_q_buf = idx_q_buf,
            .idx_raw_k_scratch = idx_raw_k_scratch,
            .idx_scores_buf = idx_scores_buf,
            .idx_sel_buf = idx_sel_buf,
            .idx_num_sel_buf = idx_num_sel_buf,
            .qsa_union_blks = qsa_union_blks,
            .qsa_union_counts = qsa_union_counts,
            .qsa_topk_part_blks = qsa_topk_part_blks,
            .qsa_topk_part_scores = qsa_topk_part_scores,
            .qsa_topk_part_counts = qsa_topk_part_counts,
            .sdpa_partial_out = sdpa_partial_out,
            .sdpa_partial_ml = sdpa_partial_ml,
            .moe_router_logits = moe_router_logits,
            .moe_topk_idx = moe_topk_idx,
            .moe_topk_w = moe_topk_w,
            .moe_sh_gate = moe_sh_gate,
            .moe_act = moe_act,
            .moe_act_rot = moe_act_rot,
            .moe_sh_act = moe_sh_act,
            .moe_sh_up_tmp = moe_sh_up_tmp,
            .moe_sh_act_rot = moe_sh_act_rot,
            .moe_sh_act_i8 = moe_sh_act_i8,
            .moe_sh_act_scales = moe_sh_act_scales,
            .moe_exp_offsets = moe_exp_offsets,
            .moe_worklist = moe_worklist,
            .moe_sorted_slots = moe_sorted_slots,
            .moe_slot_to_sorted = moe_slot_to_sorted,
            .moe_sorted_x_i8 = moe_sorted_x_i8,
            .moe_sorted_x_scales = moe_sorted_x_scales,
            .moe_sorted_act_i8 = moe_sorted_act_i8,
            .moe_sorted_act_scales = moe_sorted_act_scales,
            .moe_sorted_down = moe_sorted_down,
            .moe_sh_down = moe_sh_down,
            .logits_buf = logits_buf,
            .argmax_buf = argmax_buf,
            .argmax_prob_buf = argmax_prob_buf,
            .argmax_part_vals = argmax_part_vals,
            .argmax_part_ids = argmax_part_ids,
            .argmax_part_sums = argmax_part_sums,
            .mtp_emb_buf = mtp_emb_buf,
            .mtp_norm_emb = mtp_norm_emb,
            .mtp_fc_emb = mtp_fc_emb,
            .mtp_fc_hid = mtp_fc_hid,
            .mtp_prev_hyper = mtp_prev_hyper,
            .mtp_in_hyper = mtp_in_hyper,
        };
        try sess.reset();
        return sess;
    }

    pub fn deinit(self: *Qwen4MetalSession) void {
        self.waitInFlightPrefill() catch {};
        if (self.tap_hidden_buf) |*b| b.deinit();
        for (&self.prefix_ckpts) |*slot| {
            if (slot.*) |*ck| ck.deinit(self.allocator);
        }
        if (self.mtp_in_hyper) |*b| b.deinit();
        if (self.mtp_prev_hyper) |*b| b.deinit();
        if (self.mtp_fc_hid) |*b| b.deinit();
        if (self.mtp_fc_emb) |*b| b.deinit();
        if (self.mtp_norm_emb) |*b| b.deinit();
        if (self.mtp_emb_buf) |*b| b.deinit();
        if (self.verify_topk_bufs) |*tb| tb.deinit();
        if (self.verify_snap) |*vs| vs.deinit();
        if (self.verify_pre_mixer_hyper) |*b| b.deinit();
        if (self.verify_logits_buf) |*b| b.deinit();
        self.argmax_part_sums.deinit();
        self.argmax_part_ids.deinit();
        self.argmax_part_vals.deinit();
        self.argmax_prob_buf.deinit();
        self.argmax_buf.deinit();
        self.logits_buf.deinit();
        self.moe_sh_down.deinit();
        self.moe_sorted_down.deinit();
        self.moe_sorted_act_scales.deinit();
        self.moe_sorted_act_i8.deinit();
        self.moe_sorted_x_scales.deinit();
        self.moe_sorted_x_i8.deinit();
        self.moe_slot_to_sorted.deinit();
        self.moe_sorted_slots.deinit();
        self.moe_worklist.deinit();
        self.moe_exp_offsets.deinit();
        self.moe_sh_act_scales.deinit();
        self.moe_sh_act_i8.deinit();
        self.moe_sh_act_rot.deinit();
        self.moe_sh_up_tmp.deinit();
        self.moe_sh_act.deinit();
        self.moe_act_rot.deinit();
        self.moe_act.deinit();
        self.moe_sh_gate.deinit();
        self.moe_topk_w.deinit();
        self.moe_topk_idx.deinit();
        self.moe_router_logits.deinit();
        self.sdpa_partial_ml.deinit();
        self.sdpa_partial_out.deinit();
        self.qsa_topk_part_counts.deinit();
        self.qsa_topk_part_scores.deinit();
        self.qsa_topk_part_blks.deinit();
        self.qsa_union_counts.deinit();
        self.qsa_union_blks.deinit();
        self.idx_num_sel_buf.deinit();
        self.idx_sel_buf.deinit();
        self.idx_scores_buf.deinit();
        self.idx_raw_k_scratch.deinit();
        self.idx_q_buf.deinit();
        self.idx_qk_buf.deinit();
        self.attn_out.deinit();
        self.v_buf.deinit();
        self.k_buf.deinit();
        self.gate_buf.deinit();
        self.q_buf.deinit();
        self.q_gate_buf.deinit();
        self.gdn_out.deinit();
        self.gdn_b.deinit();
        self.gdn_a.deinit();
        self.gdn_z.deinit();
        self.gdn_qkv_conv.deinit();
        self.gdn_qkv.deinit();
        if (self.ple_conv_in) |*b| b.deinit();
        if (self.ple_gated) |*b| b.deinit();
        if (self.ple_value) |*b| b.deinit();
        if (self.ple_query_norm) |*b| b.deinit();
        if (self.ple_key_norm) |*b| b.deinit();
        if (self.ple_key_raw) |*b| b.deinit();
        if (self.ple_emb_buf) |*arr| {
            arr[1].deinit();
            arr[0].deinit();
        }
        if (self.mm_img_embeds_buf) |*b| b.deinit();
        if (self.mm_img_slots_buf) |*b| b.deinit();
        if (self.mm_pos_thw_buf) |*b| b.deinit();
        self.x_scales_buf.deinit();
        self.x_i8_buf.deinit();
        self.x_rot_buf.deinit();
        self.sub_out.deinit();
        self.mixed_buf.deinit();
        self.hc_up.deinit();
        self.hc_inject.deinit();
        self.hc_low.deinit();
        self.hc_down.deinit();
        self.hc_normed.deinit();
        self.hyper_buf.deinit();
        if (self.mtp_cpu_embed_stage_buf) |*b| b.deinit();
        if (self.cpu_embed_stage_bufs) |*bs| {
            bs[1].deinit();
            bs[0].deinit();
        }
        self.tok_bufs[1].deinit();
        self.tok_bufs[0].deinit();
        self.final_hyper_f32.deinit();
        if (self.last_pre_mixer_hyper) |*b| b.deinit();
        if (self.mflash_resume_ml) |*b| b.deinit();
        if (self.mflash_sg_scratch) |*b| b.deinit();
        if (self.mtp_mflash_kv) |*mf| mf.deinit();
        if (self.mflash_kv) |*mf| mf.deinit();
        if (self.mtp_qsa_state) |*q| q.deinit();
        if (self.ple_conv_state) |*arr| {
            arr[1].deinit();
            arr[0].deinit();
        }
        for (&self.batch_slots) |*bs| {
            if (bs.*) |*slot| slot.deinit(self.allocator);
        }
        for (self.layer_states) |*st| st.deinit();
        self.allocator.free(self.layer_states);
        self.allocator.free(self.qsa_layer_index);
        self.int8_kernels.deinit();
        self.fast_kernels.deinit();
    }

    pub inline fn curPleConv(self: *Qwen4MetalSession) ?*Buffer {
        if (self.ple_conv_state) |*arr| return &arr[self.ple_active];
        return null;
    }

    inline fn altPleConv(self: *Qwen4MetalSession) ?*Buffer {
        if (self.ple_conv_state) |*arr| return &arr[1 - self.ple_active];
        return null;
    }

    inline fn curPleEmb(self: *Qwen4MetalSession) ?*Buffer {
        if (self.ple_emb_buf) |*arr| return &arr[self.ple_emb_idx];
        return null;
    }

    inline fn altPleEmb(self: *Qwen4MetalSession) ?*Buffer {
        if (self.ple_emb_buf) |*arr| return &arr[1 - self.ple_emb_idx];
        return null;
    }

    inline fn curTokBuf(self: *Qwen4MetalSession) *Buffer {
        return &self.tok_bufs[self.tok_buf_idx];
    }

    /// Encodes embedding lookup + HC tiling, transparently using CPU-only mmap (`--cpu-embed`, 0 B GPU VRAM)
    /// when `self.weights.cpu_embed != null`, or GPU Affine-U8-G64 otherwise.
    fn encodeEmbedTileAuto(
        self: *Qwen4MetalSession,
        enc: *ComputeEncoder,
        tok_slice: BufferSlice,
        out_buf: BufferSlice,
        seq_len: usize,
        d: usize,
        hc_count: usize,
        use_f16: bool,
        for_mtp: bool,
    ) MetalError!void {
        if (self.weights.cpu_embed) |*ce| {
            const stage_buf: *Buffer = if (for_mtp)
                &self.mtp_cpu_embed_stage_buf.?
            else
                &self.cpu_embed_stage_bufs.?[self.tok_buf_idx];
            const all_toks = tok_slice.buffer.asSliceConst(u32) catch unreachable;
            const tok_off = tok_slice.offset / @sizeOf(u32);
            const toks = all_toks[tok_off .. tok_off + seq_len];
            const dst_f32 = stage_buf.asSliceMut(f32) catch unreachable;
            ce.dequantizeRows(toks, dst_f32[0 .. seq_len * d]);
            if (use_f16) {
                try self.qwen4_kernels.encodeEmbedTileF32F16(enc, BufferSlice.whole(stage_buf), out_buf, seq_len, d, hc_count);
            } else {
                try self.qwen4_kernels.encodeEmbedTileF32(enc, BufferSlice.whole(stage_buf), out_buf, seq_len, d, hc_count);
            }
            return;
        }
        const emb = &self.weights.embed_tokens.?;
        if (use_f16) {
            try self.qwen4_kernels.encodeEmbedTileF16(
                enc,
                tok_slice,
                BufferSlice.whole(&emb.weight),
                BufferSlice.whole(&emb.scales),
                BufferSlice.whole(&emb.biases),
                out_buf,
                seq_len,
                d,
                hc_count,
            );
        } else {
            try self.qwen4_kernels.encodeEmbedTile(
                enc,
                tok_slice,
                BufferSlice.whole(&emb.weight),
                BufferSlice.whole(&emb.scales),
                BufferSlice.whole(&emb.biases),
                out_buf,
                seq_len,
                d,
                hc_count,
            );
        }
    }

    fn encodeEmbedTileMultimodalAuto(
        self: *Qwen4MetalSession,
        enc: *ComputeEncoder,
        tok_slice: BufferSlice,
        img_slots: BufferSlice,
        img_embeds: BufferSlice,
        out_buf: BufferSlice,
        seq_len: usize,
        d: usize,
        hc_count: usize,
        use_f16: bool,
        for_mtp: bool,
    ) MetalError!void {
        if (self.weights.cpu_embed) |*ce| {
            const stage_buf: *Buffer = if (for_mtp)
                &self.mtp_cpu_embed_stage_buf.?
            else
                &self.cpu_embed_stage_bufs.?[self.tok_buf_idx];
            const all_toks = tok_slice.buffer.asSliceConst(u32) catch unreachable;
            const tok_off = tok_slice.offset / @sizeOf(u32);
            const toks = all_toks[tok_off .. tok_off + seq_len];
            const dst_f32 = stage_buf.asSliceMut(f32) catch unreachable;
            ce.dequantizeRows(toks, dst_f32[0 .. seq_len * d]);
            if (use_f16) {
                try self.qwen4_kernels.encodeEmbedTileMultimodalF32F16(enc, BufferSlice.whole(stage_buf), img_slots, img_embeds, out_buf, seq_len, d, hc_count);
            } else {
                try self.qwen4_kernels.encodeEmbedTileMultimodalF32(enc, BufferSlice.whole(stage_buf), img_slots, img_embeds, out_buf, seq_len, d, hc_count);
            }
            return;
        }
        const emb = &self.weights.embed_tokens.?;
        if (use_f16) {
            try self.qwen4_kernels.encodeEmbedTileMultimodalF16(
                enc,
                tok_slice,
                img_slots,
                img_embeds,
                BufferSlice.whole(&emb.weight),
                BufferSlice.whole(&emb.scales),
                BufferSlice.whole(&emb.biases),
                out_buf,
                seq_len,
                d,
                hc_count,
            );
        } else {
            try self.qwen4_kernels.encodeEmbedTileMultimodal(
                enc,
                tok_slice,
                img_slots,
                img_embeds,
                BufferSlice.whole(&emb.weight),
                BufferSlice.whole(&emb.scales),
                BufferSlice.whole(&emb.biases),
                out_buf,
                seq_len,
                d,
                hc_count,
            );
        }
    }

    pub inline fn activeLastHyper(self: *const Qwen4MetalSession) *const Buffer {
        if (self.last_hyper_override_row0) {
            if (self.verify_pre_mixer_hyper) |*vh| return vh;
        }
        return &self.last_pre_mixer_hyper.?;
    }

    pub fn hasMtp(self: *const Qwen4MetalSession) bool {
        return self.weights.mtp != null and self.mtp_qsa_state != null;
    }

    pub fn setMtpEnabled(self: *Qwen4MetalSession, enabled: bool) void {
        self.mtp_enabled = enabled and (self.weights.mtp != null);
    }

    pub fn setMtpPos(self: *Qwen4MetalSession, new_pos: usize) void {
        self.mtp_pos = new_pos;
    }

    /// Waits for any in-flight asynchronously submitted prefill command buffer to complete.
    pub fn waitInFlightPrefill(self: *Qwen4MetalSession) MetalError!void {
        if (self.in_flight_prefill_cmd) |*prev| {
            defer {
                prev.deinit();
                self.in_flight_prefill_cmd = null;
            }
            _ = try prev.wait(null, "qwen4_prefill_async");
        }
    }

    pub fn reset(self: *Qwen4MetalSession) MetalError!void {
        try self.waitInFlightPrefill();
        self.pos = 0;
        self.mtp_pos = 0;
        self.mrope_pos_offset = 0;
        self.ple_active = 0;
        self.ple_emb_idx = 0;
        self.tok_buf_idx = 0;
        self.tap_last_rows = 0;
        self.last_hyper_override_row0 = false;
        self.pending_commit_replay = null;
        @memset(&self.ple_prev, self.weights.config.eos_token_id);
        if (self.verify_snap) |*vs| {
            vs.valid = false;
            vs.ping_pong_m2 = false;
            vs.ping_pong_multi = false;
            vs.cap_active = 0;
        }

        for (self.layer_states) |*st| {
            switch (st.*) {
                .linear_attention => |*g| {
                    g.conv_active = 0;
                    g.ssm_active = 0;
                    @memset(try g.conv_state[0].asBytesMut(), 0);
                    @memset(try g.conv_state[1].asBytesMut(), 0);
                    @memset(try g.conv_state[2].asBytesMut(), 0);
                    @memset(try g.ssm_state[0].asBytesMut(), 0);
                    @memset(try g.ssm_state[1].asBytesMut(), 0);
                },
                .full_attention => |*q| q.tail_active = 0,
            }
        }
        if (self.mtp_qsa_state) |*q| q.tail_active = 0;
        if (self.mflash_kv) |*mf| mf.reset();
        if (self.mtp_mflash_kv) |*mf| mf.reset();
        if (self.ple_conv_state) |*arr| {
            @memset(try arr[0].asBytesMut(), 0);
            @memset(try arr[1].asBytesMut(), 0);
        }
        if (self.kv_cap > self.initial_kv_cap *| 4) {
            try self.shrinkQsaToInitialCapacity();
        }
    }

    /// Resets transient session state and ensures QSA capacity for `needed_seq` before
    /// loading a persisted SSD KV cache snapshot directly into Metal buffers.
    pub fn prepareForDiskLoad(self: *Qwen4MetalSession, needed_seq: usize) !void {
        try self.waitInFlightPrefill();
        self.pos = 0;
        self.mtp_pos = 0;
        self.mrope_pos_offset = 0;
        self.ple_active = 0;
        self.ple_emb_idx = 0;
        self.tok_buf_idx = 0;
        self.tap_last_rows = 0;
        self.last_hyper_override_row0 = false;
        self.pending_commit_replay = null;
        @memset(&self.ple_prev, self.weights.config.eos_token_id);
        if (self.verify_snap) |*vs| {
            vs.valid = false;
            vs.ping_pong_m2 = false;
            vs.ping_pong_multi = false;
            vs.cap_active = 0;
        }
        for (&self.prefix_ckpts) |*ck_opt| {
            if (ck_opt.*) |*ck| ck.valid = false;
        }
        for (self.layer_states) |*st| {
            switch (st.*) {
                .linear_attention => |*g| {
                    g.conv_active = 0;
                    g.ssm_active = 0;
                    @memset(try g.conv_state[1].asBytesMut(), 0);
                    @memset(try g.conv_state[2].asBytesMut(), 0);
                    @memset(try g.ssm_state[1].asBytesMut(), 0);
                },
                .full_attention => |*q| q.tail_active = 0,
            }
        }
        if (self.mtp_qsa_state) |*q| q.tail_active = 0;
        if (self.mflash_kv) |*mf| mf.reset();
        if (self.mtp_mflash_kv) |*mf| mf.reset();
        if (self.ple_conv_state) |*arr| {
            @memset(try arr[1].asBytesMut(), 0);
        }
        if (self.kv_cap > self.initial_kv_cap *| 4 and needed_seq <= self.initial_kv_cap) {
            try self.shrinkQsaToInitialCapacity();
        }
        try self.ensureQsaCapacity(needed_seq);
    }

    const QsaMFlashResizeBufs = struct {
        idx_block_k: Buffer,
        blk_to_slot: Buffer,
        padded_seq: usize,
        max_blocks: usize,

        fn deinit(self: *@This()) void {
            self.blk_to_slot.deinit();
            self.idx_block_k.deinit();
        }
    };

    fn allocQsaMFlashResizeBufs(device: *Device, cfg: *const Qwen4Config, target_seq: usize) MetalError!QsaMFlashResizeBufs {
        const padded_seq = ((target_seq + 31) / 32) * 32;
        const max_blocks = @max(@as(usize, 1), (padded_seq + cfg.indexer_compress_ratio - 1) / cfg.indexer_compress_ratio);
        const mflash_blks = @max(@as(usize, 1), (padded_seq + mflash_kv.BLOCK_TOKENS - 1) / mflash_kv.BLOCK_TOKENS);
        var bk = try device.allocPrivate(max_blocks * cfg.indexer_head_dim * @sizeOf(f16));
        errdefer bk.deinit();
        const b2s = try device.allocShared(mflash_blks * @sizeOf(u32));
        return .{
            .idx_block_k = bk,
            .blk_to_slot = b2s,
            .padded_seq = padded_seq,
            .max_blocks = max_blocks,
        };
    }

    fn applyQsaMFlashResize(qs: *QsaLayerState, bufs: QsaMFlashResizeBufs) void {
        if (qs.blk_to_slot) |*b| b.deinit();
        qs.idx_block_k.deinit();
        qs.idx_block_k = bufs.idx_block_k;
        qs.blk_to_slot = bufs.blk_to_slot;
        qs.padded_seq = bufs.padded_seq;
        qs.max_blocks = bufs.max_blocks;
    }

    fn shrinkQsaToInitialCapacity(self: *Qwen4MetalSession) MetalError!void {
        const target = self.initial_kv_cap;
        if (target == 0 or self.kv_cap <= target) return;

        const cfg = &self.weights.config;
        const num_qsa = cfg.numFullAttnLayers();

        var needed_blocks_cap = target;
        for (self.batch_slots) |bs_opt| {
            if (bs_opt) |bs| needed_blocks_cap = @max(needed_blocks_cap, bs.kv_cap);
        }
        const target_blocks = @max(@as(usize, 1), (needed_blocks_cap + cfg.indexer_compress_ratio - 1) / cfg.indexer_compress_ratio);
        var new_scores: ?Buffer = null;
        errdefer if (new_scores) |*b| b.deinit();
        if (target_blocks < self.idx_scores_max_blocks) {
            new_scores = try self.device.allocPrivate(@min(self.max_batch, QSA_SCORE_TILE) * target_blocks * @sizeOf(f32));
        }

        if (self.effective_hot_tokens > 0) {
            const resized = self.allocator.alloc(QsaMFlashResizeBufs, num_qsa) catch return MetalError.BufferAllocationFailed;
            defer self.allocator.free(resized);
            var built: usize = 0;
            errdefer {
                for (0..built) |i| resized[i].deinit();
            }
            for (0..num_qsa) |i| {
                resized[i] = try allocQsaMFlashResizeBufs(self.device, cfg, target);
                built += 1;
            }
            var mtp_resized: ?QsaMFlashResizeBufs = null;
            errdefer if (mtp_resized) |*r| r.deinit();
            if (self.mtp_qsa_state != null) {
                mtp_resized = try allocQsaMFlashResizeBufs(self.device, cfg, target);
            }

            const targets = self.allocator.alloc(mflash_kv.LayerTarget, @max(@as(usize, 1), num_qsa)) catch return MetalError.BufferAllocationFailed;
            defer self.allocator.free(targets);

            var qi: usize = 0;
            for (self.layer_states) |*st| {
                if (st.* == .full_attention) {
                    applyQsaMFlashResize(&st.full_attention, resized[qi]);
                    targets[qi] = try st.full_attention.toMFlashTarget();
                    qi += 1;
                }
            }
            if (self.mflash_kv) |*mf| {
                mf.shrinkLogicalBlocks(target, targets[0..num_qsa]) catch return MetalError.BufferAllocationFailed;
            }
            if (mtp_resized) |mr| {
                const mq = &self.mtp_qsa_state.?;
                applyQsaMFlashResize(mq, mr);
                if (self.mtp_mflash_kv) |*mmf| {
                    const mt = [_]mflash_kv.LayerTarget{try mq.toMFlashTarget()};
                    mmf.shrinkLogicalBlocks(target, &mt) catch return MetalError.BufferAllocationFailed;
                }
            }
        } else {
            const new_qsa = self.allocator.alloc(QsaLayerState, num_qsa) catch return MetalError.BufferAllocationFailed;
            defer self.allocator.free(new_qsa);
            var built: usize = 0;
            errdefer {
                for (0..built) |i| new_qsa[i].deinit();
            }
            for (0..num_qsa) |i| {
                new_qsa[i] = try QsaLayerState.init(self.device, cfg, target, self.scfg.kv_precision, 0);
                built += 1;
            }

            var new_mtp_qsa: ?QsaLayerState = null;
            errdefer if (new_mtp_qsa) |*q| q.deinit();
            if (self.mtp_qsa_state != null) {
                new_mtp_qsa = try QsaLayerState.init(self.device, cfg, target, self.scfg.kv_precision, 0);
            }

            var qi: usize = 0;
            for (self.layer_states) |*st| {
                if (st.* == .full_attention) {
                    st.full_attention.deinit();
                    st.full_attention = new_qsa[qi];
                    qi += 1;
                }
            }
            if (new_mtp_qsa) |nm| {
                self.mtp_qsa_state.?.deinit();
                self.mtp_qsa_state = nm;
            }
        }

        if (new_scores) |ns| {
            self.idx_scores_buf.deinit();
            self.idx_scores_buf = ns;
            self.idx_scores_max_blocks = target_blocks;
        }
        for (&self.prefix_ckpts) |*ck_opt| {
            if (ck_opt.*) |*ck| ck.valid = false;
        }
        self.kv_cap = target;
    }

    /// Configures Qwen4 hidden-state tapping for DFlash-2 (e.g. `[19, 23, 27, 31, 35]`).
    /// Taps `self.mixed_buf` right after `layer[L + 1].attn_hc` (the learned collapsed HC mix —
    /// NEVER `hyper_buf.mean()`!). Lazily allocates `[max_batch, num_taps * D] f32`.
    pub fn setHiddenTapLayers(self: *Qwen4MetalSession, layer_indices: []const u16) !void {
        if (layer_indices.len > MAX_TAP_LAYERS) return error.InvalidConfig;
        const num_layers = self.weights.config.num_hidden_layers;
        for (layer_indices) |li| {
            if (li >= num_layers) return error.InvalidConfig;
        }
        const needed = layer_indices.len;
        if (needed > 0 and (self.tap_hidden_buf == null or self.tap_buf_num_taps < needed)) {
            const bytes = self.max_batch * needed * self.weights.config.hidden_size * @sizeOf(f32);
            const new_buf = try self.device.allocPrivate(bytes);
            if (self.tap_hidden_buf) |*old| old.deinit();
            self.tap_hidden_buf = new_buf;
            self.tap_buf_num_taps = needed;
        }
        if (needed > 0) {
            @memcpy(self.tap_layers[0..needed], layer_indices);
        }
        self.num_tap_layers = needed;
        self.tap_last_rows = 0;
    }

    /// Returns a GPU `BufferSlice` covering `[count, num_taps * D]` FP32 tapped hidden states
    /// from the most recent chunk/decode/verify pass, or `null` if disabled/out of range.
    pub fn tappedHiddenRange(self: *const Qwen4MetalSession, count: usize) ?BufferSlice {
        if (self.num_tap_layers == 0 or count == 0 or count > self.tap_last_rows) return null;
        const buf = &(self.tap_hidden_buf orelse return null);
        return BufferSlice.whole(buf);
    }

    /// Returns a GPU `BufferSlice` covering the last `tail_count` rows of the most recent pass.
    pub fn tappedHiddenTailRange(self: *const Qwen4MetalSession, tail_count: usize) ?BufferSlice {
        if (self.num_tap_layers == 0 or tail_count == 0 or tail_count > self.tap_last_rows) return null;
        const buf = &(self.tap_hidden_buf orelse return null);
        const start_row = self.tap_last_rows - tail_count;
        const row_bytes: u64 = @intCast(self.num_tap_layers * self.weights.config.hidden_size * @sizeOf(f32));
        return BufferSlice.at(buf, @as(u64, @intCast(start_row)) * row_bytes);
    }

    /// Returns a zero-VRAM-duplication `TargetSharedRef` sharing Qwen4's Affine-U8-G64 `embed_tokens`
    /// and HINT8-B256 `lm_head` with `DFlash2MetalSession`.
    fn cpuEmbedDequantThunk(ctx: *const anyopaque, tokens: []const u32, out_f32: []f32) void {
        const ce: *const @import("rfrt_io.zig").Qwen4CpuEmbedMmap = @ptrCast(@alignCast(ctx));
        ce.dequantizeRows(tokens, out_f32);
    }

    pub fn sharedDFlash2Ref(
        self: *const Qwen4MetalSession,
        lm_head_view_storage: *qwen38.gdn_metal.MetalLinearWeight,
    ) !qwen38.dflash2.TargetSharedRef {
        const lm = &(self.weights.lm_head orelse return error.InvalidConfig);
        lm_head_view_storage.* = lm.asLinearWeightView();
        if (self.weights.cpu_embed) |*ce| {
            return .{
                .embed_tokens = .{
                    .cpu_fn = .{
                        .ctx = @ptrCast(ce),
                        .dequant_fn = cpuEmbedDequantThunk,
                    },
                },
                .lm_head = lm_head_view_storage,
            };
        }
        const emb = &(self.weights.embed_tokens orelse return error.InvalidConfig);
        return .{
            .embed_tokens = .{
                .affine_u8_g64 = .{
                    .weight = BufferSlice.whole(&emb.weight),
                    .scales = BufferSlice.whole(&emb.scales),
                    .biases = BufferSlice.whole(&emb.biases),
                },
            },
            .lm_head = lm_head_view_storage,
        };
    }

    /// Runs a single prefill chunk (size `<= max_prefill_chunk`) so callers can stream
    /// hidden-state taps into `DFlash2MetalSession` chunk-by-chunk (skipping tokens outside
    /// DFlash-2's sliding window!).
    pub fn prefillChunk(
        self: *Qwen4MetalSession,
        tokens: []const u32,
        compute_logits: bool,
    ) !?[]const f32 {
        return self.prefillChunkOverlapped(tokens, compute_logits, false, null);
    }

    /// Runs a single prefill chunk with double-buffered async PLE Engram prefetch overlap
    /// for the next chunk (`next_ple_tokens`).
    pub fn prefillChunkOverlapped(
        self: *Qwen4MetalSession,
        tokens: []const u32,
        compute_logits: bool,
        ple_preloaded: bool,
        next_ple_tokens: ?[]const u32,
    ) !?[]const f32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (tokens.len > self.max_batch) return error.ContextLengthExceeded;
        try self.ensureQsaCapacity(self.pos + tokens.len);
        try self.runChunkInternal(
            tokens,
            compute_logits,
            false,
            null,
            self.mtp_enabled and self.weights.mtp != null,
            null,
            ple_preloaded,
            next_ple_tokens,
            .none,
            false,
        );
        if (!compute_logits) return null;
        return (try self.logits_buf.asSliceConst(f32))[0..self.weights.config.vocab_size];
    }

    inline fn mflashMightSpill(self: *const Qwen4MetalSession, end_pos: usize) bool {
        const mf = &(self.mflash_kv orelse return false);
        return end_pos > mf.hot_tokens or mf.hasAnyEviction();
    }

    inline fn slotMFlashMightSpill(slot: *const BatchSlotState, extra_tokens: usize) bool {
        const mf = &(slot.mflash_kv orelse return false);
        return slot.pos + extra_tokens > mf.hot_tokens or mf.hasAnyEviction();
    }

    /// Submits a non-final, non-tapped prefill chunk asynchronously (2-deep double-buffered
    /// pipeline) so the next chunk's PLE lookup & CB encoding overlap with GPU execution and
    /// consecutive chunks execute back-to-back with zero CPU-GPU sync bubbles.
    pub fn prefillChunkAsync(
        self: *Qwen4MetalSession,
        tokens: []const u32,
        ple_preloaded: bool,
        next_ple_tokens: ?[]const u32,
    ) !void {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (tokens.len > self.max_batch) return error.ContextLengthExceeded;
        try self.ensureQsaCapacity(self.pos + tokens.len);
        const use_mtp_sync = self.mtp_enabled and self.weights.mtp != null;
        try self.runChunkInternal(
            tokens,
            false,
            false,
            null,
            use_mtp_sync,
            null,
            ple_preloaded,
            next_ple_tokens,
            .none,
            !use_mtp_sync and !self.mflashMightSpill(self.pos + tokens.len),
        );
    }

    pub fn prefill(self: *Qwen4MetalSession, tokens: []const u32) ![]const f32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        try self.ensureQsaCapacity(self.pos + tokens.len);
        errdefer self.waitInFlightPrefill() catch {};

        const use_mtp_sync = self.mtp_enabled and self.weights.mtp != null;
        var off: usize = 0;
        var ple_preloaded = false;
        while (off < tokens.len) {
            const chunk_len = @min(self.scfg.max_prefill_chunk, tokens.len - off);
            const next_off = off + chunk_len;
            const is_last = (next_off == tokens.len);
            const next_tokens: ?[]const u32 = if (!is_last)
                tokens[next_off .. next_off + @min(self.scfg.max_prefill_chunk, tokens.len - next_off)]
            else
                null;
            const async_ok = !is_last and !use_mtp_sync and !self.mflashMightSpill(self.pos + chunk_len);
            try self.runChunkInternal(tokens[off..next_off], is_last, false, null, use_mtp_sync, null, ple_preloaded, next_tokens, .none, async_ok);
            ple_preloaded = (next_tokens != null);
            off = next_off;
        }
        return (try self.logits_buf.asSliceConst(f32))[0..self.weights.config.vocab_size];
    }

    fn copyQsaStatePrefix(
        blit: *metal.BlitEncoder,
        cfg: *const Qwen4Config,
        old: *const QsaLayerState,
        new: *QsaLayerState,
        used_pos: usize,
    ) MetalError!void {
        const copy_len = @min(used_pos, old.padded_seq);
        if (copy_len == 0) return;

        const elem_bytes: usize = if (old.kv_precision == .i8) 1 else @sizeOf(f32);
        const row_bytes: u64 = @as(u64, copy_len) * @as(u64, cfg.head_dim) * @as(u64, elem_bytes);
        const old_head_stride: u64 = @as(u64, old.padded_seq) * @as(u64, cfg.head_dim) * @as(u64, elem_bytes);
        const new_head_stride: u64 = @as(u64, new.padded_seq) * @as(u64, cfg.head_dim) * @as(u64, elem_bytes);
        const n_kv_groups: u64 = @intCast((cfg.head_dim + 63) / 64);

        for (0..cfg.num_key_value_heads) |h| {
            const old_off = @as(u64, h) * old_head_stride;
            const new_off = @as(u64, h) * new_head_stride;
            try blit.copy(&old.k_cache, old_off, &new.k_cache, new_off, row_bytes);
            try blit.copy(&old.v_cache, old_off, &new.v_cache, new_off, row_bytes);
            if (old.kv_precision == .i8) {
                const sc_bytes: u64 = @as(u64, copy_len) * n_kv_groups * @sizeOf(f16);
                const old_sc_off: u64 = @as(u64, h) * @as(u64, old.padded_seq) * n_kv_groups * @sizeOf(f16);
                const new_sc_off: u64 = @as(u64, h) * @as(u64, new.padded_seq) * n_kv_groups * @sizeOf(f16);
                try blit.copy(&old.k_scales.?, old_sc_off, &new.k_scales.?, new_sc_off, sc_bytes);
                try blit.copy(&old.v_scales.?, old_sc_off, &new.v_scales.?, new_sc_off, sc_bytes);
            }
        }

        const old_tail = old.curTailConst();
        try blit.copy(old_tail, 0, &new.idx_raw_k_tail[0], 0, old_tail.logical_bytes);
        new.tail_active = 0;

        const used_blks = copy_len / cfg.indexer_compress_ratio;
        if (used_blks > 0) {
            const blk_k_bytes: u64 = @as(u64, used_blks) * @as(u64, cfg.indexer_head_dim) * @sizeOf(f16);
            try blit.copy(&old.idx_block_k, 0, &new.idx_block_k, 0, blk_k_bytes);
        }
    }

    /// Grows all QSA KV caches, indexer caches, and `idx_scores_buf` on demand up to `scfg.max_seq`
    /// (up to 1M tokens) while preserving all active tokens and saved prefix checkpoints bit-for-bit.
    pub fn ensureQsaCapacity(self: *Qwen4MetalSession, needed_seq: usize) !void {
        if (needed_seq > self.scfg.max_seq) return error.ContextLengthExceeded;
        if (needed_seq <= self.kv_cap) return;
        try self.waitInFlightPrefill();

        const cfg = &self.weights.config;
        const max_padded = ((self.scfg.max_seq + 31) / 32) * 32;
        var target = @max(self.kv_cap * 2, needed_seq);
        target = ((target + 31) / 32) * 32;
        if (target > max_padded) target = max_padded;

        // Preserve both current live positions and all saved prefix checkpoints.
        var live_main_pos = self.pos;
        var live_mtp_pos = self.mtp_pos;
        for (self.prefix_ckpts) |slot| {
            if (slot) |ck| {
                if (ck.valid) {
                    if (ck.saved_pos > live_main_pos) live_main_pos = ck.saved_pos;
                    if (ck.saved_mtp_pos > live_mtp_pos) live_mtp_pos = ck.saved_mtp_pos;
                }
            }
        }

        const num_qsa = cfg.numFullAttnLayers();
        const new_max_blocks = @max(@as(usize, 1), (target + cfg.indexer_compress_ratio - 1) / cfg.indexer_compress_ratio);
        var new_scores: ?Buffer = null;
        errdefer if (new_scores) |*b| b.deinit();
        if (new_max_blocks > self.idx_scores_max_blocks) {
            new_scores = try self.device.allocPrivate(@min(self.max_batch, QSA_SCORE_TILE) * new_max_blocks * @sizeOf(f32));
        }

        if (self.effective_hot_tokens > 0) {
            const resized = try self.allocator.alloc(QsaMFlashResizeBufs, num_qsa);
            defer self.allocator.free(resized);
            var built: usize = 0;
            errdefer {
                for (0..built) |i| resized[i].deinit();
            }
            for (0..num_qsa) |i| {
                resized[i] = try allocQsaMFlashResizeBufs(self.device, cfg, target);
                built += 1;
            }
            var mtp_resized: ?QsaMFlashResizeBufs = null;
            errdefer if (mtp_resized) |*r| r.deinit();
            if (self.mtp_qsa_state != null) {
                mtp_resized = try allocQsaMFlashResizeBufs(self.device, cfg, target);
            }
            const targets = try self.allocator.alloc(mflash_kv.LayerTarget, @max(@as(usize, 1), num_qsa));
            defer self.allocator.free(targets);

            const used_main_blks = @min(live_main_pos, self.kv_cap) / cfg.indexer_compress_ratio;
            const used_mtp_blks = @min(live_mtp_pos, self.kv_cap) / cfg.indexer_compress_ratio;
            if (used_main_blks > 0 or (mtp_resized != null and used_mtp_blks > 0)) {
                var cmd = try self.device.beginCommandBuffer();
                defer cmd.deinit();
                {
                    var blit = try cmd.beginBlitEncoder();
                    errdefer blit.end();
                    if (used_main_blks > 0) {
                        const blk_k_bytes: u64 = @as(u64, used_main_blks) * @as(u64, cfg.indexer_head_dim) * @sizeOf(f16);
                        var qi: usize = 0;
                        for (self.layer_states) |*st| {
                            if (st.* == .full_attention) {
                                try blit.copy(&st.full_attention.idx_block_k, 0, &resized[qi].idx_block_k, 0, blk_k_bytes);
                                qi += 1;
                            }
                        }
                    }
                    if (mtp_resized) |*mr| {
                        if (used_mtp_blks > 0) {
                            const blk_k_bytes: u64 = @as(u64, used_mtp_blks) * @as(u64, cfg.indexer_head_dim) * @sizeOf(f16);
                            try blit.copy(&self.mtp_qsa_state.?.idx_block_k, 0, &mr.idx_block_k, 0, blk_k_bytes);
                        }
                    }
                    blit.end();
                }
                _ = try cmd.commitAndWait(null, "qwen4_grow_qsa_mflash");
            }

            var qi: usize = 0;
            for (self.layer_states) |*st| {
                if (st.* == .full_attention) {
                    applyQsaMFlashResize(&st.full_attention, resized[qi]);
                    targets[qi] = try st.full_attention.toMFlashTarget();
                    qi += 1;
                }
            }
            if (self.mflash_kv) |*mf| {
                try mf.ensureLogicalBlocks(target, targets[0..num_qsa]);
            }
            if (mtp_resized) |mr| {
                const mq = &self.mtp_qsa_state.?;
                applyQsaMFlashResize(mq, mr);
                if (self.mtp_mflash_kv) |*mmf| {
                    const mt = [_]mflash_kv.LayerTarget{try mq.toMFlashTarget()};
                    try mmf.ensureLogicalBlocks(target, &mt);
                }
            }
        } else {
            const new_qsa = try self.allocator.alloc(QsaLayerState, num_qsa);
            defer self.allocator.free(new_qsa);
            var built: usize = 0;
            errdefer {
                for (0..built) |i| new_qsa[i].deinit();
            }
            for (0..num_qsa) |i| {
                new_qsa[i] = try QsaLayerState.init(self.device, cfg, target, self.scfg.kv_precision, 0);
                built += 1;
            }

            var new_mtp_qsa: ?QsaLayerState = null;
            errdefer if (new_mtp_qsa) |*q| q.deinit();
            if (self.mtp_qsa_state != null) {
                new_mtp_qsa = try QsaLayerState.init(self.device, cfg, target, self.scfg.kv_precision, 0);
            }

            if (live_main_pos > 0 or (new_mtp_qsa != null and live_mtp_pos > 0)) {
                var cmd = try self.device.beginCommandBuffer();
                defer cmd.deinit();
                {
                    var blit = try cmd.beginBlitEncoder();
                    errdefer blit.end();
                    if (live_main_pos > 0) {
                        var qi: usize = 0;
                        for (self.layer_states) |*st| {
                            if (st.* == .full_attention) {
                                try copyQsaStatePrefix(&blit, cfg, &st.full_attention, &new_qsa[qi], live_main_pos);
                                qi += 1;
                            }
                        }
                    }
                    if (new_mtp_qsa) |*nm| {
                        if (live_mtp_pos > 0) {
                            try copyQsaStatePrefix(&blit, cfg, &self.mtp_qsa_state.?, nm, live_mtp_pos);
                        }
                    }
                    blit.end();
                }
                _ = try cmd.commitAndWait(null, "qwen4_grow_qsa_kv");
            }

            // Commit swap (infallible past this point)
            var qi: usize = 0;
            for (self.layer_states) |*st| {
                if (st.* == .full_attention) {
                    st.full_attention.deinit();
                    st.full_attention = new_qsa[qi];
                    qi += 1;
                }
            }
            if (new_mtp_qsa) |nm| {
                self.mtp_qsa_state.?.deinit();
                self.mtp_qsa_state = nm;
            }
        }
        if (new_scores) |ns| {
            self.idx_scores_buf.deinit();
            self.idx_scores_buf = ns;
            self.idx_scores_max_blocks = new_max_blocks;
        }
        self.kv_cap = target;
    }

    /// Lazily allocates a continuous-batch slot (`0..MAX_BATCH_SLOTS-1`) on first multi-stream use,
    /// keeping single-stream memory footprint completely untouched.
    pub fn ensureBatchSlot(self: *Qwen4MetalSession, slot_idx: usize) !void {
        if (slot_idx >= MAX_BATCH_SLOTS) return error.InvalidConfig;
        if (self.batch_slots[slot_idx] != null) return;
        const cfg = &self.weights.config;
        const init_raw = @min(self.scfg.max_seq, @min(self.scfg.initial_kv_cap orelse BATCH_INITIAL_QSA_KV_CAP, BATCH_INITIAL_QSA_KV_CAP));
        const init_kv_cap = @max(@as(usize, 32), ((init_raw + 31) / 32) * 32);
        self.batch_slots[slot_idx] = try BatchSlotState.init(
            self.allocator,
            self.device,
            cfg,
            init_kv_cap,
            self.scfg.kv_precision,
            self.effective_hot_tokens,
        );
    }

    pub fn resetBatchSlot(self: *Qwen4MetalSession, slot_idx: usize) !void {
        try self.waitInFlightPrefill();
        try self.ensureBatchSlot(slot_idx);
        const slot = &self.batch_slots[slot_idx].?;
        try slot.reset(&self.weights.config);
        slot.active = true;
    }

    pub fn releaseBatchSlot(self: *Qwen4MetalSession, slot_idx: usize) void {
        if (slot_idx >= MAX_BATCH_SLOTS) return;
        if (self.batch_slots[slot_idx]) |*slot| {
            slot.active = false;
            if (slot_idx != 0 or slot.kv_cap > BATCH_INITIAL_QSA_KV_CAP) {
                slot.deinit(self.allocator);
                self.batch_slots[slot_idx] = null;
            }
        }
    }

    pub fn batchSlotPos(self: *const Qwen4MetalSession, slot_idx: usize) usize {
        if (slot_idx >= MAX_BATCH_SLOTS) return 0;
        if (self.batch_slots[slot_idx]) |slot| return slot.pos;
        return 0;
    }

    pub fn ensureSlotQsaCapacity(self: *Qwen4MetalSession, slot_idx: usize, needed_seq: usize) !void {
        if (slot_idx >= MAX_BATCH_SLOTS) return error.InvalidConfig;
        if (needed_seq > self.scfg.max_seq) return error.ContextLengthExceeded;
        try self.ensureBatchSlot(slot_idx);
        const slot = &self.batch_slots[slot_idx].?;
        if (needed_seq <= slot.kv_cap) return;
        try self.waitInFlightPrefill();

        const cfg = &self.weights.config;
        const max_padded = ((self.scfg.max_seq + 31) / 32) * 32;
        var target = @max(slot.kv_cap * 2, needed_seq);
        target = ((target + 31) / 32) * 32;
        if (target > max_padded) target = max_padded;

        const num_qsa = cfg.numFullAttnLayers();
        const new_max_blocks = @max(@as(usize, 1), (target + cfg.indexer_compress_ratio - 1) / cfg.indexer_compress_ratio);
        var new_scores: ?Buffer = null;
        errdefer if (new_scores) |*b| b.deinit();
        if (new_max_blocks > self.idx_scores_max_blocks) {
            new_scores = try self.device.allocPrivate(@min(self.max_batch, QSA_SCORE_TILE) * new_max_blocks * @sizeOf(f32));
        }

        if (self.effective_hot_tokens > 0) {
            const resized = try self.allocator.alloc(QsaMFlashResizeBufs, num_qsa);
            defer self.allocator.free(resized);
            var built: usize = 0;
            errdefer {
                for (0..built) |i| resized[i].deinit();
            }
            for (0..num_qsa) |i| {
                resized[i] = try allocQsaMFlashResizeBufs(self.device, cfg, target);
                built += 1;
            }
            const targets = try self.allocator.alloc(mflash_kv.LayerTarget, @max(@as(usize, 1), num_qsa));
            defer self.allocator.free(targets);

            const used_blks = @min(slot.pos, slot.kv_cap) / cfg.indexer_compress_ratio;
            if (used_blks > 0) {
                var cmd = try self.device.beginCommandBuffer();
                defer cmd.deinit();
                {
                    var blit = try cmd.beginBlitEncoder();
                    errdefer blit.end();
                    const blk_k_bytes: u64 = @as(u64, used_blks) * @as(u64, cfg.indexer_head_dim) * @sizeOf(f16);
                    var qi: usize = 0;
                    for (slot.layer_states) |*st| {
                        if (st.* == .full_attention) {
                            try blit.copy(&st.full_attention.idx_block_k, 0, &resized[qi].idx_block_k, 0, blk_k_bytes);
                            qi += 1;
                        }
                    }
                    blit.end();
                }
                _ = try cmd.commitAndWait(null, "qwen4_grow_slot_qsa_mflash");
            }
            var qi: usize = 0;
            for (slot.layer_states) |*st| {
                if (st.* == .full_attention) {
                    applyQsaMFlashResize(&st.full_attention, resized[qi]);
                    targets[qi] = try st.full_attention.toMFlashTarget();
                    qi += 1;
                }
            }
            if (slot.mflash_kv) |*mf| {
                try mf.ensureLogicalBlocks(target, targets[0..num_qsa]);
            }
        } else {
            const new_qsa = try self.allocator.alloc(QsaLayerState, num_qsa);
            defer self.allocator.free(new_qsa);
            var built: usize = 0;
            errdefer {
                for (0..built) |i| new_qsa[i].deinit();
            }
            for (0..num_qsa) |i| {
                new_qsa[i] = try QsaLayerState.init(self.device, cfg, target, self.scfg.kv_precision, 0);
                built += 1;
            }

            if (slot.pos > 0) {
                var cmd = try self.device.beginCommandBuffer();
                defer cmd.deinit();
                {
                    var blit = try cmd.beginBlitEncoder();
                    errdefer blit.end();
                    var qi: usize = 0;
                    for (slot.layer_states) |*st| {
                        if (st.* == .full_attention) {
                            try copyQsaStatePrefix(&blit, cfg, &st.full_attention, &new_qsa[qi], slot.pos);
                            qi += 1;
                        }
                    }
                    blit.end();
                }
                _ = try cmd.commitAndWait(null, "qwen4_grow_slot_qsa_kv");
            }

            var qi: usize = 0;
            for (slot.layer_states) |*st| {
                if (st.* == .full_attention) {
                    st.full_attention.deinit();
                    st.full_attention = new_qsa[qi];
                    qi += 1;
                }
            }
        }
        if (new_scores) |ns| {
            self.idx_scores_buf.deinit();
            self.idx_scores_buf = ns;
            self.idx_scores_max_blocks = new_max_blocks;
        }
        slot.kv_cap = target;
    }

    /// Copies a live single-stream session (`src` — either `self` or `guest_session`) into batch
    /// slot `slot_idx` via a single GPU BlitEncoder, leaving `src` and all prefix checkpoints intact.
    pub fn copyFromSessionToBatchSlot(self: *Qwen4MetalSession, slot_idx: usize, src: *Qwen4MetalSession) !void {
        try src.waitInFlightPrefill();
        try src.flushPendingReplay();
        try self.waitInFlightPrefill();
        try self.ensureBatchSlot(slot_idx);
        try self.ensureSlotQsaCapacity(slot_idx, @max(@as(usize, 1), src.pos + 1));

        const cfg = &self.weights.config;
        const slot = &self.batch_slots[slot_idx].?;
        const use_mflash = (slot.mflash_kv != null and src.mflash_kv != null);
        if ((slot.mflash_kv != null) != (src.mflash_kv != null)) return error.InvalidConfig;
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var blit = try cmd.beginBlitEncoder();
            errdefer blit.end();
            for (src.layer_states, slot.layer_states) |*src_st, *dst_st| {
                switch (src_st.*) {
                    .linear_attention => |*sg| {
                        const dg = &dst_st.linear_attention;
                        dg.conv_active = 0;
                        const sc = sg.curConv();
                        const ss = sg.curSsm();
                        try blit.copy(sc, 0, &dg.conv_state[0], 0, sc.logical_bytes);
                        try blit.copy(ss, 0, &dg.ssm_state, 0, ss.logical_bytes);
                    },
                    .full_attention => |*sq| {
                        if (use_mflash) {
                            const copy_len = @min(src.pos, sq.padded_seq);
                            if (copy_len > 0) {
                                const old_tail = sq.curTailConst();
                                try blit.copy(old_tail, 0, &dst_st.full_attention.idx_raw_k_tail[0], 0, old_tail.logical_bytes);
                                dst_st.full_attention.tail_active = 0;
                                const used_blks = copy_len / cfg.indexer_compress_ratio;
                                if (used_blks > 0) {
                                    const blk_k_bytes: u64 = @as(u64, used_blks) * @as(u64, cfg.indexer_head_dim) * @sizeOf(f16);
                                    try blit.copy(&sq.idx_block_k, 0, &dst_st.full_attention.idx_block_k, 0, blk_k_bytes);
                                }
                            }
                        } else {
                            try copyQsaStatePrefix(&blit, cfg, sq, &dst_st.full_attention, src.pos);
                        }
                    },
                }
            }
            if (src.curPleConv()) |sp| {
                if (slot.ple_conv_state) |*dp| {
                    try blit.copy(sp, 0, dp, 0, sp.logical_bytes);
                }
            }
            blit.end();
        }
        _ = try cmd.commitAndWait(null, "qwen4_handover_to_batch_slot");
        if (use_mflash) {
            try slot.mflash_kv.?.cloneFrom(&src.mflash_kv.?, src.pos);
        }
        slot.pos = src.pos;
        slot.ple_prev = src.ple_prev;
        slot.active = true;
    }

    fn ensureBatchLogitsBuffer(self: *Qwen4MetalSession, min_rows: usize) !void {
        const cfg = &self.weights.config;
        const m_cap = @max(min_rows, @max(self.scfg.max_verify_tokens, MAX_BATCH_SLOTS));
        const want_bytes = m_cap * cfg.vocab_size * @sizeOf(f32);
        if (self.verify_logits_buf) |*b| {
            if (b.logical_bytes >= want_bytes) return;
            b.deinit();
            self.verify_logits_buf = null;
        }
        self.verify_logits_buf = try self.device.allocShared(want_bytes);
    }

    /// Prefills one chunk into batch slot `slot_idx` using the full W8A8 NAX / WY-64 / BQ4 pipeline,
    /// leaving main session state, prefix checkpoints, and hidden taps completely untouched.
    pub fn prefillSlotChunk(
        self: *Qwen4MetalSession,
        slot_idx: usize,
        tokens: []const u32,
        compute_logits: bool,
    ) !?[]const f32 {
        if (slot_idx >= MAX_BATCH_SLOTS) return error.InvalidConfig;
        if (tokens.len == 0) return error.EmptyPrompt;
        if (tokens.len > self.max_batch) return error.ContextLengthExceeded;
        try self.waitInFlightPrefill();
        const slot = &(self.batch_slots[slot_idx] orelse return error.InvalidConfig);
        if (!slot.active) return error.InvalidConfig;
        try self.ensureSlotQsaCapacity(slot_idx, slot.pos + tokens.len);

        const cfg = &self.weights.config;
        const seq_len = tokens.len;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;
        const hc_dim = cfg.hcDim();
        const row_bytes: u64 = @as(u64, hc_dim) * @sizeOf(f32);
        const row_bytes_f16: u64 = @as(u64, hc_dim) * @sizeOf(f16);

        const use_f16_hyper = (seq_len >= 64) and
            self.useW8A8Nax(seq_len) and
            (cfg.hidden_size % 64 == 0) and
            (cfg.hc_lowrank == HINT8_BLOCK_SIZE) and
            self.qwen4_kernels.hasF16HyperKernels();

        const tok_buf = self.curTokBuf();
        const tok_dst = try tok_buf.asSliceMut(u32);
        @memcpy(tok_dst[0..seq_len], tokens);

        if (cfg.has_ple) {
            const hist_len = cfg.ngram_size - 1;
            const emb_dst = (try self.curPleEmb().?.asSliceMut(f32))[0 .. seq_len * cfg.ple_embed_dim];
            self.weights.lookupEngramBatch(tokens, slot.ple_prev[0..hist_len], emb_dst);
        }

        var active_cmd: ActiveCmdEnc = undefined;
        try active_cmd.initInPlace(self.device);
        defer active_cmd.deinit();

        try self.encodeEmbedTileAuto(&active_cmd.enc, BufferSlice.whole(tok_buf), BufferSlice.whole(&self.hyper_buf), seq_len, d, hc, use_f16_hyper, false);
        active_cmd.enc.memoryBarrier();

        const slot_ple_cur: ?*Buffer = if (slot.ple_conv_state) |*p| p else null;
        for (0..cfg.num_hidden_layers) |li| {
            if (cfg.has_ple and li == cfg.ple_layer_idx) {
                try self.encodePleLayerWithState(&active_cmd.enc, seq_len, .none, null, use_f16_hyper, slot_ple_cur, null);
            }
            var view = LayerStateView.fromBatch(&slot.layer_states[li]);
            const mf_ref: ?MFlashLayerRef = if (slot.mflash_kv) |*mf|
                (if (self.qsa_layer_index[li]) |qi| .{ .store = mf, .layer_idx = qi, .cmd_ctx = &active_cmd } else null)
            else
                null;
            try self.encodeDecoderLayerView(
                &active_cmd.enc,
                &self.weights.layers[li],
                &view,
                null,
                mf_ref,
                seq_len,
                slot.pos,
                slot.pos,
                .{},
                null,
                .none,
                use_f16_hyper,
                0,
                0,
            );
        }

        if (compute_logits) {
            const lm = &(self.weights.lm_head orelse return error.InvalidConfig);
            if (use_f16_hyper) {
                const last_f16 = BufferSlice.at(&self.hyper_buf, @as(u64, seq_len - 1) * row_bytes_f16);
                try self.qwen4_kernels.encodeF16ToF32(&active_cmd.enc, last_f16, BufferSlice.whole(&self.final_hyper_f32), hc_dim);
                active_cmd.enc.memoryBarrier();
                try self.encodeHcForwardAt(&active_cmd.enc, &self.weights.hc_mixer, BufferSlice.whole(&self.final_hyper_f32), 1, false);
            } else {
                const last_hyper = BufferSlice.at(&self.hyper_buf, @as(u64, seq_len - 1) * row_bytes);
                try self.encodeHcForwardAt(&active_cmd.enc, &self.weights.hc_mixer, last_hyper, 1, false);
            }
            try self.encodeHint8Linear(&active_cmd.enc, lm, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.logits_buf), 1);
        }

        active_cmd.endEncoder();
        _ = try active_cmd.cmd.commitAndWait(null, "qwen4_prefill_slot");
        slot.pos += seq_len;
        if (!compute_logits) return null;
        return (try self.logits_buf.asSliceConst(f32))[0..cfg.vocab_size];
    }

    pub fn prefillSlot(self: *Qwen4MetalSession, slot_idx: usize, tokens: []const u32) ![]const f32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        try self.ensureSlotQsaCapacity(slot_idx, self.batchSlotPos(slot_idx) + tokens.len);
        var off: usize = 0;
        while (off < tokens.len) {
            const take = @min(self.scfg.max_prefill_chunk, tokens.len - off);
            const next_off = off + take;
            const is_last = (next_off == tokens.len);
            const lg_opt = try self.prefillSlotChunk(slot_idx, tokens[off..next_off], is_last);
            if (is_last) return lg_opt.?;
            off = next_off;
        }
        unreachable;
    }

    /// Packed multi-slot prefill (`B in 1..MAX_BATCH_SLOTS`, `sum(tokens_list[b].len) <= max_batch`):
    /// Concatenates `B` independent prompt chunks into ONE forward pass so ALL dense/HC/MoE weights
    /// and `lm_head` are read ONCE across all `B` streams while per-slot PLE/GDN/QSA states run
    /// concurrently in ONE encoder! Returns `[num_logits_rows * vocab_size]` FP32 logits in order
    /// of slots where `compute_logits[b] == true`.
    pub fn prefillBatchSlots(
        self: *Qwen4MetalSession,
        slot_indices: []const usize,
        tokens_list: []const []const u32,
        compute_logits: []const bool,
    ) ![]const f32 {
        const b_len = slot_indices.len;
        if (b_len == 0) return error.EmptyPrompt;
        if (b_len > MAX_BATCH_SLOTS or tokens_list.len != b_len or compute_logits.len != b_len) {
            return error.InvalidConfig;
        }
        try self.waitInFlightPrefill();

        var slot_pos: [MAX_BATCH_SLOTS]usize = undefined;
        var row_off: [MAX_BATCH_SLOTS]usize = undefined;
        var lens: [MAX_BATCH_SLOTS]usize = undefined;
        var total_m: usize = 0;
        var n_logits: usize = 0;

        for (slot_indices, 0..) |si, bi| {
            if (si >= MAX_BATCH_SLOTS) return error.InvalidConfig;
            for (slot_indices[0..bi]) |prev_si| {
                if (prev_si == si) return error.InvalidConfig;
            }
            const sl = &(self.batch_slots[si] orelse return error.InvalidConfig);
            if (!sl.active) return error.InvalidConfig;
            const toks = tokens_list[bi];
            if (toks.len == 0) return error.EmptyPrompt;
            if (sl.pos + toks.len > self.scfg.max_seq) return error.ContextLengthExceeded;
            try self.ensureSlotQsaCapacity(si, sl.pos + toks.len);
            slot_pos[bi] = sl.pos;
            row_off[bi] = total_m;
            lens[bi] = toks.len;
            total_m += toks.len;
            if (compute_logits[bi]) n_logits += 1;
        }
        if (total_m > self.max_batch) return error.ContextLengthExceeded;
        if (n_logits > 0) try self.ensureBatchLogitsBuffer(n_logits);

        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;
        const hc_dim = cfg.hcDim();
        const use_f16_hyper = (total_m >= 64) and
            self.useW8A8Nax(total_m) and
            (cfg.hidden_size % 64 == 0) and
            (cfg.hc_lowrank == HINT8_BLOCK_SIZE) and
            self.qwen4_kernels.hasF16HyperKernels();

        const tok_buf = self.curTokBuf();
        const tok_dst = try tok_buf.asSliceMut(u32);
        for (tokens_list, 0..) |toks, bi| {
            @memcpy(tok_dst[row_off[bi] .. row_off[bi] + toks.len], toks);
        }

        if (cfg.has_ple) {
            const hist_len = cfg.ngram_size - 1;
            const emb_all = (try self.curPleEmb().?.asSliceMut(f32))[0 .. total_m * cfg.ple_embed_dim];
            for (slot_indices, 0..) |si, bi| {
                const sl = &self.batch_slots[si].?;
                const toks = tokens_list[bi];
                const dst = emb_all[row_off[bi] * cfg.ple_embed_dim ..][0 .. toks.len * cfg.ple_embed_dim];
                self.weights.lookupEngramBatch(toks, sl.ple_prev[0..hist_len], dst);
            }
        }

        var active_cmd: ActiveCmdEnc = undefined;
        try active_cmd.initInPlace(self.device);
        defer active_cmd.deinit();

        try self.encodeEmbedTileAuto(&active_cmd.enc, BufferSlice.whole(tok_buf), BufferSlice.whole(&self.hyper_buf), total_m, d, hc, use_f16_hyper, false);
        active_cmd.enc.memoryBarrier();

        for (0..cfg.num_hidden_layers) |li| {
            if (cfg.has_ple and li == cfg.ple_layer_idx) {
                try self.encodePleLayerPacked(&active_cmd.enc, slot_indices, row_off[0..b_len], lens[0..b_len], total_m, use_f16_hyper);
            }
            try self.encodeDecoderLayerPacked(
                &active_cmd.enc,
                &active_cmd,
                &self.weights.layers[li],
                li,
                slot_indices,
                slot_pos[0..b_len],
                row_off[0..b_len],
                lens[0..b_len],
                total_m,
                use_f16_hyper,
            );
        }
        if (n_logits > 0) {
            const lm = &(self.weights.lm_head orelse return error.InvalidConfig);
            var last_rows: [MAX_BATCH_SLOTS]u32 = undefined;
            var out_i: usize = 0;
            for (0..b_len) |bi| {
                if (!compute_logits[bi]) continue;
                last_rows[out_i] = @intCast(row_off[bi] + lens[bi] - 1);
                out_i += 1;
            }
            // Gather last hyper rows directly in-encoder (zero mid-stream BlitEncoder break!).
            try self.qwen4_kernels.encodeGatherLastRowsF32(
                &active_cmd.enc,
                BufferSlice.whole(&self.hyper_buf),
                BufferSlice.whole(&self.hc_up),
                last_rows[0..out_i],
                hc_dim,
                use_f16_hyper,
            );
            active_cmd.enc.memoryBarrier();
            try self.encodeHcForwardAt(&active_cmd.enc, &self.weights.hc_mixer, BufferSlice.whole(&self.hc_up), n_logits, false);
            try self.encodeHint8Linear(&active_cmd.enc, lm, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.verify_logits_buf.?), n_logits);
        }
        active_cmd.endEncoder();

        _ = try active_cmd.cmd.commitAndWait(null, "qwen4_prefill_batch_slots");
        for (slot_indices, 0..) |si, bi| {
            self.batch_slots[si].?.pos += lens[bi];
        }
        if (n_logits == 0) return &.{};
        return (try self.verify_logits_buf.?.asSliceConst(f32))[0 .. n_logits * cfg.vocab_size];
    }

    /// True continuous batched MoE decode (`B in 1..MAX_BATCH_SLOTS`):
    /// Packs `B` independent streams (with heterogeneous context lengths `pos[s]`) into `M = B` rows,
    /// reading ALL dense weights, HC, shared expert, deduplicated routed experts, and `lm_head` ONCE
    /// across all `B` streams while running per-slot GDN/QSA/PLE states concurrently in ONE encoder!
    /// Returns `[B * vocab_size]` FP32 logits.
    pub fn decodeBatchStep(
        self: *Qwen4MetalSession,
        slot_indices: []const usize,
        tokens: []const u32,
    ) ![]const f32 {
        try self.runDecodeBatchInternal(slot_indices, tokens, false);
        const total = slot_indices.len * self.weights.config.vocab_size;
        return (try self.verify_logits_buf.?.asSliceConst(f32))[0..total];
    }

    /// Fast greedy continuous batched MoE decode (`B in 1..MAX_BATCH_SLOTS`):
    /// Fuses GPU argmax across all `B` rows so CPU reads only `B * 4 <= 32` bytes!
    pub fn decodeBatchStepGreedy(
        self: *Qwen4MetalSession,
        slot_indices: []const usize,
        tokens: []const u32,
    ) ![]const u32 {
        try self.runDecodeBatchInternal(slot_indices, tokens, true);
        return (try self.argmax_buf.asSliceConst(u32))[0..slot_indices.len];
    }

    fn runDecodeBatchInternal(
        self: *Qwen4MetalSession,
        slot_indices: []const usize,
        tokens: []const u32,
        greedy: bool,
    ) !void {
        const b_len = slot_indices.len;
        if (b_len == 0) return error.EmptyPrompt;
        if (b_len > MAX_BATCH_SLOTS or b_len > self.max_batch or tokens.len != b_len) {
            return error.InvalidConfig;
        }
        try self.waitInFlightPrefill();

        var slot_pos: [MAX_BATCH_SLOTS]usize = undefined;
        for (slot_indices, 0..) |si, bi| {
            if (si >= MAX_BATCH_SLOTS) return error.InvalidConfig;
            for (slot_indices[0..bi]) |prev_si| {
                if (prev_si == si) return error.InvalidConfig;
            }
            const sl = &(self.batch_slots[si] orelse return error.InvalidConfig);
            if (!sl.active) return error.InvalidConfig;
            if (sl.pos + 1 > self.scfg.max_seq) return error.ContextLengthExceeded;
            try self.ensureSlotQsaCapacity(si, sl.pos + 1);
            slot_pos[bi] = sl.pos;
        }

        const cfg = &self.weights.config;
        const lm = &(self.weights.lm_head orelse return error.InvalidConfig);
        try self.ensureBatchLogitsBuffer(b_len);

        const d = cfg.hidden_size;
        const hc = cfg.hc_count;
        const tok_buf = self.curTokBuf();
        const tok_dst = try tok_buf.asSliceMut(u32);
        @memcpy(tok_dst[0..b_len], tokens);

        var any_batch_mflash_spill = false;
        for (slot_indices) |si| {
            if (slotMFlashMightSpill(&self.batch_slots[si].?, 1)) {
                any_batch_mflash_spill = true;
                break;
            }
        }
        const split_layer: usize = if (!any_batch_mflash_spill and cfg.num_hidden_layers > 6) 6 else 0;
        const overlap_ple_cb1: bool = !any_batch_mflash_spill and cfg.has_ple and cfg.ple_layer_idx > 0;
        if (cfg.has_ple and !overlap_ple_cb1) {
            const hist_len = cfg.ngram_size - 1;
            const emb_all = (try self.curPleEmb().?.asSliceMut(f32))[0 .. b_len * cfg.ple_embed_dim];
            for (slot_indices, 0..) |si, bi| {
                const sl = &self.batch_slots[si].?;
                const emb_row = emb_all[bi * cfg.ple_embed_dim ..][0..cfg.ple_embed_dim];
                self.weights.lookupEngramBatch(tokens[bi .. bi + 1], sl.ple_prev[0..hist_len], emb_row);
            }
        }

        const cb1_end: usize = if (overlap_ple_cb1) cfg.ple_layer_idx else split_layer;
        const cb2_end: usize = if (overlap_ple_cb1 and split_layer > cfg.ple_layer_idx) split_layer else cb1_end;

        var cmd1: ?metal.CommandBuffer = null;
        defer if (cmd1) |*c| c.deinit();
        if (cb1_end > 0) {
            var c1 = try self.device.beginCommandBuffer();
            errdefer c1.deinit();
            var enc = try c1.beginComputeEncoderConcurrent();
            errdefer enc.end();
            try self.encodeEmbedTileAuto(&enc, BufferSlice.whole(tok_buf), BufferSlice.whole(&self.hyper_buf), b_len, d, hc, false, false);
            enc.memoryBarrier();
            for (0..cb1_end) |li| {
                if (cfg.has_ple and li == cfg.ple_layer_idx) {
                    try self.encodePleLayerBatch(&enc, slot_indices);
                }
                try self.encodeDecoderLayerBatch(&enc, null, &self.weights.layers[li], li, slot_indices, slot_pos[0..b_len]);
            }
            enc.end();
            try c1.commit();
            cmd1 = c1;
        }

        if (overlap_ple_cb1) {
            const hist_len = cfg.ngram_size - 1;
            const emb_all = (try self.curPleEmb().?.asSliceMut(f32))[0 .. b_len * cfg.ple_embed_dim];
            for (slot_indices, 0..) |si, bi| {
                const sl = &self.batch_slots[si].?;
                const emb_row = emb_all[bi * cfg.ple_embed_dim ..][0..cfg.ple_embed_dim];
                self.weights.lookupEngramBatch(tokens[bi .. bi + 1], sl.ple_prev[0..hist_len], emb_row);
            }
        }

        var cmd2: ?metal.CommandBuffer = null;
        defer if (cmd2) |*c| c.deinit();
        if (cb2_end > cb1_end) {
            var c2 = try self.device.beginCommandBuffer();
            errdefer c2.deinit();
            var enc = try c2.beginComputeEncoderConcurrent();
            errdefer enc.end();
            for (cb1_end..cb2_end) |li| {
                if (cfg.has_ple and li == cfg.ple_layer_idx) {
                    try self.encodePleLayerBatch(&enc, slot_indices);
                }
                try self.encodeDecoderLayerBatch(&enc, null, &self.weights.layers[li], li, slot_indices, slot_pos[0..b_len]);
            }
            enc.end();
            try c2.commit();
            cmd2 = c2;
        }

        var active_cmd: ActiveCmdEnc = undefined;
        try active_cmd.initInPlace(self.device);
        defer active_cmd.deinit();

        if (cb1_end == 0) {
            try self.encodeEmbedTileAuto(&active_cmd.enc, BufferSlice.whole(tok_buf), BufferSlice.whole(&self.hyper_buf), b_len, d, hc, false, false);
            active_cmd.enc.memoryBarrier();
        }

        for (cb2_end..cfg.num_hidden_layers) |li| {
            if (cfg.has_ple and li == cfg.ple_layer_idx) {
                try self.encodePleLayerBatch(&active_cmd.enc, slot_indices);
            }
            try self.encodeDecoderLayerBatch(&active_cmd.enc, &active_cmd, &self.weights.layers[li], li, slot_indices, slot_pos[0..b_len]);
        }

        try self.encodeHcForward(&active_cmd.enc, &self.weights.hc_mixer, b_len, false);
        try self.encodeHint8Linear(&active_cmd.enc, lm, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.verify_logits_buf.?), b_len);
        if (greedy) {
            active_cmd.enc.memoryBarrier();
            try self.qwen4_kernels.encodeArgmaxSplitVF32(
                &active_cmd.enc,
                BufferSlice.whole(&self.verify_logits_buf.?),
                BufferSlice.whole(&self.argmax_part_vals),
                BufferSlice.whole(&self.argmax_part_ids),
                BufferSlice.whole(&self.argmax_buf),
                cfg.vocab_size,
                b_len,
            );
        }
        active_cmd.endEncoder();

        _ = try active_cmd.cmd.commitAndWait(null, if (greedy) "qwen4_decode_batch_greedy" else "qwen4_decode_batch");
        for (slot_indices) |si| {
            self.batch_slots[si].?.pos += 1;
        }
    }

    fn ensureSharedBuf(device: *Device, slot: *?Buffer, min_bytes: usize) MetalError!*Buffer {
        const want = @max(min_bytes, @as(usize, 64));
        if (slot.*) |*buf| {
            if (buf.logical_bytes >= want) return buf;
            buf.deinit();
            slot.* = null;
        }
        slot.* = try device.allocShared(want);
        return &slot.*.?;
    }

    /// Multimodal prefill with 3D interleaved M-RoPE (`mrope_section = [11, 11, 10]`)
    /// and GPU visual embedding injection tiled across `hc_count = 4` streams.
    pub fn prefillMultimodal(
        self: *Qwen4MetalSession,
        prompt_tokens: []const u32,
        images: []const qwen38.gdn_cpu.MultimodalImageSpan,
    ) ![]const f32 {
        return self.prefillMultimodalWithDFlash2(prompt_tokens, images, null);
    }

    /// Multimodal prefill that optionally streams the final `<= ring_cap` hidden-state taps
    /// into a `DFlash2MetalSession` chunk-by-chunk.
    pub fn prefillMultimodalWithDFlash2(
        self: *Qwen4MetalSession,
        prompt_tokens: []const u32,
        images: []const qwen38.gdn_cpu.MultimodalImageSpan,
        df_opt: ?*qwen38.dflash2.DFlash2MetalSession,
    ) ![]const f32 {
        if (prompt_tokens.len == 0) return error.EmptyPrompt;
        if (self.pos != 0) return error.InvalidConfig;
        const cfg = &self.weights.config;

        var expanded = try qwen38.gdn_cpu.expandMultimodalTokens(self.allocator, prompt_tokens, cfg.image_token_id, images);
        defer expanded.deinit();
        try qwen38.gdn_cpu.validateMultimodalPrompt(&expanded, images, cfg.hidden_size, cfg.vocab_size);
        try self.ensureQsaCapacity(expanded.tokens.len);

        var total_img_tokens: usize = 0;
        for (expanded.image_spans) |sp| total_img_tokens += sp.num_tokens;

        const pos_buf = try ensureSharedBuf(self.device, &self.mm_pos_thw_buf, expanded.pos_thw.len * @sizeOf(u32));
        const slots_buf = try ensureSharedBuf(self.device, &self.mm_img_slots_buf, expanded.tokens.len * @sizeOf(i32));
        const embeds_buf = try ensureSharedBuf(self.device, &self.mm_img_embeds_buf, @max(total_img_tokens, @as(usize, 1)) * cfg.hidden_size * @sizeOf(f32));

        const pos_dst = (try pos_buf.asSliceMut(u32))[0..expanded.pos_thw.len];
        for (expanded.pos_thw, 0..) |p, i| pos_dst[i] = @intCast(p);

        const slots_dst = (try slots_buf.asSliceMut(i32))[0..expanded.tokens.len];
        @memset(slots_dst, -1);
        const embeds_dst = try embeds_buf.asSliceMut(f32);
        var packed_idx: usize = 0;
        for (expanded.image_spans) |sp| {
            const img = images[sp.image_index];
            const elems = sp.num_tokens * cfg.hidden_size;
            @memcpy(embeds_dst[packed_idx * cfg.hidden_size ..][0..elems], img.embeddings[0..elems]);
            for (0..sp.num_tokens) |k| {
                slots_dst[sp.start_token + k] = @intCast(packed_idx + k);
            }
            packed_idx += sp.num_tokens;
        }

        const df_win_start: usize = if (df_opt) |df|
            (if (expanded.tokens.len > df.ring_cap) expanded.tokens.len - df.ring_cap else 0)
        else
            0;
        var off: usize = 0;
        var ple_preloaded = false;
        errdefer self.waitInFlightPrefill() catch {};
        while (off < expanded.tokens.len) {
            const chunk_len = @min(self.scfg.max_prefill_chunk, expanded.tokens.len - off);
            const next_off = off + chunk_len;
            const is_last = (next_off == expanded.tokens.len);
            const next_tokens: ?[]const u32 = if (!is_last)
                expanded.tokens[next_off .. next_off + @min(self.scfg.max_prefill_chunk, expanded.tokens.len - next_off)]
            else
                null;
            const use_mtp_sync = self.mtp_enabled and self.weights.mtp != null;
            const mtp_off = if (off == 0) off + 1 else off;
            const mm_spec = MultimodalChunkSpec{
                .img_slots = BufferSlice.at(slots_buf, @as(u64, off) * @sizeOf(i32)),
                .img_embeds = BufferSlice.whole(embeds_buf),
                .pos_thw = BufferSlice.at(pos_buf, @as(u64, off) * 3 * @sizeOf(u32)),
                .mtp_img_slots = if (mtp_off < expanded.tokens.len) BufferSlice.at(slots_buf, @as(u64, mtp_off) * @sizeOf(i32)) else null,
                .mtp_pos_thw = if (mtp_off < expanded.tokens.len) BufferSlice.at(pos_buf, @as(u64, mtp_off) * 3 * @sizeOf(u32)) else null,
            };
            const async_mm = !is_last and !use_mtp_sync and !self.mflashMightSpill(self.pos + chunk_len) and (df_opt == null or next_off <= df_win_start);
            try self.runChunkInternal(expanded.tokens[off..next_off], is_last, false, null, use_mtp_sync, mm_spec, ple_preloaded, next_tokens, .none, async_mm);
            if (df_opt) |df| {
                if (next_off <= df_win_start) {
                    df.advanceContextLen(chunk_len);
                } else if (off < df_win_start) {
                    const skip_in_chunk = df_win_start - off;
                    df.advanceContextLen(skip_in_chunk);
                    const keep_tail = chunk_len - skip_in_chunk;
                    const tap_tail = self.tappedHiddenTailRange(keep_tail) orelse return error.InvalidConfig;
                    try df.ingestTargetContextGpu(tap_tail, keep_tail, false);
                } else {
                    const tap_range = self.tappedHiddenRange(chunk_len) orelse return error.InvalidConfig;
                    try df.ingestTargetContextGpu(tap_range, chunk_len, false);
                }
            }
            ple_preloaded = (next_tokens != null);
            off = next_off;
        }

        self.mrope_pos_offset = expanded.mropePositionDelta();
        return (try self.logits_buf.asSliceConst(f32))[0..cfg.vocab_size];
    }

    pub fn decodeStep(self: *Qwen4MetalSession, token_id: u32) ![]const f32 {
        if (self.pos + 1 > self.scfg.max_seq) return error.ContextLengthExceeded;
        const tok = [_]u32{token_id};
        try self.runChunkInternal(&tok, true, false, null, false, null, false, null, .none, false);
        return (try self.logits_buf.asSliceConst(f32))[0..self.weights.config.vocab_size];
    }

    /// Fast greedy decode step: fuses 64-TG Split-V GPU argmax at the end of the decode CommandBuffer
    /// so the CPU reads 4 bytes instead of scanning a 1 MB logit vector!
    pub fn decodeStepGreedy(self: *Qwen4MetalSession, token_id: u32) !u32 {
        if (self.pos + 1 > self.scfg.max_seq) return error.ContextLengthExceeded;
        try self.waitInFlightPrefill();
        const cfg = &self.weights.config;
        const lm = &(self.weights.lm_head orelse return error.InvalidConfig);
        try self.ensureQsaCapacity(self.pos + 1);
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;
        const hc_dim = cfg.hcDim();

        const tok_buf = self.curTokBuf();
        const tok_dst = try tok_buf.asSliceMut(u32);
        tok_dst[0] = token_id;

        const might_spill = self.mflashMightSpill(self.pos + 1);
        const main_rope_pos = qwen38.gdn_cpu.effectiveRopePos(self.pos, self.mrope_pos_offset);
        const split_layer: usize = if (!might_spill and cfg.num_hidden_layers > 6) 6 else 0;
        const overlap_ple_cb1: bool = !might_spill and cfg.has_ple and cfg.ple_layer_idx > 0;
        if (cfg.has_ple and !overlap_ple_cb1) {
            const hist_len = cfg.ngram_size - 1;
            const emb_dst = (try self.curPleEmb().?.asSliceMut(f32))[0..cfg.ple_embed_dim];
            self.weights.lookupEngramBatch(&.{token_id}, self.ple_prev[0..hist_len], emb_dst);
        }

        const can_fuse_gdn_hd128 = (cfg.linear_key_head_dim == 128 and cfg.linear_value_head_dim == 128 and cfg.linear_conv_kernel_dim == 4);
        const can_fuse_pending_gdn_replay = (self.pending_commit_replay != null) and can_fuse_gdn_hd128 and ((cfg.gdnValueDim() % HINT8_BLOCK_SIZE) == 0);
        const fused_replay_acc: usize = if (can_fuse_pending_gdn_replay) self.pending_commit_replay.?.accepted_count else 0;
        const fused_replay_slot: u1 = if (can_fuse_pending_gdn_replay) self.pending_commit_replay.?.cap_slot else 0;

        const cb1_end: usize = if (overlap_ple_cb1) cfg.ple_layer_idx else split_layer;
        const cb2_end: usize = if (overlap_ple_cb1 and split_layer > cfg.ple_layer_idx) split_layer else cb1_end;

        // Multi-CB CPU-GPU overlap:
        // - CB1 commits deferred replay + embed + Layers 0..cb1_end-1 immediately so GPU starts running.
        // - When `ple_layer_idx > 0`, CPU runs 20 GB mmap `lookupEngramBatch` while GPU executes CB1!
        // - CB2 (if `cb2_end > cb1_end`) commits PLE + Layers ple_layer_idx..split_layer-1 so GPU keeps
        //   running while CPU encodes Layers split_layer..N-1 + hc_mixer + LM head + GPU Split-V argmax!
        var cmd1: ?metal.CommandBuffer = null;
        defer if (cmd1) |*c| c.deinit();
        if (cb1_end > 0) {
            var c1 = try self.device.beginCommandBuffer();
            errdefer c1.deinit();
            try self.encodePendingReplayBlit(&c1);
            var enc = try c1.beginComputeEncoderConcurrent();
            errdefer enc.end();
            try self.encodePendingReplayCompute(&enc, can_fuse_pending_gdn_replay);
            try self.encodeEmbedTileAuto(&enc, BufferSlice.whole(tok_buf), BufferSlice.whole(&self.hyper_buf), 1, d, hc, false, false);
            enc.memoryBarrier();
            self.finishPendingReplayStateSwap();
            for (0..cb1_end) |li| {
                if (cfg.has_ple and li == cfg.ple_layer_idx) {
                    try self.encodePleLayer(&enc, 1, .none, null, false);
                }
                const mf_ref: ?MFlashLayerRef = if (self.mflash_kv) |*mf|
                    (if (self.qsa_layer_index[li]) |qi| .{ .store = mf, .layer_idx = qi, .cmd_ctx = null } else null)
                else
                    null;
                try self.encodeDecoderLayer(
                    &enc,
                    &self.weights.layers[li],
                    &self.layer_states[li],
                    li,
                    mf_ref,
                    1,
                    self.pos,
                    main_rope_pos,
                    .{},
                    null,
                    .none,
                    false,
                    fused_replay_acc,
                    fused_replay_slot,
                );
            }
            enc.end();
            try c1.commit();
            cmd1 = c1;
        }

        if (overlap_ple_cb1) {
            const hist_len = cfg.ngram_size - 1;
            const emb_dst = (try self.curPleEmb().?.asSliceMut(f32))[0..cfg.ple_embed_dim];
            self.weights.lookupEngramBatch(&.{token_id}, self.ple_prev[0..hist_len], emb_dst);
        }

        var cmd2: ?metal.CommandBuffer = null;
        defer if (cmd2) |*c| c.deinit();
        if (cb2_end > cb1_end) {
            var c2 = try self.device.beginCommandBuffer();
            errdefer c2.deinit();
            var enc = try c2.beginComputeEncoderConcurrent();
            errdefer enc.end();
            for (cb1_end..cb2_end) |li| {
                if (cfg.has_ple and li == cfg.ple_layer_idx) {
                    try self.encodePleLayer(&enc, 1, .none, null, false);
                }
                const mf_ref: ?MFlashLayerRef = if (self.mflash_kv) |*mf|
                    (if (self.qsa_layer_index[li]) |qi| .{ .store = mf, .layer_idx = qi, .cmd_ctx = null } else null)
                else
                    null;
                try self.encodeDecoderLayer(
                    &enc,
                    &self.weights.layers[li],
                    &self.layer_states[li],
                    li,
                    mf_ref,
                    1,
                    self.pos,
                    main_rope_pos,
                    .{},
                    null,
                    .none,
                    false,
                    fused_replay_acc,
                    fused_replay_slot,
                );
            }
            enc.end();
            try c2.commit();
            cmd2 = c2;
        }

        var active_cmd: ActiveCmdEnc = undefined;
        try active_cmd.initInPlace(self.device);
        defer active_cmd.deinit();
        if (cb1_end == 0 and self.pending_commit_replay != null) {
            active_cmd.endEncoder();
            try self.encodePendingReplayBlit(&active_cmd.cmd);
            try active_cmd.reopenEncoder();
        }

        if (cb1_end == 0) {
            try self.encodePendingReplayCompute(&active_cmd.enc, can_fuse_pending_gdn_replay);
            try self.encodeEmbedTileAuto(&active_cmd.enc, BufferSlice.whole(tok_buf), BufferSlice.whole(&self.hyper_buf), 1, d, hc, false, false);
            active_cmd.enc.memoryBarrier();
            self.finishPendingReplayStateSwap();
        }

        for (cb2_end..cfg.num_hidden_layers) |li| {
            if (cfg.has_ple and li == cfg.ple_layer_idx) {
                try self.encodePleLayer(&active_cmd.enc, 1, .none, null, false);
            }
            const mf_ref: ?MFlashLayerRef = if (self.mflash_kv) |*mf|
                (if (self.qsa_layer_index[li]) |qi| .{ .store = mf, .layer_idx = qi, .cmd_ctx = &active_cmd } else null)
            else
                null;
            try self.encodeDecoderLayer(
                &active_cmd.enc,
                &self.weights.layers[li],
                &self.layer_states[li],
                li,
                mf_ref,
                1,
                self.pos,
                main_rope_pos,
                .{},
                null,
                .none,
                false,
                fused_replay_acc,
                fused_replay_slot,
            );
        }

        try self.encodeHcForward(&active_cmd.enc, &self.weights.hc_mixer, 1, false);
        try self.encodeFinalLayerTapIfNeeded(&active_cmd.enc, 1);
        try self.encodeHint8Linear(&active_cmd.enc, lm, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.logits_buf), 1);
        active_cmd.enc.memoryBarrier();
        try self.qwen4_kernels.encodeArgmaxSplitVF32(
            &active_cmd.enc,
            BufferSlice.whole(&self.logits_buf),
            BufferSlice.whole(&self.argmax_part_vals),
            BufferSlice.whole(&self.argmax_part_ids),
            BufferSlice.whole(&self.argmax_buf),
            cfg.vocab_size,
            1,
        );
        active_cmd.endEncoder();

        if (self.mtp_enabled) {
            if (self.last_pre_mixer_hyper) |*lmh| {
                var blit = try active_cmd.cmd.beginBlitEncoder();
                errdefer blit.end();
                try blit.copy(&self.hyper_buf, 0, lmh, 0, @as(u64, hc_dim) * @sizeOf(f32));
                blit.end();
            }
        }

        _ = try active_cmd.cmd.commitAndWait(null, "qwen4_decode_greedy");
        self.last_hyper_override_row0 = false;
        self.tap_last_rows = if (self.num_tap_layers > 0) 1 else 0;
        self.pos += 1;
        return (try self.argmax_buf.asSliceConst(u32))[0];
    }

    fn ensureSpeculativeBuffers(self: *Qwen4MetalSession) !void {
        const cfg = &self.weights.config;
        const m_cap = @max(@as(usize, 1), self.scfg.max_verify_tokens);
        if (self.verify_snap == null) {
            self.verify_snap = try VerifySnapshot.init(self.allocator, self.device, cfg, m_cap);
        }
        if (self.verify_logits_buf == null) {
            self.verify_logits_buf = try self.device.allocShared(m_cap * cfg.vocab_size * @sizeOf(f32));
        }
        if (self.weights.mtp != null and self.verify_pre_mixer_hyper == null) {
            self.verify_pre_mixer_hyper = try self.device.allocPrivate(m_cap * cfg.hcDim() * @sizeOf(f32));
        }
    }

    /// Marks the session state for zero-sync ping-pong speculative verify (`M = 1..16`).
    pub fn snapshotState(self: *Qwen4MetalSession) !void {
        try self.ensureSpeculativeBuffers();
        const snap = &self.verify_snap.?;
        snap.saved_pos = self.pos;
        snap.saved_ple_prev = self.ple_prev;
        snap.last_verify_m = 0;
        snap.valid = true;
        snap.ping_pong_m2 = false;
        snap.ping_pong_multi = false;
    }

    fn ensureVerifyTopKBuffers(self: *Qwen4MetalSession) !void {
        if (self.verify_topk_bufs == null) {
            const m_cap = @max(MAX_VERIFY_TOKENS, self.scfg.max_verify_tokens);
            self.verify_topk_bufs = try VerifyTopKBuffers.init(self.device, m_cap);
        }
    }

    fn prepareVerifyPingPong(self: *Qwen4MetalSession, tokens: []const u32) !*VerifySnapshot {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (tokens.len > self.scfg.max_verify_tokens or tokens.len > MAX_VERIFY_TOKENS) return error.ContextLengthExceeded;
        if (self.pos + tokens.len > self.scfg.max_seq) return error.ContextLengthExceeded;
        try self.ensureSpeculativeBuffers();
        const snap = &self.verify_snap.?;
        if (!snap.valid or snap.saved_pos != self.pos) {
            try self.snapshotState();
        }
        @memcpy(snap.verify_tokens[0..tokens.len], tokens);
        // Zero-blit Ping-Pong fast paths:
        // - M == 2: step t=0 writes `cur` (acc=1) and t=1 writes `alt` (acc=2), O(1) restore for both!
        // - M in {1, 3..16}: 1-pass register-resident multi-token kernel reads `cur` (S_base) ONCE and writes
        //   `alt` (S_cur) ONCE, caching tiny `(sk, delta, decay)`. Full accept swaps in O(1); partial accept
        //   fuses in-register SSM replay directly into the NEXT step's GDN kernel (zero extra DRAM pass!).
        if (tokens.len == 2) {
            snap.ping_pong_m2 = true;
            snap.ping_pong_multi = false;
        } else {
            snap.ping_pong_m2 = false;
            snap.ping_pong_multi = true;
        }
        return snap;
    }

    pub fn verifyDraftTokens(self: *Qwen4MetalSession, tokens: []const u32) ![]const f32 {
        const snap = try self.prepareVerifyPingPong(tokens);
        try self.runChunkInternal(tokens, true, true, snap, false, null, false, null, .none, false);
        snap.last_verify_m = tokens.len;
        const total = tokens.len * self.weights.config.vocab_size;
        return (try self.verify_logits_buf.?.asSliceConst(f32))[0..total];
    }

    /// Fast greedy multi-token verification (`M = 1..16`): fuses 64-TG Split-V GPU argmax at the end of CB
    /// so CPU reads `M * 4 <= 64` bytes instead of scanning up to 16 MB of FP32 logits!
    pub fn verifyDraftTokensGreedy(self: *Qwen4MetalSession, tokens: []const u32) ![]const u32 {
        const snap = try self.prepareVerifyPingPong(tokens);
        try self.runChunkInternal(tokens, true, true, snap, false, null, false, null, .argmax, false);
        snap.last_verify_m = tokens.len;
        return (try self.argmax_buf.asSliceConst(u32))[0..tokens.len];
    }

    /// Fast GPU-assisted stochastic multi-token verification (`M = 1..16`, `top_k in 1..64`):
    /// optionally applies exact HF/OpenAI penalties in-place on GPU, then runs spill-free
    /// Split-V GPU Top-K so CPU reads `< 8 KB` instead of scanning up to 16 MB!
    pub fn verifyDraftTokensTopK(
        self: *Qwen4MetalSession,
        tokens: []const u32,
        top_k: usize,
        penalty_opt: ?VerifyPenaltySpec,
    ) !VerifyTopKResult {
        if (top_k == 0 or top_k > metal_kernels.TOPK_SPLITV_MAX_K) return error.InvalidConfig;
        const snap = try self.prepareVerifyPingPong(tokens);
        try self.ensureVerifyTopKBuffers();
        const tb = &self.verify_topk_bufs.?;

        var post_op: PostVerifyOp = .{ .topk = .{
            .top_k = top_k,
            .apply_penalties = false,
            .num_base_pen = 0,
            .num_draft_pen = 0,
            .rep_penalty = 1.0,
            .pres_penalty = 0.0,
            .freq_penalty = 0.0,
        } };
        if (penalty_opt) |pen| {
            if (pen.base_entries.len > MAX_GPU_PENALTY_BASE or pen.draft_entries.len > MAX_GPU_PENALTY_DRAFT) {
                return error.InvalidConfig;
            }
            if (pen.base_entries.len > 0) {
                const dst = try tb.pen_base.asSliceMut(metal_kernels.PenEntry);
                @memcpy(dst[0..pen.base_entries.len], pen.base_entries);
            }
            if (pen.draft_entries.len > 0) {
                const dst = try tb.pen_draft.asSliceMut(metal_kernels.DraftPenEntry);
                @memcpy(dst[0..pen.draft_entries.len], pen.draft_entries);
            }
            post_op.topk.apply_penalties = (pen.base_entries.len > 0 or pen.draft_entries.len > 0);
            post_op.topk.num_base_pen = pen.base_entries.len;
            post_op.topk.num_draft_pen = pen.draft_entries.len;
            post_op.topk.rep_penalty = pen.rep_penalty;
            post_op.topk.pres_penalty = pen.pres_penalty;
            post_op.topk.freq_penalty = pen.freq_penalty;
        }

        try self.runChunkInternal(tokens, true, true, snap, false, null, false, null, post_op, false);
        snap.last_verify_m = tokens.len;
        const m = tokens.len;
        const total = m * self.weights.config.vocab_size;
        return .{
            .ids = (try tb.out_ids.asSliceConst(u32))[0 .. m * top_k],
            .vals = (try tb.out_vals.asSliceConst(f32))[0 .. m * top_k],
            .flags = (try tb.out_flags.asSliceConst(u32))[0..m],
            .logits = (try self.verify_logits_buf.?.asSliceConst(f32))[0..total],
            .top_k = top_k,
        };
    }

    /// GPU Split-V Top-K + full-vocab `sum_exp(inv_temp * (z - max_z))` verification (`M = 1..16`).
    /// Enables exact Top-P / Min-P sampling & speculative rejection without CPU full-vocab scan
    /// whenever the Top-K mass covers `top_p` (or `min_p` threshold sits inside Top-K)!
    pub fn verifyDraftTokensTopKWithSumExp(
        self: *Qwen4MetalSession,
        tokens: []const u32,
        top_k: usize,
        temperature: f32,
        penalty_opt: ?VerifyPenaltySpec,
    ) !VerifyTopKStatsResult {
        if (top_k == 0 or top_k > metal_kernels.TOPK_SPLITV_MAX_K) return error.InvalidConfig;
        if (!std.math.isFinite(temperature) or temperature <= 0.0) return error.InvalidConfig;
        const snap = try self.prepareVerifyPingPong(tokens);
        try self.ensureVerifyTopKBuffers();
        const tb = &self.verify_topk_bufs.?;

        var post_op: PostVerifyOp = .{ .topk_stats = .{
            .top_k = top_k,
            .inv_temp = 1.0 / temperature,
            .apply_penalties = false,
            .num_base_pen = 0,
            .num_draft_pen = 0,
            .rep_penalty = 1.0,
            .pres_penalty = 0.0,
            .freq_penalty = 0.0,
        } };
        if (penalty_opt) |pen| {
            if (pen.base_entries.len > MAX_GPU_PENALTY_BASE or pen.draft_entries.len > MAX_GPU_PENALTY_DRAFT) {
                return error.InvalidConfig;
            }
            if (pen.base_entries.len > 0) {
                const dst = try tb.pen_base.asSliceMut(metal_kernels.PenEntry);
                @memcpy(dst[0..pen.base_entries.len], pen.base_entries);
            }
            if (pen.draft_entries.len > 0) {
                const dst = try tb.pen_draft.asSliceMut(metal_kernels.DraftPenEntry);
                @memcpy(dst[0..pen.draft_entries.len], pen.draft_entries);
            }
            post_op.topk_stats.apply_penalties = (pen.base_entries.len > 0 or pen.draft_entries.len > 0);
            post_op.topk_stats.num_base_pen = pen.base_entries.len;
            post_op.topk_stats.num_draft_pen = pen.draft_entries.len;
            post_op.topk_stats.rep_penalty = pen.rep_penalty;
            post_op.topk_stats.pres_penalty = pen.pres_penalty;
            post_op.topk_stats.freq_penalty = pen.freq_penalty;
        }

        try self.runChunkInternal(tokens, true, true, snap, false, null, false, null, post_op, false);
        snap.last_verify_m = tokens.len;
        const m = tokens.len;
        const total = m * self.weights.config.vocab_size;
        return .{
            .ids = (try tb.out_ids.asSliceConst(u32))[0 .. m * top_k],
            .vals = (try tb.out_vals.asSliceConst(f32))[0 .. m * top_k],
            .flags = (try tb.out_flags.asSliceConst(u32))[0..m],
            .sum_exp = (try tb.out_sum_exp.asSliceConst(f32))[0..m],
            .logits = (try self.verify_logits_buf.?.asSliceConst(f32))[0..total],
            .top_k = top_k,
        };
    }

    /// M=1 non-speculative GPU Split-V Top-K + full-vocab `sum_exp` decode step.
    pub fn decodeStepTopKWithSumExp(
        self: *Qwen4MetalSession,
        token_id: u32,
        top_k: usize,
        temperature: f32,
        penalty_opt: ?VerifyPenaltySpec,
    ) !VerifyTopKStatsResult {
        if (top_k == 0 or top_k > metal_kernels.TOPK_SPLITV_MAX_K) return error.InvalidConfig;
        if (!std.math.isFinite(temperature) or temperature <= 0.0) return error.InvalidConfig;
        if (self.pos + 1 > self.scfg.max_seq) return error.ContextLengthExceeded;
        try self.ensureBatchLogitsBuffer(1);
        try self.ensureVerifyTopKBuffers();
        const tb = &self.verify_topk_bufs.?;

        var post_op: PostVerifyOp = .{ .topk_stats = .{
            .top_k = top_k,
            .inv_temp = 1.0 / temperature,
            .apply_penalties = false,
            .num_base_pen = 0,
            .num_draft_pen = 0,
            .rep_penalty = 1.0,
            .pres_penalty = 0.0,
            .freq_penalty = 0.0,
        } };
        if (penalty_opt) |pen| {
            if (pen.base_entries.len > MAX_GPU_PENALTY_BASE or pen.draft_entries.len > MAX_GPU_PENALTY_DRAFT) {
                return error.InvalidConfig;
            }
            if (pen.base_entries.len > 0) {
                const dst = try tb.pen_base.asSliceMut(metal_kernels.PenEntry);
                @memcpy(dst[0..pen.base_entries.len], pen.base_entries);
            }
            if (pen.draft_entries.len > 0) {
                const dst = try tb.pen_draft.asSliceMut(metal_kernels.DraftPenEntry);
                @memcpy(dst[0..pen.draft_entries.len], pen.draft_entries);
            }
            post_op.topk_stats.apply_penalties = (pen.base_entries.len > 0 or pen.draft_entries.len > 0);
            post_op.topk_stats.num_base_pen = pen.base_entries.len;
            post_op.topk_stats.num_draft_pen = pen.draft_entries.len;
            post_op.topk_stats.rep_penalty = pen.rep_penalty;
            post_op.topk_stats.pres_penalty = pen.pres_penalty;
            post_op.topk_stats.freq_penalty = pen.freq_penalty;
        }

        const tok = [_]u32{token_id};
        try self.runChunkInternal(&tok, true, true, null, false, null, false, null, post_op, false);
        const total = self.weights.config.vocab_size;
        return .{
            .ids = (try tb.out_ids.asSliceConst(u32))[0..top_k],
            .vals = (try tb.out_vals.asSliceConst(f32))[0..top_k],
            .flags = (try tb.out_flags.asSliceConst(u32))[0..1],
            .sum_exp = (try tb.out_sum_exp.asSliceConst(f32))[0..1],
            .logits = (try self.verify_logits_buf.?.asSliceConst(f32))[0..total],
            .top_k = top_k,
        };
    }

    pub fn restoreStateTo(self: *Qwen4MetalSession, accepted_count: usize) !void {
        const snap = &(self.verify_snap orelse return error.InvalidConfig);
        if (!snap.valid or accepted_count > snap.last_verify_m) return error.ContextLengthExceeded;

        const cfg = &self.weights.config;

        // O(1) zero-blit, zero-sync Ping-Pong restore for M = 2 verify!
        if (snap.ping_pong_m2 and snap.last_verify_m == 2) {
            const used_fused_conv = (cfg.linear_key_head_dim == 128 and cfg.linear_value_head_dim == 128 and cfg.linear_conv_kernel_dim == 4);
            if (accepted_count == 2) {
                for (self.layer_states) |*st| {
                    switch (st.*) {
                        .linear_attention => |*g| {
                            g.ssm_active ^= 1;
                            g.conv_active = if (used_fused_conv) (g.conv_active + 2) % 3 else (g.conv_active + 1) % 3;
                        },
                        .full_attention => |*q| {
                            q.tail_active ^= 1;
                        },
                    }
                }
                if (cfg.has_ple) self.ple_active ^= 1;
                self.last_hyper_override_row0 = false;
                snap.valid = false;
                snap.ping_pong_m2 = false;
                return;
            }
            if (accepted_count == 1) {
                // `ssm_active` already holds exact post-step-0 GDN & PLE states!
                for (self.layer_states) |*st| {
                    switch (st.*) {
                        .linear_attention => |*g| {
                            if (used_fused_conv) {
                                g.conv_active = (g.conv_active + 1) % 3;
                            }
                        },
                        .full_attention => |*q| {
                            q.tail_active ^= 1;
                        },
                    }
                }
                self.ple_prev = snap.saved_ple_prev;
                if (cfg.has_ple) {
                    const hist_len = cfg.ngram_size - 1;
                    for (0..hist_len - 1) |j| self.ple_prev[j] = self.ple_prev[j + 1];
                    self.ple_prev[hist_len - 1] = snap.verify_tokens[0];
                }
                self.pos = snap.saved_pos + 1;
                if (self.mflash_kv) |*mf| mf.invalidateBlocksFromPos(self.pos);
                self.last_hyper_override_row0 = true;
                snap.valid = false;
                snap.ping_pong_m2 = false;
                return;
            }
            return error.InvalidConfig;
        }

        // Zero-blit Ping-Pong restore for M in {1, 3..16} verify:
        // - Full accept (`accepted_count == M`): O(1) buffer-index swap, ZERO GPU work!
        // - Zero accept (`accepted_count == 0`): `cur` still holds exact base state, O(1), ZERO GPU work!
        // - Partial accept (`0 < acc < M`): defer replay; next step fuses in-register SSM replay directly
        //   into its GDN kernel (skipping 30 standalone `gdn_commit_replay` DRAM passes!).
        if (snap.ping_pong_multi) {
            if (accepted_count == snap.last_verify_m and snap.last_verify_m > 0) {
                for (self.layer_states) |*st| {
                    switch (st.*) {
                        .linear_attention => |*g| {
                            g.ssm_active ^= 1;
                            g.conv_active = (g.conv_active + 1) % 3;
                        },
                        .full_attention => |*q| {
                            q.tail_active ^= 1;
                        },
                    }
                }
                if (cfg.has_ple) self.ple_active ^= 1;
                self.last_hyper_override_row0 = false;
                snap.valid = false;
                snap.ping_pong_multi = false;
                return;
            }

            if (accepted_count == 0) {
                self.ple_prev = snap.saved_ple_prev;
                self.pos = snap.saved_pos;
                if (self.mflash_kv) |*mf| mf.invalidateBlocksFromPos(self.pos);
                self.last_hyper_override_row0 = false;
                snap.valid = false;
                snap.ping_pong_multi = false;
                return;
            }

            // Defer GPU replay to the start of the NEXT step's command buffer (ZERO extra `commitAndWait`!).
            // `flushPendingReplay()` guarantees 100% consistency before checkpoints, MTP, or inspection.
            self.pending_commit_replay = .{
                .accepted_count = accepted_count,
                .cap_slot = snap.cap_active,
            };

            self.ple_prev = snap.saved_ple_prev;
            if (cfg.has_ple) {
                const hist_len = cfg.ngram_size - 1;
                for (0..accepted_count) |i| {
                    for (0..hist_len - 1) |j| self.ple_prev[j] = self.ple_prev[j + 1];
                    self.ple_prev[hist_len - 1] = snap.verify_tokens[i];
                }
            }
            self.pos = snap.saved_pos + accepted_count;
            if (self.mflash_kv) |*mf| mf.invalidateBlocksFromPos(self.pos);
            self.last_hyper_override_row0 = false;
            snap.valid = false;
            snap.ping_pong_multi = false;
            return;
        }

        return error.InvalidConfig;
    }

    fn encodePendingReplayBlit(self: *Qwen4MetalSession, cmd: *metal.CommandBuffer) MetalError!void {
        const pend = self.pending_commit_replay orelse return;
        const lmh = &(self.last_pre_mixer_hyper orelse return);
        const vh = &(self.verify_pre_mixer_hyper orelse return);
        const hc_dim = self.weights.config.hcDim();
        const row_bytes: u64 = @as(u64, hc_dim) * @sizeOf(f32);
        var blit = try cmd.beginBlitEncoder();
        errdefer blit.end();
        try blit.copy(vh, @as(u64, pend.accepted_count - 1) * row_bytes, lmh, 0, row_bytes);
        blit.end();
    }

    fn encodePendingReplayCompute(self: *Qwen4MetalSession, enc: *ComputeEncoder, skip_gdn_ssm: bool) MetalError!void {
        const pend = self.pending_commit_replay orelse return;
        const snap = &(self.verify_snap orelse return);
        const cfg = &self.weights.config;
        const hc_dim = cfg.hcDim();
        const acc = pend.accepted_count;
        const slot = pend.cap_slot;

        if (cfg.has_ple) {
            if (self.curPleConv()) |p_base| {
                if (self.altPleConv()) |p_alt| {
                    try self.qwen4_kernels.encodePleConvCommitReplay(
                        enc,
                        BufferSlice.whole(&snap.capture_ple_conv_in.?),
                        BufferSlice.whole(p_base),
                        BufferSlice.whole(p_alt),
                        acc,
                        hc_dim,
                        cfg.ple_conv_kernel_size,
                        cfg.ngram_size,
                    );
                }
            }
        }

        for (self.layer_states, 0..) |*st, li| {
            if (snap.layer_to_gdn[li]) |gi| {
                const g = &st.linear_attention;
                try self.qwen4_kernels.encodeGdnConvCommitReplay(
                    enc,
                    BufferSlice.whole(&snap.capture_qkv_in[gi]),
                    BufferSlice.whole(g.curConv()),
                    BufferSlice.whole(g.nextConv1()),
                    acc,
                    cfg.gdnConvDim(),
                    cfg.linear_conv_kernel_dim,
                );
                if (!skip_gdn_ssm) {
                    // 128-TG dv-split in-place SSM commit replay (`curSsm -> curSsm`)
                    try self.qwen4_kernels.encodeGdnCommitReplay(
                        enc,
                        BufferSlice.whole(g.curSsm()),
                        BufferSlice.whole(g.curSsm()),
                        BufferSlice.whole(&snap.capture_sk[slot][gi]),
                        BufferSlice.whole(&snap.capture_delta[slot][gi]),
                        BufferSlice.whole(&snap.capture_decay[slot][gi]),
                        acc,
                        cfg.linear_num_key_heads,
                        cfg.linear_num_value_heads,
                        cfg.linear_key_head_dim,
                        cfg.linear_value_head_dim,
                    );
                }
            } else if (snap.layer_to_qsa[li]) |qi| {
                const r = cfg.indexer_compress_ratio;
                const old_tail_len = snap.saved_pos % r;
                const target_tail_len = (snap.saved_pos + acc) % r;
                if (target_tail_len > 0) {
                    const qs = &st.full_attention;
                    if (old_tail_len + acc < r) {
                        if (old_tail_len > 0) {
                            try self.qwen4_kernels.encodeCopyF16Rows(
                                enc,
                                BufferSlice.whole(qs.curTail()),
                                BufferSlice.whole(qs.altTail()),
                                0,
                                0,
                                old_tail_len,
                                cfg.indexer_head_dim,
                            );
                        }
                        try self.qwen4_kernels.encodeCopyF16Rows(
                            enc,
                            BufferSlice.whole(&snap.capture_idx_raw_k[qi]),
                            BufferSlice.whole(qs.altTail()),
                            0,
                            old_tail_len,
                            acc,
                            cfg.indexer_head_dim,
                        );
                    } else {
                        try self.qwen4_kernels.encodeCopyF16Rows(
                            enc,
                            BufferSlice.whole(&snap.capture_idx_raw_k[qi]),
                            BufferSlice.whole(qs.altTail()),
                            acc - target_tail_len,
                            0,
                            target_tail_len,
                            cfg.indexer_head_dim,
                        );
                    }
                }
            }
        }
    }

    fn finishPendingReplayStateSwap(self: *Qwen4MetalSession) void {
        if (self.pending_commit_replay == null) return;
        for (self.layer_states) |*st| {
            switch (st.*) {
                .linear_attention => |*g| {
                    // `curSsm()` was updated in-place (or will be fused in-register); only advance `conv_active`!
                    g.conv_active = (g.conv_active + 1) % 3;
                },
                .full_attention => |*q| {
                    q.tail_active ^= 1;
                },
            }
        }
        if (self.weights.config.has_ple) self.ple_active ^= 1;
        self.pending_commit_replay = null;
    }

    /// Flushes any deferred partial-accept GDN/PLE commit replay synchronously.
    /// Automatically invoked before prefix-cache checkpoints and MTP steps; normal forward/verify
    /// steps fuse the replay directly into their own CommandBuffer (zero extra sync!).
    pub fn flushPendingReplay(self: *Qwen4MetalSession) !void {
        try self.waitInFlightPrefill();
        if (self.pending_commit_replay == null) return;
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        try self.encodePendingReplayBlit(&cmd);
        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();
            try self.encodePendingReplayCompute(&enc, false);
            enc.end();
        }
        _ = try cmd.commitAndWait(null, "qwen4_gdn_commit_replay");
        self.finishPendingReplayStateSwap();
    }

    pub fn savePrefixCheckpoint(self: *Qwen4MetalSession, slot: usize) !void {
        try self.waitInFlightPrefill();
        if (slot >= MAX_PREFIX_CHECKPOINTS) return error.InvalidConfig;
        try self.flushPendingReplay();
        const cfg = &self.weights.config;
        const num_gdn = cfg.numLinearAttnLayers();
        const num_qsa = cfg.numFullAttnLayers();
        if (self.prefix_ckpts[slot] == null) {
            self.prefix_ckpts[slot] = try PrefixCheckpoint.init(self.allocator, self.device, cfg, num_gdn, num_qsa, self.weights.mtp != null);
        }
        const ck = &self.prefix_ckpts[slot].?;
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var blit = try cmd.beginBlitEncoder();
            errdefer blit.end();
            var gi: usize = 0;
            var qi: usize = 0;
            for (self.layer_states) |*st| {
                switch (st.*) {
                    .linear_attention => |*g| {
                        const cur_c = g.curConv();
                        const cur_s = g.curSsm();
                        try blit.copy(cur_c, 0, &ck.saved_conv[gi], 0, cur_c.logical_bytes);
                        try blit.copy(cur_s, 0, &ck.saved_ssm[gi], 0, cur_s.logical_bytes);
                        gi += 1;
                    },
                    .full_attention => |*q| {
                        const cur_t = q.curTailConst();
                        try blit.copy(cur_t, 0, &ck.saved_idx_raw_k_tail[qi], 0, cur_t.logical_bytes);
                        qi += 1;
                    },
                }
            }
            if (ck.saved_mtp_idx_raw_k_tail) |*dst_t| {
                if (self.mtp_qsa_state) |*mq| {
                    const cur_t = mq.curTailConst();
                    try blit.copy(cur_t, 0, dst_t, 0, cur_t.logical_bytes);
                }
            }
            if (self.curPleConv()) |ps| {
                if (ck.saved_ple_conv) |*dst| {
                    try blit.copy(ps, 0, dst, 0, ps.logical_bytes);
                }
            }
            if (ck.saved_last_hyper) |*slh| {
                if (self.last_pre_mixer_hyper != null) {
                    try blit.copy(self.activeLastHyper(), 0, slh, 0, slh.logical_bytes);
                }
            }
            blit.end();
        }
        _ = try cmd.commitAndWait(null, "qwen4_save_prefix");
        ck.saved_ple_prev = self.ple_prev;
        ck.saved_pos = self.pos;
        ck.saved_mtp_pos = self.mtp_pos;
        ck.saved_mrope_pos_offset = self.mrope_pos_offset;
        ck.valid = true;
    }

    pub fn restorePrefixCheckpoint(self: *Qwen4MetalSession, slot: usize) !void {
        try self.waitInFlightPrefill();
        if (slot >= MAX_PREFIX_CHECKPOINTS) return error.InvalidConfig;
        const ck = &(self.prefix_ckpts[slot] orelse return error.InvalidConfig);
        if (!ck.valid) return error.InvalidConfig;
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var blit = try cmd.beginBlitEncoder();
            errdefer blit.end();
            var gi: usize = 0;
            var qi: usize = 0;
            for (self.layer_states) |*st| {
                switch (st.*) {
                    .linear_attention => |*g| {
                        const cur_c = g.curConv();
                        const cur_s = g.curSsm();
                        try blit.copy(&ck.saved_conv[gi], 0, cur_c, 0, cur_c.logical_bytes);
                        try blit.copy(&ck.saved_ssm[gi], 0, cur_s, 0, cur_s.logical_bytes);
                        gi += 1;
                    },
                    .full_attention => |*q| {
                        const cur_t = q.curTail();
                        try blit.copy(&ck.saved_idx_raw_k_tail[qi], 0, cur_t, 0, cur_t.logical_bytes);
                        qi += 1;
                    },
                }
            }
            if (ck.saved_mtp_idx_raw_k_tail) |*src_t| {
                if (self.mtp_qsa_state) |*mq| {
                    const cur_t = mq.curTail();
                    try blit.copy(src_t, 0, cur_t, 0, cur_t.logical_bytes);
                }
            }
            if (self.curPleConv()) |ps| {
                if (ck.saved_ple_conv) |*src| {
                    try blit.copy(src, 0, ps, 0, ps.logical_bytes);
                }
            }
            if (ck.saved_last_hyper) |*slh| {
                if (self.last_pre_mixer_hyper) |*lmh| {
                    try blit.copy(slh, 0, lmh, 0, lmh.logical_bytes);
                }
            }
            blit.end();
        }
        _ = try cmd.commitAndWait(null, "qwen4_restore_prefix");
        self.ple_prev = ck.saved_ple_prev;
        self.pos = ck.saved_pos;
        self.mtp_pos = ck.saved_mtp_pos;
        if (self.mflash_kv) |*mf| mf.invalidateBlocksFromPos(self.pos);
        if (self.mtp_mflash_kv) |*mf| mf.invalidateBlocksFromPos(self.mtp_pos);
        self.mrope_pos_offset = ck.saved_mrope_pos_offset;
        self.last_hyper_override_row0 = false;
        self.tap_last_rows = 0;
        self.pending_commit_replay = null;
        if (self.verify_snap) |*vs| {
            vs.valid = false;
            vs.ping_pong_m2 = false;
            vs.ping_pong_multi = false;
        }
    }

    // ------------------------------------------------------------------------
    // Optional Qwen4 Native MTP-N Drafting (zero overhead when `weights.mtp == null`)
    // ------------------------------------------------------------------------

    /// Fast 64-TG Split-V GPU-argmax+prob MTP draft step: reads 8 bytes `(token_id, prob)` from GPU.
    pub fn mtpDraftStepGreedy(
        self: *Qwen4MetalSession,
        accepted_drafts: []const u32,
        next_token_id: u32,
        from_chained: bool,
    ) !MtpDraftStepGreedyResult {
        try self.mtpStepCore(accepted_drafts, next_token_id, from_chained, .argmax_prob, 0);
        const tok = (try self.argmax_buf.asSliceConst(u32))[0];
        const prob = (try self.argmax_prob_buf.asSliceConst(f32))[0];
        return .{ .token_id = tok, .prob = prob };
    }

    /// Fast GPU Split-V Top-K MTP draft step for lossless stochastic speculative decoding.
    pub fn mtpDraftStepTopK(
        self: *Qwen4MetalSession,
        accepted_drafts: []const u32,
        next_token_id: u32,
        from_chained: bool,
        top_k: usize,
    ) !MtpDraftStepTopKResult {
        if (top_k == 0 or top_k > metal_kernels.TOPK_SPLITV_MAX_K) return error.InvalidConfig;
        try self.ensureVerifyTopKBuffers();
        try self.mtpStepCore(accepted_drafts, next_token_id, from_chained, .topk, top_k);
        const tb = &self.verify_topk_bufs.?;
        return .{
            .ids = (try tb.out_ids.asSliceConst(u32))[0..top_k],
            .vals = (try tb.out_vals.asSliceConst(f32))[0..top_k],
            .flags = (try tb.out_flags.asSliceConst(u32))[0..1],
            .top_k = top_k,
        };
    }

    /// Iterative confidence-gated multi-step MTP-N greedy drafting (`max_k <= MAX_VERIFY_TOKENS - 1`).
    /// Auto-rolls `self.mtp_pos` back to the post-step-0 cursor before returning so chained unverified
    /// tokens never pollute MTP's QSA KV cache!
    pub fn mtpDraftMultiStepGreedy(
        self: *Qwen4MetalSession,
        accepted_drafts: []const u32,
        first_token_id: u32,
        max_k: usize,
        min_step_prob: f32,
        min_cum_prob: f32,
        out_tokens: []u32,
        out_probs: []f32,
    ) !usize {
        if (max_k == 0 or max_k >= MAX_VERIFY_TOKENS or max_k > out_tokens.len or max_k > out_probs.len) {
            return error.InvalidConfig;
        }
        var count: usize = 0;
        var cum_prob: f32 = 1.0;
        var cur_tok = first_token_id;
        var post_step0_pos: usize = self.mtp_pos;
        for (0..max_k) |k| {
            const res = if (k == 0)
                try self.mtpDraftStepGreedy(accepted_drafts, cur_tok, false)
            else
                try self.mtpDraftStepGreedy(&.{}, cur_tok, true);
            if (k == 0) post_step0_pos = self.mtp_pos;
            cum_prob *= res.prob;
            out_tokens[count] = res.token_id;
            out_probs[count] = res.prob;
            count += 1;
            cur_tok = res.token_id;
            if (res.prob < min_step_prob or cum_prob < min_cum_prob) break;
        }
        self.mtp_pos = post_step0_pos;
        return count;
    }

    const MtpPostMode = enum { logits, argmax_prob, topk };

    fn encodeMtpPrefixAndLayer(
        self: *Qwen4MetalSession,
        enc: *ComputeEncoder,
        cmd_ctx: ?*ActiveCmdEnc,
        hid_in: BufferSlice,
        m_mtp: usize,
        mtp_pos_start: usize,
    ) !void {
        const mtp = &self.weights.mtp.?;
        const qsa_st = &self.mtp_qsa_state.?;
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;

        try self.encodeEmbedTileAuto(enc, BufferSlice.whole(self.curTokBuf()), BufferSlice.whole(&self.mtp_emb_buf.?), m_mtp, d, 1, false, true);
        enc.memoryBarrier();
        try self.qwen4_kernels.encodeGroupRmsNormBf16(
            enc,
            BufferSlice.whole(&self.mtp_emb_buf.?),
            BufferSlice.whole(&mtp.pre_fc_norm_embedding),
            BufferSlice.whole(&self.mtp_norm_emb.?),
            m_mtp,
            1,
            d,
            cfg.rms_norm_eps,
        );
        try self.qwen4_kernels.encodeGroupRmsNormBf16(
            enc,
            hid_in,
            BufferSlice.whole(&mtp.pre_fc_norm_hidden),
            BufferSlice.whole(&self.hc_normed),
            m_mtp,
            hc,
            d,
            cfg.rms_norm_eps,
        );
        enc.memoryBarrier();

        try self.encodeHint8Linear(enc, &mtp.fc_embedding, BufferSlice.whole(&self.mtp_norm_emb.?), BufferSlice.whole(&self.mtp_fc_emb.?), m_mtp);
        enc.memoryBarrier();
        if (!self.useW8A8Nax(m_mtp * hc) and m_mtp * hc <= Int8KernelLib.hint8_small_m_max) {
            try self.encodeHint8LinearSmallM(enc, &mtp.fc_hidden, BufferSlice.whole(&self.hc_normed), BufferSlice.whole(&self.mtp_fc_hid.?), m_mtp * hc);
        } else {
            try self.encodeHint8Linear(enc, &mtp.fc_hidden, BufferSlice.whole(&self.hc_normed), BufferSlice.whole(&self.mtp_fc_hid.?), m_mtp * hc);
        }
        enc.memoryBarrier();

        try self.qwen4_kernels.encodeMtpCombine(
            enc,
            BufferSlice.whole(&self.mtp_fc_hid.?),
            BufferSlice.whole(&self.mtp_fc_emb.?),
            BufferSlice.whole(&self.hyper_buf),
            m_mtp,
            d,
            hc,
        );
        enc.memoryBarrier();

        const mtp_rope_pos = qwen38.gdn_cpu.effectiveRopePos(mtp_pos_start, self.mrope_pos_offset);
        var st_union = LayerState{ .full_attention = qsa_st.* };
        const mtp_mf_ref: ?MFlashLayerRef = if (self.mtp_mflash_kv) |*mf|
            .{ .store = mf, .layer_idx = 0, .cmd_ctx = cmd_ctx }
        else
            null;
        try self.encodeDecoderLayer(enc, &mtp.layer, &st_union, null, mtp_mf_ref, m_mtp, mtp_pos_start, mtp_rope_pos, .{}, null, .none, false, 0, 0);
        qsa_st.* = st_union.full_attention;
    }

    fn mtpStepCore(
        self: *Qwen4MetalSession,
        accepted_drafts: []const u32,
        next_token_id: u32,
        from_chained: bool,
        post_mode: MtpPostMode,
        top_k: usize,
    ) !void {
        const mtp = &(self.weights.mtp orelse return error.InvalidConfig);
        const lm = &(self.weights.lm_head orelse return error.InvalidConfig);
        const cfg = &self.weights.config;
        try self.flushPendingReplay();
        const m_mtp = accepted_drafts.len + 1;
        if (m_mtp > self.max_batch) return error.ContextLengthExceeded;
        try self.ensureQsaCapacity(self.mtp_pos + m_mtp);
        if (self.mtp_qsa_state == null or self.last_pre_mixer_hyper == null) return error.InvalidConfig;

        const row_bytes: u64 = @as(u64, cfg.hcDim()) * @sizeOf(f32);
        const tok_dst = try self.curTokBuf().asSliceMut(u32);
        if (accepted_drafts.len > 0) {
            @memcpy(tok_dst[0..accepted_drafts.len], accepted_drafts);
        }
        tok_dst[accepted_drafts.len] = next_token_id;

        var cmd_buf = try self.device.beginCommandBuffer();
        var cmd_buf_owned = true;
        defer if (cmd_buf_owned) cmd_buf.deinit();

        const hid_in_buf: *const Buffer = if (from_chained)
            &self.mtp_prev_hyper.?
        else if (accepted_drafts.len == 0)
            self.activeLastHyper()
        else blk: {
            const vh = &(self.verify_pre_mixer_hyper orelse return error.InvalidConfig);
            var blit = try cmd_buf.beginBlitEncoder();
            errdefer blit.end();
            try blit.copy(vh, 0, &self.mtp_in_hyper.?, 0, @as(u64, accepted_drafts.len) * row_bytes);
            try blit.copy(self.activeLastHyper(), 0, &self.mtp_in_hyper.?, @as(u64, accepted_drafts.len) * row_bytes, row_bytes);
            blit.end();
            break :blk &self.mtp_in_hyper.?;
        };

        var active_cmd: ActiveCmdEnc = undefined;
        try active_cmd.initWithCmdInPlace(self.device, cmd_buf, &cmd_buf_owned);
        defer active_cmd.deinit();

        try self.encodeMtpPrefixAndLayer(&active_cmd.enc, &active_cmd, BufferSlice.whole(hid_in_buf), m_mtp, self.mtp_pos);

        const last_hyper = BufferSlice.at(&self.hyper_buf, @as(u64, m_mtp - 1) * row_bytes);
        try self.encodeHcForwardAt(&active_cmd.enc, &mtp.hc_mixer, last_hyper, 1, false);
        try self.encodeHint8Linear(&active_cmd.enc, lm, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.logits_buf), 1);

        switch (post_mode) {
            .logits => {},
            .argmax_prob => {
                active_cmd.enc.memoryBarrier();
                try self.qwen4_kernels.encodeArgmaxProbSplitVF32(
                    &active_cmd.enc,
                    BufferSlice.whole(&self.logits_buf),
                    BufferSlice.whole(&self.argmax_part_vals),
                    BufferSlice.whole(&self.argmax_part_ids),
                    BufferSlice.whole(&self.argmax_part_sums),
                    BufferSlice.whole(&self.argmax_buf),
                    BufferSlice.whole(&self.argmax_prob_buf),
                    cfg.vocab_size,
                    1,
                );
            },
            .topk => {
                const tb = &self.verify_topk_bufs.?;
                active_cmd.enc.memoryBarrier();
                try self.qwen4_kernels.encodeTopkSplitVF32(
                    &active_cmd.enc,
                    BufferSlice.whole(&self.logits_buf),
                    BufferSlice.whole(&tb.part_ids),
                    BufferSlice.whole(&tb.part_vals),
                    BufferSlice.whole(&tb.part_flags),
                    BufferSlice.whole(&tb.out_ids),
                    BufferSlice.whole(&tb.out_vals),
                    BufferSlice.whole(&tb.out_flags),
                    1,
                    cfg.vocab_size,
                    top_k,
                );
            },
        }

        active_cmd.endEncoder();

        {
            var blit = try active_cmd.cmd.beginBlitEncoder();
            errdefer blit.end();
            try blit.copy(&self.hyper_buf, @as(u64, m_mtp - 1) * row_bytes, &self.mtp_prev_hyper.?, 0, row_bytes);
            blit.end();
        }

        _ = try active_cmd.cmd.commitAndWait(null, "qwen4_mtp_step");
        self.mtp_pos += m_mtp;
    }

    /// Batched MTP KV ingest in ONE CommandBuffer (zero `hc_mixer` / `lm_head`):
    /// ingests `tokens.len` tokens whose hidden states come from `verify_pre_mixer_hyper[verify_row_start..]`
    /// (with the final row optionally sourced from `activeLastHyper()` when `use_last_hyper_tail == true`).
    pub fn mtpIngestBatch(
        self: *Qwen4MetalSession,
        verify_row_start: usize,
        tokens: []const u32,
        use_last_hyper_tail: bool,
    ) !void {
        if (tokens.len == 0) return;
        if (self.weights.mtp == null or self.mtp_qsa_state == null or self.last_pre_mixer_hyper == null) return;
        const cfg = &self.weights.config;
        try self.flushPendingReplay();
        const m_mtp = tokens.len;
        if (m_mtp > self.max_batch) return error.ContextLengthExceeded;
        if (self.mtp_pos + m_mtp > self.scfg.max_seq) return error.ContextLengthExceeded;
        try self.ensureQsaCapacity(self.mtp_pos + m_mtp);

        const row_bytes: u64 = @as(u64, cfg.hcDim()) * @sizeOf(f32);
        const tok_dst = try self.curTokBuf().asSliceMut(u32);
        @memcpy(tok_dst[0..m_mtp], tokens);

        var cmd_buf = try self.device.beginCommandBuffer();
        var cmd_buf_owned = true;
        defer if (cmd_buf_owned) cmd_buf.deinit();

        const hid_in: BufferSlice = if (use_last_hyper_tail and m_mtp == 1)
            BufferSlice.whole(self.activeLastHyper())
        else if (!use_last_hyper_tail) blk: {
            const vh = &(self.verify_pre_mixer_hyper orelse return error.InvalidConfig);
            break :blk BufferSlice.at(vh, @as(u64, verify_row_start) * row_bytes);
        } else blk: {
            const vh = &(self.verify_pre_mixer_hyper orelse return error.InvalidConfig);
            const prefix_rows = m_mtp - 1;
            var blit = try cmd_buf.beginBlitEncoder();
            errdefer blit.end();
            try blit.copy(vh, @as(u64, verify_row_start) * row_bytes, &self.mtp_in_hyper.?, 0, @as(u64, prefix_rows) * row_bytes);
            try blit.copy(self.activeLastHyper(), 0, &self.mtp_in_hyper.?, @as(u64, prefix_rows) * row_bytes, row_bytes);
            blit.end();
            break :blk BufferSlice.whole(&self.mtp_in_hyper.?);
        };

        var active_cmd: ActiveCmdEnc = undefined;
        try active_cmd.initWithCmdInPlace(self.device, cmd_buf, &cmd_buf_owned);
        defer active_cmd.deinit();

        try self.encodeMtpPrefixAndLayer(&active_cmd.enc, &active_cmd, hid_in, m_mtp, self.mtp_pos);
        active_cmd.endEncoder();

        {
            var blit = try active_cmd.cmd.beginBlitEncoder();
            errdefer blit.end();
            try blit.copy(&self.hyper_buf, @as(u64, m_mtp - 1) * row_bytes, &self.mtp_prev_hyper.?, 0, row_bytes);
            blit.end();
        }

        _ = try active_cmd.cmd.commitAndWait(null, "qwen4_mtp_ingest_batch");
        self.mtp_pos += m_mtp;
    }

    fn runChunkInternal(
        self: *Qwen4MetalSession,
        tokens: []const u32,
        compute_logits: bool,
        all_logits: bool,
        verify_snap: ?*VerifySnapshot,
        sync_mtp: bool,
        mm_opt: ?MultimodalChunkSpec,
        ple_preloaded: bool,
        next_ple_tokens: ?[]const u32,
        post_op: PostVerifyOp,
        async_submit: bool,
    ) !void {
        const cfg = &self.weights.config;
        const seq_len = tokens.len;
        try self.ensureQsaCapacity(self.pos + seq_len);
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;
        const hc_dim = cfg.hcDim();
        const row_bytes: u64 = @as(u64, hc_dim) * @sizeOf(f32);
        const row_bytes_f16: u64 = @as(u64, hc_dim) * @sizeOf(f16);
        const verify_mode: VerifyMode = if (verify_snap) |vs|
            (if (vs.ping_pong_m2 and seq_len == 2)
                .ping_pong_m2
            else if (vs.ping_pong_multi and seq_len <= MAX_VERIFY_TOKENS)
                .ping_pong_multi
            else
                .none)
        else
            .none;

        const use_f16_hyper = (seq_len >= 64) and
            self.useW8A8Nax(seq_len) and
            (cfg.hidden_size % 64 == 0) and
            (cfg.hc_lowrank == HINT8_BLOCK_SIZE) and
            self.qwen4_kernels.hasF16HyperKernels() and
            (verify_mode == .none) and
            !all_logits;

        const do_mtp_sync = sync_mtp and self.mtp_enabled and self.weights.mtp != null and
            self.mtp_qsa_state != null and self.last_pre_mixer_hyper != null and
            (self.pos > 0 or seq_len >= 2);
        const save_mtp_hyper = self.mtp_enabled and self.weights.mtp != null and self.last_pre_mixer_hyper != null;

        const might_spill = self.mflashMightSpill(self.pos + seq_len) or
            (do_mtp_sync and self.mtp_mflash_kv != null and (self.mtp_pos + seq_len > self.mtp_mflash_kv.?.hot_tokens or self.mtp_mflash_kv.?.hasAnyEviction()));
        if (might_spill) {
            try self.waitInFlightPrefill();
        }
        const allow_async = async_submit and !might_spill;

        const split_layer: usize = if (!might_spill and cfg.num_hidden_layers > 6 and seq_len <= MAX_VERIFY_TOKENS and !do_mtp_sync and next_ple_tokens == null and !allow_async)
            6
        else
            0;
        const overlap_ple_cb1: bool = !might_spill and cfg.has_ple and !ple_preloaded and
            cfg.ple_layer_idx > 0 and seq_len <= MAX_VERIFY_TOKENS and !do_mtp_sync and next_ple_tokens == null and !allow_async;
        if (overlap_ple_cb1) {
            try self.waitInFlightPrefill();
        }

        const tok_buf = self.curTokBuf();
        const tok_dst = try tok_buf.asSliceMut(u32);
        @memcpy(tok_dst[0..seq_len], tokens);

        if (cfg.has_ple and !ple_preloaded and !overlap_ple_cb1) {
            const hist_len = cfg.ngram_size - 1;
            const emb_dst = (try self.curPleEmb().?.asSliceMut(f32))[0 .. seq_len * cfg.ple_embed_dim];
            self.weights.lookupEngramBatch(tokens, self.ple_prev[0..hist_len], emb_dst);
        }

        const main_mrope: MropeSpec = if (mm_opt) |mm| .{
            .pos_thw = mm.pos_thw,
            .interleaved = cfg.mrope_interleaved,
            .section = cfg.mrope_section,
        } else .{};
        const main_rope_pos: usize = if (mm_opt != null)
            self.pos
        else
            qwen38.gdn_cpu.effectiveRopePos(self.pos, self.mrope_pos_offset);

        // Fused in-register pending GDN SSM replay: skips 30 standalone `gdn_commit_replay` DRAM passes!
        const can_fuse_gdn_hd128 = (cfg.linear_key_head_dim == 128 and cfg.linear_value_head_dim == 128 and cfg.linear_conv_kernel_dim == 4);
        const can_fuse_pending_gdn_replay = (self.pending_commit_replay != null) and can_fuse_gdn_hd128 and
            ((verify_mode == .ping_pong_multi) or
                (verify_mode == .none and seq_len == 1 and !use_f16_hyper and ((cfg.gdnValueDim() % HINT8_BLOCK_SIZE) == 0)));
        const fused_replay_acc: usize = if (can_fuse_pending_gdn_replay) self.pending_commit_replay.?.accepted_count else 0;
        const fused_replay_slot: u1 = if (can_fuse_pending_gdn_replay) self.pending_commit_replay.?.cap_slot else 0;
        if (verify_mode == .ping_pong_multi and can_fuse_pending_gdn_replay) {
            // Flip capture write slot so new captures never clobber `rep_*` being read from `fused_replay_slot`!
            verify_snap.?.cap_active = 1 - fused_replay_slot;
        }

        // Multi-CB CPU-GPU overlap for small-M decode & verify:
        // - CB1 commits deferred replay + embed + Layers 0..cb1_end-1 immediately so GPU begins running.
        // - When `overlap_ple_cb1` (`ple_layer_idx > 0`), CPU runs 20 GB mmap `lookupEngramBatch` while GPU
        //   executes CB1 (`embed + Layer 0`), completely hiding PLE lookup latency!
        // - CB2 (if `cb2_end > cb1_end`) commits PLE + Layers ple_layer_idx..split_layer-1 so GPU keeps
        //   running while CPU encodes Layers split_layer..N-1 + hc_mixer + lm_head + GPU argmax/top-K!
        const cb1_end: usize = if (overlap_ple_cb1) cfg.ple_layer_idx else split_layer;
        const cb2_end: usize = if (overlap_ple_cb1 and split_layer > cfg.ple_layer_idx) split_layer else cb1_end;

        var cmd1: ?metal.CommandBuffer = null;
        defer if (cmd1) |*c| c.deinit();
        if (cb1_end > 0) {
            var c1 = try self.device.beginCommandBuffer();
            errdefer c1.deinit();
            try self.encodePendingReplayBlit(&c1);
            var enc = try c1.beginComputeEncoderConcurrent();
            errdefer enc.end();
            try self.encodePendingReplayCompute(&enc, can_fuse_pending_gdn_replay);
            if (mm_opt) |mm| {
                try self.encodeEmbedTileMultimodalAuto(&enc, BufferSlice.whole(tok_buf), mm.img_slots, mm.img_embeds, BufferSlice.whole(&self.hyper_buf), seq_len, d, hc, false, false);
            } else {
                try self.encodeEmbedTileAuto(&enc, BufferSlice.whole(tok_buf), BufferSlice.whole(&self.hyper_buf), seq_len, d, hc, false, false);
            }
            enc.memoryBarrier();
            self.finishPendingReplayStateSwap();
            for (0..cb1_end) |li| {
                if (cfg.has_ple and li == cfg.ple_layer_idx) {
                    try self.encodePleLayer(&enc, seq_len, verify_mode, verify_snap, false);
                }
                const mf_ref: ?MFlashLayerRef = if (self.mflash_kv) |*mf|
                    (if (self.qsa_layer_index[li]) |qi| .{ .store = mf, .layer_idx = qi, .cmd_ctx = null } else null)
                else
                    null;
                try self.encodeDecoderLayer(
                    &enc,
                    &self.weights.layers[li],
                    &self.layer_states[li],
                    li,
                    mf_ref,
                    seq_len,
                    self.pos,
                    main_rope_pos,
                    main_mrope,
                    verify_snap,
                    verify_mode,
                    false,
                    fused_replay_acc,
                    fused_replay_slot,
                );
            }
            enc.end();
            try c1.commit();
            cmd1 = c1;
        }

        if (overlap_ple_cb1) {
            const hist_len = cfg.ngram_size - 1;
            const emb_dst = (try self.curPleEmb().?.asSliceMut(f32))[0 .. seq_len * cfg.ple_embed_dim];
            self.weights.lookupEngramBatch(tokens, self.ple_prev[0..hist_len], emb_dst);
        }

        var cmd2: ?metal.CommandBuffer = null;
        defer if (cmd2) |*c| c.deinit();
        if (cb2_end > cb1_end) {
            var c2 = try self.device.beginCommandBuffer();
            errdefer c2.deinit();
            var enc = try c2.beginComputeEncoderConcurrent();
            errdefer enc.end();
            for (cb1_end..cb2_end) |li| {
                if (cfg.has_ple and li == cfg.ple_layer_idx) {
                    try self.encodePleLayer(&enc, seq_len, verify_mode, verify_snap, false);
                }
                const mf_ref: ?MFlashLayerRef = if (self.mflash_kv) |*mf|
                    (if (self.qsa_layer_index[li]) |qi| .{ .store = mf, .layer_idx = qi, .cmd_ctx = null } else null)
                else
                    null;
                try self.encodeDecoderLayer(
                    &enc,
                    &self.weights.layers[li],
                    &self.layer_states[li],
                    li,
                    mf_ref,
                    seq_len,
                    self.pos,
                    main_rope_pos,
                    main_mrope,
                    verify_snap,
                    verify_mode,
                    false,
                    fused_replay_acc,
                    fused_replay_slot,
                );
            }
            enc.end();
            try c2.commit();
            cmd2 = c2;
        }

        var cmd_init = try self.device.beginCommandBuffer();
        var cmd_init_owned = true;
        defer if (cmd_init_owned) cmd_init.deinit();

        if (cb1_end == 0) {
            try self.encodePendingReplayBlit(&cmd_init);
        }
        if (do_mtp_sync and self.pos > 0) {
            var blit = try cmd_init.beginBlitEncoder();
            errdefer blit.end();
            try blit.copy(self.activeLastHyper(), 0, &self.mtp_prev_hyper.?, 0, row_bytes);
            blit.end();
        }

        var active_cmd: ActiveCmdEnc = undefined;
        try active_cmd.initWithCmdInPlace(self.device, cmd_init, &cmd_init_owned);
        defer active_cmd.deinit();

        if (cb1_end == 0) {
            try self.encodePendingReplayCompute(&active_cmd.enc, can_fuse_pending_gdn_replay);

            // 1. Embedding lookup (text or multimodal visual injection) tiled across `hc_count` streams
            if (mm_opt) |mm| {
                try self.encodeEmbedTileMultimodalAuto(&active_cmd.enc, BufferSlice.whole(tok_buf), mm.img_slots, mm.img_embeds, BufferSlice.whole(&self.hyper_buf), seq_len, d, hc, use_f16_hyper, false);
            } else {
                try self.encodeEmbedTileAuto(&active_cmd.enc, BufferSlice.whole(tok_buf), BufferSlice.whole(&self.hyper_buf), seq_len, d, hc, use_f16_hyper, false);
            }
            active_cmd.enc.memoryBarrier();
            self.finishPendingReplayStateSwap();
        }

        // 2. Decoder layers (with PLE injection before `ple_layer_idx`)
        for (cb2_end..cfg.num_hidden_layers) |li| {
            if (cfg.has_ple and li == cfg.ple_layer_idx) {
                try self.encodePleLayer(&active_cmd.enc, seq_len, verify_mode, verify_snap, use_f16_hyper);
            }
            const mf_ref: ?MFlashLayerRef = if (self.mflash_kv) |*mf|
                (if (self.qsa_layer_index[li]) |qi| .{ .store = mf, .layer_idx = qi, .cmd_ctx = &active_cmd } else null)
            else
                null;
            try self.encodeDecoderLayer(
                &active_cmd.enc,
                &self.weights.layers[li],
                &self.layer_states[li],
                li,
                mf_ref,
                seq_len,
                self.pos,
                main_rope_pos,
                main_mrope,
                verify_snap,
                verify_mode,
                use_f16_hyper,
                fused_replay_acc,
                fused_replay_slot,
            );
        }

        // 3. Final hyper-connection mixer + optional final-layer tap + LM head + optional GPU argmax/top-K
        const needs_final_tap = self.needsFinalLayerTap();
        if (use_f16_hyper and ((compute_logits and !all_logits and !needs_final_tap) or save_mtp_hyper or do_mtp_sync)) {
            const last_f16 = BufferSlice.at(&self.hyper_buf, @as(u64, seq_len - 1) * row_bytes_f16);
            const last_dst = if (save_mtp_hyper)
                BufferSlice.whole(&self.last_pre_mixer_hyper.?)
            else
                BufferSlice.whole(&self.final_hyper_f32);
            try self.qwen4_kernels.encodeF16ToF32(&active_cmd.enc, last_f16, last_dst, hc_dim);
            if (do_mtp_sync) {
                if (self.pos == 0) {
                    try self.qwen4_kernels.encodeF16ToF32(
                        &active_cmd.enc,
                        BufferSlice.whole(&self.hyper_buf),
                        BufferSlice.whole(&self.mtp_in_hyper.?),
                        (seq_len - 1) * hc_dim,
                    );
                } else if (seq_len > 1) {
                    try self.qwen4_kernels.encodeF16ToF32(
                        &active_cmd.enc,
                        BufferSlice.whole(&self.hyper_buf),
                        BufferSlice.at(&self.mtp_in_hyper.?, row_bytes),
                        (seq_len - 1) * hc_dim,
                    );
                }
            }
            active_cmd.enc.memoryBarrier();
        }

        if (compute_logits) {
            const lm = &(self.weights.lm_head orelse return error.InvalidConfig);
            if (all_logits) {
                try self.encodeHcForward(&active_cmd.enc, &self.weights.hc_mixer, seq_len, false);
                if (needs_final_tap) try self.encodeFinalLayerTapIfNeeded(&active_cmd.enc, seq_len);
                try self.encodeHint8Linear(&active_cmd.enc, lm, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.verify_logits_buf.?), seq_len);
                switch (post_op) {
                    .none => {},
                    .argmax => {
                        active_cmd.enc.memoryBarrier();
                        try self.qwen4_kernels.encodeArgmaxSplitVF32(
                            &active_cmd.enc,
                            BufferSlice.whole(&self.verify_logits_buf.?),
                            BufferSlice.whole(&self.argmax_part_vals),
                            BufferSlice.whole(&self.argmax_part_ids),
                            BufferSlice.whole(&self.argmax_buf),
                            cfg.vocab_size,
                            seq_len,
                        );
                    },
                    .topk => |tk| {
                        const tb = &self.verify_topk_bufs.?;
                        active_cmd.enc.memoryBarrier();
                        if (tk.apply_penalties) {
                            try self.qwen4_kernels.encodeApplyPenaltiesVerifyF32(
                                &active_cmd.enc,
                                BufferSlice.whole(&self.verify_logits_buf.?),
                                BufferSlice.whole(&tb.pen_base),
                                BufferSlice.whole(&tb.pen_draft),
                                seq_len,
                                cfg.vocab_size,
                                tk.num_base_pen,
                                tk.num_draft_pen,
                                tk.rep_penalty,
                                tk.pres_penalty,
                                tk.freq_penalty,
                            );
                            active_cmd.enc.memoryBarrier();
                        }
                        try self.qwen4_kernels.encodeTopkSplitVF32(
                            &active_cmd.enc,
                            BufferSlice.whole(&self.verify_logits_buf.?),
                            BufferSlice.whole(&tb.part_ids),
                            BufferSlice.whole(&tb.part_vals),
                            BufferSlice.whole(&tb.part_flags),
                            BufferSlice.whole(&tb.out_ids),
                            BufferSlice.whole(&tb.out_vals),
                            BufferSlice.whole(&tb.out_flags),
                            seq_len,
                            cfg.vocab_size,
                            tk.top_k,
                        );
                    },
                    .topk_stats => |tk| {
                        const tb = &self.verify_topk_bufs.?;
                        active_cmd.enc.memoryBarrier();
                        if (tk.apply_penalties) {
                            try self.qwen4_kernels.encodeApplyPenaltiesVerifyF32(
                                &active_cmd.enc,
                                BufferSlice.whole(&self.verify_logits_buf.?),
                                BufferSlice.whole(&tb.pen_base),
                                BufferSlice.whole(&tb.pen_draft),
                                seq_len,
                                cfg.vocab_size,
                                tk.num_base_pen,
                                tk.num_draft_pen,
                                tk.rep_penalty,
                                tk.pres_penalty,
                                tk.freq_penalty,
                            );
                            active_cmd.enc.memoryBarrier();
                        }
                        try self.qwen4_kernels.encodeTopkSplitVStatsF32(
                            &active_cmd.enc,
                            BufferSlice.whole(&self.verify_logits_buf.?),
                            BufferSlice.whole(&tb.part_ids),
                            BufferSlice.whole(&tb.part_vals),
                            BufferSlice.whole(&tb.part_flags),
                            BufferSlice.whole(&tb.part_max),
                            BufferSlice.whole(&tb.part_sum_exp),
                            BufferSlice.whole(&tb.out_ids),
                            BufferSlice.whole(&tb.out_vals),
                            BufferSlice.whole(&tb.out_flags),
                            BufferSlice.whole(&tb.out_sum_exp),
                            seq_len,
                            cfg.vocab_size,
                            tk.top_k,
                            tk.inv_temp,
                        );
                    },
                }
            } else {
                if (needs_final_tap) {
                    try self.encodeHcForward(&active_cmd.enc, &self.weights.hc_mixer, seq_len, use_f16_hyper);
                    try self.encodeFinalLayerTapIfNeeded(&active_cmd.enc, seq_len);
                    const last_mixed = BufferSlice.at(&self.mixed_buf, @as(u64, seq_len - 1) * @as(u64, d) * @sizeOf(f32));
                    try self.encodeHint8Linear(&active_cmd.enc, lm, last_mixed, BufferSlice.whole(&self.logits_buf), 1);
                } else if (use_f16_hyper) {
                    const last_src = if (save_mtp_hyper)
                        BufferSlice.whole(&self.last_pre_mixer_hyper.?)
                    else
                        BufferSlice.whole(&self.final_hyper_f32);
                    try self.encodeHcForwardAt(&active_cmd.enc, &self.weights.hc_mixer, last_src, 1, false);
                    try self.encodeHint8Linear(&active_cmd.enc, lm, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.logits_buf), 1);
                } else {
                    const last_hyper = BufferSlice.at(&self.hyper_buf, @as(u64, seq_len - 1) * row_bytes);
                    try self.encodeHcForwardAt(&active_cmd.enc, &self.weights.hc_mixer, last_hyper, 1, false);
                    try self.encodeHint8Linear(&active_cmd.enc, lm, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.logits_buf), 1);
                }
            }
        } else if (needs_final_tap) {
            try self.encodeHcForward(&active_cmd.enc, &self.weights.hc_mixer, seq_len, use_f16_hyper);
            try self.encodeFinalLayerTapIfNeeded(&active_cmd.enc, seq_len);
        }

        active_cmd.endEncoder();

        // Save pre-mixer hyper rows ONLY when optional MTP weights are present & enabled!
        if (save_mtp_hyper and !use_f16_hyper) {
            var blit = try active_cmd.cmd.beginBlitEncoder();
            errdefer blit.end();
            try blit.copy(&self.hyper_buf, @as(u64, seq_len - 1) * row_bytes, &self.last_pre_mixer_hyper.?, 0, row_bytes);
            if (all_logits) {
                if (self.verify_pre_mixer_hyper) |*vh| {
                    try blit.copy(&self.hyper_buf, 0, vh, 0, @as(u64, seq_len) * row_bytes);
                }
            }
            blit.end();
        }

        // Optional batched 1-layer MTP prompt context sync
        if (do_mtp_sync) {
            const mtp = &self.weights.mtp.?;
            const qsa_st = &self.mtp_qsa_state.?;
            const m_mtp: usize = if (self.pos == 0) seq_len - 1 else seq_len;
            const tok_slice = if (self.pos == 0)
                BufferSlice.at(tok_buf, @sizeOf(u32))
            else
                BufferSlice.whole(tok_buf);
            if (use_f16_hyper) {
                if (self.pos > 0) {
                    var blit = try active_cmd.cmd.beginBlitEncoder();
                    errdefer blit.end();
                    try blit.copy(&self.mtp_prev_hyper.?, 0, &self.mtp_in_hyper.?, 0, row_bytes);
                    blit.end();
                }
            } else if (self.pos == 0) {
                var blit = try active_cmd.cmd.beginBlitEncoder();
                errdefer blit.end();
                try blit.copy(&self.hyper_buf, 0, &self.mtp_in_hyper.?, 0, @as(u64, m_mtp) * row_bytes);
                blit.end();
            } else {
                var blit = try active_cmd.cmd.beginBlitEncoder();
                errdefer blit.end();
                try blit.copy(&self.mtp_prev_hyper.?, 0, &self.mtp_in_hyper.?, 0, row_bytes);
                if (seq_len > 1) {
                    try blit.copy(&self.hyper_buf, 0, &self.mtp_in_hyper.?, row_bytes, @as(u64, seq_len - 1) * row_bytes);
                }
                blit.end();
            }
            const mtp_pos_start: usize = if (self.pos == 0) 0 else self.pos - 1;
            const mtp_mrope: MropeSpec = if (mm_opt) |mm| .{
                .pos_thw = mm.mtp_pos_thw,
                .interleaved = cfg.mrope_interleaved,
                .section = cfg.mrope_section,
            } else .{};
            const mtp_rope_pos: usize = if (mm_opt != null)
                mtp_pos_start
            else
                qwen38.gdn_cpu.effectiveRopePos(mtp_pos_start, self.mrope_pos_offset);

            try active_cmd.reopenEncoder();

            if (mm_opt) |mm| {
                if (mm.mtp_img_slots) |mslots| {
                    try self.encodeEmbedTileMultimodalAuto(&active_cmd.enc, tok_slice, mslots, mm.img_embeds, BufferSlice.whole(&self.mtp_emb_buf.?), m_mtp, d, 1, false, true);
                } else {
                    try self.encodeEmbedTileAuto(&active_cmd.enc, tok_slice, BufferSlice.whole(&self.mtp_emb_buf.?), m_mtp, d, 1, false, true);
                }
            } else {
                try self.encodeEmbedTileAuto(&active_cmd.enc, tok_slice, BufferSlice.whole(&self.mtp_emb_buf.?), m_mtp, d, 1, false, true);
            }
            active_cmd.enc.memoryBarrier();
            try self.qwen4_kernels.encodeGroupRmsNormBf16(
                &active_cmd.enc,
                BufferSlice.whole(&self.mtp_emb_buf.?),
                BufferSlice.whole(&mtp.pre_fc_norm_embedding),
                BufferSlice.whole(&self.mtp_norm_emb.?),
                m_mtp,
                1,
                d,
                cfg.rms_norm_eps,
            );
            try self.qwen4_kernels.encodeGroupRmsNormBf16(
                &active_cmd.enc,
                BufferSlice.whole(&self.mtp_in_hyper.?),
                BufferSlice.whole(&mtp.pre_fc_norm_hidden),
                BufferSlice.whole(&self.hc_normed),
                m_mtp,
                hc,
                d,
                cfg.rms_norm_eps,
            );
            active_cmd.enc.memoryBarrier();
            try self.encodeHint8Linear(&active_cmd.enc, &mtp.fc_embedding, BufferSlice.whole(&self.mtp_norm_emb.?), BufferSlice.whole(&self.mtp_fc_emb.?), m_mtp);
            active_cmd.enc.memoryBarrier();
            try self.encodeHint8Linear(&active_cmd.enc, &mtp.fc_hidden, BufferSlice.whole(&self.hc_normed), BufferSlice.whole(&self.mtp_fc_hid.?), m_mtp * hc);
            active_cmd.enc.memoryBarrier();
            try self.qwen4_kernels.encodeMtpCombine(
                &active_cmd.enc,
                BufferSlice.whole(&self.mtp_fc_hid.?),
                BufferSlice.whole(&self.mtp_fc_emb.?),
                BufferSlice.whole(&self.hyper_buf),
                m_mtp,
                d,
                hc,
            );
            active_cmd.enc.memoryBarrier();

            var st_union = LayerState{ .full_attention = qsa_st.* };
            const mtp_mf_ref: ?MFlashLayerRef = if (self.mtp_mflash_kv) |*mf|
                .{ .store = mf, .layer_idx = 0, .cmd_ctx = &active_cmd }
            else
                null;
            try self.encodeDecoderLayer(&active_cmd.enc, &mtp.layer, &st_union, null, mtp_mf_ref, m_mtp, mtp_pos_start, mtp_rope_pos, mtp_mrope, null, .none, false, 0, 0);
            qsa_st.* = st_union.full_attention;
            active_cmd.endEncoder();
            self.mtp_pos = mtp_pos_start + m_mtp;
        }

        // 2-deep async pipelined prefill + double-buffered Engram CPU/GPU overlap:
        // 1. Commit `active_cmd.cmd` immediately so GPU rolls straight from `prev` -> `cmd` with 0 ms bubble.
        // 2. Wait for `prev` (if any) so the alternate `(tok_buf, ple_emb)` slot is guaranteed free.
        // 3. Prefetch next chunk's PLE Engram rows on CPU into `altPleEmb()` while GPU runs `cmd`.
        // 4. For `allow_async`, keep `cmd` in flight and flip double-buffer slots immediately!
        try active_cmd.cmd.commit();
        try self.waitInFlightPrefill();
        if (cfg.has_ple) {
            if (next_ple_tokens) |ntoks| {
                const hist_len = cfg.ngram_size - 1;
                const alt_dst = (try self.altPleEmb().?.asSliceMut(f32))[0 .. ntoks.len * cfg.ple_embed_dim];
                self.weights.lookupEngramBatch(ntoks, self.ple_prev[0..hist_len], alt_dst);
                self.ple_emb_idx ^= 1;
            }
        }
        if (allow_async) {
            self.in_flight_prefill_cmd = active_cmd.cmd;
            active_cmd.cmd_owned = false;
            self.tok_buf_idx ^= 1;
        } else {
            _ = try active_cmd.cmd.wait(null, if (seq_len == 1) "qwen4_decode" else "qwen4_prefill");
        }
        self.last_hyper_override_row0 = false;
        self.tap_last_rows = if (self.num_tap_layers > 0) seq_len else 0;
        self.pos += seq_len;
    }

    fn needsFinalLayerTap(self: *const Qwen4MetalSession) bool {
        if (self.num_tap_layers == 0 or !self.tap_next_layer_hc) return false;
        const last_li = self.weights.config.num_hidden_layers - 1;
        for (0..self.num_tap_layers) |ti| {
            if (self.tap_layers[ti] == last_li) return true;
        }
        return false;
    }

    fn encodeFinalLayerTapIfNeeded(self: *const Qwen4MetalSession, enc: *ComputeEncoder, seq_len: usize) MetalError!void {
        if (self.num_tap_layers == 0 or !self.tap_next_layer_hc) return;
        const tb = &(self.tap_hidden_buf orelse return);
        const last_li = self.weights.config.num_hidden_layers - 1;
        for (0..self.num_tap_layers) |ti| {
            if (self.tap_layers[ti] == last_li) {
                try self.qwen38_kernels.encodeTapHiddenCopy(
                    enc,
                    BufferSlice.whole(&self.mixed_buf),
                    BufferSlice.whole(tb),
                    seq_len,
                    self.weights.config.hidden_size,
                    self.num_tap_layers,
                    ti,
                    0,
                );
            }
        }
    }

    inline fn useW8A8Nax(self: *const Qwen4MetalSession, m: usize) bool {
        const small_m_limit: usize = if (self.weights.config.hidden_size >= 512)
            Int8KernelLib.hint8_small_m_route_max
        else
            Int8KernelLib.hint8_small_m_max;
        return m > small_m_limit and self.int8_kernels.hasW8A8Nax();
    }

    fn encodeHint8Prepare(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        x: BufferSlice,
        m: usize,
        k: usize,
    ) MetalError!void {
        if (self.useW8A8Nax(m)) {
            try self.int8_kernels.encodeFwhtQuantizeI8Pc(
                enc,
                x,
                BufferSlice.whole(&self.x_i8_buf),
                BufferSlice.whole(&self.x_scales_buf),
                m,
                k,
                HINT8_SEED,
            );
        } else {
            try self.int8_kernels.encodeRotateHint8B256(
                enc,
                x,
                BufferSlice.whole(&self.x_rot_buf),
                m,
                k,
                HINT8_SEED,
            );
        }
    }

    fn encodeHint8LinearPrepared(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        w: *const MetalHint8Weight,
        out: BufferSlice,
        m: usize,
    ) MetalError!void {
        if (self.useW8A8Nax(m)) {
            try self.int8_kernels.encodeMatmulI8W8A8Pc(
                enc,
                BufferSlice.whole(&self.x_i8_buf),
                BufferSlice.whole(&self.x_scales_buf),
                w.weightsSlice(),
                w.scalesSlice(),
                null,
                out,
                m,
                w.rows_per_expert,
                w.cols,
            );
        } else {
            try self.int8_kernels.encodeGemvHint8PcPreRotated(
                enc,
                BufferSlice.whole(&self.x_rot_buf),
                w.weightsSlice(),
                w.scalesSlice(),
                null,
                out,
                m,
                w.rows_per_expert,
                w.cols,
            );
        }
    }

    fn encodeHint8Linear(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        w: *const MetalHint8Weight,
        x: BufferSlice,
        out: BufferSlice,
        m: usize,
    ) MetalError!void {
        try self.encodeHint8Prepare(enc, x, m, w.cols);
        enc.memoryBarrier();
        try self.encodeHint8LinearPrepared(enc, w, out, m);
    }

    fn encodeHint8LinearSmallM(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        w: *const MetalHint8Weight,
        x: BufferSlice,
        out: BufferSlice,
        m: usize,
    ) MetalError!void {
        try self.int8_kernels.encodeRotateHint8B256(enc, x, BufferSlice.whole(&self.x_rot_buf), m, w.cols, HINT8_SEED);
        enc.memoryBarrier();
        try self.int8_kernels.encodeGemvHint8PcPreRotated(
            enc,
            BufferSlice.whole(&self.x_rot_buf),
            w.weightsSlice(),
            w.scalesSlice(),
            null,
            out,
            m,
            w.rows_per_expert,
            w.cols,
        );
    }

    fn encodeHint8StackedPrepared(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        bank: *const StackedHint8Bank,
        out0: BufferSlice,
        out1: ?BufferSlice,
        out2: ?BufferSlice,
        out3: ?BufferSlice,
        m: usize,
    ) MetalError!void {
        if (self.useW8A8Nax(m)) {
            try self.int8_kernels.encodeMatmulI8W8A8PcStacked4(
                enc,
                BufferSlice.whole(&self.x_i8_buf),
                BufferSlice.whole(&self.x_scales_buf),
                bank.weightsSlice(),
                bank.scalesSlice(),
                out0,
                out1,
                out2,
                out3,
                m,
                bank.cols,
                bank.num_slices,
                bank.slice_rows,
                bank.scale_elem_offsets,
                false,
            );
        } else {
            try self.int8_kernels.encodeGemvHint8PcPreRotatedStacked(
                enc,
                BufferSlice.whole(&self.x_rot_buf),
                bank.weightsSlice(),
                bank.scalesSlice(),
                out0,
                out1,
                out2,
                out3,
                m,
                bank.cols,
                bank.num_slices,
                bank.slice_rows,
                bank.scale_elem_offsets,
                false,
            );
        }
    }

    fn encodeHcForward(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        hc_w: *const MetalHcWeights,
        seq_len: usize,
        use_f16_hyper: bool,
    ) MetalError!void {
        return self.encodeHcForwardAt(enc, hc_w, BufferSlice.whole(&self.hyper_buf), seq_len, use_f16_hyper);
    }

    fn encodeHcForwardAt(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        hc_w: *const MetalHcWeights,
        hyper_slice: BufferSlice,
        seq_len: usize,
        use_f16_hyper: bool,
    ) MetalError!void {
        const cfg = &self.weights.config;

        if (!use_f16_hyper and seq_len == 1 and cfg.hc_lowrank == HINT8_BLOCK_SIZE) {
            // Fused M=1 HINT8 HC path: 3 dispatches + 3 barriers, 260-TG Split-K hc_down, uint4 hc_up_mix!
            try self.qwen4_kernels.encodeGroupRmsNormRotateH8Bf16(
                enc,
                hyper_slice,
                BufferSlice.whole(&hc_w.hc_norm),
                BufferSlice.whole(&self.hc_normed),
                BufferSlice.whole(&self.x_rot_buf),
                1,
                cfg.hc_count,
                cfg.hidden_size,
                cfg.rms_norm_eps,
            );
            enc.memoryBarrier();

            try self.qwen4_kernels.encodeHcDownActH8Mv(
                enc,
                BufferSlice.whole(&self.x_rot_buf),
                hc_w.down.weightsSlice(),
                hc_w.down.scalesSlice(),
                BufferSlice.whole(&self.hc_low),
                BufferSlice.whole(&self.hc_inject),
                hc_w.logical_down_rows,
                hc_w.down.rows_per_expert,
                cfg.hcDim(),
                cfg.hc_lowrank,
                cfg.hc_count,
                hc_w.use_combine,
            );
            enc.memoryBarrier();

            try self.qwen4_kernels.encodeHcUpMixH8Mv(
                enc,
                BufferSlice.whole(&self.hc_low),
                hc_w.up.weightsSlice(),
                hc_w.up.scalesSlice(),
                BufferSlice.whole(&self.hc_normed),
                BufferSlice.whole(&self.mixed_buf),
                cfg.hidden_size,
                cfg.hc_lowrank,
                cfg.hc_count,
            );
            enc.memoryBarrier();
            return;
        }

        if (!use_f16_hyper and !self.useW8A8Nax(seq_len) and seq_len <= 8 and cfg.hc_lowrank == HINT8_BLOCK_SIZE) {
            // Fused Small-M (M = 2..4) HINT8 HC path for speculative verify (130-TG Split-K, single weight read!)
            try self.qwen4_kernels.encodeGroupRmsNormRotateH8Bf16(
                enc,
                hyper_slice,
                BufferSlice.whole(&hc_w.hc_norm),
                BufferSlice.whole(&self.hc_normed),
                BufferSlice.whole(&self.x_rot_buf),
                seq_len,
                cfg.hc_count,
                cfg.hidden_size,
                cfg.rms_norm_eps,
            );
            enc.memoryBarrier();

            try self.qwen4_kernels.encodeHcDownActH8SmallM(
                enc,
                BufferSlice.whole(&self.x_rot_buf),
                hc_w.down.weightsSlice(),
                hc_w.down.scalesSlice(),
                BufferSlice.whole(&self.hc_low),
                BufferSlice.whole(&self.hc_inject),
                seq_len,
                hc_w.logical_down_rows,
                hc_w.down.rows_per_expert,
                cfg.hcDim(),
                cfg.hc_lowrank,
                cfg.hc_count,
                hc_w.use_combine,
            );
            enc.memoryBarrier();

            try self.qwen4_kernels.encodeHcUpMixH8SmallM(
                enc,
                BufferSlice.whole(&self.hc_low),
                hc_w.up.weightsSlice(),
                hc_w.up.scalesSlice(),
                BufferSlice.whole(&self.hc_normed),
                BufferSlice.whole(&self.mixed_buf),
                seq_len,
                cfg.hidden_size,
                cfg.hc_lowrank,
                cfg.hc_count,
            );
            enc.memoryBarrier();
            return;
        }

        // Prefill W8A8 NAX (or non-NAX fallback) HC path with 64-aligned `hc.down` (100% interior NAX tiles!)
        if (self.useW8A8Nax(seq_len)) {
            if (use_f16_hyper) {
                try self.qwen4_kernels.encodeGroupRmsNormFwhtI8Bf16F16(
                    enc,
                    hyper_slice,
                    BufferSlice.whole(&hc_w.hc_norm),
                    BufferSlice.whole(&self.hc_normed),
                    BufferSlice.whole(&self.x_i8_buf),
                    BufferSlice.whole(&self.x_scales_buf),
                    seq_len,
                    cfg.hc_count,
                    cfg.hidden_size,
                    cfg.rms_norm_eps,
                );
                enc.memoryBarrier();

                try self.encodeHint8LinearPrepared(enc, &hc_w.down, BufferSlice.whole(&self.hc_down), seq_len);
                enc.memoryBarrier();

                try self.qwen4_kernels.encodeHcDownActFwhtI8B256(
                    enc,
                    BufferSlice.whole(&self.hc_down),
                    BufferSlice.whole(&self.x_i8_buf),
                    BufferSlice.whole(&self.x_scales_buf),
                    BufferSlice.whole(&self.hc_inject),
                    seq_len,
                    cfg.hc_count,
                    hc_w.use_combine,
                    hc_w.down.rows_per_expert,
                );
                enc.memoryBarrier();

                try self.qwen4_kernels.encodeHcUpMixW8A8NaxF16Norm(
                    enc,
                    BufferSlice.whole(&self.x_i8_buf),
                    BufferSlice.whole(&self.x_scales_buf),
                    hc_w.up.weightsSlice(),
                    hc_w.up.scalesSlice(),
                    BufferSlice.whole(&self.hc_normed),
                    BufferSlice.whole(&self.mixed_buf),
                    seq_len,
                    cfg.hidden_size,
                    cfg.hc_count,
                );
                enc.memoryBarrier();
                return;
            }

            try self.qwen4_kernels.encodeGroupRmsNormFwhtI8Bf16(
                enc,
                hyper_slice,
                BufferSlice.whole(&hc_w.hc_norm),
                BufferSlice.whole(&self.hc_normed),
                BufferSlice.whole(&self.x_i8_buf),
                BufferSlice.whole(&self.x_scales_buf),
                seq_len,
                cfg.hc_count,
                cfg.hidden_size,
                cfg.rms_norm_eps,
            );
            enc.memoryBarrier();

            try self.encodeHint8LinearPrepared(enc, &hc_w.down, BufferSlice.whole(&self.hc_down), seq_len);
            enc.memoryBarrier();

            if (cfg.hc_lowrank == HINT8_BLOCK_SIZE) {
                // Fused `hc_down_act + FWHT-256 + i8 quant` -> zero `hc_low` R+W + kills 82 barriers!
                try self.qwen4_kernels.encodeHcDownActFwhtI8B256(
                    enc,
                    BufferSlice.whole(&self.hc_down),
                    BufferSlice.whole(&self.x_i8_buf),
                    BufferSlice.whole(&self.x_scales_buf),
                    BufferSlice.whole(&self.hc_inject),
                    seq_len,
                    cfg.hc_count,
                    hc_w.use_combine,
                    hc_w.down.rows_per_expert,
                );
                enc.memoryBarrier();

                if (seq_len >= 64 and (cfg.hidden_size % 64) == 0 and self.qwen4_kernels.hc_up_mix_w8a8_nax != null) {
                    // Fused `hc.up` W8A8 NAX + `sigmoid * hc_normed` + reduce -> kills 11 GB `hc_up` traffic!
                    try self.qwen4_kernels.encodeHcUpMixW8A8Nax(
                        enc,
                        BufferSlice.whole(&self.x_i8_buf),
                        BufferSlice.whole(&self.x_scales_buf),
                        hc_w.up.weightsSlice(),
                        hc_w.up.scalesSlice(),
                        BufferSlice.whole(&self.hc_normed),
                        BufferSlice.whole(&self.mixed_buf),
                        seq_len,
                        cfg.hidden_size,
                        cfg.hc_count,
                    );
                    enc.memoryBarrier();
                    return;
                }
                if ((cfg.hidden_size % 32) == 0 and self.qwen4_kernels.hc_up_mix_w8a8_nax_narrow != null) {
                    // Narrow (M = 5..63) fused `hc.up` W8A8 NAX (16x32) + `sigmoid * hc_normed` + reduce!
                    try self.qwen4_kernels.encodeHcUpMixW8A8NaxNarrow(
                        enc,
                        BufferSlice.whole(&self.x_i8_buf),
                        BufferSlice.whole(&self.x_scales_buf),
                        hc_w.up.weightsSlice(),
                        hc_w.up.scalesSlice(),
                        BufferSlice.whole(&self.hc_normed),
                        BufferSlice.whole(&self.mixed_buf),
                        seq_len,
                        cfg.hidden_size,
                        cfg.hc_count,
                    );
                    enc.memoryBarrier();
                    return;
                }

                try self.encodeHint8LinearPrepared(enc, &hc_w.up, BufferSlice.whole(&self.hc_up), seq_len);
                enc.memoryBarrier();
                try self.qwen4_kernels.encodeHcMixReduce(
                    enc,
                    BufferSlice.whole(&self.hc_normed),
                    BufferSlice.whole(&self.hc_up),
                    BufferSlice.whole(&self.mixed_buf),
                    seq_len,
                    cfg.hidden_size,
                    cfg.hc_count,
                );
                enc.memoryBarrier();
                return;
            }
        } else {
            try self.qwen4_kernels.encodeGroupRmsNormRotateH8Bf16(
                enc,
                hyper_slice,
                BufferSlice.whole(&hc_w.hc_norm),
                BufferSlice.whole(&self.hc_normed),
                BufferSlice.whole(&self.x_rot_buf),
                seq_len,
                cfg.hc_count,
                cfg.hidden_size,
                cfg.rms_norm_eps,
            );
            enc.memoryBarrier();

            try self.encodeHint8LinearPrepared(enc, &hc_w.down, BufferSlice.whole(&self.hc_down), seq_len);
            enc.memoryBarrier();
        }

        try self.qwen4_kernels.encodeHcDownAct(
            enc,
            BufferSlice.whole(&self.hc_down),
            BufferSlice.whole(&self.hc_low),
            BufferSlice.whole(&self.hc_inject),
            seq_len,
            cfg.hc_lowrank,
            cfg.hc_count,
            hc_w.use_combine,
            hc_w.down.rows_per_expert,
        );
        enc.memoryBarrier();

        try self.encodeHint8Linear(enc, &hc_w.up, BufferSlice.whole(&self.hc_low), BufferSlice.whole(&self.hc_up), seq_len);
        enc.memoryBarrier();

        try self.qwen4_kernels.encodeHcMixReduce(
            enc,
            BufferSlice.whole(&self.hc_normed),
            BufferSlice.whole(&self.hc_up),
            BufferSlice.whole(&self.mixed_buf),
            seq_len,
            cfg.hidden_size,
            cfg.hc_count,
        );
        enc.memoryBarrier();
    }

    fn encodePleLayer(
        self: *Qwen4MetalSession,
        enc: *ComputeEncoder,
        seq_len: usize,
        verify_mode: VerifyMode,
        verify_snap: ?*VerifySnapshot,
        use_f16_hyper: bool,
    ) MetalError!void {
        return self.encodePleLayerWithState(enc, seq_len, verify_mode, verify_snap, use_f16_hyper, self.curPleConv(), self.altPleConv());
    }

    fn encodePleLayerWithState(
        self: *Qwen4MetalSession,
        enc: *ComputeEncoder,
        seq_len: usize,
        verify_mode: VerifyMode,
        verify_snap: ?*VerifySnapshot,
        use_f16_hyper: bool,
        ple_conv_cur: ?*Buffer,
        ple_conv_alt: ?*Buffer,
    ) MetalError!void {
        const ple_w = &(self.weights.ple orelse return);
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;
        const hc_dim = cfg.hcDim();

        const emb = BufferSlice.whole(self.curPleEmb().?);
        try self.encodeHint8Prepare(enc, emb, seq_len, cfg.ple_embed_dim);
        if (use_f16_hyper) {
            try self.qwen4_kernels.encodeGroupRmsNormBf16F16In(
                enc,
                BufferSlice.whole(&self.hyper_buf),
                BufferSlice.whole(&ple_w.norm_query),
                BufferSlice.whole(&self.ple_query_norm.?),
                seq_len,
                hc,
                d,
                cfg.rms_norm_eps,
            );
        } else {
            try self.qwen4_kernels.encodeGroupRmsNormBf16(
                enc,
                BufferSlice.whole(&self.hyper_buf),
                BufferSlice.whole(&ple_w.norm_query),
                BufferSlice.whole(&self.ple_query_norm.?),
                seq_len,
                hc,
                d,
                cfg.rms_norm_eps,
            );
        }
        enc.memoryBarrier();

        // Single-dispatch Stacked HINT8 PLE `[key_proj; value_proj]`
        try self.encodeHint8StackedPrepared(
            enc,
            &ple_w.kv_bank,
            BufferSlice.whole(&self.ple_key_raw.?),
            BufferSlice.whole(&self.ple_value.?),
            null,
            null,
            seq_len,
        );
        enc.memoryBarrier();

        try self.qwen4_kernels.encodeGroupRmsNormBf16(
            enc,
            BufferSlice.whole(&self.ple_key_raw.?),
            BufferSlice.whole(&ple_w.norm_key),
            BufferSlice.whole(&self.ple_key_norm.?),
            seq_len,
            hc,
            d,
            cfg.rms_norm_eps,
        );
        enc.memoryBarrier();

        try self.qwen4_kernels.encodePleGate(
            enc,
            BufferSlice.whole(&self.ple_key_norm.?),
            BufferSlice.whole(&self.ple_query_norm.?),
            BufferSlice.whole(&self.ple_value.?),
            BufferSlice.whole(&self.ple_gated.?),
            seq_len,
            d,
            hc,
        );
        enc.memoryBarrier();

        try self.qwen4_kernels.encodeGroupRmsNormBf16(
            enc,
            BufferSlice.whole(&self.ple_gated.?),
            BufferSlice.whole(&ple_w.norm_conv),
            BufferSlice.whole(&self.ple_conv_in.?),
            seq_len,
            hc,
            d,
            cfg.rms_norm_eps,
        );
        enc.memoryBarrier();

        switch (verify_mode) {
            .ping_pong_m2 => {
                try self.qwen4_kernels.encodePleDilatedConv1dAddM2PingPong(
                    enc,
                    BufferSlice.whole(&self.hyper_buf),
                    BufferSlice.whole(&self.ple_gated.?),
                    BufferSlice.whole(&self.ple_conv_in.?),
                    BufferSlice.whole(&ple_w.conv1d_weight),
                    BufferSlice.whole(ple_conv_cur.?),
                    BufferSlice.whole(ple_conv_alt.?),
                    hc_dim,
                    cfg.ple_conv_kernel_size,
                    cfg.ngram_size,
                );
            },
            .ping_pong_multi => {
                try self.qwen4_kernels.encodePleDilatedConv1dAddPingPong(
                    enc,
                    BufferSlice.whole(&self.hyper_buf),
                    BufferSlice.whole(&self.ple_gated.?),
                    BufferSlice.whole(&self.ple_conv_in.?),
                    BufferSlice.whole(&ple_w.conv1d_weight),
                    BufferSlice.whole(ple_conv_cur.?),
                    BufferSlice.whole(ple_conv_alt.?),
                    BufferSlice.whole(&verify_snap.?.capture_ple_conv_in.?),
                    seq_len,
                    hc_dim,
                    cfg.ple_conv_kernel_size,
                    cfg.ngram_size,
                );
            },
            .none => {
                if (use_f16_hyper) {
                    try self.qwen4_kernels.encodePleDilatedConv1dAddF16(
                        enc,
                        BufferSlice.whole(&self.hyper_buf),
                        BufferSlice.whole(&self.ple_gated.?),
                        BufferSlice.whole(&self.ple_conv_in.?),
                        BufferSlice.whole(&ple_w.conv1d_weight),
                        BufferSlice.whole(ple_conv_cur.?),
                        seq_len,
                        hc_dim,
                        cfg.ple_conv_kernel_size,
                        cfg.ngram_size,
                    );
                } else {
                    try self.qwen4_kernels.encodePleDilatedConv1dAdd(
                        enc,
                        BufferSlice.whole(&self.hyper_buf),
                        BufferSlice.whole(&self.ple_gated.?),
                        BufferSlice.whole(&self.ple_conv_in.?),
                        BufferSlice.whole(&ple_w.conv1d_weight),
                        BufferSlice.whole(ple_conv_cur.?),
                        seq_len,
                        hc_dim,
                        cfg.ple_conv_kernel_size,
                        cfg.ngram_size,
                    );
                }
            },
        }
        enc.memoryBarrier();
    }

    fn encodePleLayerBatch(
        self: *Qwen4MetalSession,
        enc: *ComputeEncoder,
        slot_indices: []const usize,
    ) MetalError!void {
        const ple_w = &(self.weights.ple orelse return);
        const cfg = &self.weights.config;
        const b_len = slot_indices.len;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;
        const hc_dim = cfg.hcDim();

        const emb = BufferSlice.whole(self.curPleEmb().?);
        try self.encodeHint8Prepare(enc, emb, b_len, cfg.ple_embed_dim);
        try self.qwen4_kernels.encodeGroupRmsNormBf16(
            enc,
            BufferSlice.whole(&self.hyper_buf),
            BufferSlice.whole(&ple_w.norm_query),
            BufferSlice.whole(&self.ple_query_norm.?),
            b_len,
            hc,
            d,
            cfg.rms_norm_eps,
        );
        enc.memoryBarrier();

        try self.encodeHint8StackedPrepared(
            enc,
            &ple_w.kv_bank,
            BufferSlice.whole(&self.ple_key_raw.?),
            BufferSlice.whole(&self.ple_value.?),
            null,
            null,
            b_len,
        );
        enc.memoryBarrier();

        try self.qwen4_kernels.encodeGroupRmsNormBf16(
            enc,
            BufferSlice.whole(&self.ple_key_raw.?),
            BufferSlice.whole(&ple_w.norm_key),
            BufferSlice.whole(&self.ple_key_norm.?),
            b_len,
            hc,
            d,
            cfg.rms_norm_eps,
        );
        enc.memoryBarrier();

        try self.qwen4_kernels.encodePleGate(
            enc,
            BufferSlice.whole(&self.ple_key_norm.?),
            BufferSlice.whole(&self.ple_query_norm.?),
            BufferSlice.whole(&self.ple_value.?),
            BufferSlice.whole(&self.ple_gated.?),
            b_len,
            d,
            hc,
        );
        enc.memoryBarrier();

        try self.qwen4_kernels.encodeGroupRmsNormBf16(
            enc,
            BufferSlice.whole(&self.ple_gated.?),
            BufferSlice.whole(&ple_w.norm_conv),
            BufferSlice.whole(&self.ple_conv_in.?),
            b_len,
            hc,
            d,
            cfg.rms_norm_eps,
        );
        enc.memoryBarrier();

        const row_bytes: u64 = @as(u64, hc_dim) * @sizeOf(f32);
        for (slot_indices, 0..) |si, bi| {
            const slot = &self.batch_slots[si].?;
            const off = @as(u64, bi) * row_bytes;
            try self.qwen4_kernels.encodePleDilatedConv1dAdd(
                enc,
                BufferSlice.at(&self.hyper_buf, off),
                BufferSlice.at(&self.ple_gated.?, off),
                BufferSlice.at(&self.ple_conv_in.?, off),
                BufferSlice.whole(&ple_w.conv1d_weight),
                BufferSlice.whole(&slot.ple_conv_state.?),
                1,
                hc_dim,
                cfg.ple_conv_kernel_size,
                cfg.ngram_size,
            );
        }
        enc.memoryBarrier();
    }

    fn encodePleLayerPacked(
        self: *Qwen4MetalSession,
        enc: *ComputeEncoder,
        slot_indices: []const usize,
        row_off: []const usize,
        lens: []const usize,
        total_m: usize,
        use_f16_hyper: bool,
    ) MetalError!void {
        const ple_w = &(self.weights.ple orelse return);
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;
        const hc_dim = cfg.hcDim();

        const emb = BufferSlice.whole(self.curPleEmb().?);
        try self.encodeHint8Prepare(enc, emb, total_m, cfg.ple_embed_dim);
        if (use_f16_hyper) {
            try self.qwen4_kernels.encodeGroupRmsNormBf16F16In(
                enc,
                BufferSlice.whole(&self.hyper_buf),
                BufferSlice.whole(&ple_w.norm_query),
                BufferSlice.whole(&self.ple_query_norm.?),
                total_m,
                hc,
                d,
                cfg.rms_norm_eps,
            );
        } else {
            try self.qwen4_kernels.encodeGroupRmsNormBf16(
                enc,
                BufferSlice.whole(&self.hyper_buf),
                BufferSlice.whole(&ple_w.norm_query),
                BufferSlice.whole(&self.ple_query_norm.?),
                total_m,
                hc,
                d,
                cfg.rms_norm_eps,
            );
        }
        enc.memoryBarrier();

        try self.encodeHint8StackedPrepared(
            enc,
            &ple_w.kv_bank,
            BufferSlice.whole(&self.ple_key_raw.?),
            BufferSlice.whole(&self.ple_value.?),
            null,
            null,
            total_m,
        );
        enc.memoryBarrier();

        try self.qwen4_kernels.encodeGroupRmsNormBf16(
            enc,
            BufferSlice.whole(&self.ple_key_raw.?),
            BufferSlice.whole(&ple_w.norm_key),
            BufferSlice.whole(&self.ple_key_norm.?),
            total_m,
            hc,
            d,
            cfg.rms_norm_eps,
        );
        enc.memoryBarrier();

        try self.qwen4_kernels.encodePleGate(
            enc,
            BufferSlice.whole(&self.ple_key_norm.?),
            BufferSlice.whole(&self.ple_query_norm.?),
            BufferSlice.whole(&self.ple_value.?),
            BufferSlice.whole(&self.ple_gated.?),
            total_m,
            d,
            hc,
        );
        enc.memoryBarrier();

        try self.qwen4_kernels.encodeGroupRmsNormBf16(
            enc,
            BufferSlice.whole(&self.ple_gated.?),
            BufferSlice.whole(&ple_w.norm_conv),
            BufferSlice.whole(&self.ple_conv_in.?),
            total_m,
            hc,
            d,
            cfg.rms_norm_eps,
        );
        enc.memoryBarrier();

        const row_bytes: u64 = @as(u64, hc_dim) * @sizeOf(f32);
        const row_bytes_f16: u64 = @as(u64, hc_dim) * @sizeOf(f16);
        for (slot_indices, 0..) |si, bi| {
            const slot = &self.batch_slots[si].?;
            const off_f32 = @as(u64, @intCast(row_off[bi])) * row_bytes;
            if (use_f16_hyper) {
                const off_f16 = @as(u64, @intCast(row_off[bi])) * row_bytes_f16;
                try self.qwen4_kernels.encodePleDilatedConv1dAddF16(
                    enc,
                    BufferSlice.at(&self.hyper_buf, off_f16),
                    BufferSlice.at(&self.ple_gated.?, off_f32),
                    BufferSlice.at(&self.ple_conv_in.?, off_f32),
                    BufferSlice.whole(&ple_w.conv1d_weight),
                    BufferSlice.whole(&slot.ple_conv_state.?),
                    lens[bi],
                    hc_dim,
                    cfg.ple_conv_kernel_size,
                    cfg.ngram_size,
                );
            } else {
                try self.qwen4_kernels.encodePleDilatedConv1dAdd(
                    enc,
                    BufferSlice.at(&self.hyper_buf, off_f32),
                    BufferSlice.at(&self.ple_gated.?, off_f32),
                    BufferSlice.at(&self.ple_conv_in.?, off_f32),
                    BufferSlice.whole(&ple_w.conv1d_weight),
                    BufferSlice.whole(&slot.ple_conv_state.?),
                    lens[bi],
                    hc_dim,
                    cfg.ple_conv_kernel_size,
                    cfg.ngram_size,
                );
            }
        }
        enc.memoryBarrier();
    }

    fn encodeOutProjAndHcInject(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        src: BufferSlice,
        out_w: *const MetalHint8Weight,
        seq_len: usize,
        use_f16_hyper: bool,
    ) MetalError!void {
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;

        if (!use_f16_hyper and seq_len == 1) {
            try self.int8_kernels.encodeRotateHint8B256(enc, src, BufferSlice.whole(&self.x_rot_buf), 1, out_w.cols, HINT8_SEED);
            enc.memoryBarrier();
            try self.qwen4_kernels.encodeH8MvHcInject(
                enc,
                BufferSlice.whole(&self.x_rot_buf),
                out_w.weightsSlice(),
                out_w.scalesSlice(),
                BufferSlice.whole(&self.hc_inject),
                BufferSlice.whole(&self.hyper_buf),
                out_w.rows_per_expert,
                out_w.cols,
                hc,
            );
            enc.memoryBarrier();
            return;
        }
        if (!use_f16_hyper and !self.useW8A8Nax(seq_len) and seq_len <= 8) {
            try self.int8_kernels.encodeRotateHint8B256(enc, src, BufferSlice.whole(&self.x_rot_buf), seq_len, out_w.cols, HINT8_SEED);
            enc.memoryBarrier();
            try self.qwen4_kernels.encodeH8SmallMHcInject(
                enc,
                BufferSlice.whole(&self.x_rot_buf),
                out_w.weightsSlice(),
                out_w.scalesSlice(),
                BufferSlice.whole(&self.hc_inject),
                BufferSlice.whole(&self.hyper_buf),
                seq_len,
                out_w.rows_per_expert,
                out_w.cols,
                hc,
            );
            enc.memoryBarrier();
            return;
        }
        if (!use_f16_hyper and self.useW8A8Nax(seq_len) and seq_len <= 32 and (out_w.rows_per_expert % 32) == 0 and
            self.qwen4_kernels.matmul_i8_w8a8_nax_pc_narrow_hc_inject_16x32 != null)
        {
            try self.int8_kernels.encodeFwhtQuantizeI8Pc(
                enc,
                src,
                BufferSlice.whole(&self.x_i8_buf),
                BufferSlice.whole(&self.x_scales_buf),
                seq_len,
                out_w.cols,
                HINT8_SEED,
            );
            enc.memoryBarrier();
            try self.qwen4_kernels.encodeMatmulI8W8A8NaxNarrowHcInject(
                enc,
                BufferSlice.whole(&self.x_i8_buf),
                BufferSlice.whole(&self.x_scales_buf),
                out_w.weightsSlice(),
                out_w.scalesSlice(),
                BufferSlice.whole(&self.hc_inject),
                BufferSlice.whole(&self.hyper_buf),
                seq_len,
                out_w.rows_per_expert,
                out_w.cols,
                hc,
            );
            enc.memoryBarrier();
            return;
        }

        try self.encodeHint8Linear(enc, out_w, src, BufferSlice.whole(&self.sub_out), seq_len);
        enc.memoryBarrier();
        if (use_f16_hyper) {
            try self.qwen4_kernels.encodeHcInjectF16(
                enc,
                BufferSlice.whole(&self.hyper_buf),
                BufferSlice.whole(&self.sub_out),
                BufferSlice.whole(&self.hc_inject),
                seq_len,
                d,
                hc,
            );
        } else {
            try self.qwen4_kernels.encodeHcInject(
                enc,
                BufferSlice.whole(&self.hyper_buf),
                BufferSlice.whole(&self.sub_out),
                BufferSlice.whole(&self.hc_inject),
                seq_len,
                d,
                hc,
            );
        }
        enc.memoryBarrier();
    }

    inline fn sliceShift(s: BufferSlice, byte_off: u64) BufferSlice {
        return BufferSlice.at(s.buffer, s.offset + byte_off);
    }

    fn readU32SliceFromBufSlice(s: BufferSlice) MetalError![]const u32 {
        const all = s.buffer.asSliceConst(u32) catch return MetalError.PrivateBufferNotCpuAccessible;
        return all[@intCast(s.offset / @sizeOf(u32))..];
    }

    inline fn qsaBlkToMFlashRange(blk: u32, r: usize, kv_len: usize) struct { beg: usize, end: usize } {
        const t_beg = @as(usize, blk) * r;
        if (t_beg >= kv_len) return .{ .beg = 0, .end = 0 };
        const t_end = @min(kv_len, t_beg + r);
        return .{
            .beg = t_beg / mflash_kv.BLOCK_TOKENS,
            .end = (t_end - 1) / mflash_kv.BLOCK_TOKENS + 1,
        };
    }

    fn writeQsaKvSlice(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        aw: *const MetalQsaWeights,
        qs: *const QsaLayerState,
        k_slice: BufferSlice,
        v_slice: BufferSlice,
        sub_len: usize,
        kv_pos_off: usize,
        rope_pos_off: usize,
        mrope: MropeSpec,
        fused_prep_k_i8: bool,
    ) MetalError!void {
        const cfg = &self.weights.config;
        const stride_seq = qs.kvStrideSeq();
        if (fused_prep_k_i8) {
            if (qs.hot_tokens > 0) {
                try self.qwen4_kernels.encodeQsaPrepKKvWriteI8G64MFlash(
                    enc,
                    k_slice,
                    v_slice,
                    BufferSlice.whole(&aw.k_norm),
                    BufferSlice.whole(&qs.k_cache),
                    BufferSlice.whole(&qs.v_cache),
                    BufferSlice.whole(&qs.k_scales.?),
                    BufferSlice.whole(&qs.v_scales.?),
                    BufferSlice.whole(&qs.blk_to_slot.?),
                    sub_len,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    cfg.rotaryDim(),
                    kv_pos_off,
                    rope_pos_off,
                    stride_seq,
                    cfg.rope_theta,
                    cfg.rms_norm_eps,
                    mrope,
                );
            } else {
                try self.qwen4_kernels.encodeQsaPrepKKvWriteI8G64(
                    enc,
                    k_slice,
                    v_slice,
                    BufferSlice.whole(&aw.k_norm),
                    BufferSlice.whole(&qs.k_cache),
                    BufferSlice.whole(&qs.v_cache),
                    BufferSlice.whole(&qs.k_scales.?),
                    BufferSlice.whole(&qs.v_scales.?),
                    sub_len,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    cfg.rotaryDim(),
                    kv_pos_off,
                    rope_pos_off,
                    stride_seq,
                    cfg.rope_theta,
                    cfg.rms_norm_eps,
                    mrope,
                );
            }
        } else if (qs.kv_precision == .i8) {
            if (qs.hot_tokens > 0) {
                try self.qwen4_kernels.encodeQsaKvWriteI8G64MFlash(
                    enc,
                    k_slice,
                    v_slice,
                    BufferSlice.whole(&qs.k_cache),
                    BufferSlice.whole(&qs.v_cache),
                    BufferSlice.whole(&qs.k_scales.?),
                    BufferSlice.whole(&qs.v_scales.?),
                    BufferSlice.whole(&qs.blk_to_slot.?),
                    sub_len,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    kv_pos_off,
                    stride_seq,
                );
            } else {
                try self.qwen4_kernels.encodeQsaKvWriteI8G64(
                    enc,
                    k_slice,
                    v_slice,
                    BufferSlice.whole(&qs.k_cache),
                    BufferSlice.whole(&qs.v_cache),
                    BufferSlice.whole(&qs.k_scales.?),
                    BufferSlice.whole(&qs.v_scales.?),
                    sub_len,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    kv_pos_off,
                    stride_seq,
                );
            }
        } else {
            if (qs.hot_tokens > 0) {
                try self.qwen4_kernels.encodeQsaKvWriteF32MFlash(
                    enc,
                    k_slice,
                    v_slice,
                    BufferSlice.whole(&qs.k_cache),
                    BufferSlice.whole(&qs.v_cache),
                    BufferSlice.whole(&qs.blk_to_slot.?),
                    sub_len,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    kv_pos_off,
                    stride_seq,
                );
            } else {
                try self.qwen38_kernels.encodeKvWriteF32(
                    enc,
                    k_slice,
                    v_slice,
                    BufferSlice.whole(&qs.k_cache),
                    BufferSlice.whole(&qs.v_cache),
                    sub_len,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    kv_pos_off,
                    stride_seq,
                );
            }
        }
    }

    fn runQsaKvWrite(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        mf_ref_opt: ?MFlashLayerRef,
        aw: *const MetalQsaWeights,
        qs: *const QsaLayerState,
        k_slice: BufferSlice,
        v_slice: BufferSlice,
        seq_len: usize,
        pos_offset: usize,
        rope_pos_offset: usize,
        mrope: MropeSpec,
        fused_prep_k_i8: bool,
    ) !void {
        if (seq_len == 0) return;
        const mf_ref = mf_ref_opt orelse {
            try self.writeQsaKvSlice(enc, aw, qs, k_slice, v_slice, seq_len, pos_offset, rope_pos_offset, mrope, fused_prep_k_i8);
            return;
        };
        const cfg = &self.weights.config;
        const kv_row_bytes: u64 = @as(u64, cfg.kvDim()) * @sizeOf(f32);
        const mf = mf_ref.store;
        const li = mf_ref.layer_idx;
        const end_pos = pos_offset + seq_len;
        const w_blk_end = (end_pos - 1) / mflash_kv.BLOCK_TOKENS + 1;

        var sub_m: usize = 0;
        while (sub_m < seq_len) {
            const cur_pos = pos_offset + sub_m;
            const b_beg = cur_pos / mflash_kv.BLOCK_TOKENS;
            const b_end = @min(w_blk_end, b_beg + mf.hot_blocks);
            const max_tok_end = @min(end_pos, b_end * mflash_kv.BLOCK_TOKENS);
            const sub_len = max_tok_end - cur_pos;

            if (sub_m > 0 or mf.needsSyncForWrite(li, b_beg, b_end)) {
                const ctx = mf_ref.cmd_ctx orelse return error.InvalidConfig;
                try ctx.syncAndReopen("qwen4_mflash_kvw");
            }
            try mf.prepareBlocksForWrite(li, b_beg, b_end);
            const sub_mrope: MropeSpec = if (mrope.pos_thw) |pthw| .{
                .pos_thw = sliceShift(pthw, @as(u64, sub_m) * 3 * @sizeOf(u32)),
                .interleaved = mrope.interleaved,
                .section = mrope.section,
            } else mrope;
            const active_enc = if (mf_ref.cmd_ctx) |c| &c.enc else enc;
            try self.writeQsaKvSlice(
                active_enc,
                aw,
                qs,
                sliceShift(k_slice, @as(u64, sub_m) * kv_row_bytes),
                sliceShift(v_slice, @as(u64, sub_m) * kv_row_bytes),
                sub_len,
                cur_pos,
                rope_pos_offset + sub_m,
                sub_mrope,
                fused_prep_k_i8,
            );
            sub_m += sub_len;
        }
    }

    const QsaSplitKMergeFlags = struct {
        can_fuse_fwht: bool = false,
        can_fuse_fwht_i8: bool = false,
        x_rot_ready: bool = false,
        x_i8_ready: bool = false,
    };

    fn emitSplitKMerge(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        pout_slice: BufferSlice,
        pml_slice: BufferSlice,
        gate_slice: BufferSlice,
        out_slice: BufferSlice,
        q_len: usize,
        splits: usize,
        flags: *QsaSplitKMergeFlags,
    ) MetalError!void {
        if (splits <= 1) return;
        const cfg = &self.weights.config;
        enc.memoryBarrier();
        if (flags.can_fuse_fwht) {
            try self.qwen4_kernels.encodeQsaSdpaSplitKMergeGateFwht(
                enc,
                pout_slice,
                pml_slice,
                gate_slice,
                BufferSlice.whole(&self.x_rot_buf),
                q_len,
                cfg.num_attention_heads,
                cfg.head_dim,
                splits,
            );
            flags.x_rot_ready = true;
        } else if (flags.can_fuse_fwht_i8) {
            try self.qwen4_kernels.encodeQsaSdpaSplitKMergeGateFwhtI8(
                enc,
                pout_slice,
                pml_slice,
                gate_slice,
                BufferSlice.whole(&self.x_i8_buf),
                BufferSlice.whole(&self.x_scales_buf),
                q_len,
                cfg.num_attention_heads,
                cfg.head_dim,
                splits,
            );
            flags.x_i8_ready = true;
        } else {
            try self.qwen4_kernels.encodeQsaSdpaSplitKMerge(
                enc,
                pout_slice,
                pml_slice,
                out_slice,
                q_len,
                cfg.num_attention_heads,
                cfg.head_dim,
                splits,
            );
        }
    }

    const QsaSplitKFlavor = enum {
        sparse_gqa_i8,
        sparse_general,
        dense_gqa_i8,
        dense_i8,
        dense_f32,
    };

    fn emitMFlashSplitKStage1(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        flavor: QsaSplitKFlavor,
        qs: *const QsaLayerState,
        q_slice: BufferSlice,
        sel_slice: BufferSlice,
        num_sel_slice: BufferSlice,
        pout_slice: BufferSlice,
        pml_slice: BufferSlice,
        out_slice: BufferSlice,
        q_len: usize,
        kv_len: usize,
        pos_offset: usize,
        max_sel: usize,
        num_splits: usize,
        dispatch_splits: usize,
        orig_q_len: usize,
        resume_params: metal_kernels.MFlashResumeParams,
    ) MetalError!void {
        const cfg = &self.weights.config;
        const b2s = BufferSlice.whole(&qs.blk_to_slot.?);
        const sg_scr = BufferSlice.whole(&self.mflash_sg_scratch.?);
        const hot_cap = qs.kvStrideSeq();
        switch (flavor) {
            .sparse_gqa_i8 => try self.qwen4_kernels.encodeQsaSdpaSplitKGqaI8MFlashStage1(
                enc,
                q_slice,
                BufferSlice.whole(&qs.k_cache),
                BufferSlice.whole(&qs.v_cache),
                BufferSlice.whole(&qs.k_scales.?),
                BufferSlice.whole(&qs.v_scales.?),
                sel_slice,
                num_sel_slice,
                pout_slice,
                pml_slice,
                out_slice,
                b2s,
                sg_scr,
                q_len,
                kv_len,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
                pos_offset,
                cfg.indexer_compress_ratio,
                hot_cap,
                max_sel,
                num_splits,
                dispatch_splits,
                orig_q_len,
                resume_params,
            ),
            .sparse_general => try self.qwen4_kernels.encodeQsaSdpaSplitKMFlashStage1(
                enc,
                q_slice,
                BufferSlice.whole(&qs.k_cache),
                BufferSlice.whole(&qs.v_cache),
                if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                sel_slice,
                num_sel_slice,
                pout_slice,
                pml_slice,
                out_slice,
                b2s,
                sg_scr,
                q_len,
                kv_len,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
                pos_offset,
                cfg.indexer_compress_ratio,
                hot_cap,
                max_sel,
                num_splits,
                dispatch_splits,
                resume_params,
            ),
            .dense_gqa_i8 => try self.qwen4_kernels.encodeQsaSdpaDenseSplitKGqaI8MFlashStage1(
                enc,
                q_slice,
                BufferSlice.whole(&qs.k_cache),
                BufferSlice.whole(&qs.v_cache),
                BufferSlice.whole(&qs.k_scales.?),
                BufferSlice.whole(&qs.v_scales.?),
                pout_slice,
                pml_slice,
                out_slice,
                b2s,
                sg_scr,
                q_len,
                kv_len,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
                pos_offset,
                hot_cap,
                num_splits,
                dispatch_splits,
                orig_q_len,
                resume_params,
            ),
            .dense_i8 => try self.qwen4_kernels.encodeQsaSdpaDenseSplitKI8MFlashStage1(
                enc,
                q_slice,
                BufferSlice.whole(&qs.k_cache),
                BufferSlice.whole(&qs.v_cache),
                BufferSlice.whole(&qs.k_scales.?),
                BufferSlice.whole(&qs.v_scales.?),
                pout_slice,
                pml_slice,
                out_slice,
                b2s,
                sg_scr,
                q_len,
                kv_len,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
                pos_offset,
                hot_cap,
                num_splits,
                dispatch_splits,
                resume_params,
            ),
            .dense_f32 => try self.qwen4_kernels.encodeQsaSdpaDenseSplitKF32MFlashStage1(
                enc,
                q_slice,
                BufferSlice.whole(&qs.k_cache),
                BufferSlice.whole(&qs.v_cache),
                pout_slice,
                pml_slice,
                out_slice,
                b2s,
                sg_scr,
                q_len,
                kv_len,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
                pos_offset,
                hot_cap,
                num_splits,
                dispatch_splits,
                resume_params,
            ),
        }
    }

    fn collectTileAddedBlocks(
        mf: *const MFlashKvStore,
        stamp: u32,
        entries: []const u32,
        mask_entry: bool,
        r: usize,
        kv_len: usize,
        tile_blks: *[64]u32,
        tile_cnt: *usize,
    ) void {
        tile_cnt.* = 0;
        for (entries) |raw| {
            const blk = if (mask_entry) (raw & 0x0FFFFFFF) else raw;
            const br = qsaBlkToMFlashRange(blk, r, kv_len);
            for (br.beg..br.end) |mb| {
                if (mb < mf.tmp_seen_stamp.len and mf.tmp_seen_stamp[mb] != stamp) {
                    const mb_u32: u32 = @intCast(mb);
                    var dup = false;
                    for (tile_blks[0..tile_cnt.*]) |existing| {
                        if (existing == mb_u32) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup and tile_cnt.* < tile_blks.len) {
                        tile_blks[tile_cnt.*] = mb_u32;
                        tile_cnt.* += 1;
                    }
                }
            }
        }
    }

    fn runMFlashSparseNaxPrefill(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        mf: *MFlashKvStore,
        mf_li: usize,
        ctx: ?*ActiveCmdEnc,
        qs: *const QsaLayerState,
        q_slice: BufferSlice,
        list_slice: BufferSlice,
        counts_slice: BufferSlice,
        out_slice: BufferSlice,
        q_len: usize,
        kv_len: usize,
        pos_offset: usize,
        list_stride: usize,
        bq: usize,
        use_bq4: bool,
    ) !void {
        const cfg = &self.weights.config;
        const r = cfg.indexer_compress_ratio;
        const num_groups = if (use_bq4) (q_len + bq - 1) / bq else q_len;
        const blocks_per_tile: usize = if (use_bq4) 16 / r else 32 / r;
        const num_log_blks = (kv_len + mflash_kv.BLOCK_TOKENS - 1) / mflash_kv.BLOCK_TOKENS;
        const resume_ml = BufferSlice.whole(&self.mflash_resume_ml.?);
        const b2s = BufferSlice.whole(&qs.blk_to_slot.?);
        const hot_cap = qs.kvStrideSeq();

        if (mf.allPrefixBlocksResident(mf_li, num_log_blks)) {
            if (use_bq4) {
                try self.qwen4_kernels.encodeQsaSdpaPrefillGqaNaxBq4MFlash(
                    enc,
                    q_slice,
                    BufferSlice.whole(&qs.k_cache),
                    BufferSlice.whole(&qs.v_cache),
                    if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                    if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                    list_slice,
                    counts_slice,
                    out_slice,
                    b2s,
                    resume_ml,
                    q_len,
                    kv_len,
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    pos_offset,
                    r,
                    hot_cap,
                    list_stride,
                    bq,
                    num_groups,
                    .{},
                );
            } else {
                try self.qwen4_kernels.encodeQsaSdpaPrefillGqaNaxMFlash(
                    enc,
                    q_slice,
                    BufferSlice.whole(&qs.k_cache),
                    BufferSlice.whole(&qs.v_cache),
                    if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                    if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                    list_slice,
                    counts_slice,
                    out_slice,
                    b2s,
                    resume_ml,
                    q_len,
                    kv_len,
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    pos_offset,
                    r,
                    hot_cap,
                    list_stride,
                    num_groups,
                    .{},
                );
            }
            return;
        }

        const cmd_ctx = ctx orelse return error.InvalidConfig;
        try cmd_ctx.syncAndReopen("qwen4_mflash_nax_pre");
        const cnts = (try readU32SliceFromBufSlice(counts_slice))[0..num_groups];
        const all_entries = try readU32SliceFromBufSlice(list_slice);

        // Try single-pass resident check across all groups
        var stamp = mf.beginCollect();
        var tot_cnt: usize = 0;
        var all_fit = true;
        for (0..num_groups) |gi| {
            const g_cnt = @min(@as(usize, cnts[gi]), list_stride);
            const g_row = all_entries[gi * list_stride ..][0..g_cnt];
            for (g_row) |raw| {
                const blk = if (use_bq4) (raw & 0x0FFFFFFF) else raw;
                const br = qsaBlkToMFlashRange(blk, r, kv_len);
                mf.commitRangeCollect(stamp, &tot_cnt, br.beg, br.end);
                if (tot_cnt > mf.hot_blocks) {
                    all_fit = false;
                    break;
                }
            }
            if (!all_fit) break;
        }

        if (all_fit) {
            try mf.ensureBlocksResident(mf_li, mf.tmp_req_blks[0..tot_cnt]);
            if (use_bq4) {
                try self.qwen4_kernels.encodeQsaSdpaPrefillGqaNaxBq4MFlash(
                    &cmd_ctx.enc,
                    q_slice,
                    BufferSlice.whole(&qs.k_cache),
                    BufferSlice.whole(&qs.v_cache),
                    if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                    if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                    list_slice,
                    counts_slice,
                    out_slice,
                    b2s,
                    resume_ml,
                    q_len,
                    kv_len,
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    pos_offset,
                    r,
                    hot_cap,
                    list_stride,
                    bq,
                    num_groups,
                    .{},
                );
            } else {
                try self.qwen4_kernels.encodeQsaSdpaPrefillGqaNaxMFlash(
                    &cmd_ctx.enc,
                    q_slice,
                    BufferSlice.whole(&qs.k_cache),
                    BufferSlice.whole(&qs.v_cache),
                    if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                    if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                    list_slice,
                    counts_slice,
                    out_slice,
                    b2s,
                    resume_ml,
                    q_len,
                    kv_len,
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    pos_offset,
                    r,
                    hot_cap,
                    list_stride,
                    num_groups,
                    .{},
                );
            }
            return;
        }

        var gpu_busy = false;
        var tile_blks: [64]u32 = undefined;
        var tile_cnt: usize = 0;
        for (0..num_groups) |gi| {
            const g_cnt = @min(@as(usize, cnts[gi]), list_stride);
            const g_row = all_entries[gi * list_stride ..][0..g_cnt];
            if (g_cnt == 0) {
                if (use_bq4) {
                    try self.qwen4_kernels.encodeQsaSdpaPrefillGqaNaxBq4MFlash(
                        &cmd_ctx.enc,
                        q_slice,
                        BufferSlice.whole(&qs.k_cache),
                        BufferSlice.whole(&qs.v_cache),
                        if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                        if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                        list_slice,
                        counts_slice,
                        out_slice,
                        b2s,
                        resume_ml,
                        q_len,
                        kv_len,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        pos_offset,
                        r,
                        hot_cap,
                        list_stride,
                        bq,
                        1,
                        .{ .split_start = gi },
                    );
                } else {
                    try self.qwen4_kernels.encodeQsaSdpaPrefillGqaNaxMFlash(
                        &cmd_ctx.enc,
                        q_slice,
                        BufferSlice.whole(&qs.k_cache),
                        BufferSlice.whole(&qs.v_cache),
                        if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                        if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                        list_slice,
                        counts_slice,
                        out_slice,
                        b2s,
                        resume_ml,
                        q_len,
                        kv_len,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        pos_offset,
                        r,
                        hot_cap,
                        list_stride,
                        1,
                        .{ .split_start = gi },
                    );
                }
                gpu_busy = true;
                continue;
            }

            var step: usize = 0;
            while (step < g_cnt) {
                stamp = mf.beginCollect();
                var win_cnt: usize = 0;
                var step_end = step;
                while (step_end < g_cnt) {
                    const next_end = @min(g_cnt, step_end + blocks_per_tile);
                    collectTileAddedBlocks(mf, stamp, g_row[step_end..next_end], use_bq4, r, kv_len, &tile_blks, &tile_cnt);
                    if (win_cnt + tile_cnt > mf.hot_blocks and step_end > step) break;
                    if (win_cnt + tile_cnt > mf.hot_blocks) return error.HotPoolCapacityExceeded;
                    for (tile_blks[0..tile_cnt]) |mb| {
                        mf.tmp_seen_stamp[mb] = stamp;
                        mf.tmp_req_blks[win_cnt] = mb;
                        win_cnt += 1;
                    }
                    step_end = next_end;
                }

                const req_blks = mf.tmp_req_blks[0..win_cnt];
                if (mf.needsSyncForEnsure(mf_li, req_blks)) {
                    if (gpu_busy) {
                        try cmd_ctx.syncAndReopen("qwen4_mflash_nax_step");
                        gpu_busy = false;
                    }
                    try mf.ensureBlocksResident(mf_li, req_blks);
                } else {
                    try mf.ensureBlocksResident(mf_li, req_blks);
                    if (step > 0) cmd_ctx.enc.memoryBarrier();
                }

                const mode: u32 = if (step == 0 and step_end >= g_cnt)
                    0
                else if (step == 0)
                    1
                else if (step_end >= g_cnt)
                    3
                else
                    2;
                const rparams = metal_kernels.MFlashResumeParams{
                    .step_start = step,
                    .step_end = step_end,
                    .resume_mode = mode,
                    .split_start = gi,
                };
                if (use_bq4) {
                    try self.qwen4_kernels.encodeQsaSdpaPrefillGqaNaxBq4MFlash(
                        &cmd_ctx.enc,
                        q_slice,
                        BufferSlice.whole(&qs.k_cache),
                        BufferSlice.whole(&qs.v_cache),
                        if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                        if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                        list_slice,
                        counts_slice,
                        out_slice,
                        b2s,
                        resume_ml,
                        q_len,
                        kv_len,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        pos_offset,
                        r,
                        hot_cap,
                        list_stride,
                        bq,
                        1,
                        rparams,
                    );
                } else {
                    try self.qwen4_kernels.encodeQsaSdpaPrefillGqaNaxMFlash(
                        &cmd_ctx.enc,
                        q_slice,
                        BufferSlice.whole(&qs.k_cache),
                        BufferSlice.whole(&qs.v_cache),
                        if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                        if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                        list_slice,
                        counts_slice,
                        out_slice,
                        b2s,
                        resume_ml,
                        q_len,
                        kv_len,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        pos_offset,
                        r,
                        hot_cap,
                        list_stride,
                        1,
                        rparams,
                    );
                }
                gpu_busy = true;
                step = step_end;
            }
        }
    }

    fn runMFlashDenseNaxPrefill(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        mf: *MFlashKvStore,
        mf_li: usize,
        ctx: ?*ActiveCmdEnc,
        qs: *const QsaLayerState,
        q_slice: BufferSlice,
        out_slice: BufferSlice,
        q_len: usize,
        kv_len: usize,
        pos_offset: usize,
        bq: usize,
    ) !void {
        const cfg = &self.weights.config;
        const num_groups = (q_len + bq - 1) / bq;
        const num_log_blks = (kv_len + mflash_kv.BLOCK_TOKENS - 1) / mflash_kv.BLOCK_TOKENS;
        const resume_ml = BufferSlice.whole(&self.mflash_resume_ml.?);
        const b2s = BufferSlice.whole(&qs.blk_to_slot.?);
        const hot_cap = qs.kvStrideSeq();

        if (mf.allPrefixBlocksResident(mf_li, num_log_blks)) {
            try self.qwen4_kernels.encodeQsaSdpaDensePrefillGqaNaxMFlash(
                enc,
                q_slice,
                BufferSlice.whole(&qs.k_cache),
                BufferSlice.whole(&qs.v_cache),
                if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                out_slice,
                b2s,
                resume_ml,
                q_len,
                kv_len,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
                pos_offset,
                hot_cap,
                bq,
                num_groups,
                .{},
            );
            return;
        }

        const cmd_ctx = ctx orelse return error.InvalidConfig;
        try cmd_ctx.syncAndReopen("qwen4_mflash_dnax_pre");
        if (num_log_blks <= mf.hot_blocks) {
            const stamp = mf.beginCollect();
            var cnt: usize = 0;
            mf.commitRangeCollect(stamp, &cnt, 0, num_log_blks);
            try mf.ensureBlocksResident(mf_li, mf.tmp_req_blks[0..cnt]);
            try self.qwen4_kernels.encodeQsaSdpaDensePrefillGqaNaxMFlash(
                &cmd_ctx.enc,
                q_slice,
                BufferSlice.whole(&qs.k_cache),
                BufferSlice.whole(&qs.v_cache),
                if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                out_slice,
                b2s,
                resume_ml,
                q_len,
                kv_len,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
                pos_offset,
                hot_cap,
                bq,
                num_groups,
                .{},
            );
            return;
        }

        var w_tok_start: usize = 0;
        var gpu_busy = false;
        while (w_tok_start < kv_len) {
            const w_tok_end = @min(kv_len, w_tok_start + mf.hot_tokens);
            const b_beg = w_tok_start / mflash_kv.BLOCK_TOKENS;
            const b_end = (w_tok_end - 1) / mflash_kv.BLOCK_TOKENS + 1;
            const stamp = mf.beginCollect();
            var cnt: usize = 0;
            mf.commitRangeCollect(stamp, &cnt, b_beg, b_end);
            if (gpu_busy) {
                try cmd_ctx.syncAndReopen("qwen4_mflash_dnax_step");
                gpu_busy = false;
            }
            try mf.ensureBlocksResident(mf_li, mf.tmp_req_blks[0..cnt]);

            var grp_first: usize = 0;
            while (grp_first < num_groups) : (grp_first += 1) {
                const q_last = @min(q_len, (grp_first + 1) * bq);
                const max_vk = @min(kv_len, pos_offset + q_last);
                if (max_vk > w_tok_start) break;
            }
            var grp_fin_end: usize = grp_first;
            while (grp_fin_end < num_groups) : (grp_fin_end += 1) {
                const q_last = @min(q_len, (grp_fin_end + 1) * bq);
                const max_vk = @min(kv_len, pos_offset + q_last);
                if (max_vk > w_tok_end) break;
            }

            if (grp_fin_end > grp_first) {
                try self.qwen4_kernels.encodeQsaSdpaDensePrefillGqaNaxMFlash(
                    &cmd_ctx.enc,
                    q_slice,
                    BufferSlice.whole(&qs.k_cache),
                    BufferSlice.whole(&qs.v_cache),
                    if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                    if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                    out_slice,
                    b2s,
                    resume_ml,
                    q_len,
                    kv_len,
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    pos_offset,
                    hot_cap,
                    bq,
                    grp_fin_end - grp_first,
                    .{
                        .step_start = w_tok_start,
                        .step_end = w_tok_end,
                        .resume_mode = if (w_tok_start == 0) 0 else 3,
                        .split_start = grp_first,
                    },
                );
                gpu_busy = true;
            }
            if (num_groups > grp_fin_end) {
                try self.qwen4_kernels.encodeQsaSdpaDensePrefillGqaNaxMFlash(
                    &cmd_ctx.enc,
                    q_slice,
                    BufferSlice.whole(&qs.k_cache),
                    BufferSlice.whole(&qs.v_cache),
                    if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                    if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                    out_slice,
                    b2s,
                    resume_ml,
                    q_len,
                    kv_len,
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    pos_offset,
                    hot_cap,
                    bq,
                    num_groups - grp_fin_end,
                    .{
                        .step_start = w_tok_start,
                        .step_end = w_tok_end,
                        .resume_mode = if (w_tok_start == 0) 1 else 2,
                        .split_start = grp_fin_end,
                    },
                );
                gpu_busy = true;
            }
            w_tok_start = w_tok_end;
        }
    }

    fn runMFlashSplitK(
        self: *const Qwen4MetalSession,
        enc: *ComputeEncoder,
        mf: *MFlashKvStore,
        mf_li: usize,
        ctx: ?*ActiveCmdEnc,
        flavor: QsaSplitKFlavor,
        qs: *const QsaLayerState,
        q_slice: BufferSlice,
        gate_slice: BufferSlice,
        sel_slice: BufferSlice,
        num_sel_slice: BufferSlice,
        pout_slice: BufferSlice,
        pml_slice: BufferSlice,
        out_slice: BufferSlice,
        q_len: usize,
        kv_len: usize,
        pos_offset: usize,
        max_sel: usize,
        splits: usize,
        run_merge: bool,
        flags: *QsaSplitKMergeFlags,
    ) !void {
        const cfg = &self.weights.config;
        const r = cfg.indexer_compress_ratio;
        const is_sparse = (flavor == .sparse_gqa_i8 or flavor == .sparse_general);
        const num_log_blks = (kv_len + mflash_kv.BLOCK_TOKENS - 1) / mflash_kv.BLOCK_TOKENS;

        if (mf.allPrefixBlocksResident(mf_li, num_log_blks)) {
            try self.emitMFlashSplitKStage1(
                enc,
                flavor,
                qs,
                q_slice,
                sel_slice,
                num_sel_slice,
                pout_slice,
                pml_slice,
                out_slice,
                q_len,
                kv_len,
                pos_offset,
                max_sel,
                splits,
                splits,
                q_len,
                .{},
            );
            if (run_merge) {
                try self.emitSplitKMerge(enc, pout_slice, pml_slice, gate_slice, out_slice, q_len, splits, flags);
            }
            return;
        }

        const cmd_ctx = ctx orelse return error.InvalidConfig;
        try cmd_ctx.syncAndReopen("qwen4_mflash_sk_pre");
        const num_sel_arr = if (is_sparse) (try readU32SliceFromBufSlice(num_sel_slice))[0..q_len] else &[_]u32{};
        const sel_all = if (is_sparse) try readU32SliceFromBufSlice(sel_slice) else &[_]u32{};

        var stamp = mf.beginCollect();
        var tot_cnt: usize = 0;
        var all_fit = true;
        if (is_sparse) {
            for (0..q_len) |qi| {
                const n_sel = @min(@as(usize, num_sel_arr[qi]), max_sel);
                const s_row = sel_all[qi * max_sel ..][0..n_sel];
                for (s_row) |blk| {
                    const br = qsaBlkToMFlashRange(blk, r, kv_len);
                    mf.commitRangeCollect(stamp, &tot_cnt, br.beg, br.end);
                    if (tot_cnt > mf.hot_blocks) {
                        all_fit = false;
                        break;
                    }
                }
                if (!all_fit) break;
            }
        } else {
            if (num_log_blks <= mf.hot_blocks) {
                mf.commitRangeCollect(stamp, &tot_cnt, 0, num_log_blks);
            } else {
                all_fit = false;
            }
        }

        if (all_fit) {
            try mf.ensureBlocksResident(mf_li, mf.tmp_req_blks[0..tot_cnt]);
            try self.emitMFlashSplitKStage1(
                &cmd_ctx.enc,
                flavor,
                qs,
                q_slice,
                sel_slice,
                num_sel_slice,
                pout_slice,
                pml_slice,
                out_slice,
                q_len,
                kv_len,
                pos_offset,
                max_sel,
                splits,
                splits,
                q_len,
                .{},
            );
            if (run_merge) {
                try self.emitSplitKMerge(&cmd_ctx.enc, pout_slice, pml_slice, gate_slice, out_slice, q_len, splits, flags);
            }
            return;
        }

        const q_row_bytes: u64 = @as(u64, cfg.qDim()) * @sizeOf(f32);
        const sel_row_bytes: u64 = @as(u64, max_sel) * @sizeOf(u32);
        const pout_q_stride: u64 = @as(u64, splits * cfg.num_attention_heads * cfg.head_dim) * @sizeOf(f32);
        const pml_q_stride: u64 = @as(u64, splits * cfg.num_attention_heads * 2) * @sizeOf(f32);
        var gpu_busy = false;
        var tile_blks: [64]u32 = undefined;
        var tile_cnt: usize = 0;

        for (0..q_len) |qi| {
            const qi64: u64 = @intCast(qi);
            const qi_q = sliceShift(q_slice, qi64 * q_row_bytes);
            const qi_out = sliceShift(out_slice, qi64 * q_row_bytes);
            const qi_pout = if (splits == 1) qi_out else sliceShift(pout_slice, qi64 * pout_q_stride);
            const qi_pml = sliceShift(pml_slice, qi64 * pml_q_stride);
            const qi_sel = if (is_sparse) sliceShift(sel_slice, qi64 * sel_row_bytes) else sel_slice;
            const qi_num_sel = if (is_sparse) sliceShift(num_sel_slice, qi64 * @sizeOf(u32)) else num_sel_slice;

            const valid_kv = @min(kv_len, pos_offset + qi + 1);
            const n_items: usize = if (is_sparse) @min(@as(usize, num_sel_arr[qi]), max_sel) else valid_kv;
            const items_per_split: usize = (n_items + splits - 1) / @max(@as(usize, 1), splits);
            const s_row = if (is_sparse) sel_all[qi * max_sel ..][0..n_items] else &[_]u32{};

            for (0..splits) |split_id| {
                const sb_begin = split_id * items_per_split;
                const sb_end = @min(n_items, sb_begin + items_per_split);
                if (sb_begin >= sb_end) {
                    try self.emitMFlashSplitKStage1(
                        &cmd_ctx.enc,
                        flavor,
                        qs,
                        qi_q,
                        qi_sel,
                        qi_num_sel,
                        qi_pout,
                        qi_pml,
                        qi_out,
                        1,
                        kv_len,
                        pos_offset + qi,
                        max_sel,
                        splits,
                        1,
                        q_len,
                        .{ .split_start = split_id },
                    );
                    gpu_busy = true;
                    continue;
                }

                var step = sb_begin;
                while (step < sb_end) {
                    var step_end = step;
                    var win_cnt: usize = 0;
                    if (is_sparse) {
                        stamp = mf.beginCollect();
                        while (step_end < sb_end) {
                            collectTileAddedBlocks(mf, stamp, s_row[step_end .. step_end + 1], false, r, kv_len, &tile_blks, &tile_cnt);
                            if (win_cnt + tile_cnt > mf.hot_blocks and step_end > step) break;
                            if (win_cnt + tile_cnt > mf.hot_blocks) return error.HotPoolCapacityExceeded;
                            for (tile_blks[0..tile_cnt]) |mb| {
                                mf.tmp_seen_stamp[mb] = stamp;
                                mf.tmp_req_blks[win_cnt] = mb;
                                win_cnt += 1;
                            }
                            step_end += 1;
                        }
                    } else {
                        const b_beg = step / mflash_kv.BLOCK_TOKENS;
                        const max_tok = @min(sb_end, (b_beg + mf.hot_blocks) * mflash_kv.BLOCK_TOKENS);
                        const b_end = (max_tok - 1) / mflash_kv.BLOCK_TOKENS + 1;
                        stamp = mf.beginCollect();
                        mf.commitRangeCollect(stamp, &win_cnt, b_beg, b_end);
                        step_end = max_tok;
                    }

                    const req_blks = mf.tmp_req_blks[0..win_cnt];
                    if (mf.needsSyncForEnsure(mf_li, req_blks)) {
                        if (gpu_busy) {
                            try cmd_ctx.syncAndReopen("qwen4_mflash_sk_step");
                            gpu_busy = false;
                        }
                        try mf.ensureBlocksResident(mf_li, req_blks);
                    } else {
                        try mf.ensureBlocksResident(mf_li, req_blks);
                        if (step > sb_begin) cmd_ctx.enc.memoryBarrier();
                    }

                    const mode: u32 = if (step == sb_begin and step_end >= sb_end)
                        0
                    else if (step == sb_begin)
                        1
                    else if (step_end >= sb_end)
                        3
                    else
                        2;
                    try self.emitMFlashSplitKStage1(
                        &cmd_ctx.enc,
                        flavor,
                        qs,
                        qi_q,
                        qi_sel,
                        qi_num_sel,
                        qi_pout,
                        qi_pml,
                        qi_out,
                        1,
                        kv_len,
                        pos_offset + qi,
                        max_sel,
                        splits,
                        1,
                        q_len,
                        .{
                            .step_start = step,
                            .step_end = step_end,
                            .resume_mode = mode,
                            .split_start = split_id,
                        },
                    );
                    gpu_busy = true;
                    step = step_end;
                }
            }
        }
        if (run_merge) {
            try self.emitSplitKMerge(&cmd_ctx.enc, pout_slice, pml_slice, gate_slice, out_slice, q_len, splits, flags);
        }
    }

    fn encodeDecoderLayer(
        self: *Qwen4MetalSession,
        enc: *ComputeEncoder,
        lw: *const MetalLayerWeights,
        st: *LayerState,
        layer_idx: ?usize,
        mflash_ref: ?MFlashLayerRef,
        seq_len: usize,
        pos_offset: usize,
        rope_pos_offset: usize,
        mrope: MropeSpec,
        verify_snap: ?*VerifySnapshot,
        verify_mode: VerifyMode,
        use_f16_hyper: bool,
        fused_gdn_replay_acc: usize,
        fused_gdn_replay_slot: u1,
    ) !void {
        var view = LayerStateView.fromMain(st);
        return self.encodeDecoderLayerView(
            enc,
            lw,
            &view,
            layer_idx,
            mflash_ref,
            seq_len,
            pos_offset,
            rope_pos_offset,
            mrope,
            verify_snap,
            verify_mode,
            use_f16_hyper,
            fused_gdn_replay_acc,
            fused_gdn_replay_slot,
        );
    }

    fn encodeDecoderLayerView(
        self: *Qwen4MetalSession,
        enc: *ComputeEncoder,
        lw: *const MetalLayerWeights,
        st: *LayerStateView,
        layer_idx: ?usize,
        mflash_ref: ?MFlashLayerRef,
        seq_len: usize,
        pos_offset: usize,
        rope_pos_offset: usize,
        mrope: MropeSpec,
        verify_snap: ?*VerifySnapshot,
        verify_mode: VerifyMode,
        use_f16_hyper: bool,
        fused_gdn_replay_acc: usize,
        fused_gdn_replay_slot: u1,
    ) !void {
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;

        // 1. Attention hyper-connection
        try self.encodeHcForward(enc, &lw.attn_hc, seq_len, use_f16_hyper);

        // Optional DFlash-2 hidden-state tap (runs concurrently with attention input prep, zero barrier!)
        if (self.num_tap_layers > 0) {
            if (layer_idx) |li| {
                if (self.tap_hidden_buf) |*tb| {
                    for (0..self.num_tap_layers) |ti| {
                        const match = if (self.tap_next_layer_hc)
                            (@as(usize, self.tap_layers[ti]) + 1 == li)
                        else
                            (@as(usize, self.tap_layers[ti]) == li);
                        if (match) {
                            try self.qwen38_kernels.encodeTapHiddenCopy(
                                enc,
                                BufferSlice.whole(&self.mixed_buf),
                                BufferSlice.whole(tb),
                                seq_len,
                                d,
                                self.num_tap_layers,
                                ti,
                                0,
                            );
                        }
                    }
                }
            }
        }

        // 2. GDN or QSA Full/Sparse Attention -> fused out_proj + HC inject
        switch (lw.attn) {
            .linear_attention => |*gw| {
                const gs = &st.linear_attention;
                try self.encodeHint8Prepare(enc, BufferSlice.whole(&self.mixed_buf), seq_len, d);
                enc.memoryBarrier();
                // Single-dispatch Stacked HINT8 GDN `[qkv; z; b; a]` (rotates ONCE in L2!)
                try self.encodeHint8StackedPrepared(
                    enc,
                    &gw.in_proj_bank,
                    BufferSlice.whole(&self.gdn_qkv),
                    BufferSlice.whole(&self.gdn_z),
                    BufferSlice.whole(&self.gdn_b),
                    BufferSlice.whole(&self.gdn_a),
                    seq_len,
                );
                enc.memoryBarrier();

                const gate_mode: u32 = if (cfg.output_gate_type == .sigmoid) 1 else 0;
                const can_fuse_gdn_hd128 = (cfg.linear_key_head_dim == 128 and cfg.linear_value_head_dim == 128 and cfg.linear_conv_kernel_dim == 4);
                const can_dvsplit_m1_inline = can_fuse_gdn_hd128 and !use_f16_hyper and ((cfg.gdnValueDim() % HINT8_BLOCK_SIZE) == 0);
                var gdn_injected = false;
                if (verify_mode == .ping_pong_m2) {
                    if (can_fuse_gdn_hd128) {
                        // Fused Conv1d(K=4)+SiLU + 2-Pass `S_cur` Ping-Pong GDN Step (kills 30 barriers + -120 MB DRAM!)
                        try self.qwen4_kernels.encodeGdnConvStepM2PingPongHd128(
                            enc,
                            BufferSlice.whole(&self.gdn_qkv),
                            BufferSlice.whole(&gw.conv1d_weight),
                            BufferSlice.whole(gs.cur_conv),
                            BufferSlice.whole(gs.next_conv1),
                            BufferSlice.whole(gs.next_conv2.?),
                            BufferSlice.whole(&self.gdn_z),
                            BufferSlice.whole(&self.gdn_a),
                            BufferSlice.whole(&self.gdn_b),
                            BufferSlice.whole(&gw.a_log),
                            BufferSlice.whole(&gw.dt_bias),
                            BufferSlice.whole(&gw.norm_weight),
                            BufferSlice.whole(gs.cur_ssm),
                            BufferSlice.whole(gs.alt_ssm.?),
                            BufferSlice.whole(&self.gdn_out),
                            cfg.linear_num_key_heads,
                            cfg.linear_num_value_heads,
                            cfg.rms_norm_eps,
                            gate_mode,
                        );
                    } else {
                        try self.qwen4_kernels.encodeGdnConv1dSiluM2PingPong(
                            enc,
                            BufferSlice.whole(&self.gdn_qkv),
                            BufferSlice.whole(&gw.conv1d_weight),
                            BufferSlice.whole(gs.cur_conv),
                            BufferSlice.whole(gs.next_conv1),
                            BufferSlice.whole(&self.gdn_qkv_conv),
                            cfg.gdnConvDim(),
                            cfg.linear_conv_kernel_dim,
                        );
                        enc.memoryBarrier();
                        try self.qwen4_kernels.encodeGdnStepM2PingPong(
                            enc,
                            BufferSlice.whole(&self.gdn_qkv_conv),
                            BufferSlice.whole(&self.gdn_z),
                            BufferSlice.whole(&self.gdn_a),
                            BufferSlice.whole(&self.gdn_b),
                            BufferSlice.whole(&gw.a_log),
                            BufferSlice.whole(&gw.dt_bias),
                            BufferSlice.whole(&gw.norm_weight),
                            BufferSlice.whole(gs.cur_ssm),
                            BufferSlice.whole(gs.alt_ssm.?),
                            BufferSlice.whole(&self.gdn_out),
                            cfg.linear_num_key_heads,
                            cfg.linear_num_value_heads,
                            cfg.linear_key_head_dim,
                            cfg.linear_value_head_dim,
                            cfg.rms_norm_eps,
                            gate_mode,
                        );
                    }
                } else if (verify_mode == .ping_pong_multi) {
                    const vs = verify_snap.?;
                    const gi = vs.layer_to_gdn[layer_idx.?].?;
                    const w_slot = vs.cap_active;
                    const r_slot = fused_gdn_replay_slot;
                    if (can_fuse_gdn_hd128) {
                        try self.qwen4_kernels.encodeGdnConvStepMultiPingPongHd128WithReplay(
                            enc,
                            BufferSlice.whole(&self.gdn_qkv),
                            BufferSlice.whole(&gw.conv1d_weight),
                            BufferSlice.whole(gs.cur_conv),
                            BufferSlice.whole(gs.next_conv1),
                            BufferSlice.whole(&self.gdn_z),
                            BufferSlice.whole(&self.gdn_a),
                            BufferSlice.whole(&self.gdn_b),
                            BufferSlice.whole(&gw.a_log),
                            BufferSlice.whole(&gw.dt_bias),
                            BufferSlice.whole(&gw.norm_weight),
                            BufferSlice.whole(gs.cur_ssm),
                            BufferSlice.whole(gs.alt_ssm.?),
                            BufferSlice.whole(&self.gdn_out),
                            BufferSlice.whole(&vs.capture_qkv_in[gi]),
                            BufferSlice.whole(&vs.capture_sk[w_slot][gi]),
                            BufferSlice.whole(&vs.capture_delta[w_slot][gi]),
                            BufferSlice.whole(&vs.capture_decay[w_slot][gi]),
                            BufferSlice.whole(&vs.capture_sk[r_slot][gi]),
                            BufferSlice.whole(&vs.capture_delta[r_slot][gi]),
                            BufferSlice.whole(&vs.capture_decay[r_slot][gi]),
                            fused_gdn_replay_acc,
                            seq_len,
                            cfg.linear_num_key_heads,
                            cfg.linear_num_value_heads,
                            cfg.rms_norm_eps,
                            gate_mode,
                        );
                    } else {
                        try self.qwen4_kernels.encodeGdnConv1dSiluMultiPingPong(
                            enc,
                            BufferSlice.whole(&self.gdn_qkv),
                            BufferSlice.whole(&gw.conv1d_weight),
                            BufferSlice.whole(gs.cur_conv),
                            BufferSlice.whole(gs.next_conv1),
                            BufferSlice.whole(&self.gdn_qkv_conv),
                            BufferSlice.whole(&vs.capture_qkv_in[gi]),
                            seq_len,
                            cfg.gdnConvDim(),
                            cfg.linear_conv_kernel_dim,
                        );
                        enc.memoryBarrier();
                        try self.qwen4_kernels.encodeGdnStepMultiPingPong(
                            enc,
                            BufferSlice.whole(&self.gdn_qkv_conv),
                            BufferSlice.whole(&self.gdn_z),
                            BufferSlice.whole(&self.gdn_a),
                            BufferSlice.whole(&self.gdn_b),
                            BufferSlice.whole(&gw.a_log),
                            BufferSlice.whole(&gw.dt_bias),
                            BufferSlice.whole(&gw.norm_weight),
                            BufferSlice.whole(gs.cur_ssm),
                            BufferSlice.whole(gs.alt_ssm.?),
                            BufferSlice.whole(&self.gdn_out),
                            BufferSlice.whole(&vs.capture_sk[w_slot][gi]),
                            BufferSlice.whole(&vs.capture_delta[w_slot][gi]),
                            BufferSlice.whole(&vs.capture_decay[w_slot][gi]),
                            seq_len,
                            cfg.linear_num_key_heads,
                            cfg.linear_num_value_heads,
                            cfg.linear_key_head_dim,
                            cfg.linear_value_head_dim,
                            cfg.rms_norm_eps,
                            gate_mode,
                        );
                    }
                } else if (seq_len == 1 and can_dvsplit_m1_inline) {
                    // 128-TG dv-split 1-pass `s_reg[32]` M=1 GDN (100% 40-core saturation + optional fused SSM replay!)
                    // followed directly by 256-TG fused RMSNorm + gate(z) + inline FWHT-256 + `out_proj` + HC inject!
                    const rep_sk = if (fused_gdn_replay_acc > 0)
                        BufferSlice.whole(&self.verify_snap.?.capture_sk[fused_gdn_replay_slot][self.verify_snap.?.layer_to_gdn[layer_idx.?].?])
                    else
                        BufferSlice.whole(&self.gdn_out);
                    const rep_delta = if (fused_gdn_replay_acc > 0)
                        BufferSlice.whole(&self.verify_snap.?.capture_delta[fused_gdn_replay_slot][self.verify_snap.?.layer_to_gdn[layer_idx.?].?])
                    else
                        BufferSlice.whole(&self.gdn_out);
                    const rep_decay = if (fused_gdn_replay_acc > 0)
                        BufferSlice.whole(&self.verify_snap.?.capture_decay[fused_gdn_replay_slot][self.verify_snap.?.layer_to_gdn[layer_idx.?].?])
                    else
                        BufferSlice.whole(&self.gdn_out);
                    try self.qwen4_kernels.encodeGdnConvStepM1Hd128DvSplit(
                        enc,
                        BufferSlice.whole(&self.gdn_qkv),
                        BufferSlice.whole(&gw.conv1d_weight),
                        BufferSlice.whole(gs.cur_conv),
                        BufferSlice.whole(gs.next_conv1),
                        BufferSlice.whole(&self.gdn_a),
                        BufferSlice.whole(&self.gdn_b),
                        BufferSlice.whole(&gw.a_log),
                        BufferSlice.whole(&gw.dt_bias),
                        BufferSlice.whole(gs.cur_ssm),
                        BufferSlice.whole(&self.gdn_out),
                        rep_sk,
                        rep_delta,
                        rep_decay,
                        fused_gdn_replay_acc,
                        cfg.linear_num_key_heads,
                        cfg.linear_num_value_heads,
                        cfg.rms_norm_eps,
                        gate_mode,
                    );
                    gs.advanceConv();
                    enc.memoryBarrier();
                    // 16-TG L2-resident RMSNorm + gate(z) + FWHT-256 (rotates ONCE!) -> zero-barrier `out_proj` + HC inject!
                    try self.qwen4_kernels.encodeGdnNormGateRotateH8(
                        enc,
                        BufferSlice.whole(&self.gdn_out),
                        BufferSlice.whole(&self.gdn_z),
                        BufferSlice.whole(&gw.norm_weight),
                        BufferSlice.whole(&self.x_rot_buf),
                        cfg.gdnValueDim(),
                        gate_mode,
                        cfg.rms_norm_eps,
                    );
                    enc.memoryBarrier();
                    try self.qwen4_kernels.encodeH8MvHcInject(
                        enc,
                        BufferSlice.whole(&self.x_rot_buf),
                        gw.out_proj.weightsSlice(),
                        gw.out_proj.scalesSlice(),
                        BufferSlice.whole(&self.hc_inject),
                        BufferSlice.whole(&self.hyper_buf),
                        gw.out_proj.rows_per_expert,
                        gw.out_proj.cols,
                        hc,
                    );
                    enc.memoryBarrier();
                    gdn_injected = true;
                } else if (seq_len == 1 and can_fuse_gdn_hd128) {
                    // Fused M=1 Conv1d(K=4)+SiLU + GDN Step (race-free curConv -> nextConv1, kills 30 barriers!)
                    try self.qwen4_kernels.encodeGdnConvStepM1Hd128(
                        enc,
                        BufferSlice.whole(&self.gdn_qkv),
                        BufferSlice.whole(&gw.conv1d_weight),
                        BufferSlice.whole(gs.cur_conv),
                        BufferSlice.whole(gs.next_conv1),
                        BufferSlice.whole(&self.gdn_z),
                        BufferSlice.whole(&self.gdn_a),
                        BufferSlice.whole(&self.gdn_b),
                        BufferSlice.whole(&gw.a_log),
                        BufferSlice.whole(&gw.dt_bias),
                        BufferSlice.whole(&gw.norm_weight),
                        BufferSlice.whole(gs.cur_ssm),
                        BufferSlice.whole(&self.gdn_out),
                        cfg.linear_num_key_heads,
                        cfg.linear_num_value_heads,
                        cfg.rms_norm_eps,
                        gate_mode,
                    );
                    gs.advanceConv();
                } else {
                    if (seq_len >= 16) {
                        try self.qwen4_kernels.encodeGdnConv1dSiluPrefill(
                            enc,
                            BufferSlice.whole(&self.gdn_qkv),
                            BufferSlice.whole(&gw.conv1d_weight),
                            BufferSlice.whole(gs.cur_conv),
                            BufferSlice.whole(&self.gdn_qkv_conv),
                            seq_len,
                            cfg.gdnConvDim(),
                            cfg.linear_conv_kernel_dim,
                        );
                    } else {
                        try self.qwen38_kernels.encodeGdnConv1dSilu(
                            enc,
                            BufferSlice.whole(&self.gdn_qkv),
                            BufferSlice.whole(&gw.conv1d_weight),
                            BufferSlice.whole(gs.cur_conv),
                            BufferSlice.whole(&self.gdn_qkv_conv),
                            seq_len,
                            cfg.gdnConvDim(),
                            cfg.linear_conv_kernel_dim,
                        );
                    }
                    enc.memoryBarrier();

                    const use_wy64 = self.scfg.use_wy64_prefill and seq_len >= 16 and
                        cfg.linear_key_head_dim == 128 and cfg.linear_value_head_dim == 128;
                    if (use_wy64) {
                        try self.fast_kernels.encodeGdnPrefillWy64Hd128F32WithGate(
                            enc,
                            BufferSlice.whole(&self.gdn_qkv_conv),
                            BufferSlice.whole(&self.gdn_z),
                            BufferSlice.whole(&self.gdn_a),
                            BufferSlice.whole(&self.gdn_b),
                            BufferSlice.whole(&gw.a_log),
                            BufferSlice.whole(&gw.dt_bias),
                            BufferSlice.whole(&gw.norm_weight),
                            BufferSlice.whole(gs.cur_ssm),
                            BufferSlice.whole(&self.gdn_out),
                            seq_len,
                            cfg.linear_num_key_heads,
                            cfg.linear_num_value_heads,
                            cfg.rms_norm_eps,
                            gate_mode,
                        );
                    } else {
                        try self.qwen38_kernels.encodeGdnStepOrPrefillWithGate(
                            enc,
                            BufferSlice.whole(&self.gdn_qkv_conv),
                            BufferSlice.whole(&self.gdn_z),
                            BufferSlice.whole(&self.gdn_a),
                            BufferSlice.whole(&self.gdn_b),
                            BufferSlice.whole(&gw.a_log),
                            BufferSlice.whole(&gw.dt_bias),
                            BufferSlice.whole(&gw.norm_weight),
                            BufferSlice.whole(gs.cur_ssm),
                            BufferSlice.whole(&self.gdn_out),
                            seq_len,
                            cfg.linear_num_key_heads,
                            cfg.linear_num_value_heads,
                            cfg.linear_key_head_dim,
                            cfg.linear_value_head_dim,
                            cfg.rms_norm_eps,
                            seq_len >= 8,
                            gate_mode,
                        );
                    }
                }
                if (!gdn_injected) {
                    enc.memoryBarrier();
                    try self.encodeOutProjAndHcInject(enc, BufferSlice.whole(&self.gdn_out), &gw.out_proj, seq_len, use_f16_hyper);
                }
            },
            .full_attention => |*aw| {
                const qs = st.full_attention;
                const kv_len = pos_offset + seq_len;

                try self.encodeHint8Prepare(enc, BufferSlice.whole(&self.mixed_buf), seq_len, d);
                enc.memoryBarrier();
                // Single-dispatch Stacked HINT8 QSA `[q; k; v; idx_qk]` (rotates ONCE in L2!)
                try self.encodeHint8StackedPrepared(
                    enc,
                    &aw.qkv_idx_bank,
                    BufferSlice.whole(&self.q_gate_buf),
                    BufferSlice.whole(&self.k_buf),
                    BufferSlice.whole(&self.v_buf),
                    BufferSlice.whole(&self.idx_qk_buf),
                    seq_len,
                );
                enc.memoryBarrier();

                const can_fuse_prep_k_i8 = (qs.kv_precision == .i8 and cfg.head_dim == 256 and cfg.rotaryDim() == 64);
                var defer_fused_kvw = false;
                if (mflash_ref) |mr| {
                    if (seq_len > 0) {
                        const wb = pos_offset / mflash_kv.BLOCK_TOKENS;
                        const we = (kv_len - 1) / mflash_kv.BLOCK_TOKENS + 1;
                        if (we - wb > mr.store.hot_blocks or mr.store.needsSyncForWrite(mr.layer_idx, wb, we)) {
                            if (can_fuse_prep_k_i8) defer_fused_kvw = true;
                        } else {
                            try mr.store.prepareBlocksForWrite(mr.layer_idx, wb, we);
                        }
                    }
                }
                const run_inline_fused_kvw = can_fuse_prep_k_i8 and !defer_fused_kvw;
                const r = cfg.indexer_compress_ratio;
                const tail_len = pos_offset % r;
                const total_raw = tail_len + seq_len;
                const first_blk = pos_offset / r;
                const end_blk = kv_len / r;
                const num_new_blks = if (end_blk > first_blk) end_blk - first_blk else 0;
                const new_tail_len = total_raw % r;

                // Q RMSNorm + M-RoPE + K-prep/KV-write + Indexer prep (all concurrent!)
                try self.qwen4_kernels.encodeQsaPrepQ(
                    enc,
                    BufferSlice.whole(&self.q_gate_buf),
                    BufferSlice.whole(&aw.q_norm),
                    BufferSlice.whole(&self.q_buf),
                    BufferSlice.whole(&self.gate_buf),
                    seq_len,
                    cfg.num_attention_heads,
                    cfg.head_dim,
                    cfg.rotaryDim(),
                    rope_pos_offset,
                    cfg.rope_theta,
                    cfg.rms_norm_eps,
                    mrope,
                );
                if (run_inline_fused_kvw) {
                    try self.writeQsaKvSlice(
                        enc,
                        aw,
                        qs,
                        BufferSlice.whole(&self.k_buf),
                        BufferSlice.whole(&self.v_buf),
                        seq_len,
                        pos_offset,
                        rope_pos_offset,
                        mrope,
                        true,
                    );
                } else if (!can_fuse_prep_k_i8) {
                    try self.qwen4_kernels.encodeQsaPrepK(
                        enc,
                        BufferSlice.whole(&self.k_buf),
                        BufferSlice.whole(&aw.k_norm),
                        seq_len,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        cfg.rotaryDim(),
                        rope_pos_offset,
                        cfg.rope_theta,
                        cfg.rms_norm_eps,
                        mrope,
                    );
                }
                if (tail_len > 0) {
                    try self.qwen4_kernels.encodeCopyF16Rows(
                        enc,
                        BufferSlice.whole(qs.curTail()),
                        BufferSlice.whole(&self.idx_raw_k_scratch),
                        0,
                        0,
                        tail_len,
                        cfg.indexer_head_dim,
                    );
                }
                try self.qwen4_kernels.encodeQsaIndexerPrep(
                    enc,
                    BufferSlice.whole(&self.idx_qk_buf),
                    BufferSlice.whole(&aw.indexer_q_norm),
                    BufferSlice.whole(&self.idx_q_buf),
                    BufferSlice.whole(&self.idx_raw_k_scratch),
                    seq_len,
                    cfg.indexer_n_heads,
                    cfg.indexer_head_dim,
                    cfg.rotaryDim(),
                    tail_len,
                    rope_pos_offset,
                    cfg.rope_theta,
                    cfg.rms_norm_eps,
                    mrope,
                );
                enc.memoryBarrier();

                if (!run_inline_fused_kvw) {
                    try self.runQsaKvWrite(
                        enc,
                        mflash_ref,
                        aw,
                        qs,
                        BufferSlice.whole(&self.k_buf),
                        BufferSlice.whole(&self.v_buf),
                        seq_len,
                        pos_offset,
                        rope_pos_offset,
                        mrope,
                        can_fuse_prep_k_i8,
                    );
                }
                if (num_new_blks > 0) {
                    try self.qwen4_kernels.encodeQsaUpdateBlockKeys(
                        enc,
                        BufferSlice.whole(&self.idx_raw_k_scratch),
                        BufferSlice.whole(&aw.indexer_k_norm),
                        BufferSlice.whole(&qs.idx_block_k),
                        cfg.indexer_head_dim,
                        cfg.rotaryDim(),
                        r,
                        first_blk,
                        num_new_blks,
                        cfg.rope_theta,
                        cfg.rms_norm_eps,
                    );
                }
                if (verify_mode == .ping_pong_m2) {
                    if (new_tail_len > 0) {
                        try self.qwen4_kernels.encodeCopyF16Rows(
                            enc,
                            BufferSlice.whole(&self.idx_raw_k_scratch),
                            BufferSlice.whole(qs.altTail()),
                            num_new_blks * r,
                            0,
                            new_tail_len,
                            cfg.indexer_head_dim,
                        );
                    } else if (r > 1) {
                        // acc == 2 needs 0 tail rows, while acc == 1 needs the (r - 1) rows of pos_offset + 1
                        try self.qwen4_kernels.encodeCopyF16Rows(
                            enc,
                            BufferSlice.whole(&self.idx_raw_k_scratch),
                            BufferSlice.whole(qs.altTail()),
                            (num_new_blks - 1) * r,
                            0,
                            r - 1,
                            cfg.indexer_head_dim,
                        );
                    }
                } else if (verify_mode == .ping_pong_multi) {
                    if (new_tail_len > 0) {
                        try self.qwen4_kernels.encodeCopyF16Rows(
                            enc,
                            BufferSlice.whole(&self.idx_raw_k_scratch),
                            BufferSlice.whole(qs.altTail()),
                            num_new_blks * r,
                            0,
                            new_tail_len,
                            cfg.indexer_head_dim,
                        );
                    }
                    if (verify_snap) |vs| {
                        if (layer_idx) |li_val| {
                            if (vs.layer_to_qsa[li_val]) |qi| {
                                try self.qwen4_kernels.encodeCopyF16Rows(
                                    enc,
                                    BufferSlice.whole(&self.idx_raw_k_scratch),
                                    BufferSlice.whole(&vs.capture_idx_raw_k[qi]),
                                    tail_len,
                                    0,
                                    seq_len,
                                    cfg.indexer_head_dim,
                                );
                            }
                        }
                    }
                } else {
                    if (new_tail_len > 0) {
                        try self.qwen4_kernels.encodeCopyF16Rows(
                            enc,
                            BufferSlice.whole(&self.idx_raw_k_scratch),
                            BufferSlice.whole(qs.altTail()),
                            num_new_blks * r,
                            0,
                            new_tail_len,
                            cfg.indexer_head_dim,
                        );
                    }
                    qs.tail_active ^= 1;
                }
                if (!run_inline_fused_kvw or num_new_blks > 0 or new_tail_len > 0 or verify_mode != .none) {
                    enc.memoryBarrier();
                }

                const can_fuse_merge_gate_fwht = !use_f16_hyper and !self.useW8A8Nax(seq_len) and seq_len <= 8 and
                    cfg.head_dim == 256 and (cfg.qDim() % HINT8_BLOCK_SIZE) == 0;
                const can_fuse_merge_gate_fwht_i8 = self.useW8A8Nax(seq_len) and seq_len <= 8 and
                    (cfg.qDim() % HINT8_BLOCK_SIZE) == 0 and
                    self.qwen4_kernels.canUseQsaSdpaSplitKMergeGateFwhtI8(cfg.num_attention_heads, cfg.head_dim);
                var merge_flags = QsaSplitKMergeFlags{
                    .can_fuse_fwht = can_fuse_merge_gate_fwht,
                    .can_fuse_fwht_i8 = can_fuse_merge_gate_fwht_i8,
                };

                const use_qsa_sparse = kv_len > cfg.indexer_budget;
                if (use_qsa_sparse) {
                    const max_complete = kv_len / r;
                    if (seq_len <= QSA_TOPK_MULTI_MAX_M and max_complete > 8192 and cfg.indexerBlockTopK() <= 512) {
                        if (max_complete > 0) {
                            try self.qwen4_kernels.encodeQsaScoreBlocksOnly(
                                enc,
                                BufferSlice.whole(&self.idx_q_buf),
                                BufferSlice.whole(&qs.idx_block_k),
                                BufferSlice.whole(&self.idx_scores_buf),
                                seq_len,
                                cfg.indexer_n_heads,
                                cfg.indexer_head_dim,
                                r,
                                cfg.indexerBlockTopK(),
                                pos_offset,
                                kv_len,
                            );
                            enc.memoryBarrier();
                        }
                        try self.qwen4_kernels.encodeQsaSelectTopkMulti(
                            enc,
                            BufferSlice.whole(&self.idx_scores_buf),
                            BufferSlice.whole(&self.qsa_topk_part_blks),
                            BufferSlice.whole(&self.qsa_topk_part_scores),
                            BufferSlice.whole(&self.qsa_topk_part_counts),
                            BufferSlice.whole(&self.idx_sel_buf),
                            BufferSlice.whole(&self.idx_num_sel_buf),
                            seq_len,
                            cfg.indexer_n_heads,
                            cfg.indexer_head_dim,
                            r,
                            cfg.indexerBlockTopK(),
                            pos_offset,
                            kv_len,
                        );
                        enc.memoryBarrier();
                    } else {
                        const idx_q_row_bytes: u64 = @as(u64, cfg.indexer_n_heads * cfg.indexer_head_dim) * @sizeOf(f32);
                        const sel_row_bytes: u64 = @as(u64, cfg.indexerBlockTopK() + 1) * @sizeOf(u32);
                        const score_tile_cap = @min(self.max_batch, QSA_SCORE_TILE);
                        var q_off: usize = 0;
                        while (q_off < seq_len) {
                            const q_len = nextQsaScoreTileLen(seq_len - q_off, score_tile_cap);
                            const q_off64: u64 = @intCast(q_off);
                            if (max_complete > 0) {
                                try self.qwen4_kernels.encodeQsaScoreBlocksOnly(
                                    enc,
                                    BufferSlice.at(&self.idx_q_buf, q_off64 * idx_q_row_bytes),
                                    BufferSlice.whole(&qs.idx_block_k),
                                    BufferSlice.whole(&self.idx_scores_buf),
                                    q_len,
                                    cfg.indexer_n_heads,
                                    cfg.indexer_head_dim,
                                    r,
                                    cfg.indexerBlockTopK(),
                                    pos_offset + q_off,
                                    kv_len,
                                );
                                enc.memoryBarrier();
                            }
                            try self.qwen4_kernels.encodeQsaSelectTopkOnly(
                                enc,
                                BufferSlice.whole(&self.idx_scores_buf),
                                BufferSlice.at(&self.idx_sel_buf, q_off64 * sel_row_bytes),
                                BufferSlice.at(&self.idx_num_sel_buf, q_off64 * @sizeOf(u32)),
                                q_len,
                                cfg.indexer_n_heads,
                                cfg.indexer_head_dim,
                                r,
                                cfg.indexerBlockTopK(),
                                pos_offset + q_off,
                                kv_len,
                            );
                            enc.memoryBarrier();
                            q_off += q_len;
                        }
                    }

                    const max_sel = cfg.indexerBlockTopK() + 1;
                    const qsa_bq = Qwen4KernelLib.qsaBatchedQFactor(cfg.num_attention_heads, cfg.num_key_value_heads);
                    if (mflash_ref) |mr| {
                        const mf = mr.store;
                        if (seq_len > 8 and (kv_len <= mf.hot_tokens or mf.hot_blocks >= (16 / r)) and self.qwen4_kernels.canUseQsaSdpaPrefillGqaNaxBq4MFlash(
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            cfg.indexer_compress_ratio,
                            max_sel,
                            qs.kv_precision == .i8,
                        )) {
                            try self.qwen4_kernels.encodeQsaBuildBlockUnion(
                                enc,
                                BufferSlice.whole(&self.idx_sel_buf),
                                BufferSlice.whole(&self.idx_num_sel_buf),
                                BufferSlice.whole(&self.qsa_union_blks),
                                BufferSlice.whole(&self.qsa_union_counts),
                                seq_len,
                                max_sel,
                                qsa_bq,
                            );
                            enc.memoryBarrier();
                            try self.runMFlashSparseNaxPrefill(
                                enc,
                                mf,
                                mr.layer_idx,
                                mr.cmd_ctx,
                                qs,
                                BufferSlice.whole(&self.q_buf),
                                BufferSlice.whole(&self.qsa_union_blks),
                                BufferSlice.whole(&self.qsa_union_counts),
                                BufferSlice.whole(&self.attn_out),
                                seq_len,
                                kv_len,
                                pos_offset,
                                qsa_bq * max_sel,
                                qsa_bq,
                                true,
                            );
                        } else if (seq_len > 8 and (kv_len <= mf.hot_tokens or mf.hot_blocks >= (32 / r)) and self.qwen4_kernels.canUseQsaSdpaPrefillGqaNaxMFlash(
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            cfg.indexer_compress_ratio,
                            qs.kv_precision == .i8,
                        )) {
                            try self.runMFlashSparseNaxPrefill(
                                enc,
                                mf,
                                mr.layer_idx,
                                mr.cmd_ctx,
                                qs,
                                BufferSlice.whole(&self.q_buf),
                                BufferSlice.whole(&self.idx_sel_buf),
                                BufferSlice.whole(&self.idx_num_sel_buf),
                                BufferSlice.whole(&self.attn_out),
                                seq_len,
                                kv_len,
                                pos_offset,
                                max_sel,
                                1,
                                false,
                            );
                        } else if (seq_len <= 8 and Qwen4KernelLib.canUseQsaSdpaSplitKGqa2I8(
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            qs.kv_precision == .i8,
                        )) {
                            const splits: usize = if (seq_len <= 4) 16 else QSA_DECODE_SPLITS;
                            try self.runMFlashSplitK(
                                enc,
                                mf,
                                mr.layer_idx,
                                mr.cmd_ctx,
                                .sparse_gqa_i8,
                                qs,
                                BufferSlice.whole(&self.q_buf),
                                BufferSlice.whole(&self.gate_buf),
                                BufferSlice.whole(&self.idx_sel_buf),
                                BufferSlice.whole(&self.idx_num_sel_buf),
                                BufferSlice.whole(&self.sdpa_partial_out),
                                BufferSlice.whole(&self.sdpa_partial_ml),
                                BufferSlice.whole(&self.attn_out),
                                seq_len,
                                kv_len,
                                pos_offset,
                                max_sel,
                                splits,
                                true,
                                &merge_flags,
                            );
                        } else {
                            const splits: usize = if (seq_len <= 8) QSA_DECODE_SPLITS else 1;
                            try self.runMFlashSplitK(
                                enc,
                                mf,
                                mr.layer_idx,
                                mr.cmd_ctx,
                                .sparse_general,
                                qs,
                                BufferSlice.whole(&self.q_buf),
                                BufferSlice.whole(&self.gate_buf),
                                BufferSlice.whole(&self.idx_sel_buf),
                                BufferSlice.whole(&self.idx_num_sel_buf),
                                BufferSlice.whole(&self.sdpa_partial_out),
                                BufferSlice.whole(&self.sdpa_partial_ml),
                                BufferSlice.whole(&self.attn_out),
                                seq_len,
                                kv_len,
                                pos_offset,
                                max_sel,
                                splits,
                                true,
                                &merge_flags,
                            );
                        }
                    } else if (seq_len > 8 and self.qwen4_kernels.canUseQsaSdpaPrefillGqaNaxBq4(
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        cfg.indexer_compress_ratio,
                        max_sel,
                        qs.kv_precision == .i8,
                    )) {
                        try self.qwen4_kernels.encodeQsaBuildBlockUnion(
                            enc,
                            BufferSlice.whole(&self.idx_sel_buf),
                            BufferSlice.whole(&self.idx_num_sel_buf),
                            BufferSlice.whole(&self.qsa_union_blks),
                            BufferSlice.whole(&self.qsa_union_counts),
                            seq_len,
                            max_sel,
                            qsa_bq,
                        );
                        enc.memoryBarrier();
                        try self.qwen4_kernels.encodeQsaSdpaPrefillGqaNaxBq4(
                            enc,
                            BufferSlice.whole(&self.q_buf),
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                            if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                            BufferSlice.whole(&self.qsa_union_blks),
                            BufferSlice.whole(&self.qsa_union_counts),
                            BufferSlice.whole(&self.attn_out),
                            seq_len,
                            kv_len,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            pos_offset,
                            cfg.indexer_compress_ratio,
                            qs.padded_seq,
                            qsa_bq * max_sel,
                            qsa_bq,
                        );
                    } else if (seq_len > 8 and self.qwen4_kernels.canUseQsaSdpaPrefillGqaNax(
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        cfg.indexer_compress_ratio,
                        qs.kv_precision == .i8,
                    )) {
                        try self.qwen4_kernels.encodeQsaSdpaPrefillGqaNax(
                            enc,
                            BufferSlice.whole(&self.q_buf),
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                            if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                            BufferSlice.whole(&self.idx_sel_buf),
                            BufferSlice.whole(&self.idx_num_sel_buf),
                            BufferSlice.whole(&self.attn_out),
                            seq_len,
                            kv_len,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            pos_offset,
                            cfg.indexer_compress_ratio,
                            qs.padded_seq,
                            max_sel,
                        );
                    } else if (seq_len <= 8 and Qwen4KernelLib.canUseQsaSdpaSplitKGqa2I8(
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        qs.kv_precision == .i8,
                    )) {
                        const splits: usize = if (seq_len <= 4) 16 else QSA_DECODE_SPLITS;
                        try self.qwen4_kernels.encodeQsaSdpaSplitKGqaI8Stage1(
                            enc,
                            BufferSlice.whole(&self.q_buf),
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            BufferSlice.whole(&qs.k_scales.?),
                            BufferSlice.whole(&qs.v_scales.?),
                            BufferSlice.whole(&self.idx_sel_buf),
                            BufferSlice.whole(&self.idx_num_sel_buf),
                            BufferSlice.whole(&self.sdpa_partial_out),
                            BufferSlice.whole(&self.sdpa_partial_ml),
                            BufferSlice.whole(&self.attn_out),
                            seq_len,
                            kv_len,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            pos_offset,
                            cfg.indexer_compress_ratio,
                            qs.padded_seq,
                            max_sel,
                            splits,
                        );
                        if (splits > 1) {
                            try self.emitSplitKMerge(
                                enc,
                                BufferSlice.whole(&self.sdpa_partial_out),
                                BufferSlice.whole(&self.sdpa_partial_ml),
                                BufferSlice.whole(&self.gate_buf),
                                BufferSlice.whole(&self.attn_out),
                                seq_len,
                                splits,
                                &merge_flags,
                            );
                        }
                    } else {
                        const splits: usize = if (seq_len <= 8) QSA_DECODE_SPLITS else 1;
                        try self.qwen4_kernels.encodeQsaSdpaSplitKStage1(
                            enc,
                            BufferSlice.whole(&self.q_buf),
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                            if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                            BufferSlice.whole(&self.idx_sel_buf),
                            BufferSlice.whole(&self.idx_num_sel_buf),
                            BufferSlice.whole(&self.sdpa_partial_out),
                            BufferSlice.whole(&self.sdpa_partial_ml),
                            BufferSlice.whole(&self.attn_out),
                            seq_len,
                            kv_len,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            pos_offset,
                            cfg.indexer_compress_ratio,
                            qs.padded_seq,
                            max_sel,
                            splits,
                        );
                        if (splits > 1) {
                            try self.emitSplitKMerge(
                                enc,
                                BufferSlice.whole(&self.sdpa_partial_out),
                                BufferSlice.whole(&self.sdpa_partial_ml),
                                BufferSlice.whole(&self.gate_buf),
                                BufferSlice.whole(&self.attn_out),
                                seq_len,
                                splits,
                                &merge_flags,
                            );
                        }
                    }
                } else if (seq_len > 8) {
                    if (mflash_ref) |mr| {
                        const mf = mr.store;
                        if (self.qwen4_kernels.canUseQsaSdpaDensePrefillGqaNaxMFlash(
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            qs.kv_precision == .i8,
                        )) {
                            const qsa_bq = Qwen4KernelLib.qsaBatchedQFactor(cfg.num_attention_heads, cfg.num_key_value_heads);
                            try self.runMFlashDenseNaxPrefill(
                                enc,
                                mf,
                                mr.layer_idx,
                                mr.cmd_ctx,
                                qs,
                                BufferSlice.whole(&self.q_buf),
                                BufferSlice.whole(&self.attn_out),
                                seq_len,
                                kv_len,
                                pos_offset,
                                qsa_bq,
                            );
                        } else {
                            try self.runMFlashSplitK(
                                enc,
                                mf,
                                mr.layer_idx,
                                mr.cmd_ctx,
                                if (qs.kv_precision == .i8) .dense_i8 else .dense_f32,
                                qs,
                                BufferSlice.whole(&self.q_buf),
                                BufferSlice.whole(&self.gate_buf),
                                BufferSlice.whole(&self.idx_sel_buf),
                                BufferSlice.whole(&self.idx_num_sel_buf),
                                BufferSlice.whole(&self.sdpa_partial_out),
                                BufferSlice.whole(&self.sdpa_partial_ml),
                                BufferSlice.whole(&self.attn_out),
                                seq_len,
                                kv_len,
                                pos_offset,
                                0,
                                1,
                                true,
                                &merge_flags,
                            );
                        }
                    } else if (self.qwen4_kernels.canUseQsaSdpaDensePrefillGqaNax(
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        qs.kv_precision == .i8,
                    )) {
                        const qsa_bq = Qwen4KernelLib.qsaBatchedQFactor(cfg.num_attention_heads, cfg.num_key_value_heads);
                        try self.qwen4_kernels.encodeQsaSdpaDensePrefillGqaNax(
                            enc,
                            BufferSlice.whole(&self.q_buf),
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                            if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                            BufferSlice.whole(&self.attn_out),
                            seq_len,
                            kv_len,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            pos_offset,
                            qs.padded_seq,
                            qsa_bq,
                        );
                    } else if (qs.kv_precision == .i8) {
                        try self.qwen4_kernels.encodeQsaSdpaDenseSplitKI8(
                            enc,
                            BufferSlice.whole(&self.q_buf),
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            BufferSlice.whole(&qs.k_scales.?),
                            BufferSlice.whole(&qs.v_scales.?),
                            BufferSlice.whole(&self.sdpa_partial_out),
                            BufferSlice.whole(&self.sdpa_partial_ml),
                            BufferSlice.whole(&self.attn_out),
                            seq_len,
                            kv_len,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            pos_offset,
                            qs.padded_seq,
                            1,
                        );
                    } else {
                        try self.qwen4_kernels.encodeQsaSdpaDenseSplitKF32Stage1(
                            enc,
                            BufferSlice.whole(&self.q_buf),
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            BufferSlice.whole(&self.sdpa_partial_out),
                            BufferSlice.whole(&self.sdpa_partial_ml),
                            BufferSlice.whole(&self.attn_out),
                            seq_len,
                            kv_len,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            pos_offset,
                            qs.padded_seq,
                            1,
                        );
                    }
                } else {
                    const total_blks = (kv_len + 31) / 32;
                    const splits: usize = if (seq_len <= 4 and total_blks >= 32) 16 else if (total_blks >= 16) QSA_DECODE_SPLITS else if (total_blks >= 4) 4 else 1;
                    if (mflash_ref) |mr| {
                        const mf = mr.store;
                        const flavor: QsaSplitKFlavor = if (splits >= 8 and Qwen4KernelLib.canUseQsaSdpaSplitKGqa2I8(
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            qs.kv_precision == .i8,
                        )) .dense_gqa_i8 else if (qs.kv_precision == .i8) .dense_i8 else .dense_f32;
                        try self.runMFlashSplitK(
                            enc,
                            mf,
                            mr.layer_idx,
                            mr.cmd_ctx,
                            flavor,
                            qs,
                            BufferSlice.whole(&self.q_buf),
                            BufferSlice.whole(&self.gate_buf),
                            BufferSlice.whole(&self.idx_sel_buf),
                            BufferSlice.whole(&self.idx_num_sel_buf),
                            BufferSlice.whole(&self.sdpa_partial_out),
                            BufferSlice.whole(&self.sdpa_partial_ml),
                            BufferSlice.whole(&self.attn_out),
                            seq_len,
                            kv_len,
                            pos_offset,
                            0,
                            splits,
                            true,
                            &merge_flags,
                        );
                    } else if (splits >= 8 and Qwen4KernelLib.canUseQsaSdpaSplitKGqa2I8(
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        qs.kv_precision == .i8,
                    )) {
                        try self.qwen4_kernels.encodeQsaSdpaDenseSplitKGqaI8Stage1(
                            enc,
                            BufferSlice.whole(&self.q_buf),
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            BufferSlice.whole(&qs.k_scales.?),
                            BufferSlice.whole(&qs.v_scales.?),
                            BufferSlice.whole(&self.sdpa_partial_out),
                            BufferSlice.whole(&self.sdpa_partial_ml),
                            BufferSlice.whole(&self.attn_out),
                            seq_len,
                            kv_len,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            pos_offset,
                            qs.padded_seq,
                            splits,
                        );
                        try self.emitSplitKMerge(
                            enc,
                            BufferSlice.whole(&self.sdpa_partial_out),
                            BufferSlice.whole(&self.sdpa_partial_ml),
                            BufferSlice.whole(&self.gate_buf),
                            BufferSlice.whole(&self.attn_out),
                            seq_len,
                            splits,
                            &merge_flags,
                        );
                    } else if (qs.kv_precision == .i8) {
                        try self.qwen4_kernels.encodeQsaSdpaDenseSplitKI8Stage1(
                            enc,
                            BufferSlice.whole(&self.q_buf),
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            BufferSlice.whole(&qs.k_scales.?),
                            BufferSlice.whole(&qs.v_scales.?),
                            BufferSlice.whole(&self.sdpa_partial_out),
                            BufferSlice.whole(&self.sdpa_partial_ml),
                            BufferSlice.whole(&self.attn_out),
                            seq_len,
                            kv_len,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            pos_offset,
                            qs.padded_seq,
                            splits,
                        );
                        if (splits > 1) {
                            try self.emitSplitKMerge(
                                enc,
                                BufferSlice.whole(&self.sdpa_partial_out),
                                BufferSlice.whole(&self.sdpa_partial_ml),
                                BufferSlice.whole(&self.gate_buf),
                                BufferSlice.whole(&self.attn_out),
                                seq_len,
                                splits,
                                &merge_flags,
                            );
                        }
                    } else {
                        try self.qwen4_kernels.encodeQsaSdpaDenseSplitKF32Stage1(
                            enc,
                            BufferSlice.whole(&self.q_buf),
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            BufferSlice.whole(&self.sdpa_partial_out),
                            BufferSlice.whole(&self.sdpa_partial_ml),
                            BufferSlice.whole(&self.attn_out),
                            seq_len,
                            kv_len,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            pos_offset,
                            qs.padded_seq,
                            splits,
                        );
                        if (splits > 1) {
                            try self.emitSplitKMerge(
                                enc,
                                BufferSlice.whole(&self.sdpa_partial_out),
                                BufferSlice.whole(&self.sdpa_partial_ml),
                                BufferSlice.whole(&self.gate_buf),
                                BufferSlice.whole(&self.attn_out),
                                seq_len,
                                splits,
                                &merge_flags,
                            );
                        }
                    }
                }
                const qsa_x_rot_ready = merge_flags.x_rot_ready;
                const qsa_x_i8_ready = merge_flags.x_i8_ready;
                enc.memoryBarrier();

                if (qsa_x_rot_ready) {
                    if (seq_len == 1) {
                        try self.qwen4_kernels.encodeH8MvHcInject(
                            enc,
                            BufferSlice.whole(&self.x_rot_buf),
                            aw.o_proj.weightsSlice(),
                            aw.o_proj.scalesSlice(),
                            BufferSlice.whole(&self.hc_inject),
                            BufferSlice.whole(&self.hyper_buf),
                            aw.o_proj.rows_per_expert,
                            aw.o_proj.cols,
                            hc,
                        );
                    } else {
                        try self.qwen4_kernels.encodeH8SmallMHcInject(
                            enc,
                            BufferSlice.whole(&self.x_rot_buf),
                            aw.o_proj.weightsSlice(),
                            aw.o_proj.scalesSlice(),
                            BufferSlice.whole(&self.hc_inject),
                            BufferSlice.whole(&self.hyper_buf),
                            seq_len,
                            aw.o_proj.rows_per_expert,
                            aw.o_proj.cols,
                            hc,
                        );
                    }
                    enc.memoryBarrier();
                } else if (!use_f16_hyper and !self.useW8A8Nax(seq_len) and seq_len <= 8 and (cfg.qDim() % HINT8_BLOCK_SIZE) == 0) {
                    // Fused `attn_out * sigmoid(gate)` + FWHT-256 -> `x_rot_buf` (kills 11 dispatches + 11 barriers!)
                    try self.qwen4_kernels.encodeAttnSigmoidGateRotateH8(
                        enc,
                        BufferSlice.whole(&self.attn_out),
                        BufferSlice.whole(&self.gate_buf),
                        BufferSlice.whole(&self.x_rot_buf),
                        seq_len,
                        cfg.qDim(),
                    );
                    enc.memoryBarrier();
                    if (seq_len == 1) {
                        try self.qwen4_kernels.encodeH8MvHcInject(
                            enc,
                            BufferSlice.whole(&self.x_rot_buf),
                            aw.o_proj.weightsSlice(),
                            aw.o_proj.scalesSlice(),
                            BufferSlice.whole(&self.hc_inject),
                            BufferSlice.whole(&self.hyper_buf),
                            aw.o_proj.rows_per_expert,
                            aw.o_proj.cols,
                            hc,
                        );
                    } else {
                        try self.qwen4_kernels.encodeH8SmallMHcInject(
                            enc,
                            BufferSlice.whole(&self.x_rot_buf),
                            aw.o_proj.weightsSlice(),
                            aw.o_proj.scalesSlice(),
                            BufferSlice.whole(&self.hc_inject),
                            BufferSlice.whole(&self.hyper_buf),
                            seq_len,
                            aw.o_proj.rows_per_expert,
                            aw.o_proj.cols,
                            hc,
                        );
                    }
                    enc.memoryBarrier();
                } else if (self.useW8A8Nax(seq_len) and (cfg.qDim() % HINT8_BLOCK_SIZE) == 0) {
                    if (!qsa_x_i8_ready) {
                        // Fused `attn_out * sigmoid(gate)` + FWHT-256 + per-row i8 quant -> `x_i8_buf` / `x_scales_buf` (kills 10 barriers!)
                        try self.qwen4_kernels.encodeAttnSigmoidGateFwhtI8(
                            enc,
                            BufferSlice.whole(&self.attn_out),
                            BufferSlice.whole(&self.gate_buf),
                            BufferSlice.whole(&self.x_i8_buf),
                            BufferSlice.whole(&self.x_scales_buf),
                            seq_len,
                            cfg.qDim(),
                        );
                        enc.memoryBarrier();
                    }
                    if (!use_f16_hyper and seq_len <= 32 and (aw.o_proj.rows_per_expert % 32) == 0 and
                        self.qwen4_kernels.matmul_i8_w8a8_nax_pc_narrow_hc_inject_16x32 != null)
                    {
                        try self.qwen4_kernels.encodeMatmulI8W8A8NaxNarrowHcInject(
                            enc,
                            BufferSlice.whole(&self.x_i8_buf),
                            BufferSlice.whole(&self.x_scales_buf),
                            aw.o_proj.weightsSlice(),
                            aw.o_proj.scalesSlice(),
                            BufferSlice.whole(&self.hc_inject),
                            BufferSlice.whole(&self.hyper_buf),
                            seq_len,
                            aw.o_proj.rows_per_expert,
                            aw.o_proj.cols,
                            hc,
                        );
                        enc.memoryBarrier();
                    } else {
                        try self.encodeHint8LinearPrepared(enc, &aw.o_proj, BufferSlice.whole(&self.sub_out), seq_len);
                        enc.memoryBarrier();
                        if (use_f16_hyper) {
                            try self.qwen4_kernels.encodeHcInjectF16(
                                enc,
                                BufferSlice.whole(&self.hyper_buf),
                                BufferSlice.whole(&self.sub_out),
                                BufferSlice.whole(&self.hc_inject),
                                seq_len,
                                d,
                                hc,
                            );
                        } else {
                            try self.qwen4_kernels.encodeHcInject(
                                enc,
                                BufferSlice.whole(&self.hyper_buf),
                                BufferSlice.whole(&self.sub_out),
                                BufferSlice.whole(&self.hc_inject),
                                seq_len,
                                d,
                                hc,
                            );
                        }
                        enc.memoryBarrier();
                    }
                } else {
                    try self.qwen4_kernels.encodeAttnSigmoidGate(
                        enc,
                        BufferSlice.whole(&self.attn_out),
                        BufferSlice.whole(&self.gate_buf),
                        seq_len * cfg.qDim(),
                    );
                    enc.memoryBarrier();

                    try self.encodeOutProjAndHcInject(enc, BufferSlice.whole(&self.attn_out), &aw.o_proj, seq_len, use_f16_hyper);
                }
            },
        }

        // 3. MoE hyper-connection + Sparse MoE + Shared Expert -> inject
        try self.encodeMoeSublayer(enc, lw, seq_len, use_f16_hyper);
    }

    fn encodeDecoderLayerBatch(
        self: *Qwen4MetalSession,
        enc: *ComputeEncoder,
        cmd_ctx: ?*ActiveCmdEnc,
        lw: *const MetalLayerWeights,
        li: usize,
        slot_indices: []const usize,
        slot_pos: []const usize,
    ) !void {
        const cfg = &self.weights.config;
        const b_len = slot_indices.len;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;

        // 1. Shared Attention HC across all B streams (single weight read!)
        try self.encodeHcForward(enc, &lw.attn_hc, b_len, false);

        // 2. Shared In-Proj -> Concurrent Per-Slot GDN/QSA -> Shared Out-Proj + HC Inject
        switch (lw.attn) {
            .linear_attention => |*gw| {
                try self.encodeHint8Prepare(enc, BufferSlice.whole(&self.mixed_buf), b_len, d);
                enc.memoryBarrier();
                try self.encodeHint8StackedPrepared(
                    enc,
                    &gw.in_proj_bank,
                    BufferSlice.whole(&self.gdn_qkv),
                    BufferSlice.whole(&self.gdn_z),
                    BufferSlice.whole(&self.gdn_b),
                    BufferSlice.whole(&self.gdn_a),
                    b_len,
                );
                enc.memoryBarrier();

                const gate_mode: u32 = if (cfg.output_gate_type == .sigmoid) 1 else 0;
                const can_fuse_gdn_hd128 = (cfg.linear_key_head_dim == 128 and cfg.linear_value_head_dim == 128 and cfg.linear_conv_kernel_dim == 4);
                const can_dvsplit_b1_inline = (b_len == 1) and can_fuse_gdn_hd128 and ((cfg.gdnValueDim() % HINT8_BLOCK_SIZE) == 0);
                const can_pair_gdn_fwht = can_fuse_gdn_hd128 and !self.useW8A8Nax(b_len) and
                    (cfg.linear_num_value_heads % 2) == 0 and
                    ((cfg.linear_num_value_heads / cfg.linear_num_key_heads) % 2) == 0;

                const qkv_row_bytes: u64 = @as(u64, cfg.gdnConvDim()) * @sizeOf(f32);
                const val_row_bytes: u64 = @as(u64, cfg.gdnValueDim()) * @sizeOf(f32);
                const ab_row_bytes: u64 = @as(u64, cfg.linear_num_value_heads) * @sizeOf(f32);
                var gdn_prepared = false;
                var gdn_injected = false;

                if (can_dvsplit_b1_inline) {
                    const gs = &self.batch_slots[slot_indices[0]].?.layer_states[li].linear_attention;
                    try self.qwen4_kernels.encodeGdnConvStepM1Hd128DvSplit(
                        enc,
                        BufferSlice.whole(&self.gdn_qkv),
                        BufferSlice.whole(&gw.conv1d_weight),
                        BufferSlice.whole(gs.curConv()),
                        BufferSlice.whole(gs.nextConv1()),
                        BufferSlice.whole(&self.gdn_a),
                        BufferSlice.whole(&self.gdn_b),
                        BufferSlice.whole(&gw.a_log),
                        BufferSlice.whole(&gw.dt_bias),
                        BufferSlice.whole(gs.curSsm()),
                        BufferSlice.whole(&self.gdn_out),
                        BufferSlice.whole(&self.gdn_out),
                        BufferSlice.whole(&self.gdn_out),
                        BufferSlice.whole(&self.gdn_out),
                        0,
                        cfg.linear_num_key_heads,
                        cfg.linear_num_value_heads,
                        cfg.rms_norm_eps,
                        gate_mode,
                    );
                    gs.conv_active ^= 1;
                    enc.memoryBarrier();
                    try self.qwen4_kernels.encodeGdnNormGateRotateH8(
                        enc,
                        BufferSlice.whole(&self.gdn_out),
                        BufferSlice.whole(&self.gdn_z),
                        BufferSlice.whole(&gw.norm_weight),
                        BufferSlice.whole(&self.x_rot_buf),
                        cfg.gdnValueDim(),
                        gate_mode,
                        cfg.rms_norm_eps,
                    );
                    enc.memoryBarrier();
                    try self.qwen4_kernels.encodeH8MvHcInject(
                        enc,
                        BufferSlice.whole(&self.x_rot_buf),
                        gw.out_proj.weightsSlice(),
                        gw.out_proj.scalesSlice(),
                        BufferSlice.whole(&self.hc_inject),
                        BufferSlice.whole(&self.hyper_buf),
                        gw.out_proj.rows_per_expert,
                        gw.out_proj.cols,
                        hc,
                    );
                    enc.memoryBarrier();
                    gdn_injected = true;
                } else if (can_pair_gdn_fwht) {
                    // Concurrent per-slot M=1 Conv1d+GDN+FWHT-256 directly into `x_rot_buf[bi]`!
                    for (slot_indices, 0..) |si, bi| {
                        const gs = &self.batch_slots[si].?.layer_states[li].linear_attention;
                        const bi64: u64 = @intCast(bi);
                        try self.qwen4_kernels.encodeGdnConvStepM1Hd128Fwht(
                            enc,
                            BufferSlice.at(&self.gdn_qkv, bi64 * qkv_row_bytes),
                            BufferSlice.whole(&gw.conv1d_weight),
                            BufferSlice.whole(gs.curConv()),
                            BufferSlice.whole(gs.nextConv1()),
                            BufferSlice.at(&self.gdn_z, bi64 * val_row_bytes),
                            BufferSlice.at(&self.gdn_a, bi64 * ab_row_bytes),
                            BufferSlice.at(&self.gdn_b, bi64 * ab_row_bytes),
                            BufferSlice.whole(&gw.a_log),
                            BufferSlice.whole(&gw.dt_bias),
                            BufferSlice.whole(&gw.norm_weight),
                            BufferSlice.whole(gs.curSsm()),
                            BufferSlice.at(&self.x_rot_buf, bi64 * val_row_bytes),
                            cfg.linear_num_key_heads,
                            cfg.linear_num_value_heads,
                            cfg.rms_norm_eps,
                            gate_mode,
                        );
                        gs.conv_active ^= 1;
                    }
                    gdn_prepared = true;
                } else if (can_fuse_gdn_hd128) {
                    // Concurrent per-slot M=1 Conv1d+GDN -> `gdn_out[bi]`, then W8A8 NAX out_proj across B!
                    for (slot_indices, 0..) |si, bi| {
                        const gs = &self.batch_slots[si].?.layer_states[li].linear_attention;
                        const bi64: u64 = @intCast(bi);
                        try self.qwen4_kernels.encodeGdnConvStepM1Hd128(
                            enc,
                            BufferSlice.at(&self.gdn_qkv, bi64 * qkv_row_bytes),
                            BufferSlice.whole(&gw.conv1d_weight),
                            BufferSlice.whole(gs.curConv()),
                            BufferSlice.whole(gs.nextConv1()),
                            BufferSlice.at(&self.gdn_z, bi64 * val_row_bytes),
                            BufferSlice.at(&self.gdn_a, bi64 * ab_row_bytes),
                            BufferSlice.at(&self.gdn_b, bi64 * ab_row_bytes),
                            BufferSlice.whole(&gw.a_log),
                            BufferSlice.whole(&gw.dt_bias),
                            BufferSlice.whole(&gw.norm_weight),
                            BufferSlice.whole(gs.curSsm()),
                            BufferSlice.at(&self.gdn_out, bi64 * val_row_bytes),
                            cfg.linear_num_key_heads,
                            cfg.linear_num_value_heads,
                            cfg.rms_norm_eps,
                            gate_mode,
                        );
                        gs.conv_active ^= 1;
                    }
                } else {
                    // Generic head-dim path (e.g. dk=dv=64): concurrent conv -> 1 barrier -> concurrent step!
                    for (slot_indices, 0..) |si, bi| {
                        const gs = &self.batch_slots[si].?.layer_states[li].linear_attention;
                        const bi64: u64 = @intCast(bi);
                        try self.qwen38_kernels.encodeGdnConv1dSilu(
                            enc,
                            BufferSlice.at(&self.gdn_qkv, bi64 * qkv_row_bytes),
                            BufferSlice.whole(&gw.conv1d_weight),
                            BufferSlice.whole(gs.curConv()),
                            BufferSlice.at(&self.gdn_qkv_conv, bi64 * qkv_row_bytes),
                            1,
                            cfg.gdnConvDim(),
                            cfg.linear_conv_kernel_dim,
                        );
                    }
                    enc.memoryBarrier();
                    for (slot_indices, 0..) |si, bi| {
                        const gs = &self.batch_slots[si].?.layer_states[li].linear_attention;
                        const bi64: u64 = @intCast(bi);
                        try self.qwen38_kernels.encodeGdnStepOrPrefillWithGate(
                            enc,
                            BufferSlice.at(&self.gdn_qkv_conv, bi64 * qkv_row_bytes),
                            BufferSlice.at(&self.gdn_z, bi64 * val_row_bytes),
                            BufferSlice.at(&self.gdn_a, bi64 * ab_row_bytes),
                            BufferSlice.at(&self.gdn_b, bi64 * ab_row_bytes),
                            BufferSlice.whole(&gw.a_log),
                            BufferSlice.whole(&gw.dt_bias),
                            BufferSlice.whole(&gw.norm_weight),
                            BufferSlice.whole(gs.curSsm()),
                            BufferSlice.at(&self.gdn_out, bi64 * val_row_bytes),
                            1,
                            cfg.linear_num_key_heads,
                            cfg.linear_num_value_heads,
                            cfg.linear_key_head_dim,
                            cfg.linear_value_head_dim,
                            cfg.rms_norm_eps,
                            false,
                            gate_mode,
                        );
                    }
                }

                if (!gdn_injected) {
                    enc.memoryBarrier();
                    if (gdn_prepared) {
                        if (b_len == 1) {
                            try self.qwen4_kernels.encodeH8MvHcInject(
                                enc,
                                BufferSlice.whole(&self.x_rot_buf),
                                gw.out_proj.weightsSlice(),
                                gw.out_proj.scalesSlice(),
                                BufferSlice.whole(&self.hc_inject),
                                BufferSlice.whole(&self.hyper_buf),
                                gw.out_proj.rows_per_expert,
                                gw.out_proj.cols,
                                hc,
                            );
                        } else {
                            try self.qwen4_kernels.encodeH8SmallMHcInject(
                                enc,
                                BufferSlice.whole(&self.x_rot_buf),
                                gw.out_proj.weightsSlice(),
                                gw.out_proj.scalesSlice(),
                                BufferSlice.whole(&self.hc_inject),
                                BufferSlice.whole(&self.hyper_buf),
                                b_len,
                                gw.out_proj.rows_per_expert,
                                gw.out_proj.cols,
                                hc,
                            );
                        }
                        enc.memoryBarrier();
                    } else {
                        try self.encodeOutProjAndHcInject(enc, BufferSlice.whole(&self.gdn_out), &gw.out_proj, b_len, false);
                    }
                }
            },
            .full_attention => |*aw| {
                try self.encodeHint8Prepare(enc, BufferSlice.whole(&self.mixed_buf), b_len, d);
                enc.memoryBarrier();
                try self.encodeHint8StackedPrepared(
                    enc,
                    &aw.qkv_idx_bank,
                    BufferSlice.whole(&self.q_gate_buf),
                    BufferSlice.whole(&self.k_buf),
                    BufferSlice.whole(&self.v_buf),
                    BufferSlice.whole(&self.idx_qk_buf),
                    b_len,
                );
                enc.memoryBarrier();

                const qg_row_bytes: u64 = @as(u64, cfg.qProjOutDim()) * @sizeOf(f32);
                const q_row_bytes: u64 = @as(u64, cfg.qDim()) * @sizeOf(f32);
                const kv_row_bytes: u64 = @as(u64, cfg.kvDim()) * @sizeOf(f32);
                const idx_qk_row_bytes: u64 = @as(u64, cfg.indexerProjOutDim()) * @sizeOf(f32);
                const idx_q_row_bytes: u64 = @as(u64, cfg.indexer_n_heads * cfg.indexer_head_dim) * @sizeOf(f32);
                const max_sel = cfg.indexerBlockTopK() + 1;
                const can_fuse_shape = (cfg.head_dim == 256 and cfg.rotaryDim() == 64);
                const qsa_li_opt = self.qsa_layer_index[li];
                var slot_sync_kvw: [MAX_BATCH_SLOTS]bool = @splat(false);

                // Per-slot Q RMSNorm + RoPE + K-prep/KV-write + Indexer prep (all B slots concurrent!)
                var any_unfused_kv = false;
                var any_new_blks = false;
                var any_sparse = false;
                var any_sparse_blocks = false;
                for (slot_indices, 0..) |si, bi| {
                    const slot_ptr = &self.batch_slots[si].?;
                    const qs = &slot_ptr.layer_states[li].full_attention;
                    const bi64: u64 = @intCast(bi);
                    const p_off = slot_pos[bi];
                    const kv_len_b = p_off + 1;
                    try self.qwen4_kernels.encodeQsaPrepQ(
                        enc,
                        BufferSlice.at(&self.q_gate_buf, bi64 * qg_row_bytes),
                        BufferSlice.whole(&aw.q_norm),
                        BufferSlice.at(&self.q_buf, bi64 * q_row_bytes),
                        BufferSlice.at(&self.gate_buf, bi64 * q_row_bytes),
                        1,
                        cfg.num_attention_heads,
                        cfg.head_dim,
                        cfg.rotaryDim(),
                        p_off,
                        cfg.rope_theta,
                        cfg.rms_norm_eps,
                        .{},
                    );
                    const is_fused_shape = can_fuse_shape and qs.kv_precision == .i8;
                    var slot_fused_inline = is_fused_shape;
                    if (slot_ptr.mflash_kv) |*mf| {
                        const mf_li = qsa_li_opt orelse return error.InvalidConfig;
                        const wb = p_off / mflash_kv.BLOCK_TOKENS;
                        const we = wb + 1;
                        if (mf.needsSyncForWrite(mf_li, wb, we)) {
                            slot_sync_kvw[bi] = true;
                            slot_fused_inline = false;
                            any_unfused_kv = true;
                        } else {
                            try mf.prepareBlocksForWrite(mf_li, wb, we);
                        }
                    }
                    if (slot_fused_inline) {
                        try self.writeQsaKvSlice(
                            enc,
                            aw,
                            qs,
                            BufferSlice.at(&self.k_buf, bi64 * kv_row_bytes),
                            BufferSlice.at(&self.v_buf, bi64 * kv_row_bytes),
                            1,
                            p_off,
                            p_off,
                            .{},
                            true,
                        );
                    } else if (!is_fused_shape) {
                        any_unfused_kv = true;
                        try self.qwen4_kernels.encodeQsaPrepK(
                            enc,
                            BufferSlice.at(&self.k_buf, bi64 * kv_row_bytes),
                            BufferSlice.whole(&aw.k_norm),
                            1,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            cfg.rotaryDim(),
                            p_off,
                            cfg.rope_theta,
                            cfg.rms_norm_eps,
                            .{},
                        );
                    }
                    const r = cfg.indexer_compress_ratio;
                    const idx_hd_row_bytes: u64 = @as(u64, cfg.indexer_head_dim) * @sizeOf(f16);
                    const rk_slice = BufferSlice.at(&self.idx_raw_k_scratch, bi64 * @as(u64, r) * idx_hd_row_bytes);
                    const tail_len = p_off % r;
                    if (tail_len > 0) {
                        try self.qwen4_kernels.encodeCopyF16Rows(
                            enc,
                            BufferSlice.whole(qs.curTail()),
                            rk_slice,
                            0,
                            0,
                            tail_len,
                            cfg.indexer_head_dim,
                        );
                    }
                    try self.qwen4_kernels.encodeQsaIndexerPrep(
                        enc,
                        BufferSlice.at(&self.idx_qk_buf, bi64 * idx_qk_row_bytes),
                        BufferSlice.whole(&aw.indexer_q_norm),
                        BufferSlice.at(&self.idx_q_buf, bi64 * idx_q_row_bytes),
                        rk_slice,
                        1,
                        cfg.indexer_n_heads,
                        cfg.indexer_head_dim,
                        cfg.rotaryDim(),
                        tail_len,
                        p_off,
                        cfg.rope_theta,
                        cfg.rms_norm_eps,
                        .{},
                    );
                    if (kv_len_b / r > p_off / r) any_new_blks = true;
                    if (kv_len_b > cfg.indexer_budget) {
                        any_sparse = true;
                        if (kv_len_b / r > 0) any_sparse_blocks = true;
                    }
                }
                enc.memoryBarrier();

                {
                    const r = cfg.indexer_compress_ratio;
                    const idx_hd_row_bytes: u64 = @as(u64, cfg.indexer_head_dim) * @sizeOf(f16);
                    for (slot_indices, 0..) |si, bi| {
                        const slot_ptr = &self.batch_slots[si].?;
                        const qs = &slot_ptr.layer_states[li].full_attention;
                        const bi64: u64 = @intCast(bi);
                        const p_off = slot_pos[bi];
                        const kv_len_b = p_off + 1;
                        const is_fused_shape = can_fuse_shape and qs.kv_precision == .i8;
                        if (!is_fused_shape or slot_sync_kvw[bi]) {
                            const mf_ref: ?MFlashLayerRef = if (slot_ptr.mflash_kv) |*mf|
                                .{ .store = mf, .layer_idx = qsa_li_opt orelse return error.InvalidConfig, .cmd_ctx = cmd_ctx }
                            else
                                null;
                            try self.runQsaKvWrite(
                                enc,
                                mf_ref,
                                aw,
                                qs,
                                BufferSlice.at(&self.k_buf, bi64 * kv_row_bytes),
                                BufferSlice.at(&self.v_buf, bi64 * kv_row_bytes),
                                1,
                                p_off,
                                p_off,
                                .{},
                                is_fused_shape,
                            );
                        }
                        const rk_slice = BufferSlice.at(&self.idx_raw_k_scratch, bi64 * @as(u64, r) * idx_hd_row_bytes);
                        const first_blk = p_off / r;
                        const end_blk = kv_len_b / r;
                        const num_new_blks = if (end_blk > first_blk) end_blk - first_blk else 0;
                        const new_tail_len = kv_len_b % r;
                        if (num_new_blks > 0) {
                            try self.qwen4_kernels.encodeQsaUpdateBlockKeys(
                                enc,
                                rk_slice,
                                BufferSlice.whole(&aw.indexer_k_norm),
                                BufferSlice.whole(&qs.idx_block_k),
                                cfg.indexer_head_dim,
                                cfg.rotaryDim(),
                                r,
                                first_blk,
                                num_new_blks,
                                cfg.rope_theta,
                                cfg.rms_norm_eps,
                            );
                        }
                        if (new_tail_len > 0) {
                            try self.qwen4_kernels.encodeCopyF16Rows(
                                enc,
                                rk_slice,
                                BufferSlice.whole(qs.altTail()),
                                num_new_blks * r,
                                0,
                                new_tail_len,
                                cfg.indexer_head_dim,
                            );
                        }
                        qs.tail_active ^= 1;
                    }
                    if (any_unfused_kv or any_new_blks) {
                        enc.memoryBarrier();
                    }
                }

                // 2-phase concurrent sparse block scoring & selection across all sparse slots
                const scores_stride_bytes: u64 = @as(u64, self.idx_scores_max_blocks) * @sizeOf(f32);
                const sel_stride_bytes: u64 = @as(u64, max_sel) * @sizeOf(u32);
                if (any_sparse_blocks) {
                    for (slot_indices, 0..) |si, bi| {
                        const kv_len_b = slot_pos[bi] + 1;
                        if (kv_len_b <= cfg.indexer_budget) continue;
                        const qs = &self.batch_slots[si].?.layer_states[li].full_attention;
                        const bi64: u64 = @intCast(bi);
                        try self.qwen4_kernels.encodeQsaScoreBlocksOnly(
                            enc,
                            BufferSlice.at(&self.idx_q_buf, bi64 * idx_q_row_bytes),
                            BufferSlice.whole(&qs.idx_block_k),
                            BufferSlice.at(&self.idx_scores_buf, bi64 * scores_stride_bytes),
                            1,
                            cfg.indexer_n_heads,
                            cfg.indexer_head_dim,
                            cfg.indexer_compress_ratio,
                            cfg.indexerBlockTopK(),
                            slot_pos[bi],
                            kv_len_b,
                        );
                    }
                    enc.memoryBarrier();
                }
                if (any_sparse) {
                    const part_blk_stride: u64 = @as(u64, metal_kernels.QSA_TOPK_MULTI_SPLITS * @max(@as(usize, 1), cfg.indexerBlockTopK())) * @sizeOf(u32);
                    const part_cnt_stride: u64 = @as(u64, metal_kernels.QSA_TOPK_MULTI_SPLITS) * @sizeOf(u32);
                    for (slot_indices, 0..) |_, bi| {
                        const kv_len_b = slot_pos[bi] + 1;
                        if (kv_len_b <= cfg.indexer_budget) continue;
                        const bi64: u64 = @intCast(bi);
                        const max_comp = kv_len_b / cfg.indexer_compress_ratio;
                        if (max_comp > 8192 and cfg.indexerBlockTopK() <= 512) {
                            try self.qwen4_kernels.encodeQsaSelectTopkMulti(
                                enc,
                                BufferSlice.at(&self.idx_scores_buf, bi64 * scores_stride_bytes),
                                BufferSlice.at(&self.qsa_topk_part_blks, bi64 * part_blk_stride),
                                BufferSlice.at(&self.qsa_topk_part_scores, bi64 * part_blk_stride),
                                BufferSlice.at(&self.qsa_topk_part_counts, bi64 * part_cnt_stride),
                                BufferSlice.at(&self.idx_sel_buf, bi64 * sel_stride_bytes),
                                BufferSlice.at(&self.idx_num_sel_buf, bi64 * @sizeOf(u32)),
                                1,
                                cfg.indexer_n_heads,
                                cfg.indexer_head_dim,
                                cfg.indexer_compress_ratio,
                                cfg.indexerBlockTopK(),
                                slot_pos[bi],
                                kv_len_b,
                            );
                        } else {
                            try self.qwen4_kernels.encodeQsaSelectTopkOnly(
                                enc,
                                BufferSlice.at(&self.idx_scores_buf, bi64 * scores_stride_bytes),
                                BufferSlice.at(&self.idx_sel_buf, bi64 * sel_stride_bytes),
                                BufferSlice.at(&self.idx_num_sel_buf, bi64 * @sizeOf(u32)),
                                1,
                                cfg.indexer_n_heads,
                                cfg.indexer_head_dim,
                                cfg.indexer_compress_ratio,
                                cfg.indexerBlockTopK(),
                                slot_pos[bi],
                                kv_len_b,
                            );
                        }
                    }
                    enc.memoryBarrier();
                }

                // 2-phase concurrent GQA-4/GQA-8 Split-K SDPA across all B slots (zero extra barriers between slots!)
                const pout_slot_bytes: u64 = @as(u64, QSA_BATCH_MAX_SPLITS * cfg.num_attention_heads * cfg.head_dim) * @sizeOf(f32);
                const pml_slot_bytes: u64 = @as(u64, QSA_BATCH_MAX_SPLITS * cfg.num_attention_heads * 2) * @sizeOf(f32);
                var slot_splits: [MAX_BATCH_SLOTS]usize = @splat(1);
                var slot_needs_merge: [MAX_BATCH_SLOTS]bool = @splat(false);
                var any_merge = false;

                var dummy_flags = QsaSplitKMergeFlags{};
                for (slot_indices, 0..) |si, bi| {
                    const slot_ptr = &self.batch_slots[si].?;
                    const qs = &slot_ptr.layer_states[li].full_attention;
                    const bi64: u64 = @intCast(bi);
                    const p_off = slot_pos[bi];
                    const kv_len_b = p_off + 1;
                    const q_slice = BufferSlice.at(&self.q_buf, bi64 * q_row_bytes);
                    const out_slice = BufferSlice.at(&self.attn_out, bi64 * q_row_bytes);
                    const pout_slice = BufferSlice.at(&self.sdpa_partial_out, bi64 * pout_slot_bytes);
                    const pml_slice = BufferSlice.at(&self.sdpa_partial_ml, bi64 * pml_slot_bytes);

                    if (kv_len_b > cfg.indexer_budget) {
                        const splits: usize = if (b_len <= 2) QSA_BATCH_MAX_SPLITS else QSA_DECODE_SPLITS;
                        slot_splits[bi] = splits;
                        const use_gqa_i8 = Qwen4KernelLib.canUseQsaSdpaSplitKGqa2I8(
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            qs.kv_precision == .i8,
                        );
                        if (slot_ptr.mflash_kv) |*mf| {
                            try self.runMFlashSplitK(
                                enc,
                                mf,
                                qsa_li_opt orelse return error.InvalidConfig,
                                cmd_ctx,
                                if (use_gqa_i8) .sparse_gqa_i8 else .sparse_general,
                                qs,
                                q_slice,
                                BufferSlice.whole(&self.gate_buf),
                                BufferSlice.at(&self.idx_sel_buf, bi64 * sel_stride_bytes),
                                BufferSlice.at(&self.idx_num_sel_buf, bi64 * @sizeOf(u32)),
                                pout_slice,
                                pml_slice,
                                out_slice,
                                1,
                                kv_len_b,
                                p_off,
                                max_sel,
                                splits,
                                false,
                                &dummy_flags,
                            );
                        } else if (use_gqa_i8) {
                            try self.qwen4_kernels.encodeQsaSdpaSplitKGqaI8Stage1(
                                enc,
                                q_slice,
                                BufferSlice.whole(&qs.k_cache),
                                BufferSlice.whole(&qs.v_cache),
                                BufferSlice.whole(&qs.k_scales.?),
                                BufferSlice.whole(&qs.v_scales.?),
                                BufferSlice.at(&self.idx_sel_buf, bi64 * sel_stride_bytes),
                                BufferSlice.at(&self.idx_num_sel_buf, bi64 * @sizeOf(u32)),
                                pout_slice,
                                pml_slice,
                                out_slice,
                                1,
                                kv_len_b,
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                cfg.head_dim,
                                p_off,
                                cfg.indexer_compress_ratio,
                                qs.padded_seq,
                                max_sel,
                                splits,
                            );
                        } else {
                            try self.qwen4_kernels.encodeQsaSdpaSplitKStage1(
                                enc,
                                q_slice,
                                BufferSlice.whole(&qs.k_cache),
                                BufferSlice.whole(&qs.v_cache),
                                if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                                if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                                BufferSlice.at(&self.idx_sel_buf, bi64 * sel_stride_bytes),
                                BufferSlice.at(&self.idx_num_sel_buf, bi64 * @sizeOf(u32)),
                                pout_slice,
                                pml_slice,
                                out_slice,
                                1,
                                kv_len_b,
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                cfg.head_dim,
                                p_off,
                                cfg.indexer_compress_ratio,
                                qs.padded_seq,
                                max_sel,
                                splits,
                            );
                        }
                        if (splits > 1) {
                            slot_needs_merge[bi] = true;
                            any_merge = true;
                        }
                    } else {
                        const total_blks = (kv_len_b + 31) / 32;
                        const splits: usize = if (b_len <= 2 and total_blks >= 32) QSA_BATCH_MAX_SPLITS else if (total_blks >= 16) QSA_DECODE_SPLITS else if (total_blks >= 4) 4 else 1;
                        slot_splits[bi] = splits;
                        const use_gqa_i8 = splits >= 8 and Qwen4KernelLib.canUseQsaSdpaSplitKGqa2I8(
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            qs.kv_precision == .i8,
                        );
                        const flavor: QsaSplitKFlavor = if (use_gqa_i8) .dense_gqa_i8 else if (qs.kv_precision == .i8) .dense_i8 else .dense_f32;
                        if (slot_ptr.mflash_kv) |*mf| {
                            try self.runMFlashSplitK(
                                enc,
                                mf,
                                qsa_li_opt orelse return error.InvalidConfig,
                                cmd_ctx,
                                flavor,
                                qs,
                                q_slice,
                                BufferSlice.whole(&self.gate_buf),
                                BufferSlice.whole(&self.idx_sel_buf),
                                BufferSlice.whole(&self.idx_num_sel_buf),
                                pout_slice,
                                pml_slice,
                                out_slice,
                                1,
                                kv_len_b,
                                p_off,
                                0,
                                splits,
                                false,
                                &dummy_flags,
                            );
                        } else if (flavor == .dense_gqa_i8) {
                            try self.qwen4_kernels.encodeQsaSdpaDenseSplitKGqaI8Stage1(
                                enc,
                                q_slice,
                                BufferSlice.whole(&qs.k_cache),
                                BufferSlice.whole(&qs.v_cache),
                                BufferSlice.whole(&qs.k_scales.?),
                                BufferSlice.whole(&qs.v_scales.?),
                                pout_slice,
                                pml_slice,
                                out_slice,
                                1,
                                kv_len_b,
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                cfg.head_dim,
                                p_off,
                                qs.padded_seq,
                                splits,
                            );
                        } else if (flavor == .dense_i8) {
                            try self.qwen4_kernels.encodeQsaSdpaDenseSplitKI8Stage1(
                                enc,
                                q_slice,
                                BufferSlice.whole(&qs.k_cache),
                                BufferSlice.whole(&qs.v_cache),
                                BufferSlice.whole(&qs.k_scales.?),
                                BufferSlice.whole(&qs.v_scales.?),
                                pout_slice,
                                pml_slice,
                                out_slice,
                                1,
                                kv_len_b,
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                cfg.head_dim,
                                p_off,
                                qs.padded_seq,
                                splits,
                            );
                        } else {
                            try self.qwen4_kernels.encodeQsaSdpaDenseSplitKF32Stage1(
                                enc,
                                q_slice,
                                BufferSlice.whole(&qs.k_cache),
                                BufferSlice.whole(&qs.v_cache),
                                pout_slice,
                                pml_slice,
                                out_slice,
                                1,
                                kv_len_b,
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                cfg.head_dim,
                                p_off,
                                qs.padded_seq,
                                splits,
                            );
                        }
                        if (splits > 1) {
                            slot_needs_merge[bi] = true;
                            any_merge = true;
                        }
                    }
                }

                // Shared Attention Merge + Sigmoid Gate + O Proj + HC Inject across all B streams
                if (!self.useW8A8Nax(b_len) and cfg.head_dim == 256 and (cfg.qDim() % HINT8_BLOCK_SIZE) == 0) {
                    enc.memoryBarrier();
                    for (0..b_len) |bi| {
                        const bi64: u64 = @intCast(bi);
                        if (slot_needs_merge[bi]) {
                            try self.qwen4_kernels.encodeQsaSdpaSplitKMergeGateFwht(
                                enc,
                                BufferSlice.at(&self.sdpa_partial_out, bi64 * pout_slot_bytes),
                                BufferSlice.at(&self.sdpa_partial_ml, bi64 * pml_slot_bytes),
                                BufferSlice.at(&self.gate_buf, bi64 * q_row_bytes),
                                BufferSlice.at(&self.x_rot_buf, bi64 * q_row_bytes),
                                1,
                                cfg.num_attention_heads,
                                cfg.head_dim,
                                slot_splits[bi],
                            );
                        } else {
                            try self.qwen4_kernels.encodeAttnSigmoidGateRotateH8(
                                enc,
                                BufferSlice.at(&self.attn_out, bi64 * q_row_bytes),
                                BufferSlice.at(&self.gate_buf, bi64 * q_row_bytes),
                                BufferSlice.at(&self.x_rot_buf, bi64 * q_row_bytes),
                                1,
                                cfg.qDim(),
                            );
                        }
                    }
                    enc.memoryBarrier();
                    if (b_len == 1) {
                        try self.qwen4_kernels.encodeH8MvHcInject(
                            enc,
                            BufferSlice.whole(&self.x_rot_buf),
                            aw.o_proj.weightsSlice(),
                            aw.o_proj.scalesSlice(),
                            BufferSlice.whole(&self.hc_inject),
                            BufferSlice.whole(&self.hyper_buf),
                            aw.o_proj.rows_per_expert,
                            aw.o_proj.cols,
                            hc,
                        );
                    } else {
                        try self.qwen4_kernels.encodeH8SmallMHcInject(
                            enc,
                            BufferSlice.whole(&self.x_rot_buf),
                            aw.o_proj.weightsSlice(),
                            aw.o_proj.scalesSlice(),
                            BufferSlice.whole(&self.hc_inject),
                            BufferSlice.whole(&self.hyper_buf),
                            b_len,
                            aw.o_proj.rows_per_expert,
                            aw.o_proj.cols,
                            hc,
                        );
                    }
                    enc.memoryBarrier();
                } else if (self.useW8A8Nax(b_len) and (cfg.qDim() % HINT8_BLOCK_SIZE) == 0 and
                    self.qwen4_kernels.canUseQsaSdpaSplitKMergeGateFwhtI8(cfg.num_attention_heads, cfg.head_dim))
                {
                    // Fused Split-K Merge + Sigmoid Gate + FWHT-256 + per-row INT8 quant across all B slots (kills 10 barriers!)
                    enc.memoryBarrier();
                    const q_i8_row_bytes: u64 = @as(u64, cfg.qDim());
                    for (0..b_len) |bi| {
                        const bi64: u64 = @intCast(bi);
                        if (slot_needs_merge[bi]) {
                            try self.qwen4_kernels.encodeQsaSdpaSplitKMergeGateFwhtI8(
                                enc,
                                BufferSlice.at(&self.sdpa_partial_out, bi64 * pout_slot_bytes),
                                BufferSlice.at(&self.sdpa_partial_ml, bi64 * pml_slot_bytes),
                                BufferSlice.at(&self.gate_buf, bi64 * q_row_bytes),
                                BufferSlice.at(&self.x_i8_buf, bi64 * q_i8_row_bytes),
                                BufferSlice.at(&self.x_scales_buf, bi64 * @sizeOf(f32)),
                                1,
                                cfg.num_attention_heads,
                                cfg.head_dim,
                                slot_splits[bi],
                            );
                        } else {
                            try self.qwen4_kernels.encodeAttnSigmoidGateFwhtI8(
                                enc,
                                BufferSlice.at(&self.attn_out, bi64 * q_row_bytes),
                                BufferSlice.at(&self.gate_buf, bi64 * q_row_bytes),
                                BufferSlice.at(&self.x_i8_buf, bi64 * q_i8_row_bytes),
                                BufferSlice.at(&self.x_scales_buf, bi64 * @sizeOf(f32)),
                                1,
                                cfg.qDim(),
                            );
                        }
                    }
                    enc.memoryBarrier();
                    if ((aw.o_proj.rows_per_expert % 32) == 0 and self.qwen4_kernels.matmul_i8_w8a8_nax_pc_narrow_hc_inject_16x32 != null) {
                        try self.qwen4_kernels.encodeMatmulI8W8A8NaxNarrowHcInject(
                            enc,
                            BufferSlice.whole(&self.x_i8_buf),
                            BufferSlice.whole(&self.x_scales_buf),
                            aw.o_proj.weightsSlice(),
                            aw.o_proj.scalesSlice(),
                            BufferSlice.whole(&self.hc_inject),
                            BufferSlice.whole(&self.hyper_buf),
                            b_len,
                            aw.o_proj.rows_per_expert,
                            aw.o_proj.cols,
                            hc,
                        );
                        enc.memoryBarrier();
                    } else {
                        try self.encodeHint8LinearPrepared(enc, &aw.o_proj, BufferSlice.whole(&self.sub_out), b_len);
                        enc.memoryBarrier();
                        try self.qwen4_kernels.encodeHcInject(
                            enc,
                            BufferSlice.whole(&self.hyper_buf),
                            BufferSlice.whole(&self.sub_out),
                            BufferSlice.whole(&self.hc_inject),
                            b_len,
                            d,
                            hc,
                        );
                        enc.memoryBarrier();
                    }
                } else {
                    if (any_merge) {
                        enc.memoryBarrier();
                        for (0..b_len) |bi| {
                            if (!slot_needs_merge[bi]) continue;
                            const bi64: u64 = @intCast(bi);
                            try self.qwen4_kernels.encodeQsaSdpaSplitKMerge(
                                enc,
                                BufferSlice.at(&self.sdpa_partial_out, bi64 * pout_slot_bytes),
                                BufferSlice.at(&self.sdpa_partial_ml, bi64 * pml_slot_bytes),
                                BufferSlice.at(&self.attn_out, bi64 * q_row_bytes),
                                1,
                                cfg.num_attention_heads,
                                cfg.head_dim,
                                slot_splits[bi],
                            );
                        }
                    }
                    enc.memoryBarrier();

                    if (!self.useW8A8Nax(b_len) and (cfg.qDim() % HINT8_BLOCK_SIZE) == 0) {
                        try self.qwen4_kernels.encodeAttnSigmoidGateRotateH8(
                            enc,
                            BufferSlice.whole(&self.attn_out),
                            BufferSlice.whole(&self.gate_buf),
                            BufferSlice.whole(&self.x_rot_buf),
                            b_len,
                            cfg.qDim(),
                        );
                        enc.memoryBarrier();
                        if (b_len == 1) {
                            try self.qwen4_kernels.encodeH8MvHcInject(
                                enc,
                                BufferSlice.whole(&self.x_rot_buf),
                                aw.o_proj.weightsSlice(),
                                aw.o_proj.scalesSlice(),
                                BufferSlice.whole(&self.hc_inject),
                                BufferSlice.whole(&self.hyper_buf),
                                aw.o_proj.rows_per_expert,
                                aw.o_proj.cols,
                                hc,
                            );
                        } else {
                            try self.qwen4_kernels.encodeH8SmallMHcInject(
                                enc,
                                BufferSlice.whole(&self.x_rot_buf),
                                aw.o_proj.weightsSlice(),
                                aw.o_proj.scalesSlice(),
                                BufferSlice.whole(&self.hc_inject),
                                BufferSlice.whole(&self.hyper_buf),
                                b_len,
                                aw.o_proj.rows_per_expert,
                                aw.o_proj.cols,
                                hc,
                            );
                        }
                        enc.memoryBarrier();
                    } else if (self.useW8A8Nax(b_len) and (cfg.qDim() % HINT8_BLOCK_SIZE) == 0) {
                        try self.qwen4_kernels.encodeAttnSigmoidGateFwhtI8(
                            enc,
                            BufferSlice.whole(&self.attn_out),
                            BufferSlice.whole(&self.gate_buf),
                            BufferSlice.whole(&self.x_i8_buf),
                            BufferSlice.whole(&self.x_scales_buf),
                            b_len,
                            cfg.qDim(),
                        );
                        enc.memoryBarrier();
                        if ((aw.o_proj.rows_per_expert % 32) == 0 and self.qwen4_kernels.matmul_i8_w8a8_nax_pc_narrow_hc_inject_16x32 != null) {
                            try self.qwen4_kernels.encodeMatmulI8W8A8NaxNarrowHcInject(
                                enc,
                                BufferSlice.whole(&self.x_i8_buf),
                                BufferSlice.whole(&self.x_scales_buf),
                                aw.o_proj.weightsSlice(),
                                aw.o_proj.scalesSlice(),
                                BufferSlice.whole(&self.hc_inject),
                                BufferSlice.whole(&self.hyper_buf),
                                b_len,
                                aw.o_proj.rows_per_expert,
                                aw.o_proj.cols,
                                hc,
                            );
                            enc.memoryBarrier();
                        } else {
                            try self.encodeHint8LinearPrepared(enc, &aw.o_proj, BufferSlice.whole(&self.sub_out), b_len);
                            enc.memoryBarrier();
                            try self.qwen4_kernels.encodeHcInject(
                                enc,
                                BufferSlice.whole(&self.hyper_buf),
                                BufferSlice.whole(&self.sub_out),
                                BufferSlice.whole(&self.hc_inject),
                                b_len,
                                d,
                                hc,
                            );
                            enc.memoryBarrier();
                        }
                    } else {
                        try self.qwen4_kernels.encodeAttnSigmoidGate(
                            enc,
                            BufferSlice.whole(&self.attn_out),
                            BufferSlice.whole(&self.gate_buf),
                            b_len * cfg.qDim(),
                        );
                        enc.memoryBarrier();
                        try self.encodeOutProjAndHcInject(enc, BufferSlice.whole(&self.attn_out), &aw.o_proj, b_len, false);
                    }
                }
            },
        }

        // 3. Shared MoE HC + Deduplicated Routed Experts + Shared Expert -> HC Inject (single weight read across B!)
        try self.encodeMoeSublayer(enc, lw, b_len, false);
    }

    fn encodeDecoderLayerPacked(
        self: *Qwen4MetalSession,
        enc: *ComputeEncoder,
        cmd_ctx: ?*ActiveCmdEnc,
        lw: *const MetalLayerWeights,
        li: usize,
        slot_indices: []const usize,
        slot_pos: []const usize,
        row_off: []const usize,
        lens: []const usize,
        total_m: usize,
        use_f16_hyper: bool,
    ) !void {
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;

        // 1. Shared Attention HC across all `total_m` packed tokens
        try self.encodeHcForward(enc, &lw.attn_hc, total_m, use_f16_hyper);

        // 2. Shared In-Proj -> Per-Slot GDN/QSA -> Shared Out-Proj + HC Inject
        switch (lw.attn) {
            .linear_attention => |*gw| {
                try self.encodeHint8Prepare(enc, BufferSlice.whole(&self.mixed_buf), total_m, d);
                enc.memoryBarrier();
                try self.encodeHint8StackedPrepared(
                    enc,
                    &gw.in_proj_bank,
                    BufferSlice.whole(&self.gdn_qkv),
                    BufferSlice.whole(&self.gdn_z),
                    BufferSlice.whole(&self.gdn_b),
                    BufferSlice.whole(&self.gdn_a),
                    total_m,
                );
                enc.memoryBarrier();

                const gate_mode: u32 = if (cfg.output_gate_type == .sigmoid) 1 else 0;
                const qkv_row_bytes: u64 = @as(u64, cfg.gdnConvDim()) * @sizeOf(f32);
                const val_row_bytes: u64 = @as(u64, cfg.gdnValueDim()) * @sizeOf(f32);
                const ab_row_bytes: u64 = @as(u64, cfg.linear_num_value_heads) * @sizeOf(f32);

                for (slot_indices, 0..) |si, bi| {
                    const gs = &self.batch_slots[si].?.layer_states[li].linear_attention;
                    const ro64: u64 = @intCast(row_off[bi]);
                    const len_b = lens[bi];
                    if (len_b >= 16) {
                        try self.qwen4_kernels.encodeGdnConv1dSiluPrefill(
                            enc,
                            BufferSlice.at(&self.gdn_qkv, ro64 * qkv_row_bytes),
                            BufferSlice.whole(&gw.conv1d_weight),
                            BufferSlice.whole(gs.curConv()),
                            BufferSlice.at(&self.gdn_qkv_conv, ro64 * qkv_row_bytes),
                            len_b,
                            cfg.gdnConvDim(),
                            cfg.linear_conv_kernel_dim,
                        );
                    } else {
                        try self.qwen38_kernels.encodeGdnConv1dSilu(
                            enc,
                            BufferSlice.at(&self.gdn_qkv, ro64 * qkv_row_bytes),
                            BufferSlice.whole(&gw.conv1d_weight),
                            BufferSlice.whole(gs.curConv()),
                            BufferSlice.at(&self.gdn_qkv_conv, ro64 * qkv_row_bytes),
                            len_b,
                            cfg.gdnConvDim(),
                            cfg.linear_conv_kernel_dim,
                        );
                    }
                }
                enc.memoryBarrier();

                for (slot_indices, 0..) |si, bi| {
                    const gs = &self.batch_slots[si].?.layer_states[li].linear_attention;
                    const ro64: u64 = @intCast(row_off[bi]);
                    const len_b = lens[bi];
                    const use_wy64 = self.scfg.use_wy64_prefill and len_b >= 16 and
                        cfg.linear_key_head_dim == 128 and cfg.linear_value_head_dim == 128;
                    if (use_wy64) {
                        try self.fast_kernels.encodeGdnPrefillWy64Hd128F32WithGate(
                            enc,
                            BufferSlice.at(&self.gdn_qkv_conv, ro64 * qkv_row_bytes),
                            BufferSlice.at(&self.gdn_z, ro64 * val_row_bytes),
                            BufferSlice.at(&self.gdn_a, ro64 * ab_row_bytes),
                            BufferSlice.at(&self.gdn_b, ro64 * ab_row_bytes),
                            BufferSlice.whole(&gw.a_log),
                            BufferSlice.whole(&gw.dt_bias),
                            BufferSlice.whole(&gw.norm_weight),
                            BufferSlice.whole(gs.curSsm()),
                            BufferSlice.at(&self.gdn_out, ro64 * val_row_bytes),
                            len_b,
                            cfg.linear_num_key_heads,
                            cfg.linear_num_value_heads,
                            cfg.rms_norm_eps,
                            gate_mode,
                        );
                    } else {
                        try self.qwen38_kernels.encodeGdnStepOrPrefillWithGate(
                            enc,
                            BufferSlice.at(&self.gdn_qkv_conv, ro64 * qkv_row_bytes),
                            BufferSlice.at(&self.gdn_z, ro64 * val_row_bytes),
                            BufferSlice.at(&self.gdn_a, ro64 * ab_row_bytes),
                            BufferSlice.at(&self.gdn_b, ro64 * ab_row_bytes),
                            BufferSlice.whole(&gw.a_log),
                            BufferSlice.whole(&gw.dt_bias),
                            BufferSlice.whole(&gw.norm_weight),
                            BufferSlice.whole(gs.curSsm()),
                            BufferSlice.at(&self.gdn_out, ro64 * val_row_bytes),
                            len_b,
                            cfg.linear_num_key_heads,
                            cfg.linear_num_value_heads,
                            cfg.linear_key_head_dim,
                            cfg.linear_value_head_dim,
                            cfg.rms_norm_eps,
                            len_b >= 8,
                            gate_mode,
                        );
                    }
                }
                enc.memoryBarrier();

                try self.encodeOutProjAndHcInject(enc, BufferSlice.whole(&self.gdn_out), &gw.out_proj, total_m, use_f16_hyper);
            },
            .full_attention => |*aw| {
                try self.encodeHint8Prepare(enc, BufferSlice.whole(&self.mixed_buf), total_m, d);
                enc.memoryBarrier();
                try self.encodeHint8StackedPrepared(
                    enc,
                    &aw.qkv_idx_bank,
                    BufferSlice.whole(&self.q_gate_buf),
                    BufferSlice.whole(&self.k_buf),
                    BufferSlice.whole(&self.v_buf),
                    BufferSlice.whole(&self.idx_qk_buf),
                    total_m,
                );
                enc.memoryBarrier();

                const qg_row_bytes: u64 = @as(u64, cfg.qProjOutDim()) * @sizeOf(f32);
                const q_row_bytes: u64 = @as(u64, cfg.qDim()) * @sizeOf(f32);
                const kv_row_bytes: u64 = @as(u64, cfg.kvDim()) * @sizeOf(f32);
                const idx_qk_row_bytes: u64 = @as(u64, cfg.indexerProjOutDim()) * @sizeOf(f32);
                const idx_q_row_bytes: u64 = @as(u64, cfg.indexer_n_heads * cfg.indexer_head_dim) * @sizeOf(f32);
                const max_sel = cfg.indexerBlockTopK() + 1;
                const can_fuse_shape = (cfg.head_dim == 256 and cfg.rotaryDim() == 64);
                const qsa_li_opt = self.qsa_layer_index[li];
                var slot_sync_kvw: [MAX_BATCH_SLOTS]bool = @splat(false);

                const idx_hd_row_bytes: u64 = @as(u64, cfg.indexer_head_dim) * @sizeOf(f16);
                const r = cfg.indexer_compress_ratio;
                var raw_k_off: [MAX_BATCH_SLOTS]usize = undefined;
                var rk_cursor: usize = 0;
                for (slot_indices, 0..) |_, bi| {
                    raw_k_off[bi] = rk_cursor;
                    rk_cursor += (slot_pos[bi] % r) + lens[bi];
                }

                var any_unfused_kv = false;
                var any_new_blks = false;
                var any_sparse = false;
                var any_sparse_blocks = false;
                for (slot_indices, 0..) |si, bi| {
                    const slot_ptr = &self.batch_slots[si].?;
                    const qs = &slot_ptr.layer_states[li].full_attention;
                    const ro64: u64 = @intCast(row_off[bi]);
                    const len_b = lens[bi];
                    const p_off = slot_pos[bi];
                    const kv_len_b = p_off + len_b;
                    try self.qwen4_kernels.encodeQsaPrepQ(
                        enc,
                        BufferSlice.at(&self.q_gate_buf, ro64 * qg_row_bytes),
                        BufferSlice.whole(&aw.q_norm),
                        BufferSlice.at(&self.q_buf, ro64 * q_row_bytes),
                        BufferSlice.at(&self.gate_buf, ro64 * q_row_bytes),
                        len_b,
                        cfg.num_attention_heads,
                        cfg.head_dim,
                        cfg.rotaryDim(),
                        p_off,
                        cfg.rope_theta,
                        cfg.rms_norm_eps,
                        .{},
                    );
                    const is_fused_shape = can_fuse_shape and qs.kv_precision == .i8;
                    var slot_fused_inline = is_fused_shape;
                    if (slot_ptr.mflash_kv) |*mf| {
                        if (len_b > 0) {
                            const mf_li = qsa_li_opt orelse return error.InvalidConfig;
                            const wb = p_off / mflash_kv.BLOCK_TOKENS;
                            const we = (kv_len_b - 1) / mflash_kv.BLOCK_TOKENS + 1;
                            if (we - wb > mf.hot_blocks or mf.needsSyncForWrite(mf_li, wb, we)) {
                                slot_sync_kvw[bi] = true;
                                slot_fused_inline = false;
                                any_unfused_kv = true;
                            } else {
                                try mf.prepareBlocksForWrite(mf_li, wb, we);
                            }
                        }
                    }
                    if (slot_fused_inline) {
                        try self.writeQsaKvSlice(
                            enc,
                            aw,
                            qs,
                            BufferSlice.at(&self.k_buf, ro64 * kv_row_bytes),
                            BufferSlice.at(&self.v_buf, ro64 * kv_row_bytes),
                            len_b,
                            p_off,
                            p_off,
                            .{},
                            true,
                        );
                    } else if (!is_fused_shape) {
                        any_unfused_kv = true;
                        try self.qwen4_kernels.encodeQsaPrepK(
                            enc,
                            BufferSlice.at(&self.k_buf, ro64 * kv_row_bytes),
                            BufferSlice.whole(&aw.k_norm),
                            len_b,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            cfg.rotaryDim(),
                            p_off,
                            cfg.rope_theta,
                            cfg.rms_norm_eps,
                            .{},
                        );
                    }
                    const rk_slice = BufferSlice.at(&self.idx_raw_k_scratch, @as(u64, raw_k_off[bi]) * idx_hd_row_bytes);
                    const tail_len = p_off % r;
                    if (tail_len > 0) {
                        try self.qwen4_kernels.encodeCopyF16Rows(
                            enc,
                            BufferSlice.whole(qs.curTail()),
                            rk_slice,
                            0,
                            0,
                            tail_len,
                            cfg.indexer_head_dim,
                        );
                    }
                    try self.qwen4_kernels.encodeQsaIndexerPrep(
                        enc,
                        BufferSlice.at(&self.idx_qk_buf, ro64 * idx_qk_row_bytes),
                        BufferSlice.whole(&aw.indexer_q_norm),
                        BufferSlice.at(&self.idx_q_buf, ro64 * idx_q_row_bytes),
                        rk_slice,
                        len_b,
                        cfg.indexer_n_heads,
                        cfg.indexer_head_dim,
                        cfg.rotaryDim(),
                        tail_len,
                        p_off,
                        cfg.rope_theta,
                        cfg.rms_norm_eps,
                        .{},
                    );
                    if (kv_len_b / r > p_off / r) any_new_blks = true;
                    if (kv_len_b > cfg.indexer_budget) {
                        any_sparse = true;
                        if (kv_len_b / r > 0) any_sparse_blocks = true;
                    }
                }
                enc.memoryBarrier();

                {
                    for (slot_indices, 0..) |si, bi| {
                        const slot_ptr = &self.batch_slots[si].?;
                        const qs = &slot_ptr.layer_states[li].full_attention;
                        const ro64: u64 = @intCast(row_off[bi]);
                        const len_b = lens[bi];
                        const p_off = slot_pos[bi];
                        const kv_len_b = p_off + len_b;
                        const is_fused_shape = can_fuse_shape and qs.kv_precision == .i8;
                        if (!is_fused_shape or slot_sync_kvw[bi]) {
                            const mf_ref: ?MFlashLayerRef = if (slot_ptr.mflash_kv) |*mf|
                                .{ .store = mf, .layer_idx = qsa_li_opt orelse return error.InvalidConfig, .cmd_ctx = cmd_ctx }
                            else
                                null;
                            try self.runQsaKvWrite(
                                enc,
                                mf_ref,
                                aw,
                                qs,
                                BufferSlice.at(&self.k_buf, ro64 * kv_row_bytes),
                                BufferSlice.at(&self.v_buf, ro64 * kv_row_bytes),
                                len_b,
                                p_off,
                                p_off,
                                .{},
                                is_fused_shape,
                            );
                        }
                        const rk_slice = BufferSlice.at(&self.idx_raw_k_scratch, @as(u64, raw_k_off[bi]) * idx_hd_row_bytes);
                        const tail_len = p_off % r;
                        const total_raw = tail_len + len_b;
                        const first_blk = p_off / r;
                        const end_blk = kv_len_b / r;
                        const num_new_blks = if (end_blk > first_blk) end_blk - first_blk else 0;
                        const new_tail_len = total_raw % r;
                        if (num_new_blks > 0) {
                            try self.qwen4_kernels.encodeQsaUpdateBlockKeys(
                                enc,
                                rk_slice,
                                BufferSlice.whole(&aw.indexer_k_norm),
                                BufferSlice.whole(&qs.idx_block_k),
                                cfg.indexer_head_dim,
                                cfg.rotaryDim(),
                                r,
                                first_blk,
                                num_new_blks,
                                cfg.rope_theta,
                                cfg.rms_norm_eps,
                            );
                        }
                        if (new_tail_len > 0) {
                            try self.qwen4_kernels.encodeCopyF16Rows(
                                enc,
                                rk_slice,
                                BufferSlice.whole(qs.altTail()),
                                num_new_blks * r,
                                0,
                                new_tail_len,
                                cfg.indexer_head_dim,
                            );
                        }
                        qs.tail_active ^= 1;
                    }
                    enc.memoryBarrier();
                }

                const score_tile_cap = @min(self.max_batch, QSA_SCORE_TILE);
                const scores_row_bytes: u64 = @as(u64, self.idx_scores_max_blocks) * @sizeOf(f32);
                const sel_row_bytes: u64 = @as(u64, max_sel) * @sizeOf(u32);
                if (total_m <= score_tile_cap) {
                    if (any_sparse_blocks) {
                        for (slot_indices, 0..) |si, bi| {
                            const len_b = lens[bi];
                            const kv_len_b = slot_pos[bi] + len_b;
                            if (kv_len_b <= cfg.indexer_budget) continue;
                            const qs = &self.batch_slots[si].?.layer_states[li].full_attention;
                            const ro64: u64 = @intCast(row_off[bi]);
                            try self.qwen4_kernels.encodeQsaScoreBlocksOnly(
                                enc,
                                BufferSlice.at(&self.idx_q_buf, ro64 * idx_q_row_bytes),
                                BufferSlice.whole(&qs.idx_block_k),
                                BufferSlice.at(&self.idx_scores_buf, ro64 * scores_row_bytes),
                                len_b,
                                cfg.indexer_n_heads,
                                cfg.indexer_head_dim,
                                r,
                                cfg.indexerBlockTopK(),
                                slot_pos[bi],
                                kv_len_b,
                            );
                        }
                        enc.memoryBarrier();
                    }
                    if (any_sparse) {
                        for (slot_indices, 0..) |_, bi| {
                            const len_b = lens[bi];
                            const kv_len_b = slot_pos[bi] + len_b;
                            if (kv_len_b <= cfg.indexer_budget) continue;
                            const ro64: u64 = @intCast(row_off[bi]);
                            try self.qwen4_kernels.encodeQsaSelectTopkOnly(
                                enc,
                                BufferSlice.at(&self.idx_scores_buf, ro64 * scores_row_bytes),
                                BufferSlice.at(&self.idx_sel_buf, ro64 * sel_row_bytes),
                                BufferSlice.at(&self.idx_num_sel_buf, ro64 * @sizeOf(u32)),
                                len_b,
                                cfg.indexer_n_heads,
                                cfg.indexer_head_dim,
                                r,
                                cfg.indexerBlockTopK(),
                                slot_pos[bi],
                                kv_len_b,
                            );
                        }
                        enc.memoryBarrier();
                    }
                } else if (any_sparse) {
                    for (slot_indices, 0..) |si, bi| {
                        const len_b = lens[bi];
                        const kv_len_b = slot_pos[bi] + len_b;
                        if (kv_len_b <= cfg.indexer_budget) continue;
                        const qs = &self.batch_slots[si].?.layer_states[li].full_attention;
                        const max_comp_b = kv_len_b / r;
                        const ro64: u64 = @intCast(row_off[bi]);
                        var q_off: usize = 0;
                        while (q_off < len_b) {
                            const q_len = nextQsaScoreTileLen(len_b - q_off, score_tile_cap);
                            const q_off64: u64 = @intCast(q_off);
                            const abs_row64 = ro64 + q_off64;
                            if (max_comp_b > 0) {
                                try self.qwen4_kernels.encodeQsaScoreBlocksOnly(
                                    enc,
                                    BufferSlice.at(&self.idx_q_buf, abs_row64 * idx_q_row_bytes),
                                    BufferSlice.whole(&qs.idx_block_k),
                                    BufferSlice.whole(&self.idx_scores_buf),
                                    q_len,
                                    cfg.indexer_n_heads,
                                    cfg.indexer_head_dim,
                                    r,
                                    cfg.indexerBlockTopK(),
                                    slot_pos[bi] + q_off,
                                    kv_len_b,
                                );
                                enc.memoryBarrier();
                            }
                            try self.qwen4_kernels.encodeQsaSelectTopkOnly(
                                enc,
                                BufferSlice.whole(&self.idx_scores_buf),
                                BufferSlice.at(&self.idx_sel_buf, abs_row64 * sel_row_bytes),
                                BufferSlice.at(&self.idx_num_sel_buf, abs_row64 * @sizeOf(u32)),
                                q_len,
                                cfg.indexer_n_heads,
                                cfg.indexer_head_dim,
                                r,
                                cfg.indexerBlockTopK(),
                                slot_pos[bi] + q_off,
                                kv_len_b,
                            );
                            enc.memoryBarrier();
                            q_off += q_len;
                        }
                    }
                }

                // Concurrent per-slot QSA SDPA (Bq4 block-union NAX SDPA for sparse len_b > 8!)
                const qsa_bq = Qwen4KernelLib.qsaBatchedQFactor(cfg.num_attention_heads, cfg.num_key_value_heads);
                const max_union_per_group: u64 = if (qsa_bq >= 2) @intCast(qsa_bq * max_sel) else 1;
                var slot_use_bq4: [MAX_BATCH_SLOTS]bool = @splat(false);
                var slot_union_off: [MAX_BATCH_SLOTS]u64 = @splat(0);
                var union_grp_cursor: u64 = 0;
                var any_bq4 = false;

                if (any_sparse and qsa_bq >= 2) {
                    for (slot_indices, 0..) |si, bi| {
                        const slot_ptr = &self.batch_slots[si].?;
                        const qs = &slot_ptr.layer_states[li].full_attention;
                        const len_b = lens[bi];
                        const kv_len_b = slot_pos[bi] + len_b;
                        if (kv_len_b <= cfg.indexer_budget or len_b <= 8) continue;
                        const can_bq4 = if (slot_ptr.mflash_kv) |mf|
                            ((kv_len_b <= mf.hot_tokens or mf.hot_blocks >= (16 / r)) and self.qwen4_kernels.canUseQsaSdpaPrefillGqaNaxBq4MFlash(
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                cfg.head_dim,
                                cfg.indexer_compress_ratio,
                                max_sel,
                                qs.kv_precision == .i8,
                            ))
                        else
                            self.qwen4_kernels.canUseQsaSdpaPrefillGqaNaxBq4(
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                cfg.head_dim,
                                cfg.indexer_compress_ratio,
                                max_sel,
                                qs.kv_precision == .i8,
                            );
                        if (!can_bq4) continue;
                        const ro64: u64 = @intCast(row_off[bi]);
                        const grp_off = union_grp_cursor;
                        const n_grps: u64 = @intCast((len_b + qsa_bq - 1) / qsa_bq);
                        try self.qwen4_kernels.encodeQsaBuildBlockUnion(
                            enc,
                            BufferSlice.at(&self.idx_sel_buf, ro64 * sel_row_bytes),
                            BufferSlice.at(&self.idx_num_sel_buf, ro64 * @sizeOf(u32)),
                            BufferSlice.at(&self.qsa_union_blks, grp_off * max_union_per_group * @sizeOf(u32)),
                            BufferSlice.at(&self.qsa_union_counts, grp_off * @sizeOf(u32)),
                            len_b,
                            max_sel,
                            qsa_bq,
                        );
                        slot_use_bq4[bi] = true;
                        slot_union_off[bi] = grp_off;
                        union_grp_cursor += n_grps;
                        any_bq4 = true;
                    }
                    if (any_bq4) enc.memoryBarrier();
                }

                var dummy_flags = QsaSplitKMergeFlags{};
                for (slot_indices, 0..) |si, bi| {
                    const slot_ptr = &self.batch_slots[si].?;
                    const qs = &slot_ptr.layer_states[li].full_attention;
                    const ro64: u64 = @intCast(row_off[bi]);
                    const len_b = lens[bi];
                    const p_off = slot_pos[bi];
                    const kv_len_b = p_off + len_b;
                    const q_slice = BufferSlice.at(&self.q_buf, ro64 * q_row_bytes);
                    const out_slice = BufferSlice.at(&self.attn_out, ro64 * q_row_bytes);

                    if (slot_ptr.mflash_kv) |*mf| {
                        const mf_li = qsa_li_opt orelse return error.InvalidConfig;
                        if (kv_len_b > cfg.indexer_budget) {
                            if (slot_use_bq4[bi]) {
                                const grp_off = slot_union_off[bi];
                                try self.runMFlashSparseNaxPrefill(
                                    enc,
                                    mf,
                                    mf_li,
                                    cmd_ctx,
                                    qs,
                                    q_slice,
                                    BufferSlice.at(&self.qsa_union_blks, grp_off * max_union_per_group * @sizeOf(u32)),
                                    BufferSlice.at(&self.qsa_union_counts, grp_off * @sizeOf(u32)),
                                    out_slice,
                                    len_b,
                                    kv_len_b,
                                    p_off,
                                    qsa_bq * max_sel,
                                    qsa_bq,
                                    true,
                                );
                            } else if (len_b > 8 and (kv_len_b <= mf.hot_tokens or mf.hot_blocks >= (32 / r)) and self.qwen4_kernels.canUseQsaSdpaPrefillGqaNaxMFlash(
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                cfg.head_dim,
                                cfg.indexer_compress_ratio,
                                qs.kv_precision == .i8,
                            )) {
                                try self.runMFlashSparseNaxPrefill(
                                    enc,
                                    mf,
                                    mf_li,
                                    cmd_ctx,
                                    qs,
                                    q_slice,
                                    BufferSlice.at(&self.idx_sel_buf, ro64 * sel_row_bytes),
                                    BufferSlice.at(&self.idx_num_sel_buf, ro64 * @sizeOf(u32)),
                                    out_slice,
                                    len_b,
                                    kv_len_b,
                                    p_off,
                                    max_sel,
                                    1,
                                    false,
                                );
                            } else {
                                try self.runMFlashSplitK(
                                    enc,
                                    mf,
                                    mf_li,
                                    cmd_ctx,
                                    .sparse_general,
                                    qs,
                                    q_slice,
                                    BufferSlice.whole(&self.gate_buf),
                                    BufferSlice.at(&self.idx_sel_buf, ro64 * sel_row_bytes),
                                    BufferSlice.at(&self.idx_num_sel_buf, ro64 * @sizeOf(u32)),
                                    out_slice,
                                    BufferSlice.whole(&self.sdpa_partial_ml),
                                    out_slice,
                                    len_b,
                                    kv_len_b,
                                    p_off,
                                    max_sel,
                                    1,
                                    false,
                                    &dummy_flags,
                                );
                            }
                        } else if (len_b > 8 and self.qwen4_kernels.canUseQsaSdpaDensePrefillGqaNaxMFlash(
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            qs.kv_precision == .i8,
                        )) {
                            try self.runMFlashDenseNaxPrefill(
                                enc,
                                mf,
                                mf_li,
                                cmd_ctx,
                                qs,
                                q_slice,
                                out_slice,
                                len_b,
                                kv_len_b,
                                p_off,
                                qsa_bq,
                            );
                        } else {
                            try self.runMFlashSplitK(
                                enc,
                                mf,
                                mf_li,
                                cmd_ctx,
                                if (qs.kv_precision == .i8) .dense_i8 else .dense_f32,
                                qs,
                                q_slice,
                                BufferSlice.whole(&self.gate_buf),
                                BufferSlice.whole(&self.idx_sel_buf),
                                BufferSlice.whole(&self.idx_num_sel_buf),
                                out_slice,
                                BufferSlice.whole(&self.sdpa_partial_ml),
                                out_slice,
                                len_b,
                                kv_len_b,
                                p_off,
                                0,
                                1,
                                false,
                                &dummy_flags,
                            );
                        }
                    } else if (kv_len_b > cfg.indexer_budget) {
                        if (slot_use_bq4[bi]) {
                            const grp_off = slot_union_off[bi];
                            try self.qwen4_kernels.encodeQsaSdpaPrefillGqaNaxBq4(
                                enc,
                                q_slice,
                                BufferSlice.whole(&qs.k_cache),
                                BufferSlice.whole(&qs.v_cache),
                                if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                                if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                                BufferSlice.at(&self.qsa_union_blks, grp_off * max_union_per_group * @sizeOf(u32)),
                                BufferSlice.at(&self.qsa_union_counts, grp_off * @sizeOf(u32)),
                                out_slice,
                                len_b,
                                kv_len_b,
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                cfg.head_dim,
                                p_off,
                                cfg.indexer_compress_ratio,
                                qs.padded_seq,
                                qsa_bq * max_sel,
                                qsa_bq,
                            );
                        } else if (len_b > 8 and self.qwen4_kernels.canUseQsaSdpaPrefillGqaNax(
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            cfg.indexer_compress_ratio,
                            qs.kv_precision == .i8,
                        )) {
                            try self.qwen4_kernels.encodeQsaSdpaPrefillGqaNax(
                                enc,
                                q_slice,
                                BufferSlice.whole(&qs.k_cache),
                                BufferSlice.whole(&qs.v_cache),
                                if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                                if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                                BufferSlice.at(&self.idx_sel_buf, ro64 * sel_row_bytes),
                                BufferSlice.at(&self.idx_num_sel_buf, ro64 * @sizeOf(u32)),
                                out_slice,
                                len_b,
                                kv_len_b,
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                cfg.head_dim,
                                p_off,
                                cfg.indexer_compress_ratio,
                                qs.padded_seq,
                                max_sel,
                            );
                        } else {
                            try self.qwen4_kernels.encodeQsaSdpaSplitKStage1(
                                enc,
                                q_slice,
                                BufferSlice.whole(&qs.k_cache),
                                BufferSlice.whole(&qs.v_cache),
                                if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                                if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                                BufferSlice.at(&self.idx_sel_buf, ro64 * sel_row_bytes),
                                BufferSlice.at(&self.idx_num_sel_buf, ro64 * @sizeOf(u32)),
                                out_slice,
                                BufferSlice.whole(&self.sdpa_partial_ml),
                                out_slice,
                                len_b,
                                kv_len_b,
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                cfg.head_dim,
                                p_off,
                                cfg.indexer_compress_ratio,
                                qs.padded_seq,
                                max_sel,
                                1,
                            );
                        }
                    } else if (len_b > 8 and self.qwen4_kernels.canUseQsaSdpaDensePrefillGqaNax(
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        qs.kv_precision == .i8,
                    )) {
                        try self.qwen4_kernels.encodeQsaSdpaDensePrefillGqaNax(
                            enc,
                            q_slice,
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            if (qs.k_scales) |*b| BufferSlice.whole(b) else null,
                            if (qs.v_scales) |*b| BufferSlice.whole(b) else null,
                            out_slice,
                            len_b,
                            kv_len_b,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            p_off,
                            qs.padded_seq,
                            qsa_bq,
                        );
                    } else if (qs.kv_precision == .i8) {
                        try self.qwen4_kernels.encodeQsaSdpaDenseSplitKI8Stage1(
                            enc,
                            q_slice,
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            BufferSlice.whole(&qs.k_scales.?),
                            BufferSlice.whole(&qs.v_scales.?),
                            out_slice,
                            BufferSlice.whole(&self.sdpa_partial_ml),
                            out_slice,
                            len_b,
                            kv_len_b,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            p_off,
                            qs.padded_seq,
                            1,
                        );
                    } else {
                        try self.qwen4_kernels.encodeQsaSdpaDenseSplitKF32Stage1(
                            enc,
                            q_slice,
                            BufferSlice.whole(&qs.k_cache),
                            BufferSlice.whole(&qs.v_cache),
                            out_slice,
                            BufferSlice.whole(&self.sdpa_partial_ml),
                            out_slice,
                            len_b,
                            kv_len_b,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            p_off,
                            qs.padded_seq,
                            1,
                        );
                    }
                }
                enc.memoryBarrier();

                // Shared Attention Sigmoid Gate + O Proj + HC Inject across `total_m`
                if (self.useW8A8Nax(total_m) and (cfg.qDim() % HINT8_BLOCK_SIZE) == 0) {
                    try self.qwen4_kernels.encodeAttnSigmoidGateFwhtI8(
                        enc,
                        BufferSlice.whole(&self.attn_out),
                        BufferSlice.whole(&self.gate_buf),
                        BufferSlice.whole(&self.x_i8_buf),
                        BufferSlice.whole(&self.x_scales_buf),
                        total_m,
                        cfg.qDim(),
                    );
                    enc.memoryBarrier();
                    if (!use_f16_hyper and total_m <= 32 and (aw.o_proj.rows_per_expert % 32) == 0 and
                        self.qwen4_kernels.matmul_i8_w8a8_nax_pc_narrow_hc_inject_16x32 != null)
                    {
                        try self.qwen4_kernels.encodeMatmulI8W8A8NaxNarrowHcInject(
                            enc,
                            BufferSlice.whole(&self.x_i8_buf),
                            BufferSlice.whole(&self.x_scales_buf),
                            aw.o_proj.weightsSlice(),
                            aw.o_proj.scalesSlice(),
                            BufferSlice.whole(&self.hc_inject),
                            BufferSlice.whole(&self.hyper_buf),
                            total_m,
                            aw.o_proj.rows_per_expert,
                            aw.o_proj.cols,
                            hc,
                        );
                        enc.memoryBarrier();
                    } else {
                        try self.encodeHint8LinearPrepared(enc, &aw.o_proj, BufferSlice.whole(&self.sub_out), total_m);
                        enc.memoryBarrier();
                        if (use_f16_hyper) {
                            try self.qwen4_kernels.encodeHcInjectF16(
                                enc,
                                BufferSlice.whole(&self.hyper_buf),
                                BufferSlice.whole(&self.sub_out),
                                BufferSlice.whole(&self.hc_inject),
                                total_m,
                                d,
                                hc,
                            );
                        } else {
                            try self.qwen4_kernels.encodeHcInject(
                                enc,
                                BufferSlice.whole(&self.hyper_buf),
                                BufferSlice.whole(&self.sub_out),
                                BufferSlice.whole(&self.hc_inject),
                                total_m,
                                d,
                                hc,
                            );
                        }
                        enc.memoryBarrier();
                    }
                } else {
                    try self.qwen4_kernels.encodeAttnSigmoidGate(
                        enc,
                        BufferSlice.whole(&self.attn_out),
                        BufferSlice.whole(&self.gate_buf),
                        total_m * cfg.qDim(),
                    );
                    enc.memoryBarrier();
                    try self.encodeOutProjAndHcInject(enc, BufferSlice.whole(&self.attn_out), &aw.o_proj, total_m, use_f16_hyper);
                }
            },
        }

        // 3. Shared MoE across all `total_m` packed tokens (reads all 256 experts ONCE across all B prompts!)
        try self.encodeMoeSublayer(enc, lw, total_m, use_f16_hyper);
    }

    fn encodeMoeSublayer(
        self: *Qwen4MetalSession,
        enc: *ComputeEncoder,
        lw: *const MetalLayerWeights,
        seq_len: usize,
        use_f16_hyper: bool,
    ) MetalError!void {
        if (self.weights.expert_cache) |ec| {
            const base = @intFromPtr(self.weights.layers.ptr);
            const cur = @intFromPtr(lw);
            const end = base + self.weights.layers.len * @sizeOf(MetalLayerWeights);
            if (cur >= base and cur < end) {
                const li = (cur - base) / @sizeOf(MetalLayerWeights);
                return self.encodeMoeSublayerCached(enc, lw, li, ec, seq_len, use_f16_hyper);
            }
        }
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;

        try self.encodeHcForward(enc, &lw.mlp_hc, seq_len, use_f16_hyper);
        const mw = &lw.moe;

        if (seq_len == 1) {
            // Wave 1: Overlap input FWHT-256 rotation with BF16 router projection
            try self.int8_kernels.encodeRotateHint8B256(enc, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.x_rot_buf), 1, d, HINT8_SEED);
            try self.qwen4_kernels.encodeMoeRouterProjOnly(
                enc,
                BufferSlice.whole(&self.mixed_buf),
                BufferSlice.whole(&mw.router_gate),
                BufferSlice.whole(&mw.shared_expert_gate),
                BufferSlice.whole(&self.moe_router_logits),
                BufferSlice.whole(&self.moe_sh_gate),
                1,
                d,
                cfg.num_experts,
                cfg.num_experts_per_tok,
            );
            enc.memoryBarrier();

            if (cfg.num_experts <= 256 and cfg.num_experts_per_tok <= 32) {
                // Wave 2: 512-TG Fused TopK+Routed Gate/Up/SiLU || 64-TG Shared SwiGLU (576 TGs concurrent, kills 40 barriers!)
                if (mw.is_hint4l) {
                    try self.qwen4_kernels.encodeMoeTopkGateUpSiluH4l(
                        enc,
                        BufferSlice.whole(&self.x_rot_buf),
                        BufferSlice.whole(&self.moe_router_logits),
                        BufferSlice.whole(&self.moe_topk_idx),
                        BufferSlice.whole(&self.moe_topk_w),
                        mw.experts_gate.weightsSlice(),
                        mw.experts_gate.scalesSlice(),
                        mw.experts_up.weightsSlice(),
                        mw.experts_up.scalesSlice(),
                        BufferSlice.whole(&self.moe_act),
                        d,
                        cfg.moe_intermediate_size,
                        cfg.num_experts_per_tok,
                        cfg.num_experts,
                    );
                } else {
                    try self.qwen4_kernels.encodeMoeTopkGateUpSiluH8(
                        enc,
                        BufferSlice.whole(&self.x_rot_buf),
                        BufferSlice.whole(&self.moe_router_logits),
                        BufferSlice.whole(&self.moe_topk_idx),
                        BufferSlice.whole(&self.moe_topk_w),
                        mw.experts_gate.weightsSlice(),
                        mw.experts_gate.scalesSlice(),
                        mw.experts_up.weightsSlice(),
                        mw.experts_up.scalesSlice(),
                        BufferSlice.whole(&self.moe_act),
                        d,
                        cfg.moe_intermediate_size,
                        cfg.num_experts_per_tok,
                        cfg.num_experts,
                    );
                }
                try self.qwen4_kernels.encodeSharedSwiGluSmallMH8(
                    enc,
                    BufferSlice.whole(&self.x_rot_buf),
                    mw.shared_gate_up_bank.sliceWeightSlice(0),
                    mw.shared_gate_up_bank.sliceScaleSlice(0),
                    mw.shared_gate_up_bank.sliceWeightSlice(1),
                    mw.shared_gate_up_bank.sliceScaleSlice(1),
                    BufferSlice.whole(&self.moe_sh_act),
                    1,
                    cfg.shared_expert_intermediate_size,
                    d,
                );
                enc.memoryBarrier();

                // Wave 3: 16-TG Routed || 2-TG Shared L2-resident FWHT-256 (concurrent in ONE wave!)
                try self.int8_kernels.encodeRotateHint8B256(
                    enc,
                    BufferSlice.whole(&self.moe_act),
                    BufferSlice.whole(&self.moe_act_rot),
                    cfg.num_experts_per_tok,
                    cfg.moe_intermediate_size,
                    HINT8_SEED,
                );
                try self.int8_kernels.encodeRotateHint8B256(
                    enc,
                    BufferSlice.whole(&self.moe_sh_act),
                    BufferSlice.whole(&self.moe_sh_act_rot),
                    1,
                    cfg.shared_expert_intermediate_size,
                    HINT8_SEED,
                );
                enc.memoryBarrier();
            } else {
                // Fallback for E > 256 or K > 32: standalone TopK || Shared SwiGLU -> Routed Gate/Up -> FWHT
                try self.qwen4_kernels.encodeMoeRouterTopkOnly(
                    enc,
                    BufferSlice.whole(&self.moe_router_logits),
                    BufferSlice.whole(&self.moe_topk_idx),
                    BufferSlice.whole(&self.moe_topk_w),
                    1,
                    d,
                    cfg.num_experts,
                    cfg.num_experts_per_tok,
                );
                try self.qwen4_kernels.encodeSharedSwiGluSmallMH8(
                    enc,
                    BufferSlice.whole(&self.x_rot_buf),
                    mw.shared_gate_up_bank.sliceWeightSlice(0),
                    mw.shared_gate_up_bank.sliceScaleSlice(0),
                    mw.shared_gate_up_bank.sliceWeightSlice(1),
                    mw.shared_gate_up_bank.sliceScaleSlice(1),
                    BufferSlice.whole(&self.moe_sh_act),
                    1,
                    cfg.shared_expert_intermediate_size,
                    d,
                );
                enc.memoryBarrier();

                if (mw.is_hint4l) {
                    try self.qwen4_kernels.encodeMoeGateUpSiluH4l(
                        enc,
                        BufferSlice.whole(&self.x_rot_buf),
                        BufferSlice.whole(&self.moe_topk_idx),
                        mw.experts_gate.weightsSlice(),
                        mw.experts_gate.scalesSlice(),
                        mw.experts_up.weightsSlice(),
                        mw.experts_up.scalesSlice(),
                        BufferSlice.whole(&self.moe_act),
                        1,
                        d,
                        cfg.moe_intermediate_size,
                        cfg.num_experts_per_tok,
                        cfg.num_experts,
                    );
                } else {
                    try self.qwen4_kernels.encodeMoeGateUpSiluH8(
                        enc,
                        BufferSlice.whole(&self.x_rot_buf),
                        BufferSlice.whole(&self.moe_topk_idx),
                        mw.experts_gate.weightsSlice(),
                        mw.experts_gate.scalesSlice(),
                        mw.experts_up.weightsSlice(),
                        mw.experts_up.scalesSlice(),
                        BufferSlice.whole(&self.moe_act),
                        1,
                        d,
                        cfg.moe_intermediate_size,
                        cfg.num_experts_per_tok,
                        cfg.num_experts,
                    );
                }
                try self.int8_kernels.encodeRotateHint8B256(
                    enc,
                    BufferSlice.whole(&self.moe_sh_act),
                    BufferSlice.whole(&self.moe_sh_act_rot),
                    1,
                    cfg.shared_expert_intermediate_size,
                    HINT8_SEED,
                );
                enc.memoryBarrier();

                try self.int8_kernels.encodeRotateHint8B256(
                    enc,
                    BufferSlice.whole(&self.moe_act),
                    BufferSlice.whole(&self.moe_act_rot),
                    cfg.num_experts_per_tok,
                    cfg.moe_intermediate_size,
                    HINT8_SEED,
                );
                enc.memoryBarrier();
            }

            // Wave 4 (or Wave 5 fallback): Zero-barrier 256-TG routed down + shared down + HC inject!
            if (mw.is_hint4l) {
                try self.qwen4_kernels.encodeMoeDownInjectH4l(
                    enc,
                    BufferSlice.whole(&self.moe_act_rot),
                    BufferSlice.whole(&self.moe_topk_idx),
                    BufferSlice.whole(&self.moe_topk_w),
                    mw.experts_down.weightsSlice(),
                    mw.experts_down.scalesSlice(),
                    BufferSlice.whole(&self.moe_sh_act_rot),
                    BufferSlice.whole(&self.moe_sh_gate),
                    mw.shared_down.weightsSlice(),
                    mw.shared_down.scalesSlice(),
                    BufferSlice.whole(&self.hc_inject),
                    BufferSlice.whole(&self.hyper_buf),
                    d,
                    cfg.moe_intermediate_size,
                    cfg.shared_expert_intermediate_size,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                    hc,
                );
            } else {
                try self.qwen4_kernels.encodeMoeDownInjectH8(
                    enc,
                    BufferSlice.whole(&self.moe_act_rot),
                    BufferSlice.whole(&self.moe_topk_idx),
                    BufferSlice.whole(&self.moe_topk_w),
                    mw.experts_down.weightsSlice(),
                    mw.experts_down.scalesSlice(),
                    BufferSlice.whole(&self.moe_sh_act_rot),
                    BufferSlice.whole(&self.moe_sh_gate),
                    mw.shared_down.weightsSlice(),
                    mw.shared_down.scalesSlice(),
                    BufferSlice.whole(&self.hc_inject),
                    BufferSlice.whole(&self.hyper_buf),
                    d,
                    cfg.moe_intermediate_size,
                    cfg.shared_expert_intermediate_size,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                    hc,
                );
            }
            enc.memoryBarrier();
            return;
        }

        if (seq_len <= 8 and seq_len * cfg.num_experts_per_tok <= 64) {
            // Wave 1: Overlap input rotation with single-read BF16 router projection
            try self.int8_kernels.encodeRotateHint8B256(enc, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.x_rot_buf), seq_len, d, HINT8_SEED);
            try self.qwen4_kernels.encodeMoeRouterProjOnly(
                enc,
                BufferSlice.whole(&self.mixed_buf),
                BufferSlice.whole(&mw.router_gate),
                BufferSlice.whole(&mw.shared_expert_gate),
                BufferSlice.whole(&self.moe_router_logits),
                BufferSlice.whole(&self.moe_sh_gate),
                seq_len,
                d,
                cfg.num_experts,
                cfg.num_experts_per_tok,
            );
            enc.memoryBarrier();

            // Wave 2: 1-TG parallel TopK+Dedup || 64..128-TG Shared SwiGLU (100% 40-core saturated!)
            try self.qwen4_kernels.encodeMoeRouterTopkDedupSmallMOnly(
                enc,
                BufferSlice.whole(&self.moe_router_logits),
                BufferSlice.whole(&self.moe_topk_idx),
                BufferSlice.whole(&self.moe_topk_w),
                BufferSlice.whole(&self.moe_exp_offsets),
                BufferSlice.whole(&self.moe_sorted_slots),
                seq_len,
                cfg.moe_intermediate_size,
                cfg.num_experts,
                cfg.num_experts_per_tok,
            );
            try self.qwen4_kernels.encodeSharedSwiGluSmallMH8(
                enc,
                BufferSlice.whole(&self.x_rot_buf),
                mw.shared_gate_up_bank.sliceWeightSlice(0),
                mw.shared_gate_up_bank.sliceScaleSlice(0),
                mw.shared_gate_up_bank.sliceWeightSlice(1),
                mw.shared_gate_up_bank.sliceScaleSlice(1),
                BufferSlice.whole(&self.moe_sh_act),
                seq_len,
                cfg.shared_expert_intermediate_size,
                d,
            );
            enc.memoryBarrier();

            // Wave 3: 64-TG/expert Deduplicated Routed gate+up+SiLU || FP16 FWHT-256 of shared activation
            if (mw.is_hint4l) {
                try self.qwen4_kernels.encodeMoeGateUpSiluDedupH4l(
                    enc,
                    BufferSlice.whole(&self.x_rot_buf),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_sorted_slots),
                    mw.experts_gate.weightsSlice(),
                    mw.experts_gate.scalesSlice(),
                    mw.experts_up.weightsSlice(),
                    mw.experts_up.scalesSlice(),
                    BufferSlice.whole(&self.moe_act),
                    seq_len,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                );
            } else {
                try self.qwen4_kernels.encodeMoeGateUpSiluDedupH8(
                    enc,
                    BufferSlice.whole(&self.x_rot_buf),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_sorted_slots),
                    mw.experts_gate.weightsSlice(),
                    mw.experts_gate.scalesSlice(),
                    mw.experts_up.weightsSlice(),
                    mw.experts_up.scalesSlice(),
                    BufferSlice.whole(&self.moe_act),
                    seq_len,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                );
            }
            try self.qwen4_kernels.encodeRotateHint8B256F16(
                enc,
                BufferSlice.whole(&self.moe_sh_act),
                BufferSlice.whole(&self.moe_sh_act_rot),
                seq_len,
                cfg.shared_expert_intermediate_size,
                HINT8_SEED,
            );
            enc.memoryBarrier();

            // Wave 4: L2-resident FP16 FWHT-256 of routed activations (rotates ONCE -> zero per-TG redundant FWHT!)
            try self.qwen4_kernels.encodeRotateHint8B256F16(
                enc,
                BufferSlice.whole(&self.moe_act),
                BufferSlice.whole(&self.moe_act_rot),
                seq_len * cfg.num_experts_per_tok,
                cfg.moe_intermediate_size,
                HINT8_SEED,
            );
            enc.memoryBarrier();

            // Wave 5: Zero-barrier routed down + shared down + HC inject (half4 activation loads!)
            if (mw.is_hint4l) {
                try self.qwen4_kernels.encodeMoeDownInjectDedupH4lF16(
                    enc,
                    BufferSlice.whole(&self.moe_act_rot),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_sorted_slots),
                    BufferSlice.whole(&self.moe_topk_w),
                    mw.experts_down.weightsSlice(),
                    mw.experts_down.scalesSlice(),
                    BufferSlice.whole(&self.moe_sh_act_rot),
                    BufferSlice.whole(&self.moe_sh_gate),
                    mw.shared_down.weightsSlice(),
                    mw.shared_down.scalesSlice(),
                    BufferSlice.whole(&self.hc_inject),
                    BufferSlice.whole(&self.hyper_buf),
                    seq_len,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.shared_expert_intermediate_size,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                    hc,
                );
            } else {
                try self.qwen4_kernels.encodeMoeDownInjectDedupH8F16(
                    enc,
                    BufferSlice.whole(&self.moe_act_rot),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_sorted_slots),
                    BufferSlice.whole(&self.moe_topk_w),
                    mw.experts_down.weightsSlice(),
                    mw.experts_down.scalesSlice(),
                    BufferSlice.whole(&self.moe_sh_act_rot),
                    BufferSlice.whole(&self.moe_sh_gate),
                    mw.shared_down.weightsSlice(),
                    mw.shared_down.scalesSlice(),
                    BufferSlice.whole(&self.hc_inject),
                    BufferSlice.whole(&self.hyper_buf),
                    seq_len,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.shared_expert_intermediate_size,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                    hc,
                );
            }
            enc.memoryBarrier();
            return;
        }

        // Prefill MoE (M >= 9): native int8xint8->int32 W8A8 NAX Grouped MoE on Apple10+, or HINT8-PC fallback
        if (self.qwen4_kernels.has_nax and self.int8_kernels.hasW8A8Nax()) {
            try self.int8_kernels.encodeFwhtQuantizeI8Pc(
                enc,
                BufferSlice.whole(&self.mixed_buf),
                BufferSlice.whole(&self.x_i8_buf),
                BufferSlice.whole(&self.x_scales_buf),
                seq_len,
                d,
                HINT8_SEED,
            );
            try self.qwen4_kernels.encodeMoeRouter(
                enc,
                BufferSlice.whole(&self.mixed_buf),
                BufferSlice.whole(&mw.router_gate),
                BufferSlice.whole(&mw.shared_expert_gate),
                BufferSlice.whole(&self.moe_router_logits),
                BufferSlice.whole(&self.moe_topk_idx),
                BufferSlice.whole(&self.moe_topk_w),
                BufferSlice.whole(&self.moe_sh_gate),
                seq_len,
                d,
                cfg.num_experts,
                cfg.num_experts_per_tok,
            );
            enc.memoryBarrier();

            // Bucket-sort routed slots (+ flattened tile worklist + indirect dispatch args) || Single-dispatch Stacked Shared `[gate; up]`!
            try self.qwen4_kernels.encodeMoeBucketSortWithIndirect(
                enc,
                BufferSlice.whole(&self.moe_topk_idx),
                BufferSlice.whole(&self.moe_exp_offsets),
                BufferSlice.whole(&self.moe_sorted_slots),
                BufferSlice.whole(&self.moe_slot_to_sorted),
                BufferSlice.whole(&self.moe_worklist),
                seq_len,
                d,
                cfg.moe_intermediate_size,
                cfg.num_experts,
                cfg.num_experts_per_tok,
            );
            try self.int8_kernels.encodeMatmulI8W8A8PcStacked4(
                enc,
                BufferSlice.whole(&self.x_i8_buf),
                BufferSlice.whole(&self.x_scales_buf),
                mw.shared_gate_up_bank.weightsSlice(),
                mw.shared_gate_up_bank.scalesSlice(),
                BufferSlice.whole(&self.moe_sh_act),
                BufferSlice.whole(&self.moe_sh_up_tmp),
                null,
                null,
                seq_len,
                d,
                mw.shared_gate_up_bank.num_slices,
                mw.shared_gate_up_bank.slice_rows,
                mw.shared_gate_up_bank.scale_elem_offsets,
                false,
            );
            enc.memoryBarrier();

            // Gather expert-sorted x_i8 || Fused SiLU*up + FWHT + per-row i8 quantize for shared expert
            try self.qwen4_kernels.encodeMoeGatherXI8(
                enc,
                BufferSlice.whole(&self.x_i8_buf),
                BufferSlice.whole(&self.x_scales_buf),
                BufferSlice.whole(&self.moe_sorted_slots),
                BufferSlice.whole(&self.moe_sorted_x_i8),
                BufferSlice.whole(&self.moe_sorted_x_scales),
                seq_len,
                d,
                cfg.num_experts_per_tok,
                cfg.num_experts,
            );
            try self.int8_kernels.encodeSiluMulFwhtI8Pc(
                enc,
                BufferSlice.whole(&self.moe_sh_act),
                BufferSlice.whole(&self.moe_sh_up_tmp),
                BufferSlice.whole(&self.moe_sh_act_i8),
                BufferSlice.whole(&self.moe_sh_act_scales),
                seq_len,
                cfg.shared_expert_intermediate_size,
                HINT8_SEED,
            );
            enc.memoryBarrier();

            // Indirect-grid Fused Grouped NAX routed gate+up+SiLU || W8A8 NAX shared expert down
            const use_fused_moe_gu_fwht = !mw.is_hint4l and cfg.moe_intermediate_size == 512 and
                self.qwen4_kernels.moe_grouped_gate_up_silu_fwht_i8_w8a8_nax_pc != null;
            if (use_fused_moe_gu_fwht) {
                try self.qwen4_kernels.encodeMoeGroupedGateUpSiluFwhtI8W8A8NaxIndirect(
                    enc,
                    BufferSlice.whole(&self.moe_sorted_x_i8),
                    BufferSlice.whole(&self.moe_sorted_x_scales),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_worklist),
                    mw.experts_gate.weightsSlice(),
                    mw.experts_gate.scalesSlice(),
                    mw.experts_up.weightsSlice(),
                    mw.experts_up.scalesSlice(),
                    BufferSlice.whole(&self.moe_sorted_act_i8),
                    BufferSlice.whole(&self.moe_sorted_act_scales),
                    seq_len,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                );
            } else if (mw.is_hint4l) {
                try self.qwen4_kernels.encodeMoeGroupedGateUpSiluW4A8NaxIndirect(
                    enc,
                    BufferSlice.whole(&self.moe_sorted_x_i8),
                    BufferSlice.whole(&self.moe_sorted_x_scales),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_worklist),
                    mw.experts_gate.weightsSlice(),
                    mw.experts_gate.scalesSlice(),
                    mw.experts_up.weightsSlice(),
                    mw.experts_up.scalesSlice(),
                    BufferSlice.whole(&self.moe_act),
                    seq_len,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                );
            } else {
                try self.qwen4_kernels.encodeMoeGroupedGateUpSiluW8A8NaxIndirect(
                    enc,
                    BufferSlice.whole(&self.moe_sorted_x_i8),
                    BufferSlice.whole(&self.moe_sorted_x_scales),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_worklist),
                    mw.experts_gate.weightsSlice(),
                    mw.experts_gate.scalesSlice(),
                    mw.experts_up.weightsSlice(),
                    mw.experts_up.scalesSlice(),
                    BufferSlice.whole(&self.moe_act),
                    seq_len,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                );
            }
            try self.int8_kernels.encodeMatmulI8W8A8Pc(
                enc,
                BufferSlice.whole(&self.moe_sh_act_i8),
                BufferSlice.whole(&self.moe_sh_act_scales),
                mw.shared_down.weightsSlice(),
                mw.shared_down.scalesSlice(),
                null,
                BufferSlice.whole(&self.moe_sh_down),
                seq_len,
                d,
                cfg.shared_expert_intermediate_size,
            );
            enc.memoryBarrier();

            if (!use_fused_moe_gu_fwht) {
                // FWHT + per-row INT8 quantize sorted routed activations
                try self.int8_kernels.encodeFwhtQuantizeI8Pc(
                    enc,
                    BufferSlice.whole(&self.moe_act),
                    BufferSlice.whole(&self.moe_sorted_act_i8),
                    BufferSlice.whole(&self.moe_sorted_act_scales),
                    seq_len * cfg.num_experts_per_tok,
                    cfg.moe_intermediate_size,
                    HINT8_SEED,
                );
                enc.memoryBarrier();
            }

            // Indirect-grid Grouped NAX routed down -> FP16 `moe_sorted_down`!
            if (mw.is_hint4l) {
                try self.qwen4_kernels.encodeMoeGroupedDownW4A8NaxIndirect(
                    enc,
                    BufferSlice.whole(&self.moe_sorted_act_i8),
                    BufferSlice.whole(&self.moe_sorted_act_scales),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_worklist),
                    mw.experts_down.weightsSlice(),
                    mw.experts_down.scalesSlice(),
                    BufferSlice.whole(&self.moe_sorted_down),
                    seq_len,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                );
            } else {
                try self.qwen4_kernels.encodeMoeGroupedDownW8A8NaxIndirect(
                    enc,
                    BufferSlice.whole(&self.moe_sorted_act_i8),
                    BufferSlice.whole(&self.moe_sorted_act_scales),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_worklist),
                    mw.experts_down.weightsSlice(),
                    mw.experts_down.scalesSlice(),
                    BufferSlice.whole(&self.moe_sorted_down),
                    seq_len,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                );
            }
            enc.memoryBarrier();
        } else {
            // Non-NAX HINT8-PC grouped prefill fallback
            try self.int8_kernels.encodeRotateHint8B256(enc, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.x_rot_buf), seq_len, d, HINT8_SEED);
            try self.qwen4_kernels.encodeMoeRouter(
                enc,
                BufferSlice.whole(&self.mixed_buf),
                BufferSlice.whole(&mw.router_gate),
                BufferSlice.whole(&mw.shared_expert_gate),
                BufferSlice.whole(&self.moe_router_logits),
                BufferSlice.whole(&self.moe_topk_idx),
                BufferSlice.whole(&self.moe_topk_w),
                BufferSlice.whole(&self.moe_sh_gate),
                seq_len,
                d,
                cfg.num_experts,
                cfg.num_experts_per_tok,
            );
            enc.memoryBarrier();

            try self.qwen4_kernels.encodeMoeBucketSort(
                enc,
                BufferSlice.whole(&self.moe_topk_idx),
                BufferSlice.whole(&self.moe_exp_offsets),
                BufferSlice.whole(&self.moe_sorted_slots),
                BufferSlice.whole(&self.moe_slot_to_sorted),
                BufferSlice.whole(&self.moe_worklist),
                seq_len,
                cfg.num_experts,
                cfg.num_experts_per_tok,
            );
            var sh_off: usize = 0;
            while (sh_off < seq_len) : (sh_off += 8) {
                const chunk = @min(@as(usize, 8), seq_len - sh_off);
                try self.qwen4_kernels.encodeSharedSwiGluSmallMH8(
                    enc,
                    BufferSlice.at(&self.x_rot_buf, @intCast(sh_off * d * @sizeOf(f32))),
                    mw.shared_gate_up_bank.sliceWeightSlice(0),
                    mw.shared_gate_up_bank.sliceScaleSlice(0),
                    mw.shared_gate_up_bank.sliceWeightSlice(1),
                    mw.shared_gate_up_bank.sliceScaleSlice(1),
                    BufferSlice.at(&self.moe_sh_act, @intCast(sh_off * cfg.shared_expert_intermediate_size * @sizeOf(f32))),
                    chunk,
                    cfg.shared_expert_intermediate_size,
                    d,
                );
            }
            enc.memoryBarrier();

            if (mw.is_hint4l) {
                try self.qwen4_kernels.encodeMoeGroupedGateUpSiluH4lFallback(
                    enc,
                    BufferSlice.whole(&self.x_rot_buf),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_sorted_slots),
                    mw.experts_gate.weightsSlice(),
                    mw.experts_gate.scalesSlice(),
                    mw.experts_up.weightsSlice(),
                    mw.experts_up.scalesSlice(),
                    BufferSlice.whole(&self.moe_act),
                    seq_len,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                );
            } else {
                try self.qwen4_kernels.encodeMoeGroupedGateUpSiluH8Fallback(
                    enc,
                    BufferSlice.whole(&self.x_rot_buf),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_sorted_slots),
                    mw.experts_gate.weightsSlice(),
                    mw.experts_gate.scalesSlice(),
                    mw.experts_up.weightsSlice(),
                    mw.experts_up.scalesSlice(),
                    BufferSlice.whole(&self.moe_act),
                    seq_len,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                );
            }
            try self.int8_kernels.encodeRotateHint8B256(
                enc,
                BufferSlice.whole(&self.moe_sh_act),
                BufferSlice.whole(&self.moe_sh_act_rot),
                seq_len,
                cfg.shared_expert_intermediate_size,
                HINT8_SEED,
            );
            enc.memoryBarrier();

            try self.int8_kernels.encodeRotateHint8B256(
                enc,
                BufferSlice.whole(&self.moe_act),
                BufferSlice.whole(&self.moe_act_rot),
                seq_len * cfg.num_experts_per_tok,
                cfg.moe_intermediate_size,
                HINT8_SEED,
            );
            try self.int8_kernels.encodeGemvHint8PcPreRotated(
                enc,
                BufferSlice.whole(&self.moe_sh_act_rot),
                mw.shared_down.weightsSlice(),
                mw.shared_down.scalesSlice(),
                null,
                BufferSlice.whole(&self.moe_sh_down),
                seq_len,
                d,
                cfg.shared_expert_intermediate_size,
            );
            enc.memoryBarrier();

            if (mw.is_hint4l) {
                try self.qwen4_kernels.encodeMoeGroupedDownH4lFallback(
                    enc,
                    BufferSlice.whole(&self.moe_act_rot),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    mw.experts_down.weightsSlice(),
                    mw.experts_down.scalesSlice(),
                    BufferSlice.whole(&self.moe_sorted_down),
                    seq_len,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                );
            } else {
                try self.qwen4_kernels.encodeMoeGroupedDownH8Fallback(
                    enc,
                    BufferSlice.whole(&self.moe_act_rot),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    mw.experts_down.weightsSlice(),
                    mw.experts_down.scalesSlice(),
                    BufferSlice.whole(&self.moe_sorted_down),
                    seq_len,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                );
            }
            enc.memoryBarrier();
        }

        // Fused MoE Gather-Reduce (FP16 `moe_sorted_down`) + HC Inject (kills `sub_out` R+W + 41 barriers!)
        if (use_f16_hyper) {
            try self.qwen4_kernels.encodeMoeGatherReduceHcInjectF16Hyper(
                enc,
                BufferSlice.whole(&self.moe_sorted_down),
                BufferSlice.whole(&self.moe_slot_to_sorted),
                BufferSlice.whole(&self.moe_topk_w),
                BufferSlice.whole(&self.moe_sh_down),
                BufferSlice.whole(&self.moe_sh_gate),
                BufferSlice.whole(&self.hc_inject),
                BufferSlice.whole(&self.hyper_buf),
                seq_len,
                d,
                cfg.num_experts_per_tok,
                hc,
            );
        } else {
            try self.qwen4_kernels.encodeMoeGatherReduceHcInjectF16(
                enc,
                BufferSlice.whole(&self.moe_sorted_down),
                BufferSlice.whole(&self.moe_slot_to_sorted),
                BufferSlice.whole(&self.moe_topk_w),
                BufferSlice.whole(&self.moe_sh_down),
                BufferSlice.whole(&self.moe_sh_gate),
                BufferSlice.whole(&self.hc_inject),
                BufferSlice.whole(&self.hyper_buf),
                seq_len,
                d,
                cfg.num_experts_per_tok,
                hc,
            );
        }
        enc.memoryBarrier();
    }

    fn flushEncAndWait(self: *Qwen4MetalSession, enc: *ComputeEncoder, label: []const u8) MetalError!void {
        const cmd = enc.cmd;
        const is_concurrent = enc.is_concurrent;
        enc.end();
        _ = try cmd.commitAndWait(null, label);
        cmd.deinit();
        cmd.* = try self.device.beginCommandBuffer();
        enc.* = if (is_concurrent)
            try cmd.beginComputeEncoderConcurrent()
        else
            try cmd.beginComputeEncoder();
    }

    fn encodeMoeSublayerCached(
        self: *Qwen4MetalSession,
        enc: *ComputeEncoder,
        lw: *const MetalLayerWeights,
        layer_idx: usize,
        ec: *@import("expert_cache.zig").Qwen4ExpertCache,
        seq_len: usize,
        use_f16_hyper: bool,
    ) MetalError!void {
        const cfg = &self.weights.config;
        const d = cfg.hidden_size;
        const hc = cfg.hc_count;
        const top_k = cfg.num_experts_per_tok;
        const eff_e = ec.num_slots;

        try self.encodeHcForward(enc, &lw.mlp_hc, seq_len, use_f16_hyper);
        const mw = &lw.moe;

        if (seq_len == 1) {
            try self.int8_kernels.encodeRotateHint8B256(enc, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.x_rot_buf), 1, d, HINT8_SEED);
            try self.qwen4_kernels.encodeMoeRouterProjOnly(
                enc,
                BufferSlice.whole(&self.mixed_buf),
                BufferSlice.whole(&mw.router_gate),
                BufferSlice.whole(&mw.shared_expert_gate),
                BufferSlice.whole(&self.moe_router_logits),
                BufferSlice.whole(&self.moe_sh_gate),
                1,
                d,
                cfg.num_experts,
                top_k,
            );
            enc.memoryBarrier();

            try self.qwen4_kernels.encodeMoeRouterTopkOnly(
                enc,
                BufferSlice.whole(&self.moe_router_logits),
                BufferSlice.whole(&self.moe_topk_idx),
                BufferSlice.whole(&self.moe_topk_w),
                1,
                d,
                cfg.num_experts,
                top_k,
            );
            try self.qwen4_kernels.encodeSharedSwiGluSmallMH8(
                enc,
                BufferSlice.whole(&self.x_rot_buf),
                mw.shared_gate_up_bank.sliceWeightSlice(0),
                mw.shared_gate_up_bank.sliceScaleSlice(0),
                mw.shared_gate_up_bank.sliceWeightSlice(1),
                mw.shared_gate_up_bank.sliceScaleSlice(1),
                BufferSlice.whole(&self.moe_sh_act),
                1,
                cfg.shared_expert_intermediate_size,
                d,
            );
            enc.memoryBarrier();

            try self.int8_kernels.encodeRotateHint8B256(
                enc,
                BufferSlice.whole(&self.moe_sh_act),
                BufferSlice.whole(&self.moe_sh_act_rot),
                1,
                cfg.shared_expert_intermediate_size,
                HINT8_SEED,
            );

            try self.flushEncAndWait(enc, "qwen4_moe_cache_m1");
            const topk_u32 = (self.moe_topk_idx.asSliceMut(u32) catch return error.InvalidBufferBinding)[0..top_k];
            ec.ensureResidentAndRemap(layer_idx, topk_u32) catch return error.CommandExecutionFailed;

            if (mw.is_hint4l) {
                try self.qwen4_kernels.encodeMoeGateUpSiluH4l(
                    enc,
                    BufferSlice.whole(&self.x_rot_buf),
                    BufferSlice.whole(&self.moe_topk_idx),
                    mw.experts_gate.weightsSlice(),
                    mw.experts_gate.scalesSlice(),
                    mw.experts_up.weightsSlice(),
                    mw.experts_up.scalesSlice(),
                    BufferSlice.whole(&self.moe_act),
                    1,
                    d,
                    cfg.moe_intermediate_size,
                    top_k,
                    eff_e,
                );
            } else {
                try self.qwen4_kernels.encodeMoeGateUpSiluH8(
                    enc,
                    BufferSlice.whole(&self.x_rot_buf),
                    BufferSlice.whole(&self.moe_topk_idx),
                    mw.experts_gate.weightsSlice(),
                    mw.experts_gate.scalesSlice(),
                    mw.experts_up.weightsSlice(),
                    mw.experts_up.scalesSlice(),
                    BufferSlice.whole(&self.moe_act),
                    1,
                    d,
                    cfg.moe_intermediate_size,
                    top_k,
                    eff_e,
                );
            }
            enc.memoryBarrier();

            try self.int8_kernels.encodeRotateHint8B256(
                enc,
                BufferSlice.whole(&self.moe_act),
                BufferSlice.whole(&self.moe_act_rot),
                top_k,
                cfg.moe_intermediate_size,
                HINT8_SEED,
            );
            enc.memoryBarrier();

            if (mw.is_hint4l) {
                try self.qwen4_kernels.encodeMoeDownInjectH4l(
                    enc,
                    BufferSlice.whole(&self.moe_act_rot),
                    BufferSlice.whole(&self.moe_topk_idx),
                    BufferSlice.whole(&self.moe_topk_w),
                    mw.experts_down.weightsSlice(),
                    mw.experts_down.scalesSlice(),
                    BufferSlice.whole(&self.moe_sh_act_rot),
                    BufferSlice.whole(&self.moe_sh_gate),
                    mw.shared_down.weightsSlice(),
                    mw.shared_down.scalesSlice(),
                    BufferSlice.whole(&self.hc_inject),
                    BufferSlice.whole(&self.hyper_buf),
                    d,
                    cfg.moe_intermediate_size,
                    cfg.shared_expert_intermediate_size,
                    top_k,
                    eff_e,
                    hc,
                );
            } else {
                try self.qwen4_kernels.encodeMoeDownInjectH8(
                    enc,
                    BufferSlice.whole(&self.moe_act_rot),
                    BufferSlice.whole(&self.moe_topk_idx),
                    BufferSlice.whole(&self.moe_topk_w),
                    mw.experts_down.weightsSlice(),
                    mw.experts_down.scalesSlice(),
                    BufferSlice.whole(&self.moe_sh_act_rot),
                    BufferSlice.whole(&self.moe_sh_gate),
                    mw.shared_down.weightsSlice(),
                    mw.shared_down.scalesSlice(),
                    BufferSlice.whole(&self.hc_inject),
                    BufferSlice.whole(&self.hyper_buf),
                    d,
                    cfg.moe_intermediate_size,
                    cfg.shared_expert_intermediate_size,
                    top_k,
                    eff_e,
                    hc,
                );
            }
            enc.memoryBarrier();
            return;
        }

        if (seq_len <= 8 and seq_len * top_k <= 64 and seq_len * top_k <= eff_e) {
            try self.int8_kernels.encodeRotateHint8B256(enc, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.x_rot_buf), seq_len, d, HINT8_SEED);
            try self.qwen4_kernels.encodeMoeRouterProjOnly(
                enc,
                BufferSlice.whole(&self.mixed_buf),
                BufferSlice.whole(&mw.router_gate),
                BufferSlice.whole(&mw.shared_expert_gate),
                BufferSlice.whole(&self.moe_router_logits),
                BufferSlice.whole(&self.moe_sh_gate),
                seq_len,
                d,
                cfg.num_experts,
                top_k,
            );
            enc.memoryBarrier();

            try self.qwen4_kernels.encodeMoeRouterTopkDedupSmallMOnly(
                enc,
                BufferSlice.whole(&self.moe_router_logits),
                BufferSlice.whole(&self.moe_topk_idx),
                BufferSlice.whole(&self.moe_topk_w),
                BufferSlice.whole(&self.moe_exp_offsets),
                BufferSlice.whole(&self.moe_sorted_slots),
                seq_len,
                cfg.moe_intermediate_size,
                cfg.num_experts,
                top_k,
            );
            try self.qwen4_kernels.encodeSharedSwiGluSmallMH8(
                enc,
                BufferSlice.whole(&self.x_rot_buf),
                mw.shared_gate_up_bank.sliceWeightSlice(0),
                mw.shared_gate_up_bank.sliceScaleSlice(0),
                mw.shared_gate_up_bank.sliceWeightSlice(1),
                mw.shared_gate_up_bank.sliceScaleSlice(1),
                BufferSlice.whole(&self.moe_sh_act),
                seq_len,
                cfg.shared_expert_intermediate_size,
                d,
            );
            enc.memoryBarrier();

            try self.qwen4_kernels.encodeRotateHint8B256F16(
                enc,
                BufferSlice.whole(&self.moe_sh_act),
                BufferSlice.whole(&self.moe_sh_act_rot),
                seq_len,
                cfg.shared_expert_intermediate_size,
                HINT8_SEED,
            );

            try self.flushEncAndWait(enc, "qwen4_moe_cache_smallm");
            const meta_u32 = self.moe_exp_offsets.asSliceMut(u32) catch return error.InvalidBufferBinding;
            const n_uniq: usize = @intCast(meta_u32[0]);
            ec.ensureResidentAndRemap(layer_idx, meta_u32[1 .. 1 + n_uniq]) catch return error.CommandExecutionFailed;

            if (mw.is_hint4l) {
                try self.qwen4_kernels.encodeMoeGateUpSiluDedupH4l(
                    enc,
                    BufferSlice.whole(&self.x_rot_buf),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_sorted_slots),
                    mw.experts_gate.weightsSlice(),
                    mw.experts_gate.scalesSlice(),
                    mw.experts_up.weightsSlice(),
                    mw.experts_up.scalesSlice(),
                    BufferSlice.whole(&self.moe_act),
                    seq_len,
                    d,
                    cfg.moe_intermediate_size,
                    top_k,
                    eff_e,
                );
            } else {
                try self.qwen4_kernels.encodeMoeGateUpSiluDedupH8(
                    enc,
                    BufferSlice.whole(&self.x_rot_buf),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_sorted_slots),
                    mw.experts_gate.weightsSlice(),
                    mw.experts_gate.scalesSlice(),
                    mw.experts_up.weightsSlice(),
                    mw.experts_up.scalesSlice(),
                    BufferSlice.whole(&self.moe_act),
                    seq_len,
                    d,
                    cfg.moe_intermediate_size,
                    top_k,
                    eff_e,
                );
            }
            enc.memoryBarrier();

            try self.qwen4_kernels.encodeRotateHint8B256F16(
                enc,
                BufferSlice.whole(&self.moe_act),
                BufferSlice.whole(&self.moe_act_rot),
                seq_len * top_k,
                cfg.moe_intermediate_size,
                HINT8_SEED,
            );
            enc.memoryBarrier();

            if (mw.is_hint4l) {
                try self.qwen4_kernels.encodeMoeDownInjectDedupH4lF16(
                    enc,
                    BufferSlice.whole(&self.moe_act_rot),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_sorted_slots),
                    BufferSlice.whole(&self.moe_topk_w),
                    mw.experts_down.weightsSlice(),
                    mw.experts_down.scalesSlice(),
                    BufferSlice.whole(&self.moe_sh_act_rot),
                    BufferSlice.whole(&self.moe_sh_gate),
                    mw.shared_down.weightsSlice(),
                    mw.shared_down.scalesSlice(),
                    BufferSlice.whole(&self.hc_inject),
                    BufferSlice.whole(&self.hyper_buf),
                    seq_len,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.shared_expert_intermediate_size,
                    top_k,
                    eff_e,
                    hc,
                );
            } else {
                try self.qwen4_kernels.encodeMoeDownInjectDedupH8F16(
                    enc,
                    BufferSlice.whole(&self.moe_act_rot),
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_sorted_slots),
                    BufferSlice.whole(&self.moe_topk_w),
                    mw.experts_down.weightsSlice(),
                    mw.experts_down.scalesSlice(),
                    BufferSlice.whole(&self.moe_sh_act_rot),
                    BufferSlice.whole(&self.moe_sh_gate),
                    mw.shared_down.weightsSlice(),
                    mw.shared_down.scalesSlice(),
                    BufferSlice.whole(&self.hc_inject),
                    BufferSlice.whole(&self.hyper_buf),
                    seq_len,
                    d,
                    cfg.moe_intermediate_size,
                    cfg.shared_expert_intermediate_size,
                    top_k,
                    eff_e,
                    hc,
                );
            }
            enc.memoryBarrier();
            return;
        }

        // Prefill MoE (or M*top_k > eff_e): run router + shared expert for all `seq_len` tokens,
        // then sub-batch routed experts into chunks whose unique expert count fits in `eff_e`.
        const use_nax = self.qwen4_kernels.has_nax and self.int8_kernels.hasW8A8Nax();
        if (use_nax) {
            try self.int8_kernels.encodeFwhtQuantizeI8Pc(
                enc,
                BufferSlice.whole(&self.mixed_buf),
                BufferSlice.whole(&self.x_i8_buf),
                BufferSlice.whole(&self.x_scales_buf),
                seq_len,
                d,
                HINT8_SEED,
            );
            try self.qwen4_kernels.encodeMoeRouter(
                enc,
                BufferSlice.whole(&self.mixed_buf),
                BufferSlice.whole(&mw.router_gate),
                BufferSlice.whole(&mw.shared_expert_gate),
                BufferSlice.whole(&self.moe_router_logits),
                BufferSlice.whole(&self.moe_topk_idx),
                BufferSlice.whole(&self.moe_topk_w),
                BufferSlice.whole(&self.moe_sh_gate),
                seq_len,
                d,
                cfg.num_experts,
                top_k,
            );
            enc.memoryBarrier();

            try self.int8_kernels.encodeMatmulI8W8A8PcStacked4(
                enc,
                BufferSlice.whole(&self.x_i8_buf),
                BufferSlice.whole(&self.x_scales_buf),
                mw.shared_gate_up_bank.weightsSlice(),
                mw.shared_gate_up_bank.scalesSlice(),
                BufferSlice.whole(&self.moe_sh_act),
                BufferSlice.whole(&self.moe_sh_up_tmp),
                null,
                null,
                seq_len,
                d,
                mw.shared_gate_up_bank.num_slices,
                mw.shared_gate_up_bank.slice_rows,
                mw.shared_gate_up_bank.scale_elem_offsets,
                false,
            );
            enc.memoryBarrier();

            try self.int8_kernels.encodeSiluMulFwhtI8Pc(
                enc,
                BufferSlice.whole(&self.moe_sh_act),
                BufferSlice.whole(&self.moe_sh_up_tmp),
                BufferSlice.whole(&self.moe_sh_act_i8),
                BufferSlice.whole(&self.moe_sh_act_scales),
                seq_len,
                cfg.shared_expert_intermediate_size,
                HINT8_SEED,
            );
            enc.memoryBarrier();

            try self.int8_kernels.encodeMatmulI8W8A8Pc(
                enc,
                BufferSlice.whole(&self.moe_sh_act_i8),
                BufferSlice.whole(&self.moe_sh_act_scales),
                mw.shared_down.weightsSlice(),
                mw.shared_down.scalesSlice(),
                null,
                BufferSlice.whole(&self.moe_sh_down),
                seq_len,
                d,
                cfg.shared_expert_intermediate_size,
            );
        } else {
            try self.int8_kernels.encodeRotateHint8B256(enc, BufferSlice.whole(&self.mixed_buf), BufferSlice.whole(&self.x_rot_buf), seq_len, d, HINT8_SEED);
            try self.qwen4_kernels.encodeMoeRouter(
                enc,
                BufferSlice.whole(&self.mixed_buf),
                BufferSlice.whole(&mw.router_gate),
                BufferSlice.whole(&mw.shared_expert_gate),
                BufferSlice.whole(&self.moe_router_logits),
                BufferSlice.whole(&self.moe_topk_idx),
                BufferSlice.whole(&self.moe_topk_w),
                BufferSlice.whole(&self.moe_sh_gate),
                seq_len,
                d,
                cfg.num_experts,
                top_k,
            );
            enc.memoryBarrier();

            var sh_off: usize = 0;
            while (sh_off < seq_len) : (sh_off += 8) {
                const chunk = @min(@as(usize, 8), seq_len - sh_off);
                try self.qwen4_kernels.encodeSharedSwiGluSmallMH8(
                    enc,
                    BufferSlice.at(&self.x_rot_buf, @intCast(sh_off * d * @sizeOf(f32))),
                    mw.shared_gate_up_bank.sliceWeightSlice(0),
                    mw.shared_gate_up_bank.sliceScaleSlice(0),
                    mw.shared_gate_up_bank.sliceWeightSlice(1),
                    mw.shared_gate_up_bank.sliceScaleSlice(1),
                    BufferSlice.at(&self.moe_sh_act, @intCast(sh_off * cfg.shared_expert_intermediate_size * @sizeOf(f32))),
                    chunk,
                    cfg.shared_expert_intermediate_size,
                    d,
                );
            }
            enc.memoryBarrier();

            try self.int8_kernels.encodeRotateHint8B256(
                enc,
                BufferSlice.whole(&self.moe_sh_act),
                BufferSlice.whole(&self.moe_sh_act_rot),
                seq_len,
                cfg.shared_expert_intermediate_size,
                HINT8_SEED,
            );
            enc.memoryBarrier();

            try self.int8_kernels.encodeGemvHint8PcPreRotated(
                enc,
                BufferSlice.whole(&self.moe_sh_act_rot),
                mw.shared_down.weightsSlice(),
                mw.shared_down.scalesSlice(),
                null,
                BufferSlice.whole(&self.moe_sh_down),
                seq_len,
                d,
                cfg.shared_expert_intermediate_size,
            );
        }

        try self.flushEncAndWait(enc, "qwen4_moe_cache_prefill_router");
        const topk_all = (self.moe_topk_idx.asSliceMut(u32) catch return error.InvalidBufferBinding)[0 .. seq_len * top_k];
        const hyper_elem_bytes: usize = if (use_f16_hyper) @sizeOf(f16) else @sizeOf(f32);
        const hyper_row_bytes: usize = hc * d * hyper_elem_bytes;
        const use_fused_moe_gu_fwht = !mw.is_hint4l and cfg.moe_intermediate_size == 512 and
            self.qwen4_kernels.moe_grouped_gate_up_silu_fwht_i8_w8a8_nax_pc != null;

        var tok_off: usize = 0;
        while (tok_off < seq_len) {
            var seen: [8]u64 = @splat(0);
            var uniq_cnt: usize = 0;
            var chunk_m: usize = 0;
            while (tok_off + chunk_m < seq_len) {
                const base_idx = (tok_off + chunk_m) * top_k;
                var added: usize = 0;
                var tmp_seen = seen;
                for (topk_all[base_idx .. base_idx + top_k]) |raw_e| {
                    const word: usize = @intCast(raw_e >> 6);
                    const bit = @as(u64, 1) << @intCast(raw_e & 63);
                    if ((tmp_seen[word] & bit) == 0) {
                        tmp_seen[word] |= bit;
                        added += 1;
                    }
                }
                if (chunk_m > 0 and uniq_cnt + added > eff_e) break;
                seen = tmp_seen;
                uniq_cnt += added;
                chunk_m += 1;
            }

            const chunk_topk = topk_all[tok_off * top_k .. (tok_off + chunk_m) * top_k];
            ec.ensureResidentAndRemap(layer_idx, chunk_topk) catch return error.CommandExecutionFailed;

            const topk_slice = BufferSlice.at(&self.moe_topk_idx, @intCast(tok_off * top_k * @sizeOf(u32)));
            const topk_w_slice = BufferSlice.at(&self.moe_topk_w, @intCast(tok_off * top_k * @sizeOf(f32)));
            const sh_down_slice = BufferSlice.at(&self.moe_sh_down, @intCast(tok_off * d * @sizeOf(f32)));
            const sh_gate_slice = BufferSlice.at(&self.moe_sh_gate, @intCast(tok_off * @sizeOf(f32)));
            const hc_inject_slice = BufferSlice.at(&self.hc_inject, @intCast(tok_off * hc * @sizeOf(f32)));
            const hyper_slice = BufferSlice.at(&self.hyper_buf, @intCast(tok_off * hyper_row_bytes));

            if (use_nax) {
                try self.qwen4_kernels.encodeMoeBucketSortWithIndirect(
                    enc,
                    topk_slice,
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_sorted_slots),
                    BufferSlice.whole(&self.moe_slot_to_sorted),
                    BufferSlice.whole(&self.moe_worklist),
                    chunk_m,
                    d,
                    cfg.moe_intermediate_size,
                    eff_e,
                    top_k,
                );
                enc.memoryBarrier();

                try self.qwen4_kernels.encodeMoeGatherXI8(
                    enc,
                    BufferSlice.at(&self.x_i8_buf, @intCast(tok_off * d)),
                    BufferSlice.at(&self.x_scales_buf, @intCast(tok_off * @sizeOf(f32))),
                    BufferSlice.whole(&self.moe_sorted_slots),
                    BufferSlice.whole(&self.moe_sorted_x_i8),
                    BufferSlice.whole(&self.moe_sorted_x_scales),
                    chunk_m,
                    d,
                    top_k,
                    eff_e,
                );
                enc.memoryBarrier();

                if (use_fused_moe_gu_fwht) {
                    try self.qwen4_kernels.encodeMoeGroupedGateUpSiluFwhtI8W8A8NaxIndirect(
                        enc,
                        BufferSlice.whole(&self.moe_sorted_x_i8),
                        BufferSlice.whole(&self.moe_sorted_x_scales),
                        BufferSlice.whole(&self.moe_exp_offsets),
                        BufferSlice.whole(&self.moe_worklist),
                        mw.experts_gate.weightsSlice(),
                        mw.experts_gate.scalesSlice(),
                        mw.experts_up.weightsSlice(),
                        mw.experts_up.scalesSlice(),
                        BufferSlice.whole(&self.moe_sorted_act_i8),
                        BufferSlice.whole(&self.moe_sorted_act_scales),
                        chunk_m,
                        d,
                        cfg.moe_intermediate_size,
                        top_k,
                        eff_e,
                    );
                } else if (mw.is_hint4l) {
                    try self.qwen4_kernels.encodeMoeGroupedGateUpSiluW4A8NaxIndirect(
                        enc,
                        BufferSlice.whole(&self.moe_sorted_x_i8),
                        BufferSlice.whole(&self.moe_sorted_x_scales),
                        BufferSlice.whole(&self.moe_exp_offsets),
                        BufferSlice.whole(&self.moe_worklist),
                        mw.experts_gate.weightsSlice(),
                        mw.experts_gate.scalesSlice(),
                        mw.experts_up.weightsSlice(),
                        mw.experts_up.scalesSlice(),
                        BufferSlice.whole(&self.moe_act),
                        chunk_m,
                        d,
                        cfg.moe_intermediate_size,
                        top_k,
                        eff_e,
                    );
                } else {
                    try self.qwen4_kernels.encodeMoeGroupedGateUpSiluW8A8NaxIndirect(
                        enc,
                        BufferSlice.whole(&self.moe_sorted_x_i8),
                        BufferSlice.whole(&self.moe_sorted_x_scales),
                        BufferSlice.whole(&self.moe_exp_offsets),
                        BufferSlice.whole(&self.moe_worklist),
                        mw.experts_gate.weightsSlice(),
                        mw.experts_gate.scalesSlice(),
                        mw.experts_up.weightsSlice(),
                        mw.experts_up.scalesSlice(),
                        BufferSlice.whole(&self.moe_act),
                        chunk_m,
                        d,
                        cfg.moe_intermediate_size,
                        top_k,
                        eff_e,
                    );
                }
                enc.memoryBarrier();

                if (!use_fused_moe_gu_fwht) {
                    try self.int8_kernels.encodeFwhtQuantizeI8Pc(
                        enc,
                        BufferSlice.whole(&self.moe_act),
                        BufferSlice.whole(&self.moe_sorted_act_i8),
                        BufferSlice.whole(&self.moe_sorted_act_scales),
                        chunk_m * top_k,
                        cfg.moe_intermediate_size,
                        HINT8_SEED,
                    );
                    enc.memoryBarrier();
                }

                if (mw.is_hint4l) {
                    try self.qwen4_kernels.encodeMoeGroupedDownW4A8NaxIndirect(
                        enc,
                        BufferSlice.whole(&self.moe_sorted_act_i8),
                        BufferSlice.whole(&self.moe_sorted_act_scales),
                        BufferSlice.whole(&self.moe_exp_offsets),
                        BufferSlice.whole(&self.moe_worklist),
                        mw.experts_down.weightsSlice(),
                        mw.experts_down.scalesSlice(),
                        BufferSlice.whole(&self.moe_sorted_down),
                        chunk_m,
                        d,
                        cfg.moe_intermediate_size,
                        top_k,
                        eff_e,
                    );
                } else {
                    try self.qwen4_kernels.encodeMoeGroupedDownW8A8NaxIndirect(
                        enc,
                        BufferSlice.whole(&self.moe_sorted_act_i8),
                        BufferSlice.whole(&self.moe_sorted_act_scales),
                        BufferSlice.whole(&self.moe_exp_offsets),
                        BufferSlice.whole(&self.moe_worklist),
                        mw.experts_down.weightsSlice(),
                        mw.experts_down.scalesSlice(),
                        BufferSlice.whole(&self.moe_sorted_down),
                        chunk_m,
                        d,
                        cfg.moe_intermediate_size,
                        top_k,
                        eff_e,
                    );
                }
                enc.memoryBarrier();
            } else {
                try self.qwen4_kernels.encodeMoeBucketSort(
                    enc,
                    topk_slice,
                    BufferSlice.whole(&self.moe_exp_offsets),
                    BufferSlice.whole(&self.moe_sorted_slots),
                    BufferSlice.whole(&self.moe_slot_to_sorted),
                    BufferSlice.whole(&self.moe_worklist),
                    chunk_m,
                    eff_e,
                    top_k,
                );
                enc.memoryBarrier();

                const x_rot_slice = BufferSlice.at(&self.x_rot_buf, @intCast(tok_off * d * @sizeOf(f32)));
                if (mw.is_hint4l) {
                    try self.qwen4_kernels.encodeMoeGroupedGateUpSiluH4lFallback(
                        enc,
                        x_rot_slice,
                        BufferSlice.whole(&self.moe_exp_offsets),
                        BufferSlice.whole(&self.moe_sorted_slots),
                        mw.experts_gate.weightsSlice(),
                        mw.experts_gate.scalesSlice(),
                        mw.experts_up.weightsSlice(),
                        mw.experts_up.scalesSlice(),
                        BufferSlice.whole(&self.moe_act),
                        chunk_m,
                        d,
                        cfg.moe_intermediate_size,
                        top_k,
                        eff_e,
                    );
                } else {
                    try self.qwen4_kernels.encodeMoeGroupedGateUpSiluH8Fallback(
                        enc,
                        x_rot_slice,
                        BufferSlice.whole(&self.moe_exp_offsets),
                        BufferSlice.whole(&self.moe_sorted_slots),
                        mw.experts_gate.weightsSlice(),
                        mw.experts_gate.scalesSlice(),
                        mw.experts_up.weightsSlice(),
                        mw.experts_up.scalesSlice(),
                        BufferSlice.whole(&self.moe_act),
                        chunk_m,
                        d,
                        cfg.moe_intermediate_size,
                        top_k,
                        eff_e,
                    );
                }
                enc.memoryBarrier();

                try self.int8_kernels.encodeRotateHint8B256(
                    enc,
                    BufferSlice.whole(&self.moe_act),
                    BufferSlice.whole(&self.moe_act_rot),
                    chunk_m * top_k,
                    cfg.moe_intermediate_size,
                    HINT8_SEED,
                );
                enc.memoryBarrier();

                if (mw.is_hint4l) {
                    try self.qwen4_kernels.encodeMoeGroupedDownH4lFallback(
                        enc,
                        BufferSlice.whole(&self.moe_act_rot),
                        BufferSlice.whole(&self.moe_exp_offsets),
                        mw.experts_down.weightsSlice(),
                        mw.experts_down.scalesSlice(),
                        BufferSlice.whole(&self.moe_sorted_down),
                        chunk_m,
                        d,
                        cfg.moe_intermediate_size,
                        top_k,
                        eff_e,
                    );
                } else {
                    try self.qwen4_kernels.encodeMoeGroupedDownH8Fallback(
                        enc,
                        BufferSlice.whole(&self.moe_act_rot),
                        BufferSlice.whole(&self.moe_exp_offsets),
                        mw.experts_down.weightsSlice(),
                        mw.experts_down.scalesSlice(),
                        BufferSlice.whole(&self.moe_sorted_down),
                        chunk_m,
                        d,
                        cfg.moe_intermediate_size,
                        top_k,
                        eff_e,
                    );
                }
                enc.memoryBarrier();
            }

            if (use_f16_hyper) {
                try self.qwen4_kernels.encodeMoeGatherReduceHcInjectF16Hyper(
                    enc,
                    BufferSlice.whole(&self.moe_sorted_down),
                    BufferSlice.whole(&self.moe_slot_to_sorted),
                    topk_w_slice,
                    sh_down_slice,
                    sh_gate_slice,
                    hc_inject_slice,
                    hyper_slice,
                    chunk_m,
                    d,
                    top_k,
                    hc,
                );
            } else {
                try self.qwen4_kernels.encodeMoeGatherReduceHcInjectF16(
                    enc,
                    BufferSlice.whole(&self.moe_sorted_down),
                    BufferSlice.whole(&self.moe_slot_to_sorted),
                    topk_w_slice,
                    sh_down_slice,
                    sh_gate_slice,
                    hc_inject_slice,
                    hyper_slice,
                    chunk_m,
                    d,
                    top_k,
                    hc,
                );
            }
            enc.memoryBarrier();

            tok_off += chunk_m;
            if (tok_off < seq_len) {
                try self.flushEncAndWait(enc, "qwen4_moe_cache_prefill_chunk");
            }
        }
    }
};

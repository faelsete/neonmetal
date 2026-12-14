#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define QWEN4_HAS_MPP_NAX 1
#else
#define QWEN4_HAS_MPP_NAX 0
#endif

static inline float bf16_to_f32(ushort bits) {
    return as_type<float>((uint)bits << 16);
}

static inline float fast_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline float fast_silu(float x) {
    return x / (1.0f + exp(-x));
}

static inline float simd_reduce_sum_xor(float v) {
    v += simd_shuffle_xor(v, 16u);
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

// Deterministic +/-1 column sign hash matching `photon_int8.metal` & `int8_kernels.zig` bit-for-bit!
static inline float hadamard_sign_f32(uint col, uint seed) {
    uint h = (col ^ seed) * 0x9E3779B1u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    return ((h & 1u) != 0u) ? -1.0f : 1.0f;
}

// 100% in-register normalized 256-point Walsh-Hadamard transform (H_256 / 16):
// 32 lanes x 8 elements/lane (zero TG memory, zero spills).
static inline void fwht256_in_register(thread float (&v)[8], uint simd_lane) {
    // Stage 1: stride 1
    {
        float a0 = v[0], b0 = v[1]; v[0] = a0 + b0; v[1] = a0 - b0;
        float a1 = v[2], b1 = v[3]; v[2] = a1 + b1; v[3] = a1 - b1;
        float a2 = v[4], b2 = v[5]; v[4] = a2 + b2; v[5] = a2 - b2;
        float a3 = v[6], b3 = v[7]; v[6] = a3 + b3; v[7] = a3 - b3;
    }
    // Stage 2: stride 2
    {
        float a0 = v[0], b0 = v[2]; v[0] = a0 + b0; v[2] = a0 - b0;
        float a1 = v[1], b1 = v[3]; v[1] = a1 + b1; v[3] = a1 - b1;
        float a2 = v[4], b2 = v[6]; v[4] = a2 + b2; v[6] = a2 - b2;
        float a3 = v[5], b3 = v[7]; v[5] = a3 + b3; v[7] = a3 - b3;
    }
    // Stage 3: stride 4
    {
        float a0 = v[0], b0 = v[4]; v[0] = a0 + b0; v[4] = a0 - b0;
        float a1 = v[1], b1 = v[5]; v[1] = a1 + b1; v[5] = a1 - b1;
        float a2 = v[2], b2 = v[6]; v[2] = a2 + b2; v[6] = a2 - b2;
        float a3 = v[3], b3 = v[7]; v[3] = a3 + b3; v[7] = a3 - b3;
    }
    // Stages 4..8: inter-lane butterflies across simd_lane (masks 1, 2, 4, 8, 16)
    #pragma clang loop unroll(full)
    for (uint shift = 0u; shift < 5u; ++shift) {
        const ushort mask = (ushort)(1u << shift);
        const bool upper = ((simd_lane & mask) != 0u);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            const float x = v[i];
            const float p = simd_shuffle_xor(x, mask);
            v[i] = upper ? (p - x) : (x + p);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
        v[i] *= 0.0625f;
    }
}

// 1-SG in-register signed FWHT-256 from 256-float TG buffer -> global float buffer.
static inline void q4_fwht256_tg_store_f32(
    threadgroup const float* tg_src,
    device float* dst,
    uint blk_base,
    uint seed,
    uint simd_lane)
{
    const uint off8 = simd_lane * 8u;
    const uint col_base = blk_base + off8;
    const float4 a4 = *reinterpret_cast<threadgroup const float4*>(tg_src + off8);
    const float4 b4 = *reinterpret_cast<threadgroup const float4*>(tg_src + off8 + 4u);
    float v[8] = {
        a4.x * hadamard_sign_f32(col_base + 0u, seed),
        a4.y * hadamard_sign_f32(col_base + 1u, seed),
        a4.z * hadamard_sign_f32(col_base + 2u, seed),
        a4.w * hadamard_sign_f32(col_base + 3u, seed),
        b4.x * hadamard_sign_f32(col_base + 4u, seed),
        b4.y * hadamard_sign_f32(col_base + 5u, seed),
        b4.z * hadamard_sign_f32(col_base + 6u, seed),
        b4.w * hadamard_sign_f32(col_base + 7u, seed),
    };
    fwht256_in_register(v, simd_lane);
    *reinterpret_cast<device float4*>(dst + off8) = float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<device float4*>(dst + off8 + 4u) = float4(v[4], v[5], v[6], v[7]);
}

static inline void q4_fwht256_tg_store_f16(
    threadgroup const float* tg_src,
    device half* dst,
    uint blk_base,
    uint seed,
    uint simd_lane)
{
    const uint off8 = simd_lane * 8u;
    const uint col_base = blk_base + off8;
    const float4 a4 = *reinterpret_cast<threadgroup const float4*>(tg_src + off8);
    const float4 b4 = *reinterpret_cast<threadgroup const float4*>(tg_src + off8 + 4u);
    float v[8] = {
        a4.x * hadamard_sign_f32(col_base + 0u, seed),
        a4.y * hadamard_sign_f32(col_base + 1u, seed),
        a4.z * hadamard_sign_f32(col_base + 2u, seed),
        a4.w * hadamard_sign_f32(col_base + 3u, seed),
        b4.x * hadamard_sign_f32(col_base + 4u, seed),
        b4.y * hadamard_sign_f32(col_base + 5u, seed),
        b4.z * hadamard_sign_f32(col_base + 6u, seed),
        b4.w * hadamard_sign_f32(col_base + 7u, seed),
    };
    fwht256_in_register(v, simd_lane);
    *reinterpret_cast<device half4*>(dst + off8) = half4(clamp(float4(v[0], v[1], v[2], v[3]), float4(-65504.0f), float4(65504.0f)));
    *reinterpret_cast<device half4*>(dst + off8 + 4u) = half4(clamp(float4(v[4], v[5], v[6], v[7]), float4(-65504.0f), float4(65504.0f)));
}

// Fast 16-element dot product: 4 x float4 against 16 packed signed int8 weights in uint4.
static inline float dot_f32x16_u4(float4 xv0, float4 xv1, float4 xv2, float4 xv3, uint4 w4) {
    const float4 w0 = float4(as_type<char4>(w4.x));
    const float4 w1 = float4(as_type<char4>(w4.y));
    const float4 w2 = float4(as_type<char4>(w4.z));
    const float4 w3 = float4(as_type<char4>(w4.w));
    return (dot(xv0, w0) + dot(xv1, w1)) + (dot(xv2, w2) + dot(xv3, w3));
}

// Fast 16-element FP16-activation x INT8-weight dot product (half4 storage -> free f16->f32 unpack + native int8->f32 FMA).
static inline float dot_f16x16_u4(uint4 a0, uint4 a1, uint4 w4) {
    const float4 xv0 = float4(as_type<half4>(a0.xy));
    const float4 xv1 = float4(as_type<half4>(a0.zw));
    const float4 xv2 = float4(as_type<half4>(a1.xy));
    const float4 xv3 = float4(as_type<half4>(a1.zw));
    return dot_f32x16_u4(xv0, xv1, xv2, xv3, w4);
}

// Canonical HINT4L (`NF4_I8` B256) 16-entry symmetric Gaussian codebook in `constant` address space
// (NEVER thread-local, avoiding AGX stack spills on runtime nibble indexing!).
constant float HINT4L_NF4_F32[16] = {
    -127.0f, -96.0f, -74.0f, -56.0f, -41.0f, -28.0f, -16.0f, -5.0f,
       5.0f,  16.0f,  28.0f,  41.0f,  56.0f,  74.0f,  96.0f, 127.0f
};

constant int8_t HINT4L_NF4_I8[16] = {
    -127, -96, -74, -56, -41, -28, -16, -5,
       5,  16,  28,  41,  56,  74,  96, 127
};

// Exact 4-step midpoint search matching CPU `quantizeNf4Nibble` bit-for-bit.
static inline uchar nf4_quantize_nibble(float v) {
    if (v > 0.0f) {
        if (v > 48.5f) {
            return (v > 85.0f) ? ((v > 111.5f) ? 15u : 14u) : ((v > 65.0f) ? 13u : 12u);
        } else {
            return (v > 22.0f) ? ((v > 34.5f) ? 11u : 10u) : ((v > 10.5f) ? 9u : 8u);
        }
    } else {
        if (v > -48.5f) {
            return (v > -22.0f) ? ((v > -10.5f) ? 7u : 6u) : ((v > -34.5f) ? 5u : 4u);
        } else {
            return (v > -85.0f) ? ((v > -65.0f) ? 3u : 2u) : ((v > -111.5f) ? 1u : 0u);
        }
    }
}

static inline void unpack_nf4_u32(uint w, thread float4& w0, thread float4& w1) {
    w0 = float4(
        HINT4L_NF4_F32[ w        & 0xFu],
        HINT4L_NF4_F32[(w >>  4) & 0xFu],
        HINT4L_NF4_F32[(w >>  8) & 0xFu],
        HINT4L_NF4_F32[(w >> 12) & 0xFu]);
    w1 = float4(
        HINT4L_NF4_F32[(w >> 16) & 0xFu],
        HINT4L_NF4_F32[(w >> 20) & 0xFu],
        HINT4L_NF4_F32[(w >> 24) & 0xFu],
        HINT4L_NF4_F32[(w >> 28) & 0xFu]);
}

// Fast 8-element dot product: 2 x float4 against 8 packed NF4 nibbles in 1 uint (4 bytes).
static inline float dot_f32x8_nf4_u32(float4 xv0, float4 xv1, uint w) {
    const float4 w0 = float4(
        HINT4L_NF4_F32[ w        & 0xFu],
        HINT4L_NF4_F32[(w >>  4) & 0xFu],
        HINT4L_NF4_F32[(w >>  8) & 0xFu],
        HINT4L_NF4_F32[(w >> 12) & 0xFu]);
    const float4 w1 = float4(
        HINT4L_NF4_F32[(w >> 16) & 0xFu],
        HINT4L_NF4_F32[(w >> 20) & 0xFu],
        HINT4L_NF4_F32[(w >> 24) & 0xFu],
        HINT4L_NF4_F32[(w >> 28) & 0xFu]);
    return dot(xv0, w0) + dot(xv1, w1);
}

// Fast 32-element dot product: streams 8 x float4 from `x4 + x_off` against 32 NF4 nibbles in `uint4 w4` (16 bytes).
static inline float dot_f32x32_nf4_u4(device const float4* x4, uint x_off, uint4 w4) {
    float acc = dot_f32x8_nf4_u32(x4[x_off + 0u], x4[x_off + 1u], w4.x);
    acc += dot_f32x8_nf4_u32(x4[x_off + 2u], x4[x_off + 3u], w4.y);
    acc += dot_f32x8_nf4_u32(x4[x_off + 4u], x4[x_off + 5u], w4.z);
    acc += dot_f32x8_nf4_u32(x4[x_off + 6u], x4[x_off + 7u], w4.w);
    return acc;
}

// Fast 8-element FP16-activation x NF4-weight dot product (8 halfs in 1 uint4 against 8 nibbles in 1 uint).
static inline float dot_f16x8_nf4_u32(uint4 a, uint w) {
    const float4 xv0 = float4(as_type<half4>(a.xy));
    const float4 xv1 = float4(as_type<half4>(a.zw));
    return dot_f32x8_nf4_u32(xv0, xv1, w);
}

// Fast 32-element FP16-activation x NF4-weight dot product: 4 x uint4 (32 halfs) against uint4 w4 (32 NF4 nibbles).
static inline float dot_f16x32_nf4_u4(device const uint4* a4, uint a_off, uint4 w4) {
    float acc = dot_f16x8_nf4_u32(a4[a_off + 0u], w4.x);
    acc += dot_f16x8_nf4_u32(a4[a_off + 1u], w4.y);
    acc += dot_f16x8_nf4_u32(a4[a_off + 2u], w4.z);
    acc += dot_f16x8_nf4_u32(a4[a_off + 3u], w4.w);
    return acc;
}

// Unpacks 32 NF4 nibbles from `uint4 w4` (16 bytes) into 32 contiguous `int8_t`s in threadgroup memory.
static inline void unpack_nf4_u4_to_tg_i8(uint4 w4, threadgroup int8_t* dst) {
    const char4 c0 = char4(
        HINT4L_NF4_I8[ w4.x        & 0xFu], HINT4L_NF4_I8[(w4.x >>  4) & 0xFu],
        HINT4L_NF4_I8[(w4.x >>  8) & 0xFu], HINT4L_NF4_I8[(w4.x >> 12) & 0xFu]);
    const char4 c1 = char4(
        HINT4L_NF4_I8[(w4.x >> 16) & 0xFu], HINT4L_NF4_I8[(w4.x >> 20) & 0xFu],
        HINT4L_NF4_I8[(w4.x >> 24) & 0xFu], HINT4L_NF4_I8[(w4.x >> 28) & 0xFu]);
    const char4 c2 = char4(
        HINT4L_NF4_I8[ w4.y        & 0xFu], HINT4L_NF4_I8[(w4.y >>  4) & 0xFu],
        HINT4L_NF4_I8[(w4.y >>  8) & 0xFu], HINT4L_NF4_I8[(w4.y >> 12) & 0xFu]);
    const char4 c3 = char4(
        HINT4L_NF4_I8[(w4.y >> 16) & 0xFu], HINT4L_NF4_I8[(w4.y >> 20) & 0xFu],
        HINT4L_NF4_I8[(w4.y >> 24) & 0xFu], HINT4L_NF4_I8[(w4.y >> 28) & 0xFu]);
    *reinterpret_cast<threadgroup uint4*>(dst) = uint4(
        as_type<uint>(c0), as_type<uint>(c1), as_type<uint>(c2), as_type<uint>(c3));

    const char4 c4 = char4(
        HINT4L_NF4_I8[ w4.z        & 0xFu], HINT4L_NF4_I8[(w4.z >>  4) & 0xFu],
        HINT4L_NF4_I8[(w4.z >>  8) & 0xFu], HINT4L_NF4_I8[(w4.z >> 12) & 0xFu]);
    const char4 c5 = char4(
        HINT4L_NF4_I8[(w4.z >> 16) & 0xFu], HINT4L_NF4_I8[(w4.z >> 20) & 0xFu],
        HINT4L_NF4_I8[(w4.z >> 24) & 0xFu], HINT4L_NF4_I8[(w4.z >> 28) & 0xFu]);
    const char4 c6 = char4(
        HINT4L_NF4_I8[ w4.w        & 0xFu], HINT4L_NF4_I8[(w4.w >>  4) & 0xFu],
        HINT4L_NF4_I8[(w4.w >>  8) & 0xFu], HINT4L_NF4_I8[(w4.w >> 12) & 0xFu]);
    const char4 c7 = char4(
        HINT4L_NF4_I8[(w4.w >> 16) & 0xFu], HINT4L_NF4_I8[(w4.w >> 20) & 0xFu],
        HINT4L_NF4_I8[(w4.w >> 24) & 0xFu], HINT4L_NF4_I8[(w4.w >> 28) & 0xFu]);
    *reinterpret_cast<threadgroup uint4*>(dst + 16) = uint4(
        as_type<uint>(c4), as_type<uint>(c5), as_type<uint>(c6), as_type<uint>(c7));
}

struct RotateF16Params {
    uint m;
    uint k;
    uint num_blocks; // k / 256
    uint seed;
};

// Signed FWHT-256 rotation FP32 -> FP16 (`half4` stores, halves L1/DRAM traffic for `down_inject_f16`).
// Grid: (num_blocks, m, 1), TG: (32, 1, 1) -> 1 SG per (row, 256-block) for max core spread!
kernel void qwen4_rotate_hint8_b256_f16(
    device const float* x            [[buffer(0)]],
    device half* out_rot             [[buffer(1)]],
    constant RotateF16Params& p      [[buffer(2)]],
    uint2 tg_id                      [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]])
{
    const uint g = tg_id.x;
    const uint row = tg_id.y;
    if (g >= p.num_blocks || row >= p.m) return;

    const uint col_base = g * 256u + simd_lane * 8u;
    const ulong off = (ulong)row * (ulong)p.k + (ulong)col_base;
    const float4 a4 = *reinterpret_cast<device const float4*>(x + off);
    const float4 b4 = *reinterpret_cast<device const float4*>(x + off + 4u);
    float v[8] = {
        a4.x * hadamard_sign_f32(col_base + 0u, p.seed),
        a4.y * hadamard_sign_f32(col_base + 1u, p.seed),
        a4.z * hadamard_sign_f32(col_base + 2u, p.seed),
        a4.w * hadamard_sign_f32(col_base + 3u, p.seed),
        b4.x * hadamard_sign_f32(col_base + 4u, p.seed),
        b4.y * hadamard_sign_f32(col_base + 5u, p.seed),
        b4.z * hadamard_sign_f32(col_base + 6u, p.seed),
        b4.w * hadamard_sign_f32(col_base + 7u, p.seed),
    };
    fwht256_in_register(v, simd_lane);
    *reinterpret_cast<device half4*>(out_rot + off) = half4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<device half4*>(out_rot + off + 4u) = half4(v[4], v[5], v[6], v[7]);
}

// ============================================================================
// 1. GPU Streaming Weight Converters (MLX Affine-U8-G64 & BF16 -> HINT8-B256)
// ============================================================================

struct ConvertHint8Params {
    uint num_experts;
    uint rows_per_expert;
    uint cols;
    uint num_blocks; // cols / 256
    uint groups;     // cols / 64
    uint seed;
    uint _pad0;
    uint _pad1;
};

// Converts MLX Affine-U8-G64 `[num_experts * rows_per_expert, cols]` into
// HINT8-PC `i8 [total_rows, cols]` + per-channel `f32 [total_rows]`.
// Grid: (total_rows, 1, 1), TG: (min(num_blocks, 8) * 32, 1, 1) -> 1 TG per row, zero DRAM re-reads!
kernel void qwen4_a8g64_to_hint8_pc(
    device const uchar* src_w         [[buffer(0)]],
    device const ushort* src_s        [[buffer(1)]],
    device const ushort* src_b        [[buffer(2)]],
    device char* dst_w                [[buffer(3)]],
    device float* dst_s               [[buffer(4)]],
    constant ConvertHint8Params& p    [[buffer(5)]],
    uint tg_id                        [[threadgroup_position_in_grid]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]],
    uint simd_groups                  [[simdgroups_per_threadgroup]])
{
    const uint abs_row = tg_id;
    const uint total_rows = p.num_experts * p.rows_per_expert;
    if (abs_row >= total_rows) return;

    threadgroup float sg_amax[8];
    float v[4][8];
    float local_amax = 0.0f;
    uint nb = 0u;
    for (uint g = simd_id; g < p.num_blocks && nb < 4u; g += simd_groups, ++nb) {
        const uint col_base = g * 256u + simd_lane * 8u;
        const uint affine_g = g * 4u + (simd_lane >> 3);
        const ulong w_off = (ulong)abs_row * (ulong)p.cols + (ulong)col_base;
        const ulong sb_off = (ulong)abs_row * (ulong)p.groups + (ulong)affine_g;
        const float sc = bf16_to_f32(src_s[sb_off]);
        const float bi = bf16_to_f32(src_b[sb_off]);
        const uchar4 u0 = *reinterpret_cast<device const uchar4*>(src_w + w_off);
        const uchar4 u1 = *reinterpret_cast<device const uchar4*>(src_w + w_off + 4u);
        const float4 f0 = fma(float4(u0), sc, bi);
        const float4 f1 = fma(float4(u1), sc, bi);
        v[nb][0] = f0.x * hadamard_sign_f32(col_base + 0u, p.seed);
        v[nb][1] = f0.y * hadamard_sign_f32(col_base + 1u, p.seed);
        v[nb][2] = f0.z * hadamard_sign_f32(col_base + 2u, p.seed);
        v[nb][3] = f0.w * hadamard_sign_f32(col_base + 3u, p.seed);
        v[nb][4] = f1.x * hadamard_sign_f32(col_base + 4u, p.seed);
        v[nb][5] = f1.y * hadamard_sign_f32(col_base + 5u, p.seed);
        v[nb][6] = f1.z * hadamard_sign_f32(col_base + 6u, p.seed);
        v[nb][7] = f1.w * hadamard_sign_f32(col_base + 7u, p.seed);
        fwht256_in_register(v[nb], simd_lane);
        const float m0 = max(max(fabs(v[nb][0]), fabs(v[nb][1])), max(fabs(v[nb][2]), fabs(v[nb][3])));
        const float m1 = max(max(fabs(v[nb][4]), fabs(v[nb][5])), max(fabs(v[nb][6]), fabs(v[nb][7])));
        local_amax = max(local_amax, max(m0, m1));
    }
    local_amax = simd_max(local_amax);
    if (simd_lane == 0u) sg_amax[simd_id] = local_amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float row_amax = 0.0f;
    for (uint s = 0u; s < simd_groups; ++s) row_amax = max(row_amax, sg_amax[s]);
    const float scale = row_amax / 127.0f;
    const float inv_scale = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    nb = 0u;
    for (uint g = simd_id; g < p.num_blocks && nb < 4u; g += simd_groups, ++nb) {
        const uint col_base = g * 256u + simd_lane * 8u;
        const ulong w_off = (ulong)abs_row * (ulong)p.cols + (ulong)col_base;
        *reinterpret_cast<device char4*>(dst_w + w_off) = char4(
            (char)clamp(rint(v[nb][0] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[nb][1] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[nb][2] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[nb][3] * inv_scale), -127.0f, 127.0f));
        *reinterpret_cast<device char4*>(dst_w + w_off + 4u) = char4(
            (char)clamp(rint(v[nb][4] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[nb][5] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[nb][6] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[nb][7] * inv_scale), -127.0f, 127.0f));
    }
    if (simd_id == 0u && simd_lane == 0u) {
        dst_s[abs_row] = scale;
    }
}

// Converts BF16 `[num_experts * rows_per_expert, cols]` into HINT8-PC.
// Grid: (total_rows, 1, 1), TG: (min(num_blocks, 8) * 32, 1, 1).
kernel void qwen4_bf16_to_hint8_pc(
    device const ushort* src_bf16     [[buffer(0)]],
    device char* dst_w                [[buffer(1)]],
    device float* dst_s               [[buffer(2)]],
    constant ConvertHint8Params& p    [[buffer(3)]],
    uint tg_id                        [[threadgroup_position_in_grid]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]],
    uint simd_groups                  [[simdgroups_per_threadgroup]])
{
    const uint abs_row = tg_id;
    const uint total_rows = p.num_experts * p.rows_per_expert;
    if (abs_row >= total_rows) return;

    threadgroup float sg_amax[8];
    float v[4][8];
    float local_amax = 0.0f;
    uint nb = 0u;
    for (uint g = simd_id; g < p.num_blocks && nb < 4u; g += simd_groups, ++nb) {
        const uint col_base = g * 256u + simd_lane * 8u;
        const ulong off = (ulong)abs_row * (ulong)p.cols + (ulong)col_base;
        const ushort4 b0 = *reinterpret_cast<device const ushort4*>(src_bf16 + off);
        const ushort4 b1 = *reinterpret_cast<device const ushort4*>(src_bf16 + off + 4u);
        v[nb][0] = bf16_to_f32(b0.x) * hadamard_sign_f32(col_base + 0u, p.seed);
        v[nb][1] = bf16_to_f32(b0.y) * hadamard_sign_f32(col_base + 1u, p.seed);
        v[nb][2] = bf16_to_f32(b0.z) * hadamard_sign_f32(col_base + 2u, p.seed);
        v[nb][3] = bf16_to_f32(b0.w) * hadamard_sign_f32(col_base + 3u, p.seed);
        v[nb][4] = bf16_to_f32(b1.x) * hadamard_sign_f32(col_base + 4u, p.seed);
        v[nb][5] = bf16_to_f32(b1.y) * hadamard_sign_f32(col_base + 5u, p.seed);
        v[nb][6] = bf16_to_f32(b1.z) * hadamard_sign_f32(col_base + 6u, p.seed);
        v[nb][7] = bf16_to_f32(b1.w) * hadamard_sign_f32(col_base + 7u, p.seed);
        fwht256_in_register(v[nb], simd_lane);
        const float m0 = max(max(fabs(v[nb][0]), fabs(v[nb][1])), max(fabs(v[nb][2]), fabs(v[nb][3])));
        const float m1 = max(max(fabs(v[nb][4]), fabs(v[nb][5])), max(fabs(v[nb][6]), fabs(v[nb][7])));
        local_amax = max(local_amax, max(m0, m1));
    }
    local_amax = simd_max(local_amax);
    if (simd_lane == 0u) sg_amax[simd_id] = local_amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float row_amax = 0.0f;
    for (uint s = 0u; s < simd_groups; ++s) row_amax = max(row_amax, sg_amax[s]);
    const float scale = row_amax / 127.0f;
    const float inv_scale = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    nb = 0u;
    for (uint g = simd_id; g < p.num_blocks && nb < 4u; g += simd_groups, ++nb) {
        const uint col_base = g * 256u + simd_lane * 8u;
        const ulong off = (ulong)abs_row * (ulong)p.cols + (ulong)col_base;
        *reinterpret_cast<device char4*>(dst_w + off) = char4(
            (char)clamp(rint(v[nb][0] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[nb][1] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[nb][2] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[nb][3] * inv_scale), -127.0f, 127.0f));
        *reinterpret_cast<device char4*>(dst_w + off + 4u) = char4(
            (char)clamp(rint(v[nb][4] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[nb][5] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[nb][6] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[nb][7] * inv_scale), -127.0f, 127.0f));
    }
    if (simd_id == 0u && simd_lane == 0u) {
        dst_s[abs_row] = scale;
    }
}

// Converts MLX Affine-U8-G64 `[num_experts * rows_per_expert, cols]` into
// HINT4L (`NF4_I8` B256) packed `uchar [total_rows, cols / 2]` + per-expert block-major `f32 [num_experts, num_blocks, rows_per_expert]`.
// Grid: (num_blocks, ceil(total_rows / 4), 1), TG: (128, 1, 1) -> 1 SG per (row, 256-block).
kernel void qwen4_a8g64_to_hint4l_b256(
    device const uchar* src_w         [[buffer(0)]],
    device const ushort* src_s        [[buffer(1)]],
    device const ushort* src_b        [[buffer(2)]],
    device uchar* dst_w               [[buffer(3)]],
    device float* dst_s               [[buffer(4)]],
    constant ConvertHint8Params& p    [[buffer(5)]],
    uint2 tg_id                       [[threadgroup_position_in_grid]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]])
{
    const uint g = tg_id.x;
    const uint abs_row = tg_id.y * 4u + simd_id;
    const uint total_rows = p.num_experts * p.rows_per_expert;
    if (g >= p.num_blocks || abs_row >= total_rows) return;

    const uint e = abs_row / p.rows_per_expert;
    const uint r = abs_row - e * p.rows_per_expert;
    const uint col_base = g * 256u + simd_lane * 8u;
    const uint affine_g = g * 4u + (simd_lane >> 3);

    const ulong w_off = (ulong)abs_row * (ulong)p.cols + (ulong)col_base;
    const ulong sb_off = (ulong)abs_row * (ulong)p.groups + (ulong)affine_g;
    const float sc = bf16_to_f32(src_s[sb_off]);
    const float bi = bf16_to_f32(src_b[sb_off]);

    const uchar4 u0 = *reinterpret_cast<device const uchar4*>(src_w + w_off);
    const uchar4 u1 = *reinterpret_cast<device const uchar4*>(src_w + w_off + 4u);
    const float4 f0 = fma(float4(u0), sc, bi);
    const float4 f1 = fma(float4(u1), sc, bi);

    float v[8] = {
        f0.x * hadamard_sign_f32(col_base + 0u, p.seed),
        f0.y * hadamard_sign_f32(col_base + 1u, p.seed),
        f0.z * hadamard_sign_f32(col_base + 2u, p.seed),
        f0.w * hadamard_sign_f32(col_base + 3u, p.seed),
        f1.x * hadamard_sign_f32(col_base + 4u, p.seed),
        f1.y * hadamard_sign_f32(col_base + 5u, p.seed),
        f1.z * hadamard_sign_f32(col_base + 6u, p.seed),
        f1.w * hadamard_sign_f32(col_base + 7u, p.seed),
    };
    fwht256_in_register(v, simd_lane);

    float amax = max(max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3]))),
                     max(max(fabs(v[4]), fabs(v[5])), max(fabs(v[6]), fabs(v[7]))));
    amax = simd_max(amax);
    const float scale = amax / 127.0f;
    const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    const uchar n0 = nf4_quantize_nibble(v[0] * inv_scale);
    const uchar n1 = nf4_quantize_nibble(v[1] * inv_scale);
    const uchar n2 = nf4_quantize_nibble(v[2] * inv_scale);
    const uchar n3 = nf4_quantize_nibble(v[3] * inv_scale);
    const uchar n4 = nf4_quantize_nibble(v[4] * inv_scale);
    const uchar n5 = nf4_quantize_nibble(v[5] * inv_scale);
    const uchar n6 = nf4_quantize_nibble(v[6] * inv_scale);
    const uchar n7 = nf4_quantize_nibble(v[7] * inv_scale);

    const uchar4 packed = uchar4(
        (uchar)(n0 | (n1 << 4)),
        (uchar)(n2 | (n3 << 4)),
        (uchar)(n4 | (n5 << 4)),
        (uchar)(n6 | (n7 << 4)));
    const ulong dst_w_off = (ulong)abs_row * (ulong)(p.cols >> 1) + (ulong)(col_base >> 1);
    *reinterpret_cast<device uchar4*>(dst_w + dst_w_off) = packed;

    if (simd_lane == 0u) {
        const ulong s_off = ((ulong)e * (ulong)p.num_blocks + (ulong)g) * (ulong)p.rows_per_expert + (ulong)r;
        dst_s[s_off] = scale;
    }
}

// Converts BF16 `[num_experts * rows_per_expert, cols]` into HINT4L (`NF4_I8` B256).
kernel void qwen4_bf16_to_hint4l_b256(
    device const ushort* src_bf16     [[buffer(0)]],
    device uchar* dst_w               [[buffer(1)]],
    device float* dst_s               [[buffer(2)]],
    constant ConvertHint8Params& p    [[buffer(3)]],
    uint2 tg_id                       [[threadgroup_position_in_grid]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]])
{
    const uint g = tg_id.x;
    const uint abs_row = tg_id.y * 4u + simd_id;
    const uint total_rows = p.num_experts * p.rows_per_expert;
    if (g >= p.num_blocks || abs_row >= total_rows) return;

    const uint e = abs_row / p.rows_per_expert;
    const uint r = abs_row - e * p.rows_per_expert;
    const uint col_base = g * 256u + simd_lane * 8u;
    const ulong off = (ulong)abs_row * (ulong)p.cols + (ulong)col_base;

    const ushort4 b0 = *reinterpret_cast<device const ushort4*>(src_bf16 + off);
    const ushort4 b1 = *reinterpret_cast<device const ushort4*>(src_bf16 + off + 4u);

    float v[8] = {
        bf16_to_f32(b0.x) * hadamard_sign_f32(col_base + 0u, p.seed),
        bf16_to_f32(b0.y) * hadamard_sign_f32(col_base + 1u, p.seed),
        bf16_to_f32(b0.z) * hadamard_sign_f32(col_base + 2u, p.seed),
        bf16_to_f32(b0.w) * hadamard_sign_f32(col_base + 3u, p.seed),
        bf16_to_f32(b1.x) * hadamard_sign_f32(col_base + 4u, p.seed),
        bf16_to_f32(b1.y) * hadamard_sign_f32(col_base + 5u, p.seed),
        bf16_to_f32(b1.z) * hadamard_sign_f32(col_base + 6u, p.seed),
        bf16_to_f32(b1.w) * hadamard_sign_f32(col_base + 7u, p.seed),
    };
    fwht256_in_register(v, simd_lane);

    float amax = max(max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3]))),
                     max(max(fabs(v[4]), fabs(v[5])), max(fabs(v[6]), fabs(v[7]))));
    amax = simd_max(amax);
    const float scale = amax / 127.0f;
    const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    const uchar n0 = nf4_quantize_nibble(v[0] * inv_scale);
    const uchar n1 = nf4_quantize_nibble(v[1] * inv_scale);
    const uchar n2 = nf4_quantize_nibble(v[2] * inv_scale);
    const uchar n3 = nf4_quantize_nibble(v[3] * inv_scale);
    const uchar n4 = nf4_quantize_nibble(v[4] * inv_scale);
    const uchar n5 = nf4_quantize_nibble(v[5] * inv_scale);
    const uchar n6 = nf4_quantize_nibble(v[6] * inv_scale);
    const uchar n7 = nf4_quantize_nibble(v[7] * inv_scale);

    const uchar4 packed = uchar4(
        (uchar)(n0 | (n1 << 4)),
        (uchar)(n2 | (n3 << 4)),
        (uchar)(n4 | (n5 << 4)),
        (uchar)(n6 | (n7 << 4)));
    const ulong dst_w_off = (ulong)abs_row * (ulong)(p.cols >> 1) + (ulong)(col_base >> 1);
    *reinterpret_cast<device uchar4*>(dst_w + dst_w_off) = packed;

    if (simd_lane == 0u) {
        const ulong s_off = ((ulong)e * (ulong)p.num_blocks + (ulong)g) * (ulong)p.rows_per_expert + (ulong)r;
        dst_s[s_off] = scale;
    }
}

// ============================================================================
// 2. Embedding Lookup & Multimodal Visual Embedding Injection
// ============================================================================

struct EmbedTileParams {
    uint seq_len;
    uint d;
    uint groups;
    uint hc_count;
};

kernel void qwen4_embed_tile_a8g64(
    device const uint* tokens     [[buffer(0)]],
    device const uchar* w         [[buffer(1)]],
    device const ushort* scales   [[buffer(2)]],
    device const ushort* biases   [[buffer(3)]],
    device float* out             [[buffer(4)]],
    constant EmbedTileParams& p   [[buffer(5)]],
    uint2 gid                     [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint m = gid.y;
    if (col >= p.d || m >= p.seq_len) return;
    const uint tok = tokens[m];
    const uint g = col >> 6;
    const float wv = (float)w[(ulong)tok * (ulong)p.d + (ulong)col];
    const float s = bf16_to_f32(scales[(ulong)tok * (ulong)p.groups + (ulong)g]);
    const float b = bf16_to_f32(biases[(ulong)tok * (ulong)p.groups + (ulong)g]);
    const float val = wv * s + b;
    const ulong base = (ulong)m * (ulong)(p.hc_count * p.d);
    for (uint c = 0u; c < p.hc_count; ++c) {
        out[base + (ulong)c * (ulong)p.d + (ulong)col] = val;
    }
}

// Multimodal embedding tile: if `img_slots[m] >= 0`, pulls FP32 visual embedding `img_embeds[slot, col]`,
// otherwise dequantizes text `embed_tokens[tokens[m], col]`, and tiles across all `hc_count` streams!
kernel void qwen4_embed_tile_multimodal_a8g64(
    device const uint* tokens     [[buffer(0)]],
    device const int* img_slots   [[buffer(1)]], // [seq_len]: -1 for text, >= 0 index into img_embeds
    device const float* img_embeds [[buffer(2)]], // [total_img_tokens, D]
    device const uchar* w         [[buffer(3)]],
    device const ushort* scales   [[buffer(4)]],
    device const ushort* biases   [[buffer(5)]],
    device float* out             [[buffer(6)]],
    constant EmbedTileParams& p   [[buffer(7)]],
    uint2 gid                     [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint m = gid.y;
    if (col >= p.d || m >= p.seq_len) return;

    const int slot = img_slots[m];
    float val;
    if (slot >= 0) {
        val = img_embeds[(ulong)(uint)slot * (ulong)p.d + (ulong)col];
    } else {
        const uint tok = tokens[m];
        const uint g = col >> 6;
        const float wv = (float)w[(ulong)tok * (ulong)p.d + (ulong)col];
        const float s = bf16_to_f32(scales[(ulong)tok * (ulong)p.groups + (ulong)g]);
        const float b = bf16_to_f32(biases[(ulong)tok * (ulong)p.groups + (ulong)g]);
        val = wv * s + b;
    }
    const ulong base = (ulong)m * (ulong)(p.hc_count * p.d);
    for (uint c = 0u; c < p.hc_count; ++c) {
        out[base + (ulong)c * (ulong)p.d + (ulong)col] = val;
    }
}

kernel void qwen4_embed_tile_a8g64_f16(
    device const uint* tokens     [[buffer(0)]],
    device const uchar* w         [[buffer(1)]],
    device const ushort* scales   [[buffer(2)]],
    device const ushort* biases   [[buffer(3)]],
    device half* out              [[buffer(4)]],
    constant EmbedTileParams& p   [[buffer(5)]],
    uint2 gid                     [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint m = gid.y;
    if (col >= p.d || m >= p.seq_len) return;
    const uint tok = tokens[m];
    const uint g = col >> 6;
    const float wv = (float)w[(ulong)tok * (ulong)p.d + (ulong)col];
    const float s = bf16_to_f32(scales[(ulong)tok * (ulong)p.groups + (ulong)g]);
    const float b = bf16_to_f32(biases[(ulong)tok * (ulong)p.groups + (ulong)g]);
    const half hv = half(clamp(wv * s + b, -65504.0f, 65504.0f));
    const ulong base = (ulong)m * (ulong)(p.hc_count * p.d);
    for (uint c = 0u; c < p.hc_count; ++c) {
        out[base + (ulong)c * (ulong)p.d + (ulong)col] = hv;
    }
}

kernel void qwen4_embed_tile_multimodal_a8g64_f16(
    device const uint* tokens      [[buffer(0)]],
    device const int* img_slots    [[buffer(1)]],
    device const float* img_embeds [[buffer(2)]],
    device const uchar* w          [[buffer(3)]],
    device const ushort* scales    [[buffer(4)]],
    device const ushort* biases    [[buffer(5)]],
    device half* out               [[buffer(6)]],
    constant EmbedTileParams& p    [[buffer(7)]],
    uint2 gid                      [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint m = gid.y;
    if (col >= p.d || m >= p.seq_len) return;

    const int slot = img_slots[m];
    float val;
    if (slot >= 0) {
        val = img_embeds[(ulong)(uint)slot * (ulong)p.d + (ulong)col];
    } else {
        const uint tok = tokens[m];
        const uint g = col >> 6;
        const float wv = (float)w[(ulong)tok * (ulong)p.d + (ulong)col];
        const float s = bf16_to_f32(scales[(ulong)tok * (ulong)p.groups + (ulong)g]);
        const float b = bf16_to_f32(biases[(ulong)tok * (ulong)p.groups + (ulong)g]);
        val = wv * s + b;
    }
    const half hv = half(clamp(val, -65504.0f, 65504.0f));
    const ulong base = (ulong)m * (ulong)(p.hc_count * p.d);
    for (uint c = 0u; c < p.hc_count; ++c) {
        out[base + (ulong)c * (ulong)p.d + (ulong)col] = hv;
    }
}

// CPU-dequantized FP32 embedding tiling kernels (for `--cpu-embed`, 0 B GPU VRAM for embed_tokens)
kernel void qwen4_embed_tile_f32(
    device const float* src       [[buffer(0)]],
    device float* out             [[buffer(1)]],
    constant EmbedTileParams& p   [[buffer(2)]],
    uint2 gid                     [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint m = gid.y;
    if (col >= p.d || m >= p.seq_len) return;
    const float val = src[(ulong)m * (ulong)p.d + (ulong)col];
    const ulong base = (ulong)m * (ulong)(p.hc_count * p.d);
    for (uint c = 0u; c < p.hc_count; ++c) {
        out[base + (ulong)c * (ulong)p.d + (ulong)col] = val;
    }
}

kernel void qwen4_embed_tile_f32_f16(
    device const float* src       [[buffer(0)]],
    device half* out              [[buffer(1)]],
    constant EmbedTileParams& p   [[buffer(2)]],
    uint2 gid                     [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint m = gid.y;
    if (col >= p.d || m >= p.seq_len) return;
    const float val = src[(ulong)m * (ulong)p.d + (ulong)col];
    const half hv = half(clamp(val, -65504.0f, 65504.0f));
    const ulong base = (ulong)m * (ulong)(p.hc_count * p.d);
    for (uint c = 0u; c < p.hc_count; ++c) {
        out[base + (ulong)c * (ulong)p.d + (ulong)col] = hv;
    }
}

kernel void qwen4_embed_tile_multimodal_f32(
    device const float* src        [[buffer(0)]],
    device const int* img_slots    [[buffer(1)]],
    device const float* img_embeds [[buffer(2)]],
    device float* out              [[buffer(3)]],
    constant EmbedTileParams& p    [[buffer(4)]],
    uint2 gid                      [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint m = gid.y;
    if (col >= p.d || m >= p.seq_len) return;
    const int slot = img_slots[m];
    const float val = (slot >= 0)
        ? img_embeds[(ulong)(uint)slot * (ulong)p.d + (ulong)col]
        : src[(ulong)m * (ulong)p.d + (ulong)col];
    const ulong base = (ulong)m * (ulong)(p.hc_count * p.d);
    for (uint c = 0u; c < p.hc_count; ++c) {
        out[base + (ulong)c * (ulong)p.d + (ulong)col] = val;
    }
}

kernel void qwen4_embed_tile_multimodal_f32_f16(
    device const float* src        [[buffer(0)]],
    device const int* img_slots    [[buffer(1)]],
    device const float* img_embeds [[buffer(2)]],
    device half* out               [[buffer(3)]],
    constant EmbedTileParams& p    [[buffer(4)]],
    uint2 gid                      [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint m = gid.y;
    if (col >= p.d || m >= p.seq_len) return;
    const int slot = img_slots[m];
    const float val = (slot >= 0)
        ? img_embeds[(ulong)(uint)slot * (ulong)p.d + (ulong)col]
        : src[(ulong)m * (ulong)p.d + (ulong)col];
    const half hv = half(clamp(val, -65504.0f, 65504.0f));
    const ulong base = (ulong)m * (ulong)(p.hc_count * p.d);
    for (uint c = 0u; c < p.hc_count; ++c) {
        out[base + (ulong)c * (ulong)p.d + (ulong)col] = hv;
    }
}

kernel void qwen4_f16_to_f32(
    device const half* src [[buffer(0)]],
    device float* dst      [[buffer(1)]],
    constant uint& count   [[buffer(2)]],
    uint gid               [[thread_position_in_grid]])
{
    const uint idx = gid * 4u;
    if (idx + 3u < count) {
        *reinterpret_cast<device float4*>(dst + idx) = float4(*reinterpret_cast<device const half4*>(src + idx));
    } else {
        for (uint i = idx; i < count && i < idx + 4u; ++i) {
            dst[i] = float(src[i]);
        }
    }
}

// ============================================================================
// 3. Hyper-Connections, Fused Group RMSNorm + FWHT-256 & Fused OutProj + Inject
// ============================================================================

struct GroupRmsNormParams {
    uint seq_len;
    uint groups;     // hc_count (4) or 1
    uint group_size; // D (2048, multiple of 256)
    float eps;
    uint seed;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

kernel void qwen4_group_rmsnorm_bf16(
    device const float* x          [[buffer(0)]],
    device const ushort* weight    [[buffer(1)]],
    device float* out              [[buffer(2)]],
    constant GroupRmsNormParams& p [[buffer(3)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint2 tg_size2                 [[threads_per_threadgroup]])
{
    const uint tg_size = tg_size2.x;
    const uint grp = tg_id.x;
    const uint m = tg_id.y;
    if (grp >= p.groups || m >= p.seq_len) return;

    const ulong w_base = (ulong)grp * (ulong)p.group_size;
    const ulong x_base = (ulong)m * (ulong)(p.groups * p.group_size) + w_base;
    const uint gs4 = p.group_size >> 2;

    float local_sq = 0.0f;
    for (uint i = tid; i < gs4; i += tg_size) {
        const float4 v = *reinterpret_cast<device const float4*>(x + x_base + (ulong)(i << 2));
        local_sq += dot(v, v);
    }
    local_sq = simd_sum(local_sq);
    threadgroup float sg_sums[8];
    if (simd_lane == 0u) sg_sums[simd_id] = local_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint num_sgs = (tg_size + 31u) >> 5;
    float total_sq = 0.0f;
    for (uint s = 0u; s < num_sgs; ++s) total_sq += sg_sums[s];
    const float inv_rms = rsqrt(total_sq / (float)p.group_size + p.eps);

    for (uint i = tid; i < gs4; i += tg_size) {
        const ulong off = (ulong)(i << 2);
        const float4 v = *reinterpret_cast<device const float4*>(x + x_base + off);
        const ushort4 wb = *reinterpret_cast<device const ushort4*>(weight + w_base + off);
        const float4 wf = float4(bf16_to_f32(wb.x), bf16_to_f32(wb.y), bf16_to_f32(wb.z), bf16_to_f32(wb.w));
        *reinterpret_cast<device float4*>(out + x_base + off) = v * (inv_rms * wf);
    }
}

kernel void qwen4_group_rmsnorm_bf16_f16in(
    device const half* x           [[buffer(0)]],
    device const ushort* weight    [[buffer(1)]],
    device float* out              [[buffer(2)]],
    constant GroupRmsNormParams& p [[buffer(3)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint2 tg_size2                 [[threads_per_threadgroup]])
{
    const uint tg_size = tg_size2.x;
    const uint grp = tg_id.x;
    const uint m = tg_id.y;
    if (grp >= p.groups || m >= p.seq_len) return;

    const ulong w_base = (ulong)grp * (ulong)p.group_size;
    const ulong x_base = (ulong)m * (ulong)(p.groups * p.group_size) + w_base;
    const uint gs4 = p.group_size >> 2;

    float local_sq = 0.0f;
    for (uint i = tid; i < gs4; i += tg_size) {
        const float4 v = float4(*reinterpret_cast<device const half4*>(x + x_base + (ulong)(i << 2)));
        local_sq += dot(v, v);
    }
    local_sq = simd_sum(local_sq);
    threadgroup float sg_sums[8];
    if (simd_lane == 0u) sg_sums[simd_id] = local_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint num_sgs = (tg_size + 31u) >> 5;
    float total_sq = 0.0f;
    for (uint s = 0u; s < num_sgs; ++s) total_sq += sg_sums[s];
    const float inv_rms = rsqrt(total_sq / (float)p.group_size + p.eps);

    for (uint i = tid; i < gs4; i += tg_size) {
        const ulong off = (ulong)(i << 2);
        const float4 v = float4(*reinterpret_cast<device const half4*>(x + x_base + off));
        const ushort4 wb = *reinterpret_cast<device const ushort4*>(weight + w_base + off);
        const float4 wf = float4(bf16_to_f32(wb.x), bf16_to_f32(wb.y), bf16_to_f32(wb.z), bf16_to_f32(wb.w));
        *reinterpret_cast<device float4*>(out + x_base + off) = v * (inv_rms * wf);
    }
}

// Fused Group RMSNorm (BF16 weights) + Signed FWHT-256 rotation!
// Writes BOTH `out_normed` (for `hc_up_mix`) AND `out_rot` (pre-rotated for HINT8 `hc.down`) in 1 dispatch!
// Grid: (groups, seq_len, 1), TG: (min(256, (group_size/256)*32), 1, 1) -> each SG handles 256-blocks.
kernel void qwen4_group_rmsnorm_rotate_h8_bf16(
    device const float* x          [[buffer(0)]],
    device const ushort* weight    [[buffer(1)]],
    device float* out_normed       [[buffer(2)]],
    device float* out_rot          [[buffer(3)]],
    constant GroupRmsNormParams& p [[buffer(4)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint simd_groups               [[simdgroups_per_threadgroup]])
{
    const uint grp = tg_id.x;
    const uint m = tg_id.y;
    if (grp >= p.groups || m >= p.seq_len) return;

    const uint tg_size = simd_groups * 32u;
    const uint hc_dim = p.groups * p.group_size;
    const ulong w_base = (ulong)grp * (ulong)p.group_size;
    const ulong x_base = (ulong)m * (ulong)hc_dim + w_base;
    const uint gs4 = p.group_size >> 2;

    const uint blocks_in_grp = p.group_size >> 8;
    const uint grp_col_base = grp * p.group_size;

    // Fast single-read path (e.g. D=2048, 8 SGs -> each thread owns exactly 8 floats, reads `x` ONCE!)
    if (blocks_in_grp == simd_groups) {
        const uint local_col = simd_id * 256u + simd_lane * 8u;
        const uint global_col = grp_col_base + local_col;
        const ulong off = x_base + (ulong)local_col;
        const ulong woff = w_base + (ulong)local_col;

        const float4 xa = *reinterpret_cast<device const float4*>(x + off);
        const float4 xb = *reinterpret_cast<device const float4*>(x + off + 4u);
        const ushort4 wa = *reinterpret_cast<device const ushort4*>(weight + woff);
        const ushort4 wb = *reinterpret_cast<device const ushort4*>(weight + woff + 4u);

        const float local_sq = simd_sum(dot(xa, xa) + dot(xb, xb));
        threadgroup float sg_sums[8];
        if (simd_lane == 0u) sg_sums[simd_id] = local_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float total_sq = 0.0f;
        for (uint s = 0u; s < simd_groups; ++s) total_sq += sg_sums[s];
        const float inv_rms = rsqrt(total_sq / (float)p.group_size + p.eps);

        const float4 na = xa * (inv_rms * float4(bf16_to_f32(wa.x), bf16_to_f32(wa.y), bf16_to_f32(wa.z), bf16_to_f32(wa.w)));
        const float4 nb = xb * (inv_rms * float4(bf16_to_f32(wb.x), bf16_to_f32(wb.y), bf16_to_f32(wb.z), bf16_to_f32(wb.w)));
        *reinterpret_cast<device float4*>(out_normed + off) = na;
        *reinterpret_cast<device float4*>(out_normed + off + 4u) = nb;

        float v[8] = {
            na.x * hadamard_sign_f32(global_col + 0u, p.seed),
            na.y * hadamard_sign_f32(global_col + 1u, p.seed),
            na.z * hadamard_sign_f32(global_col + 2u, p.seed),
            na.w * hadamard_sign_f32(global_col + 3u, p.seed),
            nb.x * hadamard_sign_f32(global_col + 4u, p.seed),
            nb.y * hadamard_sign_f32(global_col + 5u, p.seed),
            nb.z * hadamard_sign_f32(global_col + 6u, p.seed),
            nb.w * hadamard_sign_f32(global_col + 7u, p.seed),
        };
        fwht256_in_register(v, simd_lane);
        *reinterpret_cast<device float4*>(out_rot + off) = float4(v[0], v[1], v[2], v[3]);
        *reinterpret_cast<device float4*>(out_rot + off + 4u) = float4(v[4], v[5], v[6], v[7]);
        return;
    }

    float local_sq = 0.0f;
    for (uint i = tid; i < gs4; i += tg_size) {
        const float4 v = *reinterpret_cast<device const float4*>(x + x_base + (ulong)(i << 2));
        local_sq += dot(v, v);
    }
    local_sq = simd_sum(local_sq);
    threadgroup float sg_sums[8];
    if (simd_lane == 0u) sg_sums[simd_id] = local_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = 0.0f;
    for (uint s = 0u; s < simd_groups; ++s) total_sq += sg_sums[s];
    const float inv_rms = rsqrt(total_sq / (float)p.group_size + p.eps);

    for (uint b = simd_id; b < blocks_in_grp; b += simd_groups) {
        const uint local_col = b * 256u + simd_lane * 8u;
        const uint global_col = grp_col_base + local_col;
        const ulong off = x_base + (ulong)local_col;
        const ulong woff = w_base + (ulong)local_col;

        const float4 xa = *reinterpret_cast<device const float4*>(x + off);
        const float4 xb = *reinterpret_cast<device const float4*>(x + off + 4u);
        const ushort4 wa = *reinterpret_cast<device const ushort4*>(weight + woff);
        const ushort4 wb = *reinterpret_cast<device const ushort4*>(weight + woff + 4u);

        const float4 na = xa * (inv_rms * float4(bf16_to_f32(wa.x), bf16_to_f32(wa.y), bf16_to_f32(wa.z), bf16_to_f32(wa.w)));
        const float4 nb = xb * (inv_rms * float4(bf16_to_f32(wb.x), bf16_to_f32(wb.y), bf16_to_f32(wb.z), bf16_to_f32(wb.w)));
        *reinterpret_cast<device float4*>(out_normed + off) = na;
        *reinterpret_cast<device float4*>(out_normed + off + 4u) = nb;

        float v[8] = {
            na.x * hadamard_sign_f32(global_col + 0u, p.seed),
            na.y * hadamard_sign_f32(global_col + 1u, p.seed),
            na.z * hadamard_sign_f32(global_col + 2u, p.seed),
            na.w * hadamard_sign_f32(global_col + 3u, p.seed),
            nb.x * hadamard_sign_f32(global_col + 4u, p.seed),
            nb.y * hadamard_sign_f32(global_col + 5u, p.seed),
            nb.z * hadamard_sign_f32(global_col + 6u, p.seed),
            nb.w * hadamard_sign_f32(global_col + 7u, p.seed),
        };
        fwht256_in_register(v, simd_lane);
        *reinterpret_cast<device float4*>(out_rot + off) = float4(v[0], v[1], v[2], v[3]);
        *reinterpret_cast<device float4*>(out_rot + off + 4u) = float4(v[4], v[5], v[6], v[7]);
    }
}

// Per-row HINT8-PC GroupRMSNorm + Signed FWHT-256 + Symmetric INT8 Quantization (FP32 hyper input/normed).
// Grid: (seq_len, 1, 1), TG: (256, 1, 1) (8 SGs).
template <typename HyperT>
static inline void qwen4_group_rmsnorm_fwht_i8_pc_impl(
    device const HyperT* x,
    device const ushort* weight,
    device HyperT* out_normed,
    device char* out_i8,
    device float* out_scales,
    constant GroupRmsNormParams& p,
    threadgroup float* sg_sq,
    threadgroup float* sg_amax,
    uint tg_id,
    uint simd_lane,
    uint simd_id
) {
    const uint m = tg_id;
    if (m >= p.seq_len) return;
    const uint hc_dim = p.groups * p.group_size;
    const uint total_blocks = hc_dim >> 8;

    // Fast 1-pass zero-re-read register path for canonical Qwen4 (`groups == 4, group_size == 2048`, 8192 = 32 blocks):
    // 2 SGs per group (`grp = simd_id >> 1`, `half_id = simd_id & 1`), 4 blocks/SG kept in `v[4][8]`.
    if (p.groups == 4u && p.group_size == 2048u) {
        const uint grp = simd_id >> 1;
        const uint half_id = simd_id & 1u;
        const ulong row_base = (ulong)m * 8192ul;
        const uint grp_col_base = grp * 2048u;

        float4 xa_r[4], xb_r[4];
        ushort4 wa_r[4], wb_r[4];
        float local_sq = 0.0f;
        #pragma clang loop unroll(full)
        for (uint bi = 0u; bi < 4u; ++bi) {
            const uint local_col = (half_id * 4u + bi) * 256u + simd_lane * 8u;
            const uint global_col = grp_col_base + local_col;
            const ulong off = row_base + (ulong)global_col;
            if (sizeof(HyperT) == 2u) {
                xa_r[bi] = float4(*reinterpret_cast<device const half4*>(x + off));
                xb_r[bi] = float4(*reinterpret_cast<device const half4*>(x + off + 4u));
            } else {
                xa_r[bi] = *reinterpret_cast<device const float4*>(x + off);
                xb_r[bi] = *reinterpret_cast<device const float4*>(x + off + 4u);
            }
            wa_r[bi] = *reinterpret_cast<device const ushort4*>(weight + (ulong)global_col);
            wb_r[bi] = *reinterpret_cast<device const ushort4*>(weight + (ulong)global_col + 4ul);
            local_sq += dot(xa_r[bi], xa_r[bi]) + dot(xb_r[bi], xb_r[bi]);
        }
        local_sq = simd_sum(local_sq);
        if (simd_lane == 0u) sg_sq[simd_id] = local_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_rms = rsqrt((sg_sq[grp * 2u] + sg_sq[grp * 2u + 1u]) * (1.0f / 2048.0f) + p.eps);

        float v[4][8];
        float local_amax = 0.0f;
        #pragma clang loop unroll(full)
        for (uint bi = 0u; bi < 4u; ++bi) {
            const uint local_col = (half_id * 4u + bi) * 256u + simd_lane * 8u;
            const uint global_col = grp_col_base + local_col;
            const ulong off = row_base + (ulong)global_col;
            const float4 na = xa_r[bi] * (inv_rms * float4(bf16_to_f32(wa_r[bi].x), bf16_to_f32(wa_r[bi].y), bf16_to_f32(wa_r[bi].z), bf16_to_f32(wa_r[bi].w)));
            const float4 nb = xb_r[bi] * (inv_rms * float4(bf16_to_f32(wb_r[bi].x), bf16_to_f32(wb_r[bi].y), bf16_to_f32(wb_r[bi].z), bf16_to_f32(wb_r[bi].w)));
            if (sizeof(HyperT) == 2u) {
                *reinterpret_cast<device half4*>(out_normed + off) = half4(clamp(na, float4(-65504.0f), float4(65504.0f)));
                *reinterpret_cast<device half4*>(out_normed + off + 4u) = half4(clamp(nb, float4(-65504.0f), float4(65504.0f)));
            } else {
                *reinterpret_cast<device float4*>(out_normed + off) = na;
                *reinterpret_cast<device float4*>(out_normed + off + 4u) = nb;
            }
            v[bi][0] = na.x * hadamard_sign_f32(global_col + 0u, p.seed);
            v[bi][1] = na.y * hadamard_sign_f32(global_col + 1u, p.seed);
            v[bi][2] = na.z * hadamard_sign_f32(global_col + 2u, p.seed);
            v[bi][3] = na.w * hadamard_sign_f32(global_col + 3u, p.seed);
            v[bi][4] = nb.x * hadamard_sign_f32(global_col + 4u, p.seed);
            v[bi][5] = nb.y * hadamard_sign_f32(global_col + 5u, p.seed);
            v[bi][6] = nb.z * hadamard_sign_f32(global_col + 6u, p.seed);
            v[bi][7] = nb.w * hadamard_sign_f32(global_col + 7u, p.seed);
            fwht256_in_register(v[bi], simd_lane);
            const float m0 = max(max(fabs(v[bi][0]), fabs(v[bi][1])), max(fabs(v[bi][2]), fabs(v[bi][3])));
            const float m1 = max(max(fabs(v[bi][4]), fabs(v[bi][5])), max(fabs(v[bi][6]), fabs(v[bi][7])));
            local_amax = max(local_amax, max(m0, m1));
        }
        local_amax = simd_max(local_amax);
        if (simd_lane == 0u) sg_amax[simd_id] = local_amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float row_amax = 0.0f;
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 8u; ++s) row_amax = max(row_amax, sg_amax[s]);
        const float scale = row_amax / 127.0f;
        const float inv_scale = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

        #pragma clang loop unroll(full)
        for (uint bi = 0u; bi < 4u; ++bi) {
            const uint local_col = (half_id * 4u + bi) * 256u + simd_lane * 8u;
            const ulong off = row_base + (ulong)(grp_col_base + local_col);
            *reinterpret_cast<device char4*>(out_i8 + off) = char4(
                (char)clamp(rint(v[bi][0] * inv_scale), -127.0f, 127.0f),
                (char)clamp(rint(v[bi][1] * inv_scale), -127.0f, 127.0f),
                (char)clamp(rint(v[bi][2] * inv_scale), -127.0f, 127.0f),
                (char)clamp(rint(v[bi][3] * inv_scale), -127.0f, 127.0f));
            *reinterpret_cast<device char4*>(out_i8 + off + 4u) = char4(
                (char)clamp(rint(v[bi][4] * inv_scale), -127.0f, 127.0f),
                (char)clamp(rint(v[bi][5] * inv_scale), -127.0f, 127.0f),
                (char)clamp(rint(v[bi][6] * inv_scale), -127.0f, 127.0f),
                (char)clamp(rint(v[bi][7] * inv_scale), -127.0f, 127.0f));
        }
        if (simd_id == 0u && simd_lane == 0u) {
            out_scales[m] = scale;
        }
        return;
    }

    // General path for arbitrary (groups, group_size)
    const uint tid = simd_id * 32u + simd_lane;
    const uint blocks_in_grp = p.group_size >> 8;
    const ulong row_base = (ulong)m * (ulong)hc_dim;
    float local_amax = 0.0f;
    for (uint grp = 0u; grp < p.groups; ++grp) {
        const ulong w_base = (ulong)grp * (ulong)p.group_size;
        const ulong x_base = row_base + w_base;
        const uint gs4 = p.group_size >> 2;
        float sq = 0.0f;
        for (uint i = tid; i < gs4; i += 256u) {
            float4 v4;
            if (sizeof(HyperT) == 2u) v4 = float4(*reinterpret_cast<device const half4*>(x + x_base + (ulong)(i << 2)));
            else v4 = *reinterpret_cast<device const float4*>(x + x_base + (ulong)(i << 2));
            sq += dot(v4, v4);
        }
        sq = simd_sum(sq);
        if (simd_lane == 0u) sg_sq[simd_id] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_sq = 0.0f;
        for (uint s = 0u; s < 8u; ++s) tot_sq += sg_sq[s];
        const float inv_rms = rsqrt(tot_sq / (float)p.group_size + p.eps);

        for (uint b = simd_id; b < blocks_in_grp; b += 8u) {
            const uint local_col = b * 256u + simd_lane * 8u;
            const uint global_col = grp * p.group_size + local_col;
            const ulong off = x_base + (ulong)local_col;
            const ulong woff = w_base + (ulong)local_col;
            float4 xa, xb;
            if (sizeof(HyperT) == 2u) {
                xa = float4(*reinterpret_cast<device const half4*>(x + off));
                xb = float4(*reinterpret_cast<device const half4*>(x + off + 4u));
            } else {
                xa = *reinterpret_cast<device const float4*>(x + off);
                xb = *reinterpret_cast<device const float4*>(x + off + 4u);
            }
            const ushort4 wa = *reinterpret_cast<device const ushort4*>(weight + woff);
            const ushort4 wb = *reinterpret_cast<device const ushort4*>(weight + woff + 4u);
            const float4 na = xa * (inv_rms * float4(bf16_to_f32(wa.x), bf16_to_f32(wa.y), bf16_to_f32(wa.z), bf16_to_f32(wa.w)));
            const float4 nb = xb * (inv_rms * float4(bf16_to_f32(wb.x), bf16_to_f32(wb.y), bf16_to_f32(wb.z), bf16_to_f32(wb.w)));
            if (sizeof(HyperT) == 2u) {
                *reinterpret_cast<device half4*>(out_normed + off) = half4(clamp(na, float4(-65504.0f), float4(65504.0f)));
                *reinterpret_cast<device half4*>(out_normed + off + 4u) = half4(clamp(nb, float4(-65504.0f), float4(65504.0f)));
            } else {
                *reinterpret_cast<device float4*>(out_normed + off) = na;
                *reinterpret_cast<device float4*>(out_normed + off + 4u) = nb;
            }
            float v[8] = {
                na.x * hadamard_sign_f32(global_col + 0u, p.seed),
                na.y * hadamard_sign_f32(global_col + 1u, p.seed),
                na.z * hadamard_sign_f32(global_col + 2u, p.seed),
                na.w * hadamard_sign_f32(global_col + 3u, p.seed),
                nb.x * hadamard_sign_f32(global_col + 4u, p.seed),
                nb.y * hadamard_sign_f32(global_col + 5u, p.seed),
                nb.z * hadamard_sign_f32(global_col + 6u, p.seed),
                nb.w * hadamard_sign_f32(global_col + 7u, p.seed),
            };
            fwht256_in_register(v, simd_lane);
            const float m0 = max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3])));
            const float m1 = max(max(fabs(v[4]), fabs(v[5])), max(fabs(v[6]), fabs(v[7])));
            local_amax = max(local_amax, max(m0, m1));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    local_amax = simd_max(local_amax);
    if (simd_lane == 0u) sg_amax[simd_id] = local_amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float row_amax = 0.0f;
    for (uint s = 0u; s < 8u; ++s) row_amax = max(row_amax, sg_amax[s]);
    const float scale = row_amax / 127.0f;
    const float inv_scale = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    for (uint blk = simd_id; blk < total_blocks; blk += 8u) {
        const uint global_col = blk * 256u + simd_lane * 8u;
        const ulong off = row_base + (ulong)global_col;
        float4 na, nb;
        if (sizeof(HyperT) == 2u) {
            na = float4(*reinterpret_cast<device const half4*>(out_normed + off));
            nb = float4(*reinterpret_cast<device const half4*>(out_normed + off + 4u));
        } else {
            na = *reinterpret_cast<device const float4*>(out_normed + off);
            nb = *reinterpret_cast<device const float4*>(out_normed + off + 4u);
        }
        float v[8] = {
            na.x * hadamard_sign_f32(global_col + 0u, p.seed),
            na.y * hadamard_sign_f32(global_col + 1u, p.seed),
            na.z * hadamard_sign_f32(global_col + 2u, p.seed),
            na.w * hadamard_sign_f32(global_col + 3u, p.seed),
            nb.x * hadamard_sign_f32(global_col + 4u, p.seed),
            nb.y * hadamard_sign_f32(global_col + 5u, p.seed),
            nb.z * hadamard_sign_f32(global_col + 6u, p.seed),
            nb.w * hadamard_sign_f32(global_col + 7u, p.seed),
        };
        fwht256_in_register(v, simd_lane);
        *reinterpret_cast<device char4*>(out_i8 + off) = char4(
            (char)clamp(rint(v[0] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[1] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[2] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[3] * inv_scale), -127.0f, 127.0f));
        *reinterpret_cast<device char4*>(out_i8 + off + 4u) = char4(
            (char)clamp(rint(v[4] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[5] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[6] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[7] * inv_scale), -127.0f, 127.0f));
        if (simd_id == 0u && simd_lane == 0u) out_scales[m] = scale;
    }
}

kernel void qwen4_group_rmsnorm_fwht_i8_pc_bf16(
    device const float* x          [[buffer(0)]],
    device const ushort* weight    [[buffer(1)]],
    device float* out_normed       [[buffer(2)]],
    device char* out_i8            [[buffer(3)]],
    device float* out_scales       [[buffer(4)]],
    constant GroupRmsNormParams& p [[buffer(5)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sg_sq[8];
    threadgroup float sg_amax[8];
    qwen4_group_rmsnorm_fwht_i8_pc_impl<float>(x, weight, out_normed, out_i8, out_scales, p, sg_sq, sg_amax, tg_id, simd_lane, simd_id);
}

kernel void qwen4_group_rmsnorm_fwht_i8_pc_bf16_f16(
    device const half* x           [[buffer(0)]],
    device const ushort* weight    [[buffer(1)]],
    device half* out_normed        [[buffer(2)]],
    device char* out_i8            [[buffer(3)]],
    device float* out_scales       [[buffer(4)]],
    constant GroupRmsNormParams& p [[buffer(5)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sg_sq[8];
    threadgroup float sg_amax[8];
    qwen4_group_rmsnorm_fwht_i8_pc_impl<half>(x, weight, out_normed, out_i8, out_scales, p, sg_sq, sg_amax, tg_id, simd_lane, simd_id);
}

struct HcDownMvParams {
    uint down_rows;    // logical rows: lowrank + (use_combine ? hc_count : 0)
    uint hc_dim;       // hc_count * D
    uint num_blocks;   // hc_dim / 256
    uint lowrank;      // 256
    uint hc_count;     // 4
    uint use_combine;
    uint m;
    uint scale_stride; // padded down rows stride in `scales` (>= down_rows)
};

// High-occupancy M = 1 HINT8 `hc.down` + activation: 2 rows/TG with 4-SG Split-K over K!
// Grid: (ceil(down_rows / 2), 1, 1) (= 130 TGs = 520 SGs across 40 cores, 2x x_rot reuse!), TG: (128, 1, 1).
kernel void qwen4_hc_down_act_h8_mv_f32(
    device const float* normed_rot [[buffer(0)]],
    device const char* w           [[buffer(1)]],
    device const float* scales     [[buffer(2)]], // [num_blocks, scale_stride]
    device float* low_out          [[buffer(3)]],
    device float* inject_out       [[buffer(4)]],
    constant HcDownMvParams& p     [[buffer(5)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tg_id * 2u;
    if (r0 >= p.down_rows) return;
    const bool has_r1 = (r0 + 1u < p.down_rows);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    device const float4* x4 = reinterpret_cast<device const float4*>(normed_rot);
    device const uint4* w0_u4 = reinterpret_cast<device const uint4*>(w + (ulong)r0 * (ulong)p.hc_dim);
    device const uint4* w1_u4 = reinterpret_cast<device const uint4*>(w + (ulong)r1 * (ulong)p.hc_dim);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint g = simd_id * 2u; g < p.num_blocks; g += 8u) {
        const uint bg = g + blk_half;
        if (bg < p.num_blocks) {
            const uint x_off = (bg << 6) + (lane_in_blk << 2);
            const uint w_idx = (bg << 4) + lane_in_blk;
            const uint4 wv0 = w0_u4[w_idx];
            const uint4 wv1 = has_r1 ? w1_u4[w_idx] : wv0;
            const float4 xv0 = x4[x_off + 0u];
            const float4 xv1 = x4[x_off + 1u];
            const float4 xv2 = x4[x_off + 2u];
            const float4 xv3 = x4[x_off + 3u];
            acc0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0);
            if (has_r1) {
                acc1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1);
            }
        }
    }

    const float s0 = simd_reduce_sum_xor(acc0);
    const float s1 = has_r1 ? simd_reduce_sum_xor(acc1) : 0.0f;
    threadgroup float sg_s0[4];
    threadgroup float sg_s1[4];
    if (simd_lane == 0u) {
        sg_s0[simd_id] = s0;
        sg_s1[simd_id] = s1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && simd_lane == 0u) {
        const float inv_hc = 1.0f / (float)p.hc_count;
        const float v0 = (sg_s0[0] + sg_s0[1] + sg_s0[2] + sg_s0[3]) * (scales[r0] * inv_hc);
        if (r0 < p.lowrank) low_out[r0] = fast_silu(v0);
        else if (p.use_combine) inject_out[r0 - p.lowrank] = 2.0f * fast_sigmoid(v0);
        if (has_r1) {
            const float v1 = (sg_s1[0] + sg_s1[1] + sg_s1[2] + sg_s1[3]) * (scales[r1] * inv_hc);
            if (r1 < p.lowrank) low_out[r1] = fast_silu(v1);
            else if (p.use_combine) inject_out[r1 - p.lowrank] = 2.0f * fast_sigmoid(v1);
        }
    }
}

// High-occupancy Small-M (M = 2..8) HINT8-PC `hc.down` + activation: 2 rows/TG with 4-SG Split-K!
// Grid: (ceil(down_rows / 2), 1, 1) (= 130 TGs = 520 SGs), TG: (128, 1, 1).
kernel void qwen4_hc_down_act_h8_smallm_f32(
    device const float* normed_rot [[buffer(0)]],
    device const char* w           [[buffer(1)]],
    device const float* scales     [[buffer(2)]],
    device float* low_out          [[buffer(3)]],
    device float* inject_out       [[buffer(4)]],
    constant HcDownMvParams& p     [[buffer(5)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tg_id * 2u;
    if (r0 >= p.down_rows) return;
    const bool has_r1 = (r0 + 1u < p.down_rows);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    const uint M = p.m;
    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    device const uint4* w0_u4 = reinterpret_cast<device const uint4*>(w + (ulong)r0 * (ulong)p.hc_dim);
    device const uint4* w1_u4 = reinterpret_cast<device const uint4*>(w + (ulong)r1 * (ulong)p.hc_dim);

    if (M == 2u) {
        float a0_0 = 0.0f, a0_1 = 0.0f, a1_0 = 0.0f, a1_1 = 0.0f;
        device const float4* x0 = reinterpret_cast<device const float4*>(normed_rot);
        device const float4* x1 = reinterpret_cast<device const float4*>(normed_rot + (ulong)p.hc_dim);
        for (uint g = simd_id * 2u; g < p.num_blocks; g += 8u) {
            const uint bg = g + blk_half;
            if (bg < p.num_blocks) {
                const uint w_idx = (bg << 4) + lane_in_blk;
                const uint4 wv0 = w0_u4[w_idx];
                const uint4 wv1 = has_r1 ? w1_u4[w_idx] : wv0;
                const uint x_off = (bg << 6) + (lane_in_blk << 2);
                {
                    const float4 xv0 = x0[x_off], xv1 = x0[x_off + 1u], xv2 = x0[x_off + 2u], xv3 = x0[x_off + 3u];
                    a0_0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0);
                    if (has_r1) a1_0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1);
                }
                {
                    const float4 xv0 = x1[x_off], xv1 = x1[x_off + 1u], xv2 = x1[x_off + 2u], xv3 = x1[x_off + 3u];
                    a0_1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0);
                    if (has_r1) a1_1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1);
                }
            }
        }
        threadgroup float sg_s[4][4];
        const float r0m0 = simd_reduce_sum_xor(a0_0);
        const float r0m1 = simd_reduce_sum_xor(a0_1);
        const float r1m0 = has_r1 ? simd_reduce_sum_xor(a1_0) : 0.0f;
        const float r1m1 = has_r1 ? simd_reduce_sum_xor(a1_1) : 0.0f;
        if (simd_lane == 0u) {
            sg_s[0][simd_id] = r0m0;
            sg_s[1][simd_id] = r0m1;
            sg_s[2][simd_id] = r1m0;
            sg_s[3][simd_id] = r1m1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u && simd_lane == 0u) {
            const float inv_hc = 1.0f / (float)p.hc_count;
            const float sc0 = scales[r0] * inv_hc;
            const float v0_0 = (sg_s[0][0] + sg_s[0][1] + sg_s[0][2] + sg_s[0][3]) * sc0;
            const float v0_1 = (sg_s[1][0] + sg_s[1][1] + sg_s[1][2] + sg_s[1][3]) * sc0;
            if (r0 < p.lowrank) {
                low_out[r0] = fast_silu(v0_0);
                low_out[(ulong)p.lowrank + (ulong)r0] = fast_silu(v0_1);
            } else if (p.use_combine) {
                const uint ic = r0 - p.lowrank;
                inject_out[ic] = 2.0f * fast_sigmoid(v0_0);
                inject_out[(ulong)p.hc_count + (ulong)ic] = 2.0f * fast_sigmoid(v0_1);
            }
            if (has_r1) {
                const float sc1 = scales[r1] * inv_hc;
                const float v1_0 = (sg_s[2][0] + sg_s[2][1] + sg_s[2][2] + sg_s[2][3]) * sc1;
                const float v1_1 = (sg_s[3][0] + sg_s[3][1] + sg_s[3][2] + sg_s[3][3]) * sc1;
                if (r1 < p.lowrank) {
                    low_out[r1] = fast_silu(v1_0);
                    low_out[(ulong)p.lowrank + (ulong)r1] = fast_silu(v1_1);
                } else if (p.use_combine) {
                    const uint ic = r1 - p.lowrank;
                    inject_out[ic] = 2.0f * fast_sigmoid(v1_0);
                    inject_out[(ulong)p.hc_count + (ulong)ic] = 2.0f * fast_sigmoid(v1_1);
                }
            }
        }
        return;
    }

    if (M <= 4u) {
        float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
        float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
        for (uint g = simd_id * 2u; g < p.num_blocks; g += 8u) {
            const uint bg = g + blk_half;
            if (bg < p.num_blocks) {
                const uint w_idx = (bg << 4) + lane_in_blk;
                const uint4 wv0 = w0_u4[w_idx];
                const uint4 wv1 = has_r1 ? w1_u4[w_idx] : wv0;
                const uint x_off = (bg << 6) + (lane_in_blk << 2);
#define HCD_SM(COND, MI, AV0, AV1) \
                if (COND) { \
                    device const float4* xm = reinterpret_cast<device const float4*>(normed_rot + (ulong)(MI) * (ulong)p.hc_dim); \
                    const float4 xv0 = xm[x_off], xv1 = xm[x_off + 1u], xv2 = xm[x_off + 2u], xv3 = xm[x_off + 3u]; \
                    AV0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0); \
                    if (has_r1) AV1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1); \
                }
                HCD_SM(true, 0u, a0_0, a1_0);
                HCD_SM(M > 1u, 1u, a0_1, a1_1);
                HCD_SM(M > 2u, 2u, a0_2, a1_2);
                HCD_SM(M > 3u, 3u, a0_3, a1_3);
#undef HCD_SM
            }
        }

        threadgroup float sg_s[8][4];
        const float r0m0 = simd_reduce_sum_xor(a0_0);
        const float r0m1 = (M > 1u) ? simd_reduce_sum_xor(a0_1) : 0.0f;
        const float r0m2 = (M > 2u) ? simd_reduce_sum_xor(a0_2) : 0.0f;
        const float r0m3 = (M > 3u) ? simd_reduce_sum_xor(a0_3) : 0.0f;
        const float r1m0 = has_r1 ? simd_reduce_sum_xor(a1_0) : 0.0f;
        const float r1m1 = (has_r1 && M > 1u) ? simd_reduce_sum_xor(a1_1) : 0.0f;
        const float r1m2 = (has_r1 && M > 2u) ? simd_reduce_sum_xor(a1_2) : 0.0f;
        const float r1m3 = (has_r1 && M > 3u) ? simd_reduce_sum_xor(a1_3) : 0.0f;
        if (simd_lane == 0u) {
            sg_s[0][simd_id] = r0m0; sg_s[1][simd_id] = r0m1; sg_s[2][simd_id] = r0m2; sg_s[3][simd_id] = r0m3;
            sg_s[4][simd_id] = r1m0; sg_s[5][simd_id] = r1m1; sg_s[6][simd_id] = r1m2; sg_s[7][simd_id] = r1m3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u && simd_lane == 0u) {
            const float inv_hc = 1.0f / (float)p.hc_count;
            const float sc0 = scales[r0] * inv_hc;
            const float sc1 = has_r1 ? (scales[r1] * inv_hc) : 0.0f;
#define HCD_WR(COND, MI, ROW, BASE, SC) \
            if (COND) { \
                const float V = (sg_s[(BASE) + (MI)][0] + sg_s[(BASE) + (MI)][1] + sg_s[(BASE) + (MI)][2] + sg_s[(BASE) + (MI)][3]) * (SC); \
                if ((ROW) < p.lowrank) low_out[(ulong)(MI) * (ulong)p.lowrank + (ulong)(ROW)] = fast_silu(V); \
                else if (p.use_combine) inject_out[(ulong)(MI) * (ulong)p.hc_count + (ulong)((ROW) - p.lowrank)] = 2.0f * fast_sigmoid(V); \
            }
            HCD_WR(true,   0u, r0, 0u, sc0); HCD_WR(M > 1u, 1u, r0, 0u, sc0); HCD_WR(M > 2u, 2u, r0, 0u, sc0); HCD_WR(M > 3u, 3u, r0, 0u, sc0);
            if (has_r1) {
                HCD_WR(true,   0u, r1, 4u, sc1); HCD_WR(M > 1u, 1u, r1, 4u, sc1); HCD_WR(M > 2u, 2u, r1, 4u, sc1); HCD_WR(M > 3u, 3u, r1, 4u, sc1);
            }
#undef HCD_WR
        }
        return;
    }

    // Single-read batched M = 5..8 path (non-NAX fallback): 1 row at a time -> 8 scalar regs, ZERO stack spills!
    threadgroup float sg_s8[8][4];
    const float inv_hc = 1.0f / (float)p.hc_count;
    for (uint ri = 0u; ri < (has_r1 ? 2u : 1u); ++ri) {
        const uint row = (ri == 0u) ? r0 : r1;
        device const uint4* w_u4 = (ri == 0u) ? w0_u4 : w1_u4;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (uint g = simd_id * 2u; g < p.num_blocks; g += 8u) {
            const uint bg = g + blk_half;
            if (bg < p.num_blocks) {
                const uint w_idx = (bg << 4) + lane_in_blk;
                const uint4 wv = w_u4[w_idx];
                const uint x_off = (bg << 6) + (lane_in_blk << 2);
#define HCD_SM8(COND, MI, AV) \
                if (COND) { \
                    device const float4* xm = reinterpret_cast<device const float4*>(normed_rot + (ulong)(MI) * (ulong)p.hc_dim); \
                    AV += dot_f32x16_u4(xm[x_off], xm[x_off + 1u], xm[x_off + 2u], xm[x_off + 3u], wv); \
                }
                HCD_SM8(true,   0u, a0); HCD_SM8(M > 1u, 1u, a1); HCD_SM8(M > 2u, 2u, a2); HCD_SM8(M > 3u, 3u, a3);
                HCD_SM8(M > 4u, 4u, a4); HCD_SM8(M > 5u, 5u, a5); HCD_SM8(M > 6u, 6u, a6); HCD_SM8(M > 7u, 7u, a7);
#undef HCD_SM8
            }
        }
        const float v0 = simd_reduce_sum_xor(a0);
        const float v1 = (M > 1u) ? simd_reduce_sum_xor(a1) : 0.0f;
        const float v2 = (M > 2u) ? simd_reduce_sum_xor(a2) : 0.0f;
        const float v3 = (M > 3u) ? simd_reduce_sum_xor(a3) : 0.0f;
        const float v4 = (M > 4u) ? simd_reduce_sum_xor(a4) : 0.0f;
        const float v5 = (M > 5u) ? simd_reduce_sum_xor(a5) : 0.0f;
        const float v6 = (M > 6u) ? simd_reduce_sum_xor(a6) : 0.0f;
        const float v7 = (M > 7u) ? simd_reduce_sum_xor(a7) : 0.0f;
        if (simd_lane == 0u) {
            sg_s8[0][simd_id] = v0; sg_s8[1][simd_id] = v1; sg_s8[2][simd_id] = v2; sg_s8[3][simd_id] = v3;
            sg_s8[4][simd_id] = v4; sg_s8[5][simd_id] = v5; sg_s8[6][simd_id] = v6; sg_s8[7][simd_id] = v7;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u && simd_lane < M) {
            const float val = (sg_s8[simd_lane][0] + sg_s8[simd_lane][1] + sg_s8[simd_lane][2] + sg_s8[simd_lane][3]) * (scales[row] * inv_hc);
            if (row < p.lowrank) low_out[(ulong)simd_lane * (ulong)p.lowrank + (ulong)row] = fast_silu(val);
            else if (p.use_combine) inject_out[(ulong)simd_lane * (ulong)p.hc_count + (ulong)(row - p.lowrank)] = 2.0f * fast_sigmoid(val);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct HcUpMixMvParams {
    uint d;
    uint lowrank;    // 256 (multiple of 256)
    uint num_blocks; // lowrank / 256
    uint hc_count;
    uint m;
    uint seed;
    uint _pad0;
    uint _pad1;
};

static inline float simd_reduce_sum_xor16(float v) {
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

// Fused M = 1 HINT8 `hc.up` (inline TG FWHT-256 + 4 cols/SG uint4 16B/lane loads!) + `sigmoid * normed` + reduce!
// Grid: (ceil(D / 16), 1, 1) (= 128 TGs: 4x less redundant FWHT/barrier overhead + 4x low_rot reuse!), TG: (128, 1, 1).
kernel void qwen4_hc_up_mix_h8_mv_f32(
    device const float* hc_low     [[buffer(0)]], // [lowrank] (unrotated when lowrank==256!)
    device const char* w_up        [[buffer(1)]], // [hc_count * D, lowrank]
    device const float* s_up       [[buffer(2)]], // [num_blocks, hc_count * D]
    device const float* normed     [[buffer(3)]], // [hc_count, D]
    device float* mixed_out        [[buffer(4)]], // [D]
    constant HcUpMixMvParams& p    [[buffer(5)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint col_base = (tg_id * 4u + simd_id) * 4u;

    threadgroup float low_rot[256];
    if (p.lowrank == 256u) {
        if (simd_id == 0u) {
            const uint base = simd_lane * 8u;
            const float4 a4 = *reinterpret_cast<device const float4*>(hc_low + base);
            const float4 b4 = *reinterpret_cast<device const float4*>(hc_low + base + 4u);
            float v[8] = {
                a4.x * hadamard_sign_f32(base + 0u, p.seed),
                a4.y * hadamard_sign_f32(base + 1u, p.seed),
                a4.z * hadamard_sign_f32(base + 2u, p.seed),
                a4.w * hadamard_sign_f32(base + 3u, p.seed),
                b4.x * hadamard_sign_f32(base + 4u, p.seed),
                b4.y * hadamard_sign_f32(base + 5u, p.seed),
                b4.z * hadamard_sign_f32(base + 6u, p.seed),
                b4.w * hadamard_sign_f32(base + 7u, p.seed),
            };
            fwht256_in_register(v, simd_lane);
            *reinterpret_cast<threadgroup float4*>(&low_rot[base]) = float4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<threadgroup float4*>(&low_rot[base + 4u]) = float4(v[4], v[5], v[6], v[7]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (col_base >= p.d) return;

    if (p.lowrank == 256u && p.hc_count == 4u && (col_base + 3u < p.d)) {
        // Stream-outer contiguous 1 KB bursts per stream c (col..col+3 sequential in w_up, s_up, normed!)
        const uint lane_in_blk = simd_lane & 15u;
        const uint blk_half = simd_lane >> 4;
        const uint x_off = lane_in_blk << 4;
        const float4 xv0 = *reinterpret_cast<threadgroup const float4*>(&low_rot[x_off + 0u]);
        const float4 xv1 = *reinterpret_cast<threadgroup const float4*>(&low_rot[x_off + 4u]);
        const float4 xv2 = *reinterpret_cast<threadgroup const float4*>(&low_rot[x_off + 8u]);
        const float4 xv3 = *reinterpret_cast<threadgroup const float4*>(&low_rot[x_off + 12u]);

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint c_pair = 0u; c_pair < 4u; c_pair += 2u) {
            const uint r_base = (c_pair + blk_half) * p.d + col_base;
            device const uint4* wb = reinterpret_cast<device const uint4*>(w_up + (ulong)r_base * 256ul);
            const uint4 w0 = wb[0u * 16u + lane_in_blk];
            const uint4 w1 = wb[1u * 16u + lane_in_blk];
            const uint4 w2 = wb[2u * 16u + lane_in_blk];
            const uint4 w3 = wb[3u * 16u + lane_in_blk];
            const float4 sc = *reinterpret_cast<device const float4*>(s_up + r_base);
            const float4 nv = *reinterpret_cast<device const float4*>(normed + r_base);

            acc0 += fast_sigmoid(simd_reduce_sum_xor16(dot_f32x16_u4(xv0, xv1, xv2, xv3, w0) * sc.x)) * nv.x;
            acc1 += fast_sigmoid(simd_reduce_sum_xor16(dot_f32x16_u4(xv0, xv1, xv2, xv3, w1) * sc.y)) * nv.y;
            acc2 += fast_sigmoid(simd_reduce_sum_xor16(dot_f32x16_u4(xv0, xv1, xv2, xv3, w2) * sc.z)) * nv.z;
            acc3 += fast_sigmoid(simd_reduce_sum_xor16(dot_f32x16_u4(xv0, xv1, xv2, xv3, w3) * sc.w)) * nv.w;
        }
        const float m0 = (acc0 + simd_shuffle_xor(acc0, 16u)) * 0.25f;
        const float m1 = (acc1 + simd_shuffle_xor(acc1, 16u)) * 0.25f;
        const float m2 = (acc2 + simd_shuffle_xor(acc2, 16u)) * 0.25f;
        const float m3 = (acc3 + simd_shuffle_xor(acc3, 16u)) * 0.25f;
        if (simd_lane == 0u) {
            *reinterpret_cast<device float4*>(mixed_out + col_base) = float4(m0, m1, m2, m3);
        }
        return;
    }

    const float inv_hc = 1.0f / (float)p.hc_count;
    for (uint ci = 0u; ci < 4u; ++ci) {
        const uint col = col_base + ci;
        if (col >= p.d) break;
        float mixed_acc = 0.0f;
        if (p.lowrank == 256u) {
            const uint off8 = simd_lane * 8u;
            const float4 x0 = *reinterpret_cast<threadgroup const float4*>(&low_rot[off8]);
            const float4 x1 = *reinterpret_cast<threadgroup const float4*>(&low_rot[off8 + 4u]);
            for (uint c = 0u; c < p.hc_count; ++c) {
                const uint up_row = c * p.d + col;
                device const char* wp = w_up + (ulong)up_row * 256ul + (ulong)off8;
                const float4 w0 = float4(*reinterpret_cast<device const char4*>(wp));
                const float4 w1 = float4(*reinterpret_cast<device const char4*>(wp + 4u));
                const float up_val = simd_reduce_sum_xor((dot(x0, w0) + dot(x1, w1)) * s_up[up_row]);
                if (simd_lane == 0u) mixed_acc += fast_sigmoid(up_val) * normed[up_row];
            }
        } else {
            const uint lane_in_blk = simd_lane & 15u;
            const uint blk_half = simd_lane >> 4;
            device const float4* x4 = reinterpret_cast<device const float4*>(hc_low);
            for (uint c = 0u; c < p.hc_count; ++c) {
                const uint up_row = c * p.d + col;
                device const uint4* w_u4 = reinterpret_cast<device const uint4*>(w_up + (ulong)up_row * (ulong)p.lowrank);
                const float sc = s_up[up_row];
                float acc = 0.0f;
                for (uint g = 0u; g < p.num_blocks; g += 2u) {
                    const uint bg = g + blk_half;
                    if (bg < p.num_blocks) {
                        const uint x_off = (bg << 6) + (lane_in_blk << 2);
                        acc += dot_f32x16_u4(x4[x_off], x4[x_off + 1u], x4[x_off + 2u], x4[x_off + 3u],
                                             w_u4[(bg << 4) + lane_in_blk]);
                    }
                }
                const float up_val = simd_reduce_sum_xor(acc) * sc;
                if (simd_lane == 0u) mixed_acc += fast_sigmoid(up_val) * normed[up_row];
            }
        }
        if (simd_lane == 0u) mixed_out[col] = mixed_acc * inv_hc;
    }
}

// Fused Small-M (M = 2..8) HINT8 `hc.up` (inline TG FWHT-256 + 4 cols/SG uint4 16B/lane + tight M=2 path)!
// Grid: (ceil(D / 16), 1, 1) (= 128 TGs), TG: (128, 1, 1).
kernel void qwen4_hc_up_mix_h8_smallm_f32(
    device const float* hc_low     [[buffer(0)]], // [M, lowrank]
    device const char* w_up        [[buffer(1)]], // [hc_count * D, lowrank]
    device const float* s_up       [[buffer(2)]], // [num_blocks, hc_count * D]
    device const float* normed     [[buffer(3)]], // [M, hc_count, D]
    device float* mixed_out        [[buffer(4)]], // [M, D]
    constant HcUpMixMvParams& p    [[buffer(5)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.m;
    const uint col_base = (tg_id * 4u + simd_id) * 4u;
    const uint hc_dim = p.hc_count * p.d;

    threadgroup float low_rot[8][256];
    if (p.lowrank == 256u) {
        for (uint mi = simd_id; mi < M; mi += 4u) {
            const uint base = simd_lane * 8u;
            device const float* src = hc_low + (ulong)mi * 256ul + (ulong)base;
            const float4 a4 = *reinterpret_cast<device const float4*>(src);
            const float4 b4 = *reinterpret_cast<device const float4*>(src + 4u);
            float v[8] = {
                a4.x * hadamard_sign_f32(base + 0u, p.seed),
                a4.y * hadamard_sign_f32(base + 1u, p.seed),
                a4.z * hadamard_sign_f32(base + 2u, p.seed),
                a4.w * hadamard_sign_f32(base + 3u, p.seed),
                b4.x * hadamard_sign_f32(base + 4u, p.seed),
                b4.y * hadamard_sign_f32(base + 5u, p.seed),
                b4.z * hadamard_sign_f32(base + 6u, p.seed),
                b4.w * hadamard_sign_f32(base + 7u, p.seed),
            };
            fwht256_in_register(v, simd_lane);
            *reinterpret_cast<threadgroup float4*>(&low_rot[mi][base]) = float4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<threadgroup float4*>(&low_rot[mi][base + 4u]) = float4(v[4], v[5], v[6], v[7]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (col_base >= p.d) return;

    if (p.lowrank == 256u && p.hc_count == 4u && M == 2u && (col_base + 3u < p.d)) {
        // Stream-outer contiguous 1 KB bursts per stream c for M = 2!
        const uint lane_in_blk = simd_lane & 15u;
        const uint blk_half = simd_lane >> 4;
        const uint x_off = lane_in_blk << 4;
        const float4 x0_0 = *reinterpret_cast<threadgroup const float4*>(&low_rot[0][x_off + 0u]);
        const float4 x0_1 = *reinterpret_cast<threadgroup const float4*>(&low_rot[0][x_off + 4u]);
        const float4 x0_2 = *reinterpret_cast<threadgroup const float4*>(&low_rot[0][x_off + 8u]);
        const float4 x0_3 = *reinterpret_cast<threadgroup const float4*>(&low_rot[0][x_off + 12u]);
        const float4 x1_0 = *reinterpret_cast<threadgroup const float4*>(&low_rot[1][x_off + 0u]);
        const float4 x1_1 = *reinterpret_cast<threadgroup const float4*>(&low_rot[1][x_off + 4u]);
        const float4 x1_2 = *reinterpret_cast<threadgroup const float4*>(&low_rot[1][x_off + 8u]);
        const float4 x1_3 = *reinterpret_cast<threadgroup const float4*>(&low_rot[1][x_off + 12u]);

        float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
        float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint c_pair = 0u; c_pair < 4u; c_pair += 2u) {
            const uint r_base = (c_pair + blk_half) * p.d + col_base;
            device const uint4* wb = reinterpret_cast<device const uint4*>(w_up + (ulong)r_base * 256ul);
            const uint4 w0 = wb[0u * 16u + lane_in_blk];
            const uint4 w1 = wb[1u * 16u + lane_in_blk];
            const uint4 w2 = wb[2u * 16u + lane_in_blk];
            const uint4 w3 = wb[3u * 16u + lane_in_blk];
            const float4 sc = *reinterpret_cast<device const float4*>(s_up + r_base);
            const float4 n0 = *reinterpret_cast<device const float4*>(normed + r_base);
            const float4 n1 = *reinterpret_cast<device const float4*>(normed + (ulong)hc_dim + (ulong)r_base);

            a0_0 += fast_sigmoid(simd_reduce_sum_xor16(dot_f32x16_u4(x0_0, x0_1, x0_2, x0_3, w0) * sc.x)) * n0.x;
            a1_0 += fast_sigmoid(simd_reduce_sum_xor16(dot_f32x16_u4(x1_0, x1_1, x1_2, x1_3, w0) * sc.x)) * n1.x;
            a0_1 += fast_sigmoid(simd_reduce_sum_xor16(dot_f32x16_u4(x0_0, x0_1, x0_2, x0_3, w1) * sc.y)) * n0.y;
            a1_1 += fast_sigmoid(simd_reduce_sum_xor16(dot_f32x16_u4(x1_0, x1_1, x1_2, x1_3, w1) * sc.y)) * n1.y;
            a0_2 += fast_sigmoid(simd_reduce_sum_xor16(dot_f32x16_u4(x0_0, x0_1, x0_2, x0_3, w2) * sc.z)) * n0.z;
            a1_2 += fast_sigmoid(simd_reduce_sum_xor16(dot_f32x16_u4(x1_0, x1_1, x1_2, x1_3, w2) * sc.z)) * n1.z;
            a0_3 += fast_sigmoid(simd_reduce_sum_xor16(dot_f32x16_u4(x0_0, x0_1, x0_2, x0_3, w3) * sc.w)) * n0.w;
            a1_3 += fast_sigmoid(simd_reduce_sum_xor16(dot_f32x16_u4(x1_0, x1_1, x1_2, x1_3, w3) * sc.w)) * n1.w;
        }
        const float m0_0 = (a0_0 + simd_shuffle_xor(a0_0, 16u)) * 0.25f;
        const float m0_1 = (a0_1 + simd_shuffle_xor(a0_1, 16u)) * 0.25f;
        const float m0_2 = (a0_2 + simd_shuffle_xor(a0_2, 16u)) * 0.25f;
        const float m0_3 = (a0_3 + simd_shuffle_xor(a0_3, 16u)) * 0.25f;
        const float m1_0 = (a1_0 + simd_shuffle_xor(a1_0, 16u)) * 0.25f;
        const float m1_1 = (a1_1 + simd_shuffle_xor(a1_1, 16u)) * 0.25f;
        const float m1_2 = (a1_2 + simd_shuffle_xor(a1_2, 16u)) * 0.25f;
        const float m1_3 = (a1_3 + simd_shuffle_xor(a1_3, 16u)) * 0.25f;
        if (simd_lane == 0u) {
            *reinterpret_cast<device float4*>(mixed_out + col_base) = float4(m0_0, m0_1, m0_2, m0_3);
            *reinterpret_cast<device float4*>(mixed_out + (ulong)p.d + (ulong)col_base) = float4(m1_0, m1_1, m1_2, m1_3);
        }
        return;
    }

    // Vectorized uint4 stream-outer 4-cols/SG path for M = 3..4 (ZERO scalar char4 loads, ZERO spills!)
    if (p.lowrank == 256u && p.hc_count == 4u && M <= 4u && (col_base + 3u < p.d)) {
        const uint lane_in_blk = simd_lane & 15u;
        const uint blk_half = simd_lane >> 4;
        const uint x_off = lane_in_blk << 4;

        float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
        float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
        float a2_0 = 0.0f, a2_1 = 0.0f, a2_2 = 0.0f, a2_3 = 0.0f;
        float a3_0 = 0.0f, a3_1 = 0.0f, a3_2 = 0.0f, a3_3 = 0.0f;

        #pragma clang loop unroll(full)
        for (uint c_pair = 0u; c_pair < 4u; c_pair += 2u) {
            const uint r_base = (c_pair + blk_half) * p.d + col_base;
            device const uint4* wb = reinterpret_cast<device const uint4*>(w_up + (ulong)r_base * 256ul);
            const uint4 w0 = wb[0u * 16u + lane_in_blk];
            const uint4 w1 = wb[1u * 16u + lane_in_blk];
            const uint4 w2 = wb[2u * 16u + lane_in_blk];
            const uint4 w3 = wb[3u * 16u + lane_in_blk];
            const float4 sc = *reinterpret_cast<device const float4*>(s_up + r_base);

#define HCUP_SM4(COND, MI, A0, A1, A2, A3) \
            if (COND) { \
                const float4 xm0 = *reinterpret_cast<threadgroup const float4*>(&low_rot[(MI)][x_off + 0u]); \
                const float4 xm1 = *reinterpret_cast<threadgroup const float4*>(&low_rot[(MI)][x_off + 4u]); \
                const float4 xm2 = *reinterpret_cast<threadgroup const float4*>(&low_rot[(MI)][x_off + 8u]); \
                const float4 xm3 = *reinterpret_cast<threadgroup const float4*>(&low_rot[(MI)][x_off + 12u]); \
                const float4 nm = *reinterpret_cast<device const float4*>(normed + (ulong)(MI) * (ulong)hc_dim + (ulong)r_base); \
                A0 += fast_sigmoid(simd_reduce_sum_xor16(dot_f32x16_u4(xm0, xm1, xm2, xm3, w0) * sc.x)) * nm.x; \
                A1 += fast_sigmoid(simd_reduce_sum_xor16(dot_f32x16_u4(xm0, xm1, xm2, xm3, w1) * sc.y)) * nm.y; \
                A2 += fast_sigmoid(simd_reduce_sum_xor16(dot_f32x16_u4(xm0, xm1, xm2, xm3, w2) * sc.z)) * nm.z; \
                A3 += fast_sigmoid(simd_reduce_sum_xor16(dot_f32x16_u4(xm0, xm1, xm2, xm3, w3) * sc.w)) * nm.w; \
            }
            HCUP_SM4(true,   0u, a0_0, a0_1, a0_2, a0_3);
            HCUP_SM4(M > 1u, 1u, a1_0, a1_1, a1_2, a1_3);
            HCUP_SM4(M > 2u, 2u, a2_0, a2_1, a2_2, a2_3);
            HCUP_SM4(M > 3u, 3u, a3_0, a3_1, a3_2, a3_3);
#undef HCUP_SM4
        }

#define HCUP_SM4_WR(COND, MI, A0, A1, A2, A3) \
        if (COND) { \
            const float m0 = (A0 + simd_shuffle_xor(A0, 16u)) * 0.25f; \
            const float m1 = (A1 + simd_shuffle_xor(A1, 16u)) * 0.25f; \
            const float m2 = (A2 + simd_shuffle_xor(A2, 16u)) * 0.25f; \
            const float m3 = (A3 + simd_shuffle_xor(A3, 16u)) * 0.25f; \
            if (simd_lane == 0u) { \
                *reinterpret_cast<device float4*>(mixed_out + (ulong)(MI) * (ulong)p.d + (ulong)col_base) = float4(m0, m1, m2, m3); \
            } \
        }
        HCUP_SM4_WR(true,   0u, a0_0, a0_1, a0_2, a0_3);
        HCUP_SM4_WR(M > 1u, 1u, a1_0, a1_1, a1_2, a1_3);
        HCUP_SM4_WR(M > 2u, 2u, a2_0, a2_1, a2_2, a2_3);
        HCUP_SM4_WR(M > 3u, 3u, a3_0, a3_1, a3_2, a3_3);
#undef HCUP_SM4_WR
        return;
    }

    // Spill-free uint4 vectorized general Small-M path (handles M = 5..8 fallback and any hc_count / tail cols)
    const float inv_hc = 1.0f / (float)p.hc_count;
    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    const uint x_off = lane_in_blk << 4;

    for (uint ci = 0u; ci < 4u; ++ci) {
        const uint col = col_base + ci;
        if (col >= p.d) break;
        float ma0 = 0.0f, ma1 = 0.0f, ma2 = 0.0f, ma3 = 0.0f;
        float ma4 = 0.0f, ma5 = 0.0f, ma6 = 0.0f, ma7 = 0.0f;
        if (p.lowrank == 256u) {
            for (uint c_pair = 0u; c_pair < p.hc_count; c_pair += 2u) {
                const uint c = c_pair + blk_half;
                const bool valid_c = (c < p.hc_count);
                const uint up_row = valid_c ? (c * p.d + col) : col;
                device const uint4* wb = reinterpret_cast<device const uint4*>(w_up + (ulong)up_row * 256ul);
                const uint4 wv = valid_c ? wb[lane_in_blk] : uint4(0u);
                const float sc = valid_c ? s_up[up_row] : 0.0f;
#define HCUP_SM8(COND, MI, MA) \
                if (COND) { \
                    const float4 xm0 = *reinterpret_cast<threadgroup const float4*>(&low_rot[(MI)][x_off + 0u]); \
                    const float4 xm1 = *reinterpret_cast<threadgroup const float4*>(&low_rot[(MI)][x_off + 4u]); \
                    const float4 xm2 = *reinterpret_cast<threadgroup const float4*>(&low_rot[(MI)][x_off + 8u]); \
                    const float4 xm3 = *reinterpret_cast<threadgroup const float4*>(&low_rot[(MI)][x_off + 12u]); \
                    const float um = simd_reduce_sum_xor16(dot_f32x16_u4(xm0, xm1, xm2, xm3, wv) * sc); \
                    if (valid_c) MA += fast_sigmoid(um) * normed[(ulong)(MI) * (ulong)hc_dim + (ulong)up_row]; \
                }
                HCUP_SM8(true,   0u, ma0); HCUP_SM8(M > 1u, 1u, ma1); HCUP_SM8(M > 2u, 2u, ma2); HCUP_SM8(M > 3u, 3u, ma3);
                HCUP_SM8(M > 4u, 4u, ma4); HCUP_SM8(M > 5u, 5u, ma5); HCUP_SM8(M > 6u, 6u, ma6); HCUP_SM8(M > 7u, 7u, ma7);
#undef HCUP_SM8
            }
        }
#define HCUP_SM8_WR(COND, MI, MA) \
        if (COND) { \
            const float mv = (MA + simd_shuffle_xor(MA, 16u)) * inv_hc; \
            if (simd_lane == 0u) mixed_out[(ulong)(MI) * (ulong)p.d + (ulong)col] = mv; \
        }
        HCUP_SM8_WR(true,   0u, ma0); HCUP_SM8_WR(M > 1u, 1u, ma1); HCUP_SM8_WR(M > 2u, 2u, ma2); HCUP_SM8_WR(M > 3u, 3u, ma3);
        HCUP_SM8_WR(M > 4u, 4u, ma4); HCUP_SM8_WR(M > 5u, 5u, ma5); HCUP_SM8_WR(M > 6u, 6u, ma6); HCUP_SM8_WR(M > 7u, 7u, ma7);
#undef HCUP_SM8_WR
    }
}

struct HcDownActParams {
    uint seq_len;
    uint lowrank;
    uint hc_count;
    uint use_combine;
    uint down_stride; // padded row stride of `down_in` (>= lowrank + (use_combine ? hc_count : 0))
    uint _pad;
};

kernel void qwen4_hc_down_act(
    device const float* down_in [[buffer(0)]],
    device float* low_out       [[buffer(1)]],
    device float* inject_out    [[buffer(2)]],
    constant HcDownActParams& p [[buffer(3)]],
    uint2 gid                   [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint m = gid.y;
    const uint down_dim = p.lowrank + (p.use_combine ? p.hc_count : 0u);
    if (col >= down_dim || m >= p.seq_len) return;

    const float inv_hc = 1.0f / (float)p.hc_count;
    const float v = down_in[(ulong)m * (ulong)p.down_stride + (ulong)col] * inv_hc;
    if (col < p.lowrank) {
        low_out[(ulong)m * (ulong)p.lowrank + (ulong)col] = fast_silu(v);
    } else if (p.use_combine) {
        inject_out[(ulong)m * (ulong)p.hc_count + (ulong)(col - p.lowrank)] = 2.0f * fast_sigmoid(v);
    }
}

// Prefill & Small-M Fused `hc_down_act` + Signed FWHT-256 + Symmetric INT8 Quantize for `lowrank == 256`!
// Eliminates `hc_low` R+W + 82 `fwht_quantize_i8_b256` dispatches + 82 global barriers!
// Grid: (seq_len, 1, 1), TG: (32, 1, 1) (1 SG per token).
kernel void qwen4_hc_down_act_fwht_i8_b256(
    device const float* down_in [[buffer(0)]],
    device char* out_i8         [[buffer(1)]],
    device float* out_scales    [[buffer(2)]],
    device float* inject_out    [[buffer(3)]],
    constant HcDownActParams& p [[buffer(4)]],
    uint m                      [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]])
{
    if (m >= p.seq_len) return;
    const float inv_hc = 1.0f / (float)p.hc_count;
    const ulong row_base = (ulong)m * (ulong)p.down_stride;
    const uint base = simd_lane * 8u;
    const uint seed = p._pad; // pass HINT8_SEED in `_pad`

    const float4 a4 = *reinterpret_cast<device const float4*>(down_in + row_base + base) * inv_hc;
    const float4 b4 = *reinterpret_cast<device const float4*>(down_in + row_base + base + 4u) * inv_hc;

    float v[8] = {
        fast_silu(a4.x) * hadamard_sign_f32(base + 0u, seed),
        fast_silu(a4.y) * hadamard_sign_f32(base + 1u, seed),
        fast_silu(a4.z) * hadamard_sign_f32(base + 2u, seed),
        fast_silu(a4.w) * hadamard_sign_f32(base + 3u, seed),
        fast_silu(b4.x) * hadamard_sign_f32(base + 4u, seed),
        fast_silu(b4.y) * hadamard_sign_f32(base + 5u, seed),
        fast_silu(b4.z) * hadamard_sign_f32(base + 6u, seed),
        fast_silu(b4.w) * hadamard_sign_f32(base + 7u, seed),
    };
    fwht256_in_register(v, simd_lane);

    float amax = max(max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3]))),
                     max(max(fabs(v[4]), fabs(v[5])), max(fabs(v[6]), fabs(v[7]))));
    amax = simd_max(amax);
    const float scale = amax / 127.0f;
    const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    const ulong dst_off = (ulong)m * 256ul + (ulong)base;
    *reinterpret_cast<device char4*>(out_i8 + dst_off) = char4(
        (char)clamp(rint(v[0] * inv_scale), -127.0f, 127.0f),
        (char)clamp(rint(v[1] * inv_scale), -127.0f, 127.0f),
        (char)clamp(rint(v[2] * inv_scale), -127.0f, 127.0f),
        (char)clamp(rint(v[3] * inv_scale), -127.0f, 127.0f));
    *reinterpret_cast<device char4*>(out_i8 + dst_off + 4u) = char4(
        (char)clamp(rint(v[4] * inv_scale), -127.0f, 127.0f),
        (char)clamp(rint(v[5] * inv_scale), -127.0f, 127.0f),
        (char)clamp(rint(v[6] * inv_scale), -127.0f, 127.0f),
        (char)clamp(rint(v[7] * inv_scale), -127.0f, 127.0f));
    if (simd_lane == 0u) out_scales[m] = scale;

    if (p.use_combine != 0u && simd_lane < p.hc_count) {
        const float iv = down_in[row_base + 256ul + (ulong)simd_lane] * inv_hc;
        inject_out[(ulong)m * (ulong)p.hc_count + (ulong)simd_lane] = 2.0f * fast_sigmoid(iv);
    }
}

struct HcMixParams {
    uint seq_len;
    uint d;
    uint hc_count;
    uint _pad;
};

#if QWEN4_HAS_MPP_NAX
// Prefill Fused `hc.up` W8A8 NAX (K=256 = 1 block!) + `sigmoid(up) * hc_normed` + reduce -> `mixed`!
// Eliminates `hc_up` 67 MB/block R+W (-11 GB/2048-chunk!) + 82 dispatches + 82 global barriers!
// Requires: M >= 64, (M % 32) == 0 (or handles boundary with padded x_i8), (D % 64) == 0, lowrank == 256.
// Canonical Apple10 NAX cooperative_tensor layout helpers for Qwen4 HC & MoE kernels.
template <int MR, int NC, typename CoopT>
static inline bool q4_nax_is_canonical_ct(thread const CoopT& cT, uint simd_lane) {
    constexpr uint16_t EXPECTED_CAP = static_cast<uint16_t>(MR * NC * 8);
    if (cT.get_capacity() != EXPECTED_CAP) return false;
    const uint r0 = ((simd_lane >> 1) & 3u) | ((simd_lane >> 2) & 4u);
    const uint c0 = ((simd_lane & 1u) << 2) | (simd_lane & 8u);
    bool ok = true;
    #pragma clang loop unroll(full)
    for (uint16_t mr = 0; mr < MR; ++mr) {
        #pragma clang loop unroll(full)
        for (uint16_t nc = 0; nc < NC; ++nc) {
            #pragma clang loop unroll(full)
            for (uint16_t rh = 0; rh < 2; ++rh) {
                const uint er = r0 + (uint)mr * 16u + (uint)rh * 8u;
                const uint ec_base = c0 + (uint)nc * 16u;
                const uint16_t base = ((mr * NC + nc) * 2u + rh) * 4u;
                #pragma clang loop unroll(full)
                for (uint16_t q = 0; q < 4; ++q) {
                    const uint16_t idx_i = base + q;
                    auto idx = cT.get_multidimensional_index(idx_i);
                    ok = ok && cT.is_valid_element(idx_i) &&
                         ((uint)idx[1] == er) && ((uint)idx[0] == ec_base + q);
                }
            }
        }
    }
    return simd_all(ok);
}

// Grid: (ceil(D / 128), ceil(M / 64), 1), TG: (128, 1, 1) (4 independent 32x64 per-SG NAX tiles).
kernel void qwen4_hc_up_mix_w8a8_nax(
    device const int8_t* x_i8    [[buffer(0)]], // [M_padded, 256]
    device const float* x_scales [[buffer(1)]], // [M]
    device const int8_t* w_up    [[buffer(2)]], // [hc_count * D, 256]
    device const float* s_up     [[buffer(3)]], // [hc_count * D]
    device const float* normed   [[buffer(4)]], // [M, hc_count * D]
    device float* mixed          [[buffer(5)]], // [M, D]
    constant HcMixParams& p      [[buffer(6)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    constexpr int SG_M = 32;
    constexpr int SG_N = 64;
    constexpr int BLOCK_K = 256;
    constexpr uint16_t MAX_COOP_CAP = 64u;

    const int block_m = (int)(tg_id.y * 64u + (simd_id >> 1) * 32u);
    const int block_d = (int)(tg_id.x * 128u + (simd_id & 1u) * 64u);
    const int M = (int)p.seq_len;
    const int D = (int)p.d;
    if (block_m >= M || block_d >= D) return;

    const int hc_dim = (int)(p.hc_count * p.d);
    const int M_pad = ((M + 31) / 32) * 32;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, BLOCK_K, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(BLOCK_K, M_pad));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_up), dextents<int32_t, 2>(BLOCK_K, hc_dim));

    auto sA = tA.template slice<BLOCK_K, SG_M>(0, block_m);
    auto sB0 = tB.template slice<BLOCK_K, SG_N>(0, block_d);
    auto cT = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB0), int32_t>();
    const uint16_t cap = min(cT.get_capacity(), MAX_COOP_CAP);

    float acc[MAX_COOP_CAP];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < MAX_COOP_CAP; ++i) acc[i] = 0.0f;

    const uint lane_m = (uint)block_m + simd_lane;
    const float xs_lane = (lane_m < p.seq_len) ? x_scales[lane_m] : 0.0f;

    if (q4_nax_is_canonical_ct<2, 4>(cT, simd_lane)) {
        const ushort r0 = (ushort)(((simd_lane >> 1) & 3u) | ((simd_lane >> 2) & 4u));
        const ushort c0 = (ushort)(((simd_lane & 1u) << 2) | (simd_lane & 8u));
        const float xs0 = simd_shuffle(xs_lane, r0);
        const float xs1 = simd_shuffle(xs_lane, r0 + 8u);
        const float xs2 = simd_shuffle(xs_lane, r0 + 16u);
        const float xs3 = simd_shuffle(xs_lane, r0 + 24u);
        const uint gm0 = (uint)block_m + (uint)r0;
        const uint gm1 = gm0 + 8u;
        const uint gm2 = gm0 + 16u;
        const uint gm3 = gm0 + 24u;
        const bool ok0 = gm0 < p.seq_len;
        const bool ok1 = gm1 < p.seq_len;
        const bool ok2 = gm2 < p.seq_len;
        const bool ok3 = gm3 < p.seq_len;

        for (uint c = 0u; c < p.hc_count; ++c) {
            const uint row_off = c * p.d + (uint)block_d;
            const float ws_lo = s_up[row_off + simd_lane];
            const float ws_hi = s_up[row_off + simd_lane + 32u];

            auto sB = tB.template slice<BLOCK_K, SG_N>(0, (int)row_off);
            op.run(sA, sB, cT);

            const ulong base_c = (ulong)(row_off + (uint)c0);
            #pragma clang loop unroll(full)
            for (uint16_t nc = 0u; nc < 4u; ++nc) {
                const float ws_src = (nc < 2u) ? ws_lo : ws_hi;
                const ushort col_base = c0 + (ushort)((nc & 1u) * 16u);
                const uint16_t b0 = nc * 8u;
                const uint16_t b1 = 32u + nc * 8u;
                const ulong nc_off = base_c + (ulong)(nc * 16u);
                const float4 wv = float4(
                    simd_shuffle(ws_src, col_base + 0u), simd_shuffle(ws_src, col_base + 1u),
                    simd_shuffle(ws_src, col_base + 2u), simd_shuffle(ws_src, col_base + 3u));
                if (ok0) {
                    const float4 nv = *reinterpret_cast<device const float4*>(normed + (ulong)gm0 * (ulong)hc_dim + nc_off);
                    acc[b0 + 0u] = fma(fast_sigmoid(float(cT[b0 + 0u]) * (xs0 * wv.x)), nv.x, acc[b0 + 0u]);
                    acc[b0 + 1u] = fma(fast_sigmoid(float(cT[b0 + 1u]) * (xs0 * wv.y)), nv.y, acc[b0 + 1u]);
                    acc[b0 + 2u] = fma(fast_sigmoid(float(cT[b0 + 2u]) * (xs0 * wv.z)), nv.z, acc[b0 + 2u]);
                    acc[b0 + 3u] = fma(fast_sigmoid(float(cT[b0 + 3u]) * (xs0 * wv.w)), nv.w, acc[b0 + 3u]);
                }
                if (ok1) {
                    const float4 nv = *reinterpret_cast<device const float4*>(normed + (ulong)gm1 * (ulong)hc_dim + nc_off);
                    acc[b0 + 4u] = fma(fast_sigmoid(float(cT[b0 + 4u]) * (xs1 * wv.x)), nv.x, acc[b0 + 4u]);
                    acc[b0 + 5u] = fma(fast_sigmoid(float(cT[b0 + 5u]) * (xs1 * wv.y)), nv.y, acc[b0 + 5u]);
                    acc[b0 + 6u] = fma(fast_sigmoid(float(cT[b0 + 6u]) * (xs1 * wv.z)), nv.z, acc[b0 + 6u]);
                    acc[b0 + 7u] = fma(fast_sigmoid(float(cT[b0 + 7u]) * (xs1 * wv.w)), nv.w, acc[b0 + 7u]);
                }
                if (ok2) {
                    const float4 nv = *reinterpret_cast<device const float4*>(normed + (ulong)gm2 * (ulong)hc_dim + nc_off);
                    acc[b1 + 0u] = fma(fast_sigmoid(float(cT[b1 + 0u]) * (xs2 * wv.x)), nv.x, acc[b1 + 0u]);
                    acc[b1 + 1u] = fma(fast_sigmoid(float(cT[b1 + 1u]) * (xs2 * wv.y)), nv.y, acc[b1 + 1u]);
                    acc[b1 + 2u] = fma(fast_sigmoid(float(cT[b1 + 2u]) * (xs2 * wv.z)), nv.z, acc[b1 + 2u]);
                    acc[b1 + 3u] = fma(fast_sigmoid(float(cT[b1 + 3u]) * (xs2 * wv.w)), nv.w, acc[b1 + 3u]);
                }
                if (ok3) {
                    const float4 nv = *reinterpret_cast<device const float4*>(normed + (ulong)gm3 * (ulong)hc_dim + nc_off);
                    acc[b1 + 4u] = fma(fast_sigmoid(float(cT[b1 + 4u]) * (xs3 * wv.x)), nv.x, acc[b1 + 4u]);
                    acc[b1 + 5u] = fma(fast_sigmoid(float(cT[b1 + 5u]) * (xs3 * wv.y)), nv.y, acc[b1 + 5u]);
                    acc[b1 + 6u] = fma(fast_sigmoid(float(cT[b1 + 6u]) * (xs3 * wv.z)), nv.z, acc[b1 + 6u]);
                    acc[b1 + 7u] = fma(fast_sigmoid(float(cT[b1 + 7u]) * (xs3 * wv.w)), nv.w, acc[b1 + 7u]);
                }
            }
        }

        const float inv_hc = 1.0f / (float)p.hc_count;
        const ulong d_u = (ulong)p.d;
        const ulong col0 = (ulong)((uint)block_d + (uint)c0);
        #pragma clang loop unroll(full)
        for (uint16_t nc = 0u; nc < 4u; ++nc) {
            const uint16_t b0 = nc * 8u;
            const uint16_t b1 = 32u + nc * 8u;
            const ulong co = col0 + (ulong)(nc * 16u);
            if (ok0) *reinterpret_cast<device float4*>(mixed + (ulong)gm0 * d_u + co) = float4(acc[b0 + 0u], acc[b0 + 1u], acc[b0 + 2u], acc[b0 + 3u]) * inv_hc;
            if (ok1) *reinterpret_cast<device float4*>(mixed + (ulong)gm1 * d_u + co) = float4(acc[b0 + 4u], acc[b0 + 5u], acc[b0 + 6u], acc[b0 + 7u]) * inv_hc;
            if (ok2) *reinterpret_cast<device float4*>(mixed + (ulong)gm2 * d_u + co) = float4(acc[b1 + 0u], acc[b1 + 1u], acc[b1 + 2u], acc[b1 + 3u]) * inv_hc;
            if (ok3) *reinterpret_cast<device float4*>(mixed + (ulong)gm3 * d_u + co) = float4(acc[b1 + 4u], acc[b1 + 5u], acc[b1 + 6u], acc[b1 + 7u]) * inv_hc;
        }
        return;
    }

    for (uint c = 0u; c < p.hc_count; ++c) {
        const uint row_off = c * p.d + (uint)block_d;
        const float ws_lo = s_up[row_off + simd_lane];
        const float ws_hi = s_up[row_off + simd_lane + 32u];

        auto sB = tB.template slice<BLOCK_K, SG_N>(0, (int)row_off);
        op.run(sA, sB, cT);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cap; ++i) {
            const bool valid = cT.is_valid_element(i);
            auto idx = cT.get_multidimensional_index(i);
            const ushort r = valid ? (ushort)idx[1] : 0u;
            const ushort col = valid ? (ushort)idx[0] : 0u;
            const float xs_v = simd_shuffle(xs_lane, r);
            const float ws_v0 = simd_shuffle(ws_lo, col & 31u);
            const float ws_v1 = simd_shuffle(ws_hi, col & 31u);
            const float ws_v = (col < 32u) ? ws_v0 : ws_v1;
            if (valid) {
                const uint gm = (uint)block_m + (uint)r;
                if (gm < p.seq_len) {
                    const float up_val = float(cT[i]) * (xs_v * ws_v);
                    const float nv = normed[(ulong)gm * (ulong)hc_dim + (ulong)(row_off + (uint)col)];
                    acc[i] = fma(fast_sigmoid(up_val), nv, acc[i]);
                }
            }
        }
    }

    const float inv_hc = 1.0f / (float)p.hc_count;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cap; ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint gm = (uint)block_m + (uint)idx[1];
            const uint gd = (uint)block_d + (uint)idx[0];
            if (gm < p.seq_len && gd < p.d) {
                mixed[(ulong)gm * (ulong)p.d + (ulong)gd] = acc[i] * inv_hc;
            }
        }
    }
}

// FP16-normed variant of `qwen4_hc_up_mix_w8a8_nax`: reads FP16 `hc_normed` (halves DRAM reads!).
kernel void qwen4_hc_up_mix_w8a8_nax_f16norm(
    device const int8_t* x_i8    [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_up    [[buffer(2)]],
    device const float* s_up     [[buffer(3)]],
    device const half* normed    [[buffer(4)]],
    device float* mixed          [[buffer(5)]],
    constant HcMixParams& p      [[buffer(6)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    constexpr int SG_M = 32;
    constexpr int SG_N = 64;
    constexpr int BLOCK_K = 256;
    constexpr uint16_t MAX_COOP_CAP = 64u;

    const int block_m = (int)(tg_id.y * 64u + (simd_id >> 1) * 32u);
    const int block_d = (int)(tg_id.x * 128u + (simd_id & 1u) * 64u);
    const int M = (int)p.seq_len;
    const int D = (int)p.d;
    if (block_m >= M || block_d >= D) return;

    const int hc_dim = (int)(p.hc_count * p.d);
    const int M_pad = ((M + 31) / 32) * 32;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, BLOCK_K, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(BLOCK_K, M_pad));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_up), dextents<int32_t, 2>(BLOCK_K, hc_dim));

    auto sA = tA.template slice<BLOCK_K, SG_M>(0, block_m);
    auto sB0 = tB.template slice<BLOCK_K, SG_N>(0, block_d);
    auto cT = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB0), int32_t>();
    const uint16_t cap = min(cT.get_capacity(), MAX_COOP_CAP);

    float acc[MAX_COOP_CAP];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < MAX_COOP_CAP; ++i) acc[i] = 0.0f;

    const uint lane_m = (uint)block_m + simd_lane;
    const float xs_lane = (lane_m < p.seq_len) ? x_scales[lane_m] : 0.0f;

    if (q4_nax_is_canonical_ct<2, 4>(cT, simd_lane)) {
        const ushort r0 = (ushort)(((simd_lane >> 1) & 3u) | ((simd_lane >> 2) & 4u));
        const ushort c0 = (ushort)(((simd_lane & 1u) << 2) | (simd_lane & 8u));
        const float xs0 = simd_shuffle(xs_lane, r0);
        const float xs1 = simd_shuffle(xs_lane, r0 + 8u);
        const float xs2 = simd_shuffle(xs_lane, r0 + 16u);
        const float xs3 = simd_shuffle(xs_lane, r0 + 24u);
        const uint gm0 = (uint)block_m + (uint)r0;
        const uint gm1 = gm0 + 8u;
        const uint gm2 = gm0 + 16u;
        const uint gm3 = gm0 + 24u;
        const bool ok0 = gm0 < p.seq_len;
        const bool ok1 = gm1 < p.seq_len;
        const bool ok2 = gm2 < p.seq_len;
        const bool ok3 = gm3 < p.seq_len;

        for (uint c = 0u; c < p.hc_count; ++c) {
            const uint row_off = c * p.d + (uint)block_d;
            const float ws_lo = s_up[row_off + simd_lane];
            const float ws_hi = s_up[row_off + simd_lane + 32u];

            auto sB = tB.template slice<BLOCK_K, SG_N>(0, (int)row_off);
            op.run(sA, sB, cT);

            const ulong base_c = (ulong)(row_off + (uint)c0);
            #pragma clang loop unroll(full)
            for (uint16_t nc = 0u; nc < 4u; ++nc) {
                const float ws_src = (nc < 2u) ? ws_lo : ws_hi;
                const ushort col_base = c0 + (ushort)((nc & 1u) * 16u);
                const uint16_t b0 = nc * 8u;
                const uint16_t b1 = 32u + nc * 8u;
                const ulong nc_off = base_c + (ulong)(nc * 16u);
                const float4 wv = float4(
                    simd_shuffle(ws_src, col_base + 0u), simd_shuffle(ws_src, col_base + 1u),
                    simd_shuffle(ws_src, col_base + 2u), simd_shuffle(ws_src, col_base + 3u));
                if (ok0) {
                    const half4 nv = *reinterpret_cast<device const half4*>(normed + (ulong)gm0 * (ulong)hc_dim + nc_off);
                    acc[b0 + 0u] = fma(fast_sigmoid(float(cT[b0 + 0u]) * (xs0 * wv.x)), float(nv.x), acc[b0 + 0u]);
                    acc[b0 + 1u] = fma(fast_sigmoid(float(cT[b0 + 1u]) * (xs0 * wv.y)), float(nv.y), acc[b0 + 1u]);
                    acc[b0 + 2u] = fma(fast_sigmoid(float(cT[b0 + 2u]) * (xs0 * wv.z)), float(nv.z), acc[b0 + 2u]);
                    acc[b0 + 3u] = fma(fast_sigmoid(float(cT[b0 + 3u]) * (xs0 * wv.w)), float(nv.w), acc[b0 + 3u]);
                }
                if (ok1) {
                    const half4 nv = *reinterpret_cast<device const half4*>(normed + (ulong)gm1 * (ulong)hc_dim + nc_off);
                    acc[b0 + 4u] = fma(fast_sigmoid(float(cT[b0 + 4u]) * (xs1 * wv.x)), float(nv.x), acc[b0 + 4u]);
                    acc[b0 + 5u] = fma(fast_sigmoid(float(cT[b0 + 5u]) * (xs1 * wv.y)), float(nv.y), acc[b0 + 5u]);
                    acc[b0 + 6u] = fma(fast_sigmoid(float(cT[b0 + 6u]) * (xs1 * wv.z)), float(nv.z), acc[b0 + 6u]);
                    acc[b0 + 7u] = fma(fast_sigmoid(float(cT[b0 + 7u]) * (xs1 * wv.w)), float(nv.w), acc[b0 + 7u]);
                }
                if (ok2) {
                    const half4 nv = *reinterpret_cast<device const half4*>(normed + (ulong)gm2 * (ulong)hc_dim + nc_off);
                    acc[b1 + 0u] = fma(fast_sigmoid(float(cT[b1 + 0u]) * (xs2 * wv.x)), float(nv.x), acc[b1 + 0u]);
                    acc[b1 + 1u] = fma(fast_sigmoid(float(cT[b1 + 1u]) * (xs2 * wv.y)), float(nv.y), acc[b1 + 1u]);
                    acc[b1 + 2u] = fma(fast_sigmoid(float(cT[b1 + 2u]) * (xs2 * wv.z)), float(nv.z), acc[b1 + 2u]);
                    acc[b1 + 3u] = fma(fast_sigmoid(float(cT[b1 + 3u]) * (xs2 * wv.w)), float(nv.w), acc[b1 + 3u]);
                }
                if (ok3) {
                    const half4 nv = *reinterpret_cast<device const half4*>(normed + (ulong)gm3 * (ulong)hc_dim + nc_off);
                    acc[b1 + 4u] = fma(fast_sigmoid(float(cT[b1 + 4u]) * (xs3 * wv.x)), float(nv.x), acc[b1 + 4u]);
                    acc[b1 + 5u] = fma(fast_sigmoid(float(cT[b1 + 5u]) * (xs3 * wv.y)), float(nv.y), acc[b1 + 5u]);
                    acc[b1 + 6u] = fma(fast_sigmoid(float(cT[b1 + 6u]) * (xs3 * wv.z)), float(nv.z), acc[b1 + 6u]);
                    acc[b1 + 7u] = fma(fast_sigmoid(float(cT[b1 + 7u]) * (xs3 * wv.w)), float(nv.w), acc[b1 + 7u]);
                }
            }
        }

        const float inv_hc = 1.0f / (float)p.hc_count;
        const ulong d_u = (ulong)p.d;
        const ulong col0 = (ulong)((uint)block_d + (uint)c0);
        #pragma clang loop unroll(full)
        for (uint16_t nc = 0u; nc < 4u; ++nc) {
            const uint16_t b0 = nc * 8u;
            const uint16_t b1 = 32u + nc * 8u;
            const ulong co = col0 + (ulong)(nc * 16u);
            if (ok0) *reinterpret_cast<device float4*>(mixed + (ulong)gm0 * d_u + co) = float4(acc[b0 + 0u], acc[b0 + 1u], acc[b0 + 2u], acc[b0 + 3u]) * inv_hc;
            if (ok1) *reinterpret_cast<device float4*>(mixed + (ulong)gm1 * d_u + co) = float4(acc[b0 + 4u], acc[b0 + 5u], acc[b0 + 6u], acc[b0 + 7u]) * inv_hc;
            if (ok2) *reinterpret_cast<device float4*>(mixed + (ulong)gm2 * d_u + co) = float4(acc[b1 + 0u], acc[b1 + 1u], acc[b1 + 2u], acc[b1 + 3u]) * inv_hc;
            if (ok3) *reinterpret_cast<device float4*>(mixed + (ulong)gm3 * d_u + co) = float4(acc[b1 + 4u], acc[b1 + 5u], acc[b1 + 6u], acc[b1 + 7u]) * inv_hc;
        }
        return;
    }

    for (uint c = 0u; c < p.hc_count; ++c) {
        const uint row_off = c * p.d + (uint)block_d;
        const float ws_lo = s_up[row_off + simd_lane];
        const float ws_hi = s_up[row_off + simd_lane + 32u];

        auto sB = tB.template slice<BLOCK_K, SG_N>(0, (int)row_off);
        op.run(sA, sB, cT);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cap; ++i) {
            const bool valid = cT.is_valid_element(i);
            auto idx = cT.get_multidimensional_index(i);
            const ushort r = valid ? (ushort)idx[1] : 0u;
            const ushort col = valid ? (ushort)idx[0] : 0u;
            const float xs_v = simd_shuffle(xs_lane, r);
            const float ws_v0 = simd_shuffle(ws_lo, col & 31u);
            const float ws_v1 = simd_shuffle(ws_hi, col & 31u);
            const float ws_v = (col < 32u) ? ws_v0 : ws_v1;
            if (valid) {
                const uint gm = (uint)block_m + (uint)r;
                if (gm < p.seq_len) {
                    const float up_val = float(cT[i]) * (xs_v * ws_v);
                    const float nv = float(normed[(ulong)gm * (ulong)hc_dim + (ulong)(row_off + (uint)col)]);
                    acc[i] = fma(fast_sigmoid(up_val), nv, acc[i]);
                }
            }
        }
    }

    const float inv_hc = 1.0f / (float)p.hc_count;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cap; ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint gm = (uint)block_m + (uint)idx[1];
            const uint gd = (uint)block_d + (uint)idx[0];
            if (gm < p.seq_len && gd < p.d) {
                mixed[(ulong)gm * (ulong)p.d + (ulong)gd] = acc[i] * inv_hc;
            }
        }
    }
}

// Narrow (M = 2..63) Fused `hc.up` W8A8 NAX (16x32x256, 8 KB TG SRAM!) + `sigmoid(up) * hc_normed` + reduce -> `mixed`!
// 4 SGs/TG process streams `c = simd_id` in parallel via hardware `cT.store(tPart)` into `int32_t` TG SRAM ->
// 100% coalesced `s_up` & `normed` reads, ZERO `is_valid_element` / `simd_shuffle` scalar unpack!
// Grid: (ceil(D / 32), ceil(M / 16), 1), TG: (128, 1, 1).
kernel void qwen4_hc_up_mix_w8a8_nax_narrow(
    device const int8_t* x_i8    [[buffer(0)]], // [M_padded, 256]
    device const float* x_scales [[buffer(1)]], // [M]
    device const int8_t* w_up    [[buffer(2)]], // [hc_count * D, 256]
    device const float* s_up     [[buffer(3)]], // [hc_count * D]
    device const float* normed   [[buffer(4)]], // [M, hc_count * D]
    device float* mixed          [[buffer(5)]], // [M, D]
    constant HcMixParams& p      [[buffer(6)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    constexpr int SG_M = 16;
    constexpr int SG_N = 32;
    constexpr int BLOCK_K = 256;
    constexpr uint TILE_ELEMS = 16u * 32u;

    const int block_m = (int)(tg_id.y * 16u);
    const int block_d = (int)(tg_id.x * 32u);
    const int M = (int)p.seq_len;
    const int D = (int)p.d;
    if (block_m >= M || block_d >= D) return;

    const int hc_dim = (int)(p.hc_count * p.d);
    const int M_pad = ((M + 15) / 16) * 16;

    threadgroup int32_t tg_i32[4u * TILE_ELEMS];

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, BLOCK_K, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(BLOCK_K, M_pad));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_up), dextents<int32_t, 2>(BLOCK_K, hc_dim));

    if (p.hc_count <= 4u) {
        if (simd_id < p.hc_count) {
            auto sA = tA.template slice<BLOCK_K, SG_M>(0, block_m);
            auto sB = tB.template slice<BLOCK_K, SG_N>(0, (int)(simd_id * p.d + (uint)block_d));
            auto cT = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), int32_t>();
            op.run(sA, sB, cT);
            auto tPart = tensor<threadgroup int32_t, extents<int32_t, SG_N, SG_M>, tensor_inline>(
                tg_i32 + simd_id * TILE_ELEMS, extents<int32_t, SG_N, SG_M>());
            cT.store(tPart);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint col = tid & 31u;
        const uint row0 = tid >> 5;
        const uint gd = (uint)block_d + col;
        if (gd < p.d) {
            const float inv_hc = 1.0f / (float)p.hc_count;
            if (p.hc_count == 4u) {
                const float ws0 = s_up[0u * p.d + gd];
                const float ws1 = s_up[1u * p.d + gd];
                const float ws2 = s_up[2u * p.d + gd];
                const float ws3 = s_up[3u * p.d + gd];
                #pragma clang loop unroll(full)
                for (uint it = 0u; it < 4u; ++it) {
                    const uint r = row0 + it * 4u;
                    const uint gm = (uint)block_m + r;
                    if (gm < p.seq_len) {
                        const float xs = x_scales[gm];
                        const uint off = r * 32u + col;
                        const ulong n_base = (ulong)gm * (ulong)hc_dim + (ulong)gd;
                        float sum = fast_sigmoid(float(tg_i32[0u * TILE_ELEMS + off]) * (xs * ws0)) * normed[n_base + 0ul * (ulong)p.d];
                        sum = fma(fast_sigmoid(float(tg_i32[1u * TILE_ELEMS + off]) * (xs * ws1)), normed[n_base + 1ul * (ulong)p.d], sum);
                        sum = fma(fast_sigmoid(float(tg_i32[2u * TILE_ELEMS + off]) * (xs * ws2)), normed[n_base + 2ul * (ulong)p.d], sum);
                        sum = fma(fast_sigmoid(float(tg_i32[3u * TILE_ELEMS + off]) * (xs * ws3)), normed[n_base + 3ul * (ulong)p.d], sum);
                        mixed[(ulong)gm * (ulong)p.d + (ulong)gd] = sum * inv_hc;
                    }
                }
            } else {
                float ws[4];
                for (uint c = 0u; c < p.hc_count; ++c) ws[c] = s_up[c * p.d + gd];
                #pragma clang loop unroll(full)
                for (uint it = 0u; it < 4u; ++it) {
                    const uint r = row0 + it * 4u;
                    const uint gm = (uint)block_m + r;
                    if (gm < p.seq_len) {
                        const float xs = x_scales[gm];
                        const uint off = r * 32u + col;
                        const ulong n_base = (ulong)gm * (ulong)hc_dim + (ulong)gd;
                        float sum = 0.0f;
                        for (uint c = 0u; c < p.hc_count; ++c) {
                            sum = fma(fast_sigmoid(float(tg_i32[c * TILE_ELEMS + off]) * (xs * ws[c])), normed[n_base + (ulong)c * (ulong)p.d], sum);
                        }
                        mixed[(ulong)gm * (ulong)p.d + (ulong)gd] = sum * inv_hc;
                    }
                }
            }
        }
        return;
    }

    // Generic fallback for hc_count > 4 (reuses tg_i32 as float accumulator)
    threadgroup float* tg_acc = reinterpret_cast<threadgroup float*>(tg_i32);
    constexpr uint16_t MAX_COOP_CAP = 32u;
    if (simd_id < p.hc_count) {
        auto sA = tA.template slice<BLOCK_K, SG_M>(0, block_m);
        auto sB0 = tB.template slice<BLOCK_K, SG_N>(0, block_d);
        auto cT = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB0), int32_t>();
        const uint16_t cap = min(cT.get_capacity(), MAX_COOP_CAP);
        const uint lane_m = (uint)block_m + simd_lane;
        const float xs_lane = (simd_lane < 16u && lane_m < p.seq_len) ? x_scales[lane_m] : 0.0f;
        for (uint c = simd_id; c < p.hc_count; c += 4u) {
            const uint row_off = c * p.d + (uint)block_d;
            const float ws_lane = s_up[row_off + simd_lane];
            auto sB = tB.template slice<BLOCK_K, SG_N>(0, (int)row_off);
            op.run(sA, sB, cT);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cap; ++i) {
                const bool valid = cT.is_valid_element(i);
                auto idx = cT.get_multidimensional_index(i);
                const ushort r = valid ? (ushort)idx[1] : 0u;
                const ushort col = valid ? (ushort)idx[0] : 0u;
                const float xs_v = simd_shuffle(xs_lane, r);
                const float ws_v = simd_shuffle(ws_lane, col);
                if (valid) {
                    const uint gm = (uint)block_m + (uint)r;
                    if (gm < p.seq_len) {
                        const float up_val = float(cT[i]) * (xs_v * ws_v);
                        const float nv = normed[(ulong)gm * (ulong)hc_dim + (ulong)(row_off + (uint)col)];
                        const float contrib = fast_sigmoid(up_val) * nv;
                        const uint off = simd_id * TILE_ELEMS + (uint)r * 32u + (uint)col;
                        if (c == simd_id) tg_acc[off] = contrib; else tg_acc[off] += contrib;
                    }
                }
            }
        }
    } else {
        for (uint e = simd_lane; e < TILE_ELEMS; e += 32u) tg_acc[simd_id * TILE_ELEMS + e] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_hc = 1.0f / (float)p.hc_count;
    for (uint e = tid; e < TILE_ELEMS; e += 128u) {
        const uint r = e >> 5;
        const uint col = e & 31u;
        const uint gm = (uint)block_m + r;
        const uint gd = (uint)block_d + col;
        if (gm < p.seq_len && gd < p.d) {
            const float sum = (tg_acc[0u * TILE_ELEMS + e] + tg_acc[1u * TILE_ELEMS + e]) +
                              (tg_acc[2u * TILE_ELEMS + e] + tg_acc[3u * TILE_ELEMS + e]);
            mixed[(ulong)gm * (ulong)p.d + (ulong)gd] = sum * inv_hc;
        }
    }
}

struct NarrowHcInjectParams {
    uint m;
    uint n;
    uint k;
    uint hc_count;
};

// Narrow (M = 3..32) 8-SG Split-K W8A8 NAX PC (16x32x256, 16 KiB int32 TG SRAM) with hardware `cT.store(tPart)`
// and fused coalesced HC inject epilogue!
// Matches `matmul_i8_w8a8_nax_pc_narrow_16x32_f32` full 8-SG occupancy (512 SGs at N=2048, 2 K-blocks/SG at K=4096)
// while eliminating 40 standalone `hc_inject` dispatches + 40 global barriers + 40 `sub_out` round-trips per step!
// Grid: (ceil(N / 32), ceil(M / 16), 1), TG: (256, 1, 1). Requires N % 32 == 0, K % 256 == 0.
kernel void qwen4_matmul_i8_w8a8_nax_pc_narrow_hc_inject_16x32(
    device const int8_t* x_i8    [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8    [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device const float* hc_inj   [[buffer(4)]],
    device float* hyper          [[buffer(5)]],
    constant NarrowHcInjectParams& p [[buffer(6)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    constexpr int SG_M = 16;
    constexpr int SG_N = 32;
    constexpr int BLOCK_K = 256;
    constexpr uint TILE_ELEMS = 16u * 32u;

    const int block_m = (int)(tg_id.y * 16u);
    const int block_n = (int)(tg_id.x * 32u);
    const int M = (int)p.m;
    const int N = (int)p.n;
    const int K = (int)p.k;
    if (block_m >= M || block_n >= N) return;

    const int M_pad = ((M + 15) / 16) * 16;
    const uint num_blocks = p.k / 256u;

    threadgroup int32_t tg_partials[8u * TILE_ELEMS];
    threadgroup int32_t* sg_dst = tg_partials + simd_id * TILE_ELEMS;

    if (simd_id < num_blocks) {
        constexpr auto desc_first = mpp::tensor_ops::matmul2d_descriptor(
            SG_M, SG_N, BLOCK_K, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
        constexpr auto desc_acc = mpp::tensor_ops::matmul2d_descriptor(
            SG_M, SG_N, BLOCK_K, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<desc_first, execution_simdgroup> op_first;
        mpp::tensor_ops::matmul2d<desc_acc, execution_simdgroup> op_acc;

        auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M_pad));
        auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(K, N));

        const int k0 = (int)(simd_id * 256u);
        auto sA0 = tA.template slice<BLOCK_K, SG_M>(k0, block_m);
        auto sB0 = tB.template slice<BLOCK_K, SG_N>(k0, block_n);
        auto cT = op_first.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
        op_first.run(sA0, sB0, cT);

        for (uint b = simd_id + 8u; b < num_blocks; b += 8u) {
            const int kb = (int)(b * 256u);
            auto sA = tA.template slice<BLOCK_K, SG_M>(kb, block_m);
            auto sB = tB.template slice<BLOCK_K, SG_N>(kb, block_n);
            op_acc.run(sA, sB, cT);
        }

        auto tPart = tensor<threadgroup int32_t, extents<int32_t, SG_N, SG_M>, tensor_inline>(
            sg_dst, extents<int32_t, SG_N, SG_M>());
        cT.store(tPart);
    } else {
        #pragma clang loop unroll(full)
        for (uint e = simd_lane; e < TILE_ELEMS; e += 32u) {
            sg_dst[e] = 0;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint col = tid & 31u;
    const uint row0 = tid >> 5;
    const uint gn = (uint)block_n + col;
    if (gn < p.n) {
        const float ws = w_scales[gn];
        const ulong hc_dim = (ulong)p.hc_count * (ulong)p.n;
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 2u; ++it) {
            const uint r = row0 + it * 8u;
            const uint gm = (uint)block_m + r;
            if (gm < p.m) {
                const uint off = r * 32u + col;
                const int32_t s03 = (tg_partials[0u * TILE_ELEMS + off] + tg_partials[1u * TILE_ELEMS + off]) +
                                    (tg_partials[2u * TILE_ELEMS + off] + tg_partials[3u * TILE_ELEMS + off]);
                const int32_t s47 = (tg_partials[4u * TILE_ELEMS + off] + tg_partials[5u * TILE_ELEMS + off]) +
                                    (tg_partials[6u * TILE_ELEMS + off] + tg_partials[7u * TILE_ELEMS + off]);
                const float val = float(s03 + s47) * (x_scales[gm] * ws);
                const ulong h_base = (ulong)gm * hc_dim + (ulong)gn;
                const ulong i_base = (ulong)gm * (ulong)p.hc_count;
                if (p.hc_count == 4u) {
                    hyper[h_base + 0ul * (ulong)p.n] += hc_inj[i_base + 0ul] * val;
                    hyper[h_base + 1ul * (ulong)p.n] += hc_inj[i_base + 1ul] * val;
                    hyper[h_base + 2ul * (ulong)p.n] += hc_inj[i_base + 2ul] * val;
                    hyper[h_base + 3ul * (ulong)p.n] += hc_inj[i_base + 3ul] * val;
                } else {
                    for (uint c = 0u; c < p.hc_count; ++c) {
                        hyper[h_base + (ulong)c * (ulong)p.n] += hc_inj[i_base + (ulong)c] * val;
                    }
                }
            }
        }
    }
}
#endif

kernel void qwen4_hc_mix_reduce(
    device const float* normed [[buffer(0)]],
    device const float* up_out [[buffer(1)]],
    device float* mixed        [[buffer(2)]],
    constant HcMixParams& p    [[buffer(3)]],
    uint2 gid                  [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint m = gid.y;
    if (col >= p.d || m >= p.seq_len) return;

    const ulong base = (ulong)m * (ulong)(p.hc_count * p.d);
    float acc = 0.0f;
    for (uint c = 0u; c < p.hc_count; ++c) {
        const ulong idx = base + (ulong)c * (ulong)p.d + (ulong)col;
        acc += fast_sigmoid(up_out[idx]) * normed[idx];
    }
    mixed[(ulong)m * (ulong)p.d + (ulong)col] = acc / (float)p.hc_count;
}

kernel void qwen4_hc_inject(
    device float* hyper        [[buffer(0)]],
    device const float* sub    [[buffer(1)]],
    device const float* inject [[buffer(2)]],
    constant HcMixParams& p    [[buffer(3)]],
    uint2 gid                  [[thread_position_in_grid]])
{
    const uint col = gid.x * 4u;
    const uint m = gid.y;
    if (col >= p.d || m >= p.seq_len) return;

    const ulong base = (ulong)m * (ulong)(p.hc_count * p.d);
    const ulong ibase = (ulong)m * (ulong)p.hc_count;
    if (col + 3u < p.d) {
        const float4 sv = *reinterpret_cast<device const float4*>(sub + (ulong)m * (ulong)p.d + (ulong)col);
        for (uint c = 0u; c < p.hc_count; ++c) {
            device float4* hp = reinterpret_cast<device float4*>(hyper + base + (ulong)c * (ulong)p.d + (ulong)col);
            *hp = fma(float4(inject[ibase + c]), sv, *hp);
        }
    } else {
        for (uint k = col; k < p.d && k < col + 4u; ++k) {
            const float sv = sub[(ulong)m * (ulong)p.d + (ulong)k];
            for (uint c = 0u; c < p.hc_count; ++c) {
                hyper[base + (ulong)c * (ulong)p.d + (ulong)k] += inject[ibase + c] * sv;
            }
        }
    }
}

// Vectorized FP16-Hyper HC inject (`float4` sub_out -> `half4` RMW in FP32 accum).
kernel void qwen4_hc_inject_f16(
    device half* hyper         [[buffer(0)]],
    device const float* sub    [[buffer(1)]],
    device const float* inject [[buffer(2)]],
    constant HcMixParams& p    [[buffer(3)]],
    uint2 gid                  [[thread_position_in_grid]])
{
    const uint col = gid.x * 4u;
    const uint m = gid.y;
    if (col >= p.d || m >= p.seq_len) return;

    const ulong base = (ulong)m * (ulong)(p.hc_count * p.d);
    const ulong ibase = (ulong)m * (ulong)p.hc_count;
    if (col + 3u < p.d) {
        const float4 sv = *reinterpret_cast<device const float4*>(sub + (ulong)m * (ulong)p.d + (ulong)col);
        for (uint c = 0u; c < p.hc_count; ++c) {
            device half4* hp = reinterpret_cast<device half4*>(hyper + base + (ulong)c * (ulong)p.d + (ulong)col);
            const float4 nv = fma(float4(inject[ibase + c]), sv, float4(*hp));
            *hp = half4(clamp(nv, float4(-65504.0f), float4(65504.0f)));
        }
    } else {
        for (uint k = col; k < p.d && k < col + 4u; ++k) {
            const float sv = sub[(ulong)m * (ulong)p.d + (ulong)k];
            for (uint c = 0u; c < p.hc_count; ++c) {
                const ulong idx = base + (ulong)c * (ulong)p.d + (ulong)k;
                hyper[idx] = half(clamp(float(hyper[idx]) + inject[ibase + c] * sv, -65504.0f, 65504.0f));
            }
        }
    }
}

struct InlineStackedHint8Params {
    uint m;
    uint k;
    uint num_blocks;
    uint num_slices;
    uint slice_rows[4];
    uint scale_offsets[4];
    uint seed;
    uint _pad0;
};

// Inline TG-SRAM FWHT-256 Stacked HINT8 GEMV for M = 1 (`K <= 2048` = 8 KiB TG SRAM)!
// Eliminates 40 `rotate_hint8_b256` dispatches + 40 global barriers across GDN & QSA!
kernel void qwen4_gemv_hint8_inline_stacked_m1_f32(
    device const float* x          [[buffer(0)]],
    device const char* w_stacked   [[buffer(1)]],
    device const float* s_stacked  [[buffer(2)]],
    device float* out0             [[buffer(3)]],
    device float* out1             [[buffer(4)]],
    device float* out2             [[buffer(5)]],
    device float* out3             [[buffer(6)]],
    constant InlineStackedHint8Params& p [[buffer(7)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint n0_lim = p.slice_rows[0];
    const uint n1_lim = n0_lim + ((p.num_slices > 1u) ? p.slice_rows[1] : 0u);
    const uint n2_lim = n1_lim + ((p.num_slices > 2u) ? p.slice_rows[2] : 0u);
    const uint total_n = n2_lim + ((p.num_slices > 3u) ? p.slice_rows[3] : 0u);

    const uint r0 = (tg_id * 4u + simd_id) * 2u;
    const bool valid_r0 = (r0 < total_n);
    const uint r0_safe = valid_r0 ? r0 : 0u;
    const uint r1 = r0 + 1u;
    const bool has_r1 = (r1 < total_n);

    uint s_idx0 = 0u, lr0 = r0_safe;
    if (r0_safe < n0_lim)      { s_idx0 = 0u; lr0 = r0_safe; }
    else if (r0_safe < n1_lim) { s_idx0 = 1u; lr0 = r0_safe - n0_lim; }
    else if (r0_safe < n2_lim) { s_idx0 = 2u; lr0 = r0_safe - n1_lim; }
    else                       { s_idx0 = 3u; lr0 = r0_safe - n2_lim; }

    uint s_idx1 = s_idx0, lr1 = lr0;
    if (has_r1) {
        if (r1 < n0_lim)      { s_idx1 = 0u; lr1 = r1; }
        else if (r1 < n1_lim) { s_idx1 = 1u; lr1 = r1 - n0_lim; }
        else if (r1 < n2_lim) { s_idx1 = 2u; lr1 = r1 - n1_lim; }
        else                  { s_idx1 = 3u; lr1 = r1 - n2_lim; }
    }

    device const float* sb0 = s_stacked + (ulong)p.scale_offsets[s_idx0] + (ulong)lr0;
    device const float* sb1 = s_stacked + (ulong)p.scale_offsets[s_idx1] + (ulong)lr1;
    device const uint4* w0_u4 = reinterpret_cast<device const uint4*>(w_stacked + (ulong)r0_safe * (ulong)p.k);
    device const uint4* w1_u4 = reinterpret_cast<device const uint4*>(w_stacked + (ulong)(has_r1 ? r1 : r0_safe) * (ulong)p.k);

    threadgroup float x_tile[4][256]; // 4 blocks = 4 KiB TG SRAM (8 TGs/core!)
    threadgroup const float4* x4 = reinterpret_cast<threadgroup const float4*>(&x_tile[0][0]);

    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint g = 0u; g < p.num_blocks; g += 4u) {
        const uint bg_rot = g + simd_id;
        if (bg_rot < p.num_blocks) {
            const uint base = bg_rot * 256u + simd_lane * 8u;
            const float4 a4 = *reinterpret_cast<device const float4*>(x + base);
            const float4 b4 = *reinterpret_cast<device const float4*>(x + base + 4u);
            float v[8] = {
                a4.x * hadamard_sign_f32(base + 0u, p.seed),
                a4.y * hadamard_sign_f32(base + 1u, p.seed),
                a4.z * hadamard_sign_f32(base + 2u, p.seed),
                a4.w * hadamard_sign_f32(base + 3u, p.seed),
                b4.x * hadamard_sign_f32(base + 4u, p.seed),
                b4.y * hadamard_sign_f32(base + 5u, p.seed),
                b4.z * hadamard_sign_f32(base + 6u, p.seed),
                b4.w * hadamard_sign_f32(base + 7u, p.seed),
            };
            fwht256_in_register(v, simd_lane);
            const uint dst = simd_lane * 8u;
            *reinterpret_cast<threadgroup float4*>(&x_tile[simd_id][dst]) = float4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<threadgroup float4*>(&x_tile[simd_id][dst + 4u]) = float4(v[4], v[5], v[6], v[7]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_r0) {
            {
                const uint bg = g + blk_half;
                if (bg < p.num_blocks) {
                    const uint x_off = (blk_half << 6) + (lane_in_blk << 2);
                    const float4 xv0 = x4[x_off], xv1 = x4[x_off + 1u], xv2 = x4[x_off + 2u], xv3 = x4[x_off + 3u];
                    const uint w_idx = (bg << 4) + lane_in_blk;
                    acc0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, w0_u4[w_idx]);
                    if (has_r1) acc1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, w1_u4[w_idx]);
                }
            }
            {
                const uint bg = g + 2u + blk_half;
                if (bg < p.num_blocks) {
                    const uint x_off = ((2u + blk_half) << 6) + (lane_in_blk << 2);
                    const float4 xv0 = x4[x_off], xv1 = x4[x_off + 1u], xv2 = x4[x_off + 2u], xv3 = x4[x_off + 3u];
                    const uint w_idx = (bg << 4) + lane_in_blk;
                    acc0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, w0_u4[w_idx]);
                    if (has_r1) acc1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, w1_u4[w_idx]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!valid_r0) return;
    const float t0 = simd_reduce_sum_xor(acc0) * sb0[0];
    if (simd_lane == 0u) {
        device float* dst0 = (s_idx0 == 0u) ? out0 : ((s_idx0 == 1u) ? out1 : ((s_idx0 == 2u) ? out2 : out3));
        dst0[lr0] = t0;
    }
    if (has_r1) {
        const float t1 = simd_reduce_sum_xor(acc1) * sb1[0];
        if (simd_lane == 0u) {
            device float* dst1 = (s_idx1 == 0u) ? out0 : ((s_idx1 == 1u) ? out1 : ((s_idx1 == 2u) ? out2 : out3));
            dst1[lr1] = t1;
        }
    }
}

// Tiled Inline TG-SRAM FWHT-256 Stacked HINT8 GEMV for M = 2 (4 KiB TG SRAM, any K!)
kernel void qwen4_gemv_hint8_inline_stacked_m2_f32(
    device const float* x          [[buffer(0)]],
    device const char* w_stacked   [[buffer(1)]],
    device const float* s_stacked  [[buffer(2)]],
    device float* out0             [[buffer(3)]],
    device float* out1             [[buffer(4)]],
    device float* out2             [[buffer(5)]],
    device float* out3             [[buffer(6)]],
    constant InlineStackedHint8Params& p [[buffer(7)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint n0_lim = p.slice_rows[0];
    const uint n1_lim = n0_lim + ((p.num_slices > 1u) ? p.slice_rows[1] : 0u);
    const uint n2_lim = n1_lim + ((p.num_slices > 2u) ? p.slice_rows[2] : 0u);
    const uint total_n = n2_lim + ((p.num_slices > 3u) ? p.slice_rows[3] : 0u);

    const uint r0 = (tg_id * 4u + simd_id) * 2u;
    const bool valid_r0 = (r0 < total_n);
    const uint r0_safe = valid_r0 ? r0 : 0u;
    const uint r1 = r0 + 1u;
    const bool has_r1 = (r1 < total_n);

    uint s_idx0 = 0u, lr0 = r0_safe;
    if (r0_safe < n0_lim)      { s_idx0 = 0u; lr0 = r0_safe; }
    else if (r0_safe < n1_lim) { s_idx0 = 1u; lr0 = r0_safe - n0_lim; }
    else if (r0_safe < n2_lim) { s_idx0 = 2u; lr0 = r0_safe - n1_lim; }
    else                       { s_idx0 = 3u; lr0 = r0_safe - n2_lim; }

    uint s_idx1 = s_idx0, lr1 = lr0;
    if (has_r1) {
        if (r1 < n0_lim)      { s_idx1 = 0u; lr1 = r1; }
        else if (r1 < n1_lim) { s_idx1 = 1u; lr1 = r1 - n0_lim; }
        else if (r1 < n2_lim) { s_idx1 = 2u; lr1 = r1 - n1_lim; }
        else                  { s_idx1 = 3u; lr1 = r1 - n2_lim; }
    }

    const uint ss0 = p.slice_rows[s_idx0];
    const uint ss1 = p.slice_rows[s_idx1];
    device const float* sb0 = s_stacked + (ulong)p.scale_offsets[s_idx0] + (ulong)lr0;
    device const float* sb1 = s_stacked + (ulong)p.scale_offsets[s_idx1] + (ulong)lr1;
    device const uint4* w0_u4 = reinterpret_cast<device const uint4*>(w_stacked + (ulong)r0_safe * (ulong)p.k);
    device const uint4* w1_u4 = reinterpret_cast<device const uint4*>(w_stacked + (ulong)(has_r1 ? r1 : r0_safe) * (ulong)p.k);

    threadgroup float x_tile[2][512]; // 2 tokens x 2 blocks = 4 KiB TG SRAM!
    threadgroup const float4* x0_4 = reinterpret_cast<threadgroup const float4*>(x_tile[0]);
    threadgroup const float4* x1_4 = reinterpret_cast<threadgroup const float4*>(x_tile[1]);

    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    float a0_0 = 0.0f, a0_1 = 0.0f, a1_0 = 0.0f, a1_1 = 0.0f;

    for (uint g = 0u; g < p.num_blocks; g += 2u) {
        const uint mi = simd_id >> 1;
        const uint lb = simd_id & 1u;
        const uint bg_rot = g + lb;
        if (bg_rot < p.num_blocks) {
            const uint base = bg_rot * 256u + simd_lane * 8u;
            device const float* src = x + (ulong)mi * (ulong)p.k + (ulong)base;
            const float4 a4 = *reinterpret_cast<device const float4*>(src);
            const float4 b4 = *reinterpret_cast<device const float4*>(src + 4u);
            float v[8] = {
                a4.x * hadamard_sign_f32(base + 0u, p.seed),
                a4.y * hadamard_sign_f32(base + 1u, p.seed),
                a4.z * hadamard_sign_f32(base + 2u, p.seed),
                a4.w * hadamard_sign_f32(base + 3u, p.seed),
                b4.x * hadamard_sign_f32(base + 4u, p.seed),
                b4.y * hadamard_sign_f32(base + 5u, p.seed),
                b4.z * hadamard_sign_f32(base + 6u, p.seed),
                b4.w * hadamard_sign_f32(base + 7u, p.seed),
            };
            fwht256_in_register(v, simd_lane);
            const uint dst = lb * 256u + simd_lane * 8u;
            *reinterpret_cast<threadgroup float4*>(&x_tile[mi][dst]) = float4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<threadgroup float4*>(&x_tile[mi][dst + 4u]) = float4(v[4], v[5], v[6], v[7]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint bg = g + blk_half;
        if (valid_r0 && bg < p.num_blocks) {
            const uint w_idx = (bg << 4) + lane_in_blk;
            const uint4 wv0 = w0_u4[w_idx];
            const uint4 wv1 = has_r1 ? w1_u4[w_idx] : wv0;
            const uint x_off = (blk_half << 6) + (lane_in_blk << 2);
            {
                const float4 xv0 = x0_4[x_off], xv1 = x0_4[x_off + 1u], xv2 = x0_4[x_off + 2u], xv3 = x0_4[x_off + 3u];
                a0_0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0);
                if (has_r1) a1_0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1);
            }
            {
                const float4 xv0 = x1_4[x_off], xv1 = x1_4[x_off + 1u], xv2 = x1_4[x_off + 2u], xv3 = x1_4[x_off + 3u];
                a0_1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0);
                if (has_r1) a1_1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!valid_r0) return;
    const float sc0 = sb0[0];
    const float t0_0 = simd_reduce_sum_xor(a0_0) * sc0;
    const float t0_1 = simd_reduce_sum_xor(a0_1) * sc0;
    if (simd_lane == 0u) {
        device float* dst0 = (s_idx0 == 0u) ? out0 : ((s_idx0 == 1u) ? out1 : ((s_idx0 == 2u) ? out2 : out3));
        dst0[lr0] = t0_0;
        dst0[(ulong)ss0 + (ulong)lr0] = t0_1;
    }
    if (has_r1) {
        const float sc1 = sb1[0];
        const float t1_0 = simd_reduce_sum_xor(a1_0) * sc1;
        const float t1_1 = simd_reduce_sum_xor(a1_1) * sc1;
        if (simd_lane == 0u) {
            device float* dst1 = (s_idx1 == 0u) ? out0 : ((s_idx1 == 1u) ? out1 : ((s_idx1 == 2u) ? out2 : out3));
            dst1[lr1] = t1_0;
            dst1[(ulong)ss1 + (ulong)lr1] = t1_1;
        }
    }
}

struct MvHcInjectParams {
    uint n;
    uint k;
    uint num_blocks;
    uint hc_count;
    uint m;
    uint seed;
};

// Fused M = 1 Tiled Inline TG-SRAM FWHT-256 `out_proj` / `o_proj` (2 rows/SG, 4 KiB TG SRAM, any K!) + HC inject!
kernel void qwen4_h8_mv_hc_inject_inline_f32(
    device const float* x_in      [[buffer(0)]],
    device const char* w          [[buffer(1)]],
    device const float* scales    [[buffer(2)]],
    device const float* hc_inject [[buffer(3)]],
    device float* hyper           [[buffer(4)]],
    constant MvHcInjectParams& p  [[buffer(5)]],
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tg_id * 8u + simd_id * 2u;
    const bool valid_r0 = (r0 < p.n);
    const uint r0_safe = valid_r0 ? r0 : 0u;
    const bool has_r1 = (r0 + 1u < p.n);
    const uint r1 = has_r1 ? (r0 + 1u) : r0_safe;

    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    device const uint4* w0_u4 = reinterpret_cast<device const uint4*>(w + (ulong)r0_safe * (ulong)p.k);
    device const uint4* w1_u4 = reinterpret_cast<device const uint4*>(w + (ulong)r1 * (ulong)p.k);

    threadgroup float x_tile[4][256]; // 4 blocks = 4 KiB TG SRAM!
    threadgroup const float4* x4 = reinterpret_cast<threadgroup const float4*>(&x_tile[0][0]);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint g = 0u; g < p.num_blocks; g += 4u) {
        const uint bg_rot = g + simd_id;
        if (bg_rot < p.num_blocks) {
            const uint base = bg_rot * 256u + simd_lane * 8u;
            const float4 a4 = *reinterpret_cast<device const float4*>(x_in + base);
            const float4 b4 = *reinterpret_cast<device const float4*>(x_in + base + 4u);
            float v[8] = {
                a4.x * hadamard_sign_f32(base + 0u, p.seed),
                a4.y * hadamard_sign_f32(base + 1u, p.seed),
                a4.z * hadamard_sign_f32(base + 2u, p.seed),
                a4.w * hadamard_sign_f32(base + 3u, p.seed),
                b4.x * hadamard_sign_f32(base + 4u, p.seed),
                b4.y * hadamard_sign_f32(base + 5u, p.seed),
                b4.z * hadamard_sign_f32(base + 6u, p.seed),
                b4.w * hadamard_sign_f32(base + 7u, p.seed),
            };
            fwht256_in_register(v, simd_lane);
            const uint dst = simd_lane * 8u;
            *reinterpret_cast<threadgroup float4*>(&x_tile[simd_id][dst]) = float4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<threadgroup float4*>(&x_tile[simd_id][dst + 4u]) = float4(v[4], v[5], v[6], v[7]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_r0) {
            {
                const uint bg = g + blk_half;
                if (bg < p.num_blocks) {
                    const uint x_off = (blk_half << 6) + (lane_in_blk << 2);
                    const float4 xv0 = x4[x_off], xv1 = x4[x_off + 1u], xv2 = x4[x_off + 2u], xv3 = x4[x_off + 3u];
                    const uint w_idx = (bg << 4) + lane_in_blk;
                    acc0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, w0_u4[w_idx]);
                    if (has_r1) acc1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, w1_u4[w_idx]);
                }
            }
            {
                const uint bg = g + 2u + blk_half;
                if (bg < p.num_blocks) {
                    const uint x_off = ((2u + blk_half) << 6) + (lane_in_blk << 2);
                    const float4 xv0 = x4[x_off], xv1 = x4[x_off + 1u], xv2 = x4[x_off + 2u], xv3 = x4[x_off + 3u];
                    const uint w_idx = (bg << 4) + lane_in_blk;
                    acc0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, w0_u4[w_idx]);
                    if (has_r1) acc1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, w1_u4[w_idx]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!valid_r0) return;
    const float v0 = simd_reduce_sum_xor(acc0) * scales[r0_safe];
    const float v1 = has_r1 ? (simd_reduce_sum_xor(acc1) * scales[r1]) : 0.0f;
    if (simd_lane == 0u) {
        for (uint c = 0u; c < p.hc_count; ++c) {
            const float iv = hc_inject[c];
            hyper[(ulong)c * (ulong)p.n + (ulong)r0] += iv * v0;
            if (has_r1) hyper[(ulong)c * (ulong)p.n + (ulong)r1] += iv * v1;
        }
    }
}

struct MvHcInjectGdnNormParams {
    uint n;
    uint k;
    uint num_blocks;
    uint hc_count;
    uint gate_mode;
    uint seed;
    float norm_eps;
    uint _pad0;
};

// Fused M = 1 GDN RMSNorm(hd=128) + Gate(z) + Inline TG-SRAM FWHT-256 + `out_proj` (2 rows/SG) + HC inject!
// Pairs each 256-col FWHT block = 2 adjacent GDN value heads (lanes 0..15 = head 2*b, lanes 16..31 = head 2*b+1),
// using 16-lane half-SIMD XOR reduction for zero-barrier per-head RMSNorm!
// Grid: (ceil(n / 8), 1, 1), TG: (128, 1, 1). Requires dv == 128, k % 256 == 0.
kernel void qwen4_h8_mv_hc_inject_gdn_norm_inline_f32(
    device const float* gdn_raw   [[buffer(0)]], // [num_v_heads * 128] raw o_j from dvsplit GDN
    device const float* z_in      [[buffer(1)]], // [num_v_heads * 128]
    device const float* norm_w    [[buffer(2)]], // [128]
    device const char* w          [[buffer(3)]],
    device const float* scales    [[buffer(4)]],
    device const float* hc_inject [[buffer(5)]],
    device float* hyper           [[buffer(6)]],
    constant MvHcInjectGdnNormParams& p [[buffer(7)]],
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tg_id * 8u + simd_id * 2u;
    const bool valid_r0 = (r0 < p.n);
    const uint r0_safe = valid_r0 ? r0 : 0u;
    const bool has_r1 = (r0 + 1u < p.n);
    const uint r1 = has_r1 ? (r0 + 1u) : r0_safe;

    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    const uint nw_off = lane_in_blk * 8u;
    const float4 nw0 = *reinterpret_cast<device const float4*>(norm_w + nw_off);
    const float4 nw1 = *reinterpret_cast<device const float4*>(norm_w + nw_off + 4u);

    device const uint4* w0_u4 = reinterpret_cast<device const uint4*>(w + (ulong)r0_safe * (ulong)p.k);
    device const uint4* w1_u4 = reinterpret_cast<device const uint4*>(w + (ulong)r1 * (ulong)p.k);

    threadgroup float x_tile[4][256]; // 4 blocks = 4 KiB TG SRAM!
    threadgroup const float4* x4 = reinterpret_cast<threadgroup const float4*>(&x_tile[0][0]);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint g = 0u; g < p.num_blocks; g += 4u) {
        const uint bg_rot = g + simd_id;
        if (bg_rot < p.num_blocks) {
            const uint base = bg_rot * 256u + simd_lane * 8u;
            const float4 oa = *reinterpret_cast<device const float4*>(gdn_raw + base);
            const float4 ob = *reinterpret_cast<device const float4*>(gdn_raw + base + 4u);
            float ssq = dot(oa, oa) + dot(ob, ob);
            ssq += simd_shuffle_xor(ssq, 1u);
            ssq += simd_shuffle_xor(ssq, 2u);
            ssq += simd_shuffle_xor(ssq, 4u);
            ssq += simd_shuffle_xor(ssq, 8u);
            const float inv_rms = rsqrt(ssq * (1.0f / 128.0f) + p.norm_eps);

            const float4 za = *reinterpret_cast<device const float4*>(z_in + base);
            const float4 zb = *reinterpret_cast<device const float4*>(z_in + base + 4u);
            const float4 ga = (p.gate_mode != 0u) ? (1.0f / (1.0f + exp(-za))) : (za / (1.0f + exp(-za)));
            const float4 gb = (p.gate_mode != 0u) ? (1.0f / (1.0f + exp(-zb))) : (zb / (1.0f + exp(-zb)));
            const float4 a4 = (oa * inv_rms * nw0) * ga;
            const float4 b4 = (ob * inv_rms * nw1) * gb;

            float v[8] = {
                a4.x * hadamard_sign_f32(base + 0u, p.seed),
                a4.y * hadamard_sign_f32(base + 1u, p.seed),
                a4.z * hadamard_sign_f32(base + 2u, p.seed),
                a4.w * hadamard_sign_f32(base + 3u, p.seed),
                b4.x * hadamard_sign_f32(base + 4u, p.seed),
                b4.y * hadamard_sign_f32(base + 5u, p.seed),
                b4.z * hadamard_sign_f32(base + 6u, p.seed),
                b4.w * hadamard_sign_f32(base + 7u, p.seed),
            };
            fwht256_in_register(v, simd_lane);
            const uint dst = simd_lane * 8u;
            *reinterpret_cast<threadgroup float4*>(&x_tile[simd_id][dst]) = float4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<threadgroup float4*>(&x_tile[simd_id][dst + 4u]) = float4(v[4], v[5], v[6], v[7]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_r0) {
            {
                const uint bg = g + blk_half;
                if (bg < p.num_blocks) {
                    const uint x_off = (blk_half << 6) + (lane_in_blk << 2);
                    const float4 xv0 = x4[x_off], xv1 = x4[x_off + 1u], xv2 = x4[x_off + 2u], xv3 = x4[x_off + 3u];
                    const uint w_idx = (bg << 4) + lane_in_blk;
                    acc0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, w0_u4[w_idx]);
                    if (has_r1) acc1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, w1_u4[w_idx]);
                }
            }
            {
                const uint bg = g + 2u + blk_half;
                if (bg < p.num_blocks) {
                    const uint x_off = ((2u + blk_half) << 6) + (lane_in_blk << 2);
                    const float4 xv0 = x4[x_off], xv1 = x4[x_off + 1u], xv2 = x4[x_off + 2u], xv3 = x4[x_off + 3u];
                    const uint w_idx = (bg << 4) + lane_in_blk;
                    acc0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, w0_u4[w_idx]);
                    if (has_r1) acc1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, w1_u4[w_idx]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!valid_r0) return;
    const float v0 = simd_reduce_sum_xor(acc0) * scales[r0_safe];
    const float v1 = has_r1 ? (simd_reduce_sum_xor(acc1) * scales[r1]) : 0.0f;
    if (simd_lane == 0u) {
        for (uint c = 0u; c < p.hc_count; ++c) {
            const float iv = hc_inject[c];
            hyper[(ulong)c * (ulong)p.n + (ulong)r0] += iv * v0;
            if (has_r1) hyper[(ulong)c * (ulong)p.n + (ulong)r1] += iv * v1;
        }
    }
}

// Fused M = 2 Tiled Inline TG-SRAM FWHT-256 `out_proj` / `o_proj` (2 rows/SG, any K!) + HC inject!
// Rotates 2 blocks (= 512 floats) per pass for BOTH tokens in 4 KiB TG SRAM (zero global rotate dispatch!).
kernel void qwen4_h8_m2_hc_inject_inline_f32(
    device const float* x_in      [[buffer(0)]],
    device const char* w          [[buffer(1)]],
    device const float* scales    [[buffer(2)]],
    device const float* hc_inject [[buffer(3)]],
    device float* hyper           [[buffer(4)]],
    constant MvHcInjectParams& p  [[buffer(5)]],
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tg_id * 8u + simd_id * 2u;
    const bool valid_r0 = (r0 < p.n);
    const bool has_r1 = (r0 + 1u < p.n);
    const uint r1 = has_r1 ? (r0 + 1u) : (valid_r0 ? r0 : 0u);
    const uint r0_safe = valid_r0 ? r0 : 0u;

    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    device const uint4* w0_u4 = reinterpret_cast<device const uint4*>(w + (ulong)r0_safe * (ulong)p.k);
    device const uint4* w1_u4 = reinterpret_cast<device const uint4*>(w + (ulong)r1 * (ulong)p.k);

    threadgroup float x_tile[2][512]; // 2 tokens x 2 blocks of 256 = 4 KiB!
    threadgroup const float4* x0_4 = reinterpret_cast<threadgroup const float4*>(x_tile[0]);
    threadgroup const float4* x1_4 = reinterpret_cast<threadgroup const float4*>(x_tile[1]);

    float a0_0 = 0.0f, a0_1 = 0.0f, a1_0 = 0.0f, a1_1 = 0.0f;

    for (uint g = 0u; g < p.num_blocks; g += 2u) {
        // 4 SGs rotate (mi = simd_id >> 1, local_b = simd_id & 1) in 10 cycles!
        const uint mi = simd_id >> 1;
        const uint lb = simd_id & 1u;
        const uint bg_rot = g + lb;
        if (bg_rot < p.num_blocks) {
            const uint base = bg_rot * 256u + simd_lane * 8u;
            device const float* src = x_in + (ulong)mi * (ulong)p.k + (ulong)base;
            const float4 a4 = *reinterpret_cast<device const float4*>(src);
            const float4 b4 = *reinterpret_cast<device const float4*>(src + 4u);
            float v[8] = {
                a4.x * hadamard_sign_f32(base + 0u, p.seed),
                a4.y * hadamard_sign_f32(base + 1u, p.seed),
                a4.z * hadamard_sign_f32(base + 2u, p.seed),
                a4.w * hadamard_sign_f32(base + 3u, p.seed),
                b4.x * hadamard_sign_f32(base + 4u, p.seed),
                b4.y * hadamard_sign_f32(base + 5u, p.seed),
                b4.z * hadamard_sign_f32(base + 6u, p.seed),
                b4.w * hadamard_sign_f32(base + 7u, p.seed),
            };
            fwht256_in_register(v, simd_lane);
            const uint dst_base = lb * 256u + simd_lane * 8u;
            *reinterpret_cast<threadgroup float4*>(&x_tile[mi][dst_base]) = float4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<threadgroup float4*>(&x_tile[mi][dst_base + 4u]) = float4(v[4], v[5], v[6], v[7]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint bg = g + blk_half;
        if (valid_r0 && bg < p.num_blocks) {
            const uint w_idx = (bg << 4) + lane_in_blk;
            const uint4 wv0 = w0_u4[w_idx];
            const uint4 wv1 = has_r1 ? w1_u4[w_idx] : wv0;
            const uint x_off = (blk_half << 6) + (lane_in_blk << 2);
            {
                const float4 xv0 = x0_4[x_off], xv1 = x0_4[x_off + 1u], xv2 = x0_4[x_off + 2u], xv3 = x0_4[x_off + 3u];
                a0_0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0);
                if (has_r1) a1_0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1);
            }
            {
                const float4 xv0 = x1_4[x_off], xv1 = x1_4[x_off + 1u], xv2 = x1_4[x_off + 2u], xv3 = x1_4[x_off + 3u];
                a0_1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0);
                if (has_r1) a1_1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!valid_r0) return;
    const float sc0 = scales[r0_safe];
    const float sc1 = has_r1 ? scales[r1] : 0.0f;
    const float v0_0 = simd_reduce_sum_xor(a0_0) * sc0, v0_1 = simd_reduce_sum_xor(a0_1) * sc0;
    const float v1_0 = has_r1 ? (simd_reduce_sum_xor(a1_0) * sc1) : 0.0f;
    const float v1_1 = has_r1 ? (simd_reduce_sum_xor(a1_1) * sc1) : 0.0f;
    if (simd_lane == 0u) {
        const uint hc_dim = p.hc_count * p.n;
        for (uint c = 0u; c < p.hc_count; ++c) {
            const float iv0 = hc_inject[c];
            const float iv1 = hc_inject[p.hc_count + c];
            hyper[(ulong)c * (ulong)p.n + (ulong)r0] += iv0 * v0_0;
            hyper[(ulong)hc_dim + (ulong)c * (ulong)p.n + (ulong)r0] += iv1 * v0_1;
            if (has_r1) {
                hyper[(ulong)c * (ulong)p.n + (ulong)r1] += iv0 * v1_0;
                hyper[(ulong)hc_dim + (ulong)c * (ulong)p.n + (ulong)r1] += iv1 * v1_1;
            }
        }
    }
}

// Fused M = 1 HINT8-PC pre-rotated `out_proj` / `o_proj` (2 rows/SG) + HyperConnection residual inject!
kernel void qwen4_h8_mv_hc_inject_f32(
    device const float* x_rot     [[buffer(0)]],
    device const char* w          [[buffer(1)]],
    device const float* scales    [[buffer(2)]],
    device const float* hc_inject [[buffer(3)]],
    device float* hyper           [[buffer(4)]],
    constant MvHcInjectParams& p  [[buffer(5)]],
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tg_id * 8u + simd_id * 2u;
    if (r0 >= p.n) return;
    const bool has_r1 = (r0 + 1u < p.n);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    device const float4* x4 = reinterpret_cast<device const float4*>(x_rot);
    device const uint4* w0_u4 = reinterpret_cast<device const uint4*>(w + (ulong)r0 * (ulong)p.k);
    device const uint4* w1_u4 = reinterpret_cast<device const uint4*>(w + (ulong)r1 * (ulong)p.k);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint g = 0u; g < p.num_blocks; g += 2u) {
        const uint bg = g + blk_half;
        if (bg < p.num_blocks) {
            const uint x_off = (bg << 6) + (lane_in_blk << 2);
            const uint w_idx = (bg << 4) + lane_in_blk;
            const uint4 wv0 = w0_u4[w_idx];
            const uint4 wv1 = has_r1 ? w1_u4[w_idx] : wv0;
            const float4 xv0 = x4[x_off + 0u];
            const float4 xv1 = x4[x_off + 1u];
            const float4 xv2 = x4[x_off + 2u];
            const float4 xv3 = x4[x_off + 3u];
            acc0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0);
            if (has_r1) {
                acc1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1);
            }
        }
    }

    const float v0 = simd_reduce_sum_xor(acc0) * scales[r0];
    const float v1 = has_r1 ? (simd_reduce_sum_xor(acc1) * scales[r1]) : 0.0f;
    if (simd_lane == 0u) {
        for (uint c = 0u; c < p.hc_count; ++c) {
            const float iv = hc_inject[c];
            hyper[(ulong)c * (ulong)p.n + (ulong)r0] += iv * v0;
            if (has_r1) hyper[(ulong)c * (ulong)p.n + (ulong)r1] += iv * v1;
        }
    }
}

// Fused M = 2 2-row/SG HINT8-PC pre-rotated `out_proj` / `o_proj` + HyperConnection residual inject!
kernel void qwen4_h8_m2_hc_inject_f32(
    device const float* x_rot     [[buffer(0)]],
    device const char* w          [[buffer(1)]],
    device const float* scales    [[buffer(2)]],
    device const float* hc_inject [[buffer(3)]],
    device float* hyper           [[buffer(4)]],
    constant MvHcInjectParams& p  [[buffer(5)]],
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tg_id * 8u + simd_id * 2u;
    if (r0 >= p.n) return;
    const bool has_r1 = (r0 + 1u < p.n);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    device const float4* x0 = reinterpret_cast<device const float4*>(x_rot);
    device const float4* x1 = reinterpret_cast<device const float4*>(x_rot + (ulong)p.k);
    device const uint4* w0_u4 = reinterpret_cast<device const uint4*>(w + (ulong)r0 * (ulong)p.k);
    device const uint4* w1_u4 = reinterpret_cast<device const uint4*>(w + (ulong)r1 * (ulong)p.k);

    float a0_0 = 0.0f, a0_1 = 0.0f, a1_0 = 0.0f, a1_1 = 0.0f;
    for (uint g = 0u; g < p.num_blocks; g += 2u) {
        const uint bg = g + blk_half;
        if (bg < p.num_blocks) {
            const uint w_idx = (bg << 4) + lane_in_blk;
            const uint4 wv0 = w0_u4[w_idx];
            const uint4 wv1 = has_r1 ? w1_u4[w_idx] : wv0;
            const uint x_off = (bg << 6) + (lane_in_blk << 2);
            {
                const float4 xv0 = x0[x_off], xv1 = x0[x_off + 1u], xv2 = x0[x_off + 2u], xv3 = x0[x_off + 3u];
                a0_0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0);
                if (has_r1) a1_0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1);
            }
            {
                const float4 xv0 = x1[x_off], xv1 = x1[x_off + 1u], xv2 = x1[x_off + 2u], xv3 = x1[x_off + 3u];
                a0_1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0);
                if (has_r1) a1_1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1);
            }
        }
    }

    const float sc0 = scales[r0];
    const float sc1 = has_r1 ? scales[r1] : 0.0f;
    const float v0_0 = simd_reduce_sum_xor(a0_0) * sc0, v0_1 = simd_reduce_sum_xor(a0_1) * sc0;
    const float v1_0 = has_r1 ? (simd_reduce_sum_xor(a1_0) * sc1) : 0.0f;
    const float v1_1 = has_r1 ? (simd_reduce_sum_xor(a1_1) * sc1) : 0.0f;
    if (simd_lane == 0u) {
        const uint hc_dim = p.hc_count * p.n;
        for (uint c = 0u; c < p.hc_count; ++c) {
            const float iv0 = hc_inject[c];
            const float iv1 = hc_inject[p.hc_count + c];
            hyper[(ulong)c * (ulong)p.n + (ulong)r0] += iv0 * v0_0;
            hyper[(ulong)hc_dim + (ulong)c * (ulong)p.n + (ulong)r0] += iv1 * v0_1;
            if (has_r1) {
                hyper[(ulong)c * (ulong)p.n + (ulong)r1] += iv0 * v1_0;
                hyper[(ulong)hc_dim + (ulong)c * (ulong)p.n + (ulong)r1] += iv1 * v1_1;
            }
        }
    }
}

// Fused Small-M (M = 2..8) HINT8-PC pre-rotated `out_proj` / `o_proj` + HyperConnection inject!
kernel void qwen4_h8_smallm_hc_inject_f32(
    device const float* x_rot     [[buffer(0)]],
    device const char* w          [[buffer(1)]],
    device const float* scales    [[buffer(2)]],
    device const float* hc_inject [[buffer(3)]],
    device float* hyper           [[buffer(4)]],
    constant MvHcInjectParams& p  [[buffer(5)]],
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg_id * 4u + simd_id;
    if (row >= p.n) return;

    const uint M = p.m;
    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    const float sc = scales[row];
    device const uint4* w_u4 = reinterpret_cast<device const uint4*>(w + (ulong)row * (ulong)p.k);

    if (M == 2u) {
        float a0 = 0.0f, a1 = 0.0f;
        device const float4* x0 = reinterpret_cast<device const float4*>(x_rot);
        device const float4* x1 = reinterpret_cast<device const float4*>(x_rot + (ulong)p.k);
        for (uint g = 0u; g < p.num_blocks; g += 2u) {
            const uint bg = g + blk_half;
            if (bg < p.num_blocks) {
                const uint4 wv = w_u4[(bg << 4) + lane_in_blk];
                const uint x_off = (bg << 6) + (lane_in_blk << 2);
                a0 += dot_f32x16_u4(x0[x_off], x0[x_off + 1u], x0[x_off + 2u], x0[x_off + 3u], wv);
                a1 += dot_f32x16_u4(x1[x_off], x1[x_off + 1u], x1[x_off + 2u], x1[x_off + 3u], wv);
            }
        }
        const float v0 = simd_reduce_sum_xor(a0) * sc;
        const float v1 = simd_reduce_sum_xor(a1) * sc;
        if (simd_lane == 0u) {
            const uint hc_dim = p.hc_count * p.n;
            for (uint c = 0u; c < p.hc_count; ++c) {
                hyper[(ulong)c * (ulong)p.n + (ulong)row] += hc_inject[c] * v0;
                hyper[(ulong)hc_dim + (ulong)c * (ulong)p.n + (ulong)row] += hc_inject[p.hc_count + c] * v1;
            }
        }
        return;
    }

    if (M <= 4u) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint g = 0u; g < p.num_blocks; g += 2u) {
            const uint bg = g + blk_half;
            if (bg < p.num_blocks) {
                const uint4 wv = w_u4[(bg << 4) + lane_in_blk];
                const uint x_off = (bg << 6) + (lane_in_blk << 2);
#define SM_INJ(COND, MI, AV) \
                if (COND) { \
                    device const float4* xm = reinterpret_cast<device const float4*>(x_rot + (ulong)(MI) * (ulong)p.k); \
                    AV += dot_f32x16_u4(xm[x_off], xm[x_off + 1u], xm[x_off + 2u], xm[x_off + 3u], wv); \
                }
                SM_INJ(true, 0u, a0);
                SM_INJ(M > 1u, 1u, a1);
                SM_INJ(M > 2u, 2u, a2);
                SM_INJ(M > 3u, 3u, a3);
#undef SM_INJ
            }
        }

        const float v0 = simd_reduce_sum_xor(a0) * sc;
        const float v1 = (M > 1u) ? (simd_reduce_sum_xor(a1) * sc) : 0.0f;
        const float v2 = (M > 2u) ? (simd_reduce_sum_xor(a2) * sc) : 0.0f;
        const float v3 = (M > 3u) ? (simd_reduce_sum_xor(a3) * sc) : 0.0f;
        if (simd_lane == 0u) {
            const uint hc_dim = p.hc_count * p.n;
            for (uint c = 0u; c < p.hc_count; ++c) {
                hyper[(ulong)c * (ulong)p.n + (ulong)row] += hc_inject[c] * v0;
                if (M > 1u) hyper[(ulong)hc_dim + (ulong)c * (ulong)p.n + (ulong)row] += hc_inject[p.hc_count + c] * v1;
                if (M > 2u) hyper[(ulong)(2u * hc_dim) + (ulong)c * (ulong)p.n + (ulong)row] += hc_inject[2u * p.hc_count + c] * v2;
                if (M > 3u) hyper[(ulong)(3u * hc_dim) + (ulong)c * (ulong)p.n + (ulong)row] += hc_inject[3u * p.hc_count + c] * v3;
            }
        }
        return;
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint g = 0u; g < p.num_blocks; g += 2u) {
        const uint bg = g + blk_half;
        if (bg < p.num_blocks) {
            const uint4 wv = w_u4[(bg << 4) + lane_in_blk];
            const uint x_off = (bg << 6) + (lane_in_blk << 2);
#define SM_INJ8(COND, MI, AV) \
            if (COND) { \
                device const float4* xm = reinterpret_cast<device const float4*>(x_rot + (ulong)(MI) * (ulong)p.k); \
                AV += dot_f32x16_u4(xm[x_off], xm[x_off + 1u], xm[x_off + 2u], xm[x_off + 3u], wv); \
            }
            SM_INJ8(true,   0u, a0); SM_INJ8(M > 1u, 1u, a1); SM_INJ8(M > 2u, 2u, a2); SM_INJ8(M > 3u, 3u, a3);
            SM_INJ8(M > 4u, 4u, a4); SM_INJ8(M > 5u, 5u, a5); SM_INJ8(M > 6u, 6u, a6); SM_INJ8(M > 7u, 7u, a7);
#undef SM_INJ8
        }
    }

    const float v0 = simd_reduce_sum_xor(a0) * sc;
    const float v1 = (M > 1u) ? (simd_reduce_sum_xor(a1) * sc) : 0.0f;
    const float v2 = (M > 2u) ? (simd_reduce_sum_xor(a2) * sc) : 0.0f;
    const float v3 = (M > 3u) ? (simd_reduce_sum_xor(a3) * sc) : 0.0f;
    const float v4 = (M > 4u) ? (simd_reduce_sum_xor(a4) * sc) : 0.0f;
    const float v5 = (M > 5u) ? (simd_reduce_sum_xor(a5) * sc) : 0.0f;
    const float v6 = (M > 6u) ? (simd_reduce_sum_xor(a6) * sc) : 0.0f;
    const float v7 = (M > 7u) ? (simd_reduce_sum_xor(a7) * sc) : 0.0f;
    if (simd_lane == 0u) {
        const uint hc_dim = p.hc_count * p.n;
        for (uint c = 0u; c < p.hc_count; ++c) {
            hyper[(ulong)c * (ulong)p.n + (ulong)row] += hc_inject[c] * v0;
            if (M > 1u) hyper[(ulong)(1u * hc_dim) + (ulong)c * (ulong)p.n + (ulong)row] += hc_inject[1u * p.hc_count + c] * v1;
            if (M > 2u) hyper[(ulong)(2u * hc_dim) + (ulong)c * (ulong)p.n + (ulong)row] += hc_inject[2u * p.hc_count + c] * v2;
            if (M > 3u) hyper[(ulong)(3u * hc_dim) + (ulong)c * (ulong)p.n + (ulong)row] += hc_inject[3u * p.hc_count + c] * v3;
            if (M > 4u) hyper[(ulong)(4u * hc_dim) + (ulong)c * (ulong)p.n + (ulong)row] += hc_inject[4u * p.hc_count + c] * v4;
            if (M > 5u) hyper[(ulong)(5u * hc_dim) + (ulong)c * (ulong)p.n + (ulong)row] += hc_inject[5u * p.hc_count + c] * v5;
            if (M > 6u) hyper[(ulong)(6u * hc_dim) + (ulong)c * (ulong)p.n + (ulong)row] += hc_inject[6u * p.hc_count + c] * v6;
            if (M > 7u) hyper[(ulong)(7u * hc_dim) + (ulong)c * (ulong)p.n + (ulong)row] += hc_inject[7u * p.hc_count + c] * v7;
        }
    }
}

// ============================================================================
// 4. PLE / Engram Gating, Dilated Depthwise Conv1d, GDN Norm & Attn Gate
// ============================================================================

kernel void qwen4_ple_gate(
    device const float* key_norm   [[buffer(0)]],
    device const float* query_norm [[buffer(1)]],
    device const float* value      [[buffer(2)]],
    device float* gated_out        [[buffer(3)]],
    constant HcMixParams& p        [[buffer(4)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint2 tg_size2                 [[threads_per_threadgroup]])
{
    const uint tg_size = tg_size2.x;
    const uint c = tg_id.x;
    const uint m = tg_id.y;
    if (c >= p.hc_count || m >= p.seq_len) return;

    const ulong base = ((ulong)m * (ulong)p.hc_count + (ulong)c) * (ulong)p.d;
    const ulong vbase = (ulong)m * (ulong)p.d;

    float local_dot = 0.0f;
    for (uint i = tid; i < p.d; i += tg_size) {
        local_dot += key_norm[base + i] * query_norm[base + i];
    }
    local_dot = simd_sum(local_dot);
    threadgroup float sg_dots[8];
    if (simd_lane == 0u) sg_dots[simd_id] = local_dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint num_sgs = (tg_size + 31u) >> 5;
    float dot_tot = 0.0f;
    for (uint s = 0u; s < num_sgs; ++s) dot_tot += sg_dots[s];

    const float raw_g = dot_tot * rsqrt((float)p.d);
    const float sign_g = (raw_g > 0.0f) ? 1.0f : ((raw_g < 0.0f) ? -1.0f : 0.0f);
    const float g_sig = fast_sigmoid(sqrt(max(fabs(raw_g), 1e-6f)) * sign_g);

    for (uint i = tid; i < p.d; i += tg_size) {
        gated_out[base + i] = g_sig * value[vbase + i];
    }
}

struct PleConvParams {
    uint seq_len;
    uint hc_dim;
    uint k_size;     // 4
    uint dilation;   // 3
    uint state_len;  // (k_size - 1) * dilation = 9
    uint _pad;
};

kernel void qwen4_ple_dilated_conv1d_add(
    device float* hyper            [[buffer(0)]],
    device const float* gated      [[buffer(1)]],
    device const float* conv_in    [[buffer(2)]],
    device const ushort* conv_w    [[buffer(3)]],
    device float* conv_state       [[buffer(4)]],
    constant PleConvParams& p      [[buffer(5)]],
    uint ch                        [[thread_position_in_grid]])
{
    if (ch >= p.hc_dim) return;

    const uint K = p.k_size;
    const uint D = p.dilation;
    const uint SL = p.state_len;
    const uint S = p.seq_len;

    float w[8];
    for (uint t = 0u; t < K; ++t) {
        w[t] = bf16_to_f32(conv_w[(ulong)ch * (ulong)K + (ulong)t]);
    }
    float st[16];
    for (uint i = 0u; i < SL; ++i) {
        st[i] = conv_state[(ulong)i * (ulong)p.hc_dim + (ulong)ch];
    }

    for (uint m = 0u; m < S; ++m) {
        const ulong idx = (ulong)m * (ulong)p.hc_dim + (ulong)ch;
        const float cur = conv_in[idx];
        float acc = 0.0f;
        for (uint t = 0u; t < K - 1u; ++t) {
            const uint tap = t * D;
            const float x_tap = (m >= SL - tap)
                ? conv_in[(ulong)(m - (SL - tap)) * (ulong)p.hc_dim + (ulong)ch]
                : st[tap + m];
            acc += x_tap * w[t];
        }
        acc += cur * w[K - 1u];
        hyper[idx] += gated[idx] + fast_silu(acc);
    }

    for (uint i = 0u; i < SL; ++i) {
        float v;
        if (S >= SL - i) {
            const uint src_m = S - (SL - i);
            v = conv_in[(ulong)src_m * (ulong)p.hc_dim + (ulong)ch];
        } else {
            v = st[i + S];
        }
        conv_state[(ulong)i * (ulong)p.hc_dim + (ulong)ch] = v;
    }
}

kernel void qwen4_ple_dilated_conv1d_add_f16(
    device half* hyper             [[buffer(0)]],
    device const float* gated      [[buffer(1)]],
    device const float* conv_in    [[buffer(2)]],
    device const ushort* conv_w    [[buffer(3)]],
    device float* conv_state       [[buffer(4)]],
    constant PleConvParams& p      [[buffer(5)]],
    uint ch                        [[thread_position_in_grid]])
{
    if (ch >= p.hc_dim) return;

    const uint K = p.k_size;
    const uint D = p.dilation;
    const uint SL = p.state_len;
    const uint S = p.seq_len;

    float w[8];
    for (uint t = 0u; t < K; ++t) {
        w[t] = bf16_to_f32(conv_w[(ulong)ch * (ulong)K + (ulong)t]);
    }
    float st[16];
    for (uint i = 0u; i < SL; ++i) {
        st[i] = conv_state[(ulong)i * (ulong)p.hc_dim + (ulong)ch];
    }

    for (uint m = 0u; m < S; ++m) {
        const ulong idx = (ulong)m * (ulong)p.hc_dim + (ulong)ch;
        const float cur = conv_in[idx];
        float acc = 0.0f;
        for (uint t = 0u; t < K - 1u; ++t) {
            const uint tap = t * D;
            const float x_tap = (m >= SL - tap)
                ? conv_in[(ulong)(m - (SL - tap)) * (ulong)p.hc_dim + (ulong)ch]
                : st[tap + m];
            acc += x_tap * w[t];
        }
        acc += cur * w[K - 1u];
        hyper[idx] = half(clamp(float(hyper[idx]) + gated[idx] + fast_silu(acc), -65504.0f, 65504.0f));
    }

    for (uint i = 0u; i < SL; ++i) {
        float v;
        if (S >= SL - i) {
            const uint src_m = S - (SL - i);
            v = conv_in[(ulong)src_m * (ulong)p.hc_dim + (ulong)ch];
        } else {
            v = st[i + S];
        }
        conv_state[(ulong)i * (ulong)p.hc_dim + (ulong)ch] = v;
    }
}

// Zero-blit M = 2 Ping-Pong PLE dilated conv1d + add:
// - Writes post-step-0 state into `conv_state_cur` (accepted_count == 1)
// - Writes post-step-1 state into `conv_state_alt` (accepted_count == 2)
kernel void qwen4_ple_dilated_conv1d_add_m2_pingpong(
    device float* hyper            [[buffer(0)]],
    device const float* gated      [[buffer(1)]],
    device const float* conv_in    [[buffer(2)]],
    device const ushort* conv_w    [[buffer(3)]],
    device float* conv_state_cur   [[buffer(4)]],
    device float* conv_state_alt   [[buffer(5)]],
    constant PleConvParams& p      [[buffer(6)]],
    uint ch                        [[thread_position_in_grid]])
{
    if (ch >= p.hc_dim) return;

    const uint K = p.k_size;
    const uint D = p.dilation;
    const uint SL = p.state_len;

    const float cur0 = conv_in[(ulong)ch];
    const float cur1 = conv_in[(ulong)p.hc_dim + (ulong)ch];

    float acc0 = cur0 * bf16_to_f32(conv_w[(ulong)ch * (ulong)K + (ulong)(K - 1u)]);
    float acc1 = cur1 * bf16_to_f32(conv_w[(ulong)ch * (ulong)K + (ulong)(K - 1u)]);
    for (uint t = 0u; t < K - 1u; ++t) {
        const float wt = bf16_to_f32(conv_w[(ulong)ch * (ulong)K + (ulong)t]);
        const uint tap = t * D;
        const float x0_tap = conv_state_cur[(ulong)tap * (ulong)p.hc_dim + (ulong)ch];
        const float x1_tap = (tap + 1u < SL)
            ? conv_state_cur[(ulong)(tap + 1u) * (ulong)p.hc_dim + (ulong)ch]
            : cur0;
        acc0 += x0_tap * wt;
        acc1 += x1_tap * wt;
    }

    hyper[(ulong)ch] += gated[(ulong)ch] + fast_silu(acc0);
    hyper[(ulong)p.hc_dim + (ulong)ch] += gated[(ulong)p.hc_dim + (ulong)ch] + fast_silu(acc1);

    // Update conv_state_cur (shift by 1, push cur0) and conv_state_alt (shift by 2, push cur0, cur1)
    for (uint i = 0u; i < SL; ++i) {
        const float v_cur = (i + 1u < SL) ? conv_state_cur[(ulong)(i + 1u) * (ulong)p.hc_dim + (ulong)ch] : cur0;
        const float v_alt = (i + 2u < SL) ? conv_state_cur[(ulong)(i + 2u) * (ulong)p.hc_dim + (ulong)ch]
                          : ((i + 1u < SL) ? cur0 : cur1);
        conv_state_cur[(ulong)i * (ulong)p.hc_dim + (ulong)ch] = v_cur;
        conv_state_alt[(ulong)i * (ulong)p.hc_dim + (ulong)ch] = v_alt;
    }
}

// Zero-blit M = 2..8 Ping-Pong PLE dilated conv1d + add:
// Reads `conv_state_base` READ-ONLY, writes post-step-S state into `conv_state_alt`,
// and saves `conv_in[0..S-1]` into `cap_conv_in` for O(1) accept or exact commit replay.
kernel void qwen4_ple_dilated_conv1d_add_pingpong(
    device float* hyper            [[buffer(0)]],
    device const float* gated      [[buffer(1)]],
    device const float* conv_in    [[buffer(2)]],
    device const ushort* conv_w    [[buffer(3)]],
    device const float* conv_base  [[buffer(4)]],
    device float* conv_alt         [[buffer(5)]],
    device float* cap_conv_in      [[buffer(6)]],
    constant PleConvParams& p      [[buffer(7)]],
    uint ch                        [[thread_position_in_grid]])
{
    if (ch >= p.hc_dim) return;

    const uint K = p.k_size;
    const uint D = p.dilation;
    const uint SL = p.state_len;
    const uint S = p.seq_len;

    float w[8];
    for (uint t = 0u; t < K; ++t) {
        w[t] = bf16_to_f32(conv_w[(ulong)ch * (ulong)K + (ulong)t]);
    }
    float st[16];
    for (uint i = 0u; i < SL; ++i) {
        st[i] = conv_base[(ulong)i * (ulong)p.hc_dim + (ulong)ch];
    }

    for (uint m = 0u; m < S; ++m) {
        const ulong idx = (ulong)m * (ulong)p.hc_dim + (ulong)ch;
        const float cur = conv_in[idx];
        cap_conv_in[idx] = cur;
        float acc = 0.0f;
        for (uint t = 0u; t < K - 1u; ++t) {
            const uint tap = t * D;
            const float x_tap = (m >= SL - tap)
                ? conv_in[(ulong)(m - (SL - tap)) * (ulong)p.hc_dim + (ulong)ch]
                : st[tap + m];
            acc += x_tap * w[t];
        }
        acc += cur * w[K - 1u];
        hyper[idx] += gated[idx] + fast_silu(acc);
    }

    for (uint i = 0u; i < SL; ++i) {
        float v;
        if (S >= SL - i) {
            const uint src_m = S - (SL - i);
            v = conv_in[(ulong)src_m * (ulong)p.hc_dim + (ulong)ch];
        } else {
            v = st[i + S];
        }
        conv_alt[(ulong)i * (ulong)p.hc_dim + (ulong)ch] = v;
    }
}

// Exact PLE conv state commit replay for `acc < M`: shifts `conv_base` by `acc` using `cap_conv_in` into `conv_alt`.
kernel void qwen4_ple_conv_commit_replay(
    device const float* cap_conv_in [[buffer(0)]],
    device const float* conv_base   [[buffer(1)]],
    device float* conv_alt          [[buffer(2)]],
    constant PleConvParams& p       [[buffer(3)]],
    uint ch                         [[thread_position_in_grid]])
{
    if (ch >= p.hc_dim) return;
    const uint SL = p.state_len;
    const uint S = p.seq_len;
    for (uint i = 0u; i < SL; ++i) {
        float v;
        if (S >= SL - i) {
            const uint src_m = S - (SL - i);
            v = cap_conv_in[(ulong)src_m * (ulong)p.hc_dim + (ulong)ch];
        } else {
            v = conv_base[(ulong)(i + S) * (ulong)p.hc_dim + (ulong)ch];
        }
        conv_alt[(ulong)i * (ulong)p.hc_dim + (ulong)ch] = v;
    }
}

struct GdnM2ConvParams {
    uint conv_dim;
    uint kernel_size;
    uint _pad0;
    uint _pad1;
};

// Zero-blit M = 2 Ping-Pong GDN Conv1d + SiLU:
// - Writes post-step-0 state into `conv_state_cur` (accepted_count == 1)
// - Writes post-step-1 state into `conv_state_alt` (accepted_count == 2)
kernel void qwen4_gdn_conv1d_silu_m2_pingpong_f32(
    device const float* qkv_in     [[buffer(0)]],
    device const float* conv_w     [[buffer(1)]],
    device float* conv_state_cur   [[buffer(2)]],
    device float* conv_state_alt   [[buffer(3)]],
    device float* qkv_out          [[buffer(4)]],
    constant GdnM2ConvParams& p    [[buffer(5)]],
    uint c                         [[thread_position_in_grid]])
{
    if (c >= p.conv_dim || p.kernel_size == 0u) return;

    const uint K = p.kernel_size;
    const uint base_w = c * K;
    if (K == 4u) {
        const float4 wv = *reinterpret_cast<device const float4*>(conv_w + base_w);
        const float h0 = conv_state_cur[base_w + 0u];
        const float h1 = conv_state_cur[base_w + 1u];
        const float h2 = conv_state_cur[base_w + 2u];
        const float x0 = qkv_in[c];
        const float x1 = qkv_in[(ulong)p.conv_dim + (ulong)c];

        const float acc0 = ((wv.x * h0 + wv.y * h1) + wv.z * h2) + wv.w * x0;
        const float acc1 = ((wv.x * h1 + wv.y * h2) + wv.z * x0) + wv.w * x1;
        qkv_out[c] = acc0 / (1.0f + exp(-acc0));
        qkv_out[(ulong)p.conv_dim + (ulong)c] = acc1 / (1.0f + exp(-acc1));

        conv_state_cur[base_w + 0u] = h1;
        conv_state_cur[base_w + 1u] = h2;
        conv_state_cur[base_w + 2u] = x0;

        conv_state_alt[base_w + 0u] = h2;
        conv_state_alt[base_w + 1u] = x0;
        conv_state_alt[base_w + 2u] = x1;
        return;
    }

    const uint hist_len = K - 1u;
    const float x0 = qkv_in[c];
    const float x1 = qkv_in[(ulong)p.conv_dim + (ulong)c];
    float acc0 = conv_w[base_w + hist_len] * x0;
    float acc1 = conv_w[base_w + hist_len] * x1;
    for (uint j = 0u; j < hist_len; ++j) {
        const float wj = conv_w[base_w + j];
        const float v0 = conv_state_cur[base_w + j];
        const float v1 = (j + 1u < hist_len) ? conv_state_cur[base_w + j + 1u] : x0;
        acc0 += wj * v0;
        acc1 += wj * v1;
    }
    qkv_out[c] = acc0 / (1.0f + exp(-acc0));
    qkv_out[(ulong)p.conv_dim + (ulong)c] = acc1 / (1.0f + exp(-acc1));

    for (uint j = 0u; j < hist_len; ++j) {
        const float s_cur = (j + 1u < hist_len) ? conv_state_cur[base_w + j + 1u] : x0;
        const float s_alt = (j + 2u < hist_len) ? conv_state_cur[base_w + j + 2u]
                          : ((j + 1u < hist_len) ? x0 : x1);
        conv_state_cur[base_w + j] = s_cur;
        conv_state_alt[base_w + j] = s_alt;
    }
}

struct GdnPrefillConvParams {
    uint conv_dim;
    uint seq_len;
    uint kernel_size;
    uint _pad;
};

// 2D Parallel GDN Conv1d + SiLU for prefill (`seq_len >= 16`):
// Grid: (ceil(conv_dim / 128), ceil(seq_len / 16), 1), TG: (128, 1, 1).
// Each thread processes 16 consecutive timesteps for 1 channel with sliding register window (zero race on `conv_state`!).
kernel void qwen4_gdn_conv1d_silu_prefill_f32(
    device const float* qkv_in     [[buffer(0)]],
    device const float* conv_w     [[buffer(1)]],
    device const float* conv_state [[buffer(2)]],
    device float* qkv_out          [[buffer(3)]],
    constant GdnPrefillConvParams& p [[buffer(4)]],
    uint2 gid                      [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint t0 = gid.y * 16u;
    if (c >= p.conv_dim || t0 >= p.seq_len || p.kernel_size == 0u) return;

    const uint K = p.kernel_size;
    const uint base_w = c * K;
    const uint t_end = min(p.seq_len, t0 + 16u);
    const ulong stride = (ulong)p.conv_dim;

    if (K == 4u) {
        const float4 wv = *reinterpret_cast<device const float4*>(conv_w + base_w);
        float h0 = (t0 >= 3u) ? qkv_in[(ulong)(t0 - 3u) * stride + c] : conv_state[base_w + t0];
        float h1 = (t0 >= 2u) ? qkv_in[(ulong)(t0 - 2u) * stride + c] : conv_state[base_w + t0 + 1u];
        float h2 = (t0 >= 1u) ? qkv_in[(ulong)(t0 - 1u) * stride + c] : conv_state[base_w + 2u];
        for (uint t = t0; t < t_end; ++t) {
            const ulong idx = (ulong)t * stride + c;
            const float x = qkv_in[idx];
            const float acc = ((wv.x * h0 + wv.y * h1) + wv.z * h2) + wv.w * x;
            qkv_out[idx] = acc / (1.0f + exp(-acc));
            h0 = h1;
            h1 = h2;
            h2 = x;
        }
        return;
    }

    const uint hist_len = K - 1u;
    for (uint t = t0; t < t_end; ++t) {
        const ulong idx = (ulong)t * stride + c;
        const float x = qkv_in[idx];
        float acc = conv_w[base_w + hist_len] * x;
        for (uint j = 0u; j < hist_len; ++j) {
            const uint offset = hist_len - j;
            const float v = (t >= offset)
                ? qkv_in[(ulong)(t - offset) * stride + c]
                : conv_state[base_w + j + t];
            acc += conv_w[base_w + j] * v;
        }
        qkv_out[idx] = acc / (1.0f + exp(-acc));
    }
}

// Updates `conv_state` after 2D parallel prefill conv1d (`seq_len >= K - 1`).
kernel void qwen4_gdn_conv1d_state_update_f32(
    device const float* qkv_in     [[buffer(0)]],
    device float* conv_state       [[buffer(1)]],
    constant GdnPrefillConvParams& p [[buffer(2)]],
    uint c                         [[thread_position_in_grid]])
{
    if (c >= p.conv_dim || p.kernel_size <= 1u) return;
    const uint K = p.kernel_size;
    const uint hist_len = K - 1u;
    const uint base_w = c * K;
    const ulong stride = (ulong)p.conv_dim;
    if (p.seq_len >= hist_len) {
        const uint start = p.seq_len - hist_len;
        for (uint j = 0u; j < hist_len; ++j) {
            conv_state[base_w + j] = qkv_in[(ulong)(start + j) * stride + c];
        }
    } else {
        for (uint j = 0u; j < hist_len; ++j) {
            const float v = (j + p.seq_len < hist_len)
                ? conv_state[base_w + j + p.seq_len]
                : qkv_in[(ulong)(j + p.seq_len - hist_len) * stride + c];
            conv_state[base_w + j] = v;
        }
    }
}

struct GdnM2StepParams {
    uint num_k_heads;
    uint num_v_heads;
    uint key_head_dim;
    uint val_head_dim;
    float eps;
    float norm_eps;
    float q_scale;
    uint gate_mode;
};

static inline float q4_stable_softplus_f32(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

// Fused M = 1 Conv1d(K=4)+SiLU + GDN Step for d_k == d_v == 128!
// Race-free: reads `conv_state_in` READ-ONLY and writes `conv_state_out`.
// Kills 30 `gdn_conv1d_silu` dispatches + 30 global barriers on M = 1!
// Preserves exact `(S_col[i] * decay) * sk[i]` expression order!
// Fused M = 1 Conv1d(K=4)+SiLU + 1-Pass Register-Resident GDN Step for d_k == d_v == 128!
// Grid: (num_v_heads, 1, 1), TG: (512, 1, 1) -> 4 k_parts x 128 columns (32 S floats/thread in regs).
// Reads `S` from DRAM ONCE (halving S reads across 30 layers), preserves exact `(S * decay) * sk` order!
kernel void qwen4_gdn_conv_step_m1_hd128_f32(
    device const float* qkv_in         [[buffer(0)]],
    device const float* conv_w         [[buffer(1)]],
    device const float* conv_state_in  [[buffer(2)]],
    device float* conv_state_out       [[buffer(3)]],
    device const float* z_in           [[buffer(4)]],
    device const float* a_in           [[buffer(5)]],
    device const float* b_in           [[buffer(6)]],
    device const float* a_log          [[buffer(7)]],
    device const float* dt_bias        [[buffer(8)]],
    device const float* norm_w         [[buffer(9)]],
    device float* state                [[buffer(10)]],
    device float* out                  [[buffer(11)]],
    constant GdnM2StepParams& p        [[buffer(12)]],
    uint h_v                           [[threadgroup_position_in_grid]],
    uint lid                           [[thread_position_in_threadgroup]],
    uint simd_lane                     [[thread_index_in_simdgroup]],
    uint simd_id                       [[simdgroup_index_in_threadgroup]])
{
    if (h_v >= p.num_v_heads) return;

    const uint col = lid & 127u;
    const uint k_part = lid >> 7; // 0..3 -> 32 rows of S per thread

    threadgroup float sq[128];
    threadgroup float sk[128];
    threadgroup float sv[128];
    threadgroup float red_kv[4][128];
    threadgroup float red_o[4][128];
    threadgroup float sg_q[4];
    threadgroup float sg_k[4];
    threadgroup float sg_o[4];

    if (k_part == 0u) {
        const uint key_dim = p.num_k_heads * 128u;
        const uint gva_ratio = p.num_v_heads / p.num_k_heads;
        const uint h_k = h_v / gva_ratio;
        const bool owns_qk = ((h_v % gva_ratio) == 0u);

        const uint cq = h_k * 128u + col;
        const uint ck = key_dim + h_k * 128u + col;
        const uint cv = 2u * key_dim + h_v * 128u + col;

        // Inline 4-tap conv1d + SiLU on q, k, v channels (race-free read from conv_state_in!)
        const float4 wq = *reinterpret_cast<device const float4*>(conv_w + cq * 4u);
        const float4 wk = *reinterpret_cast<device const float4*>(conv_w + ck * 4u);
        const float4 wv = *reinterpret_cast<device const float4*>(conv_w + cv * 4u);

        const float qh0 = conv_state_in[cq * 4u + 0u], qh1 = conv_state_in[cq * 4u + 1u], qh2 = conv_state_in[cq * 4u + 2u];
        const float kh0 = conv_state_in[ck * 4u + 0u], kh1 = conv_state_in[ck * 4u + 1u], kh2 = conv_state_in[ck * 4u + 2u];
        const float vh0 = conv_state_in[cv * 4u + 0u], vh1 = conv_state_in[cv * 4u + 1u], vh2 = conv_state_in[cv * 4u + 2u];

        const float q_raw = qkv_in[cq], k_raw = qkv_in[ck], v_raw = qkv_in[cv];
        const float qa = ((wq.x * qh0 + wq.y * qh1) + wq.z * qh2) + wq.w * q_raw;
        const float ka = ((wk.x * kh0 + wk.y * kh1) + wk.z * kh2) + wk.w * k_raw;
        const float va = ((wv.x * vh0 + wv.y * vh1) + wv.z * vh2) + wv.w * v_raw;

        const float qv = qa / (1.0f + exp(-qa));
        const float kv = ka / (1.0f + exp(-ka));
        const float vv = va / (1.0f + exp(-va));

        if (owns_qk) {
            conv_state_out[cq * 4u + 0u] = qh1; conv_state_out[cq * 4u + 1u] = qh2; conv_state_out[cq * 4u + 2u] = q_raw;
            conv_state_out[ck * 4u + 0u] = kh1; conv_state_out[ck * 4u + 1u] = kh2; conv_state_out[ck * 4u + 2u] = k_raw;
        }
        conv_state_out[cv * 4u + 0u] = vh1; conv_state_out[cv * 4u + 1u] = vh2; conv_state_out[cv * 4u + 2u] = v_raw;

        const float rq = simd_sum(qv * qv);
        const float rk = simd_sum(kv * kv);
        if (simd_lane == 0u) { sg_q[simd_id] = rq; sg_k[simd_id] = rk; }
        sq[col] = qv;
        sk[col] = kv;
        sv[col] = vv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (k_part == 0u) {
        const float inv_q = rsqrt((sg_q[0] + sg_q[1] + sg_q[2] + sg_q[3]) + p.eps) * p.q_scale;
        const float inv_k = rsqrt((sg_k[0] + sg_k[1] + sg_k[2] + sg_k[3]) + p.eps);
        sq[col] *= inv_q;
        sk[col] *= inv_k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float beta = 1.0f / (1.0f + exp(-b_in[h_v]));
    const float g_val = -exp(a_log[h_v]) * q4_stable_softplus_f32(a_in[h_v] + dt_bias[h_v]);
    const float decay = exp(g_val);

    device float* S_col = state + (ulong)h_v * 16384ul + (ulong)col;
    const uint k0 = k_part * 32u;

    // Single DRAM read of S into compile-time unrolled registers (exact `(S * decay) * sk` order!)
    float s_reg[32];
    float kv_part = 0.0f;
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 32u; ++r) {
        const float sd = S_col[(k0 + r) * 128u] * decay;
        s_reg[r] = sd;
        kv_part += sd * sk[k0 + r];
    }
    red_kv[k_part][col] = kv_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float kv_mem = (red_kv[0][col] + red_kv[1][col]) + (red_kv[2][col] + red_kv[3][col]);
    const float delta_j = (sv[col] - kv_mem) * beta;

    float o_part = 0.0f;
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 32u; ++r) {
        const float s_new = s_reg[r] + sk[k0 + r] * delta_j;
        S_col[(k0 + r) * 128u] = s_new;
        o_part += s_new * sq[k0 + r];
    }
    red_o[k_part][col] = o_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (k_part == 0u) {
        const float o_j = (red_o[0][col] + red_o[1][col]) + (red_o[2][col] + red_o[3][col]);
        const float ro = simd_sum(o_j * o_j);
        if (simd_lane == 0u) sg_o[simd_id] = ro;
        red_kv[0][col] = o_j;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (k_part == 0u) {
        const float o_j = red_kv[0][col];
        const float inv_rms = rsqrt((sg_o[0] + sg_o[1] + sg_o[2] + sg_o[3]) / 128.0f + p.norm_eps);
        const float z_j = z_in[h_v * 128u + col];
        const float gate_z = (p.gate_mode != 0u) ? (1.0f / (1.0f + exp(-z_j))) : (z_j / (1.0f + exp(-z_j)));
        out[h_v * 128u + col] = (o_j * inv_rms * norm_w[col]) * gate_z;
    }
}

// Fused M = 2 Ping-Pong Conv1d(K=4)+SiLU + 2-PASS `S_cur` GDN Step for d_k == d_v == 128!
// - Race-free: reads `conv_state_in` READ-ONLY, writes `conv_state_out0` (step 0) & `conv_state_out1` (step 1).
// - Algebraic 2-pass `S_cur`: cuts `S_cur` DRAM reads IN HALF (-120 MB across 30 layers!) while preserving exact
//   `(S * decay) * sk` expression order!
kernel void qwen4_gdn_conv_step_m2_pingpong_hd128_f32(
    device const float* qkv_in         [[buffer(0)]],
    device const float* conv_w         [[buffer(1)]],
    device const float* conv_state_in  [[buffer(2)]],
    device float* conv_state_out0      [[buffer(3)]],
    device float* conv_state_out1      [[buffer(4)]],
    device const float* z_in           [[buffer(5)]],
    device const float* a_in           [[buffer(6)]],
    device const float* b_in           [[buffer(7)]],
    device const float* a_log          [[buffer(8)]],
    device const float* dt_bias        [[buffer(9)]],
    device const float* norm_w         [[buffer(10)]],
    device float* state_cur            [[buffer(11)]],
    device float* state_alt            [[buffer(12)]],
    device float* out                  [[buffer(13)]],
    constant GdnM2StepParams& p        [[buffer(14)]],
    uint h_v                           [[threadgroup_position_in_grid]],
    uint lid                           [[thread_position_in_threadgroup]],
    uint simd_lane                     [[thread_index_in_simdgroup]],
    uint simd_id                       [[simdgroup_index_in_threadgroup]])
{
    if (h_v >= p.num_v_heads) return;

    const uint key_dim = p.num_k_heads * 128u;
    const uint val_dim = p.num_v_heads * 128u;
    const uint conv_dim = 2u * key_dim + val_dim;
    const uint gva_ratio = p.num_v_heads / p.num_k_heads;
    const uint h_k = h_v / gva_ratio;
    const bool owns_qk = ((h_v % gva_ratio) == 0u);

    const uint cq = h_k * 128u + lid;
    const uint ck = key_dim + h_k * 128u + lid;
    const uint cv = 2u * key_dim + h_v * 128u + lid;

    // Inline 4-tap conv1d + SiLU for BOTH step 0 and step 1!
    const float4 wq = *reinterpret_cast<device const float4*>(conv_w + cq * 4u);
    const float4 wk = *reinterpret_cast<device const float4*>(conv_w + ck * 4u);
    const float4 wv = *reinterpret_cast<device const float4*>(conv_w + cv * 4u);

    const float qh0 = conv_state_in[cq * 4u + 0u], qh1 = conv_state_in[cq * 4u + 1u], qh2 = conv_state_in[cq * 4u + 2u];
    const float kh0 = conv_state_in[ck * 4u + 0u], kh1 = conv_state_in[ck * 4u + 1u], kh2 = conv_state_in[ck * 4u + 2u];
    const float vh0 = conv_state_in[cv * 4u + 0u], vh1 = conv_state_in[cv * 4u + 1u], vh2 = conv_state_in[cv * 4u + 2u];

    const float qr0 = qkv_in[cq], qr1 = qkv_in[(ulong)conv_dim + cq];
    const float kr0 = qkv_in[ck], kr1 = qkv_in[(ulong)conv_dim + ck];
    const float vr0 = qkv_in[cv], vr1 = qkv_in[(ulong)conv_dim + cv];

    const float qa0 = ((wq.x * qh0 + wq.y * qh1) + wq.z * qh2) + wq.w * qr0;
    const float qa1 = ((wq.x * qh1 + wq.y * qh2) + wq.z * qr0) + wq.w * qr1;
    const float ka0 = ((wk.x * kh0 + wk.y * kh1) + wk.z * kh2) + wk.w * kr0;
    const float ka1 = ((wk.x * kh1 + wk.y * kh2) + wk.z * kr0) + wk.w * kr1;
    const float va0 = ((wv.x * vh0 + wv.y * vh1) + wv.z * vh2) + wv.w * vr0;
    const float va1 = ((wv.x * vh1 + wv.y * vh2) + wv.z * vr0) + wv.w * vr1;

    const float qv0 = qa0 / (1.0f + exp(-qa0)), qv1 = qa1 / (1.0f + exp(-qa1));
    const float kv0 = ka0 / (1.0f + exp(-ka0)), kv1 = ka1 / (1.0f + exp(-ka1));
    const float vv0 = va0 / (1.0f + exp(-va0)), vv1 = va1 / (1.0f + exp(-va1));

    if (owns_qk) {
        conv_state_out0[cq * 4u + 0u] = qh1; conv_state_out0[cq * 4u + 1u] = qh2; conv_state_out0[cq * 4u + 2u] = qr0;
        conv_state_out1[cq * 4u + 0u] = qh2; conv_state_out1[cq * 4u + 1u] = qr0; conv_state_out1[cq * 4u + 2u] = qr1;
        conv_state_out0[ck * 4u + 0u] = kh1; conv_state_out0[ck * 4u + 1u] = kh2; conv_state_out0[ck * 4u + 2u] = kr0;
        conv_state_out1[ck * 4u + 0u] = kh2; conv_state_out1[ck * 4u + 1u] = kr0; conv_state_out1[ck * 4u + 2u] = kr1;
    }
    conv_state_out0[cv * 4u + 0u] = vh1; conv_state_out0[cv * 4u + 1u] = vh2; conv_state_out0[cv * 4u + 2u] = vr0;
    conv_state_out1[cv * 4u + 0u] = vh2; conv_state_out1[cv * 4u + 1u] = vr0; conv_state_out1[cv * 4u + 2u] = vr1;

    threadgroup float sq0[128], sk0[128];
    threadgroup float sq1[128], sk1[128];
    threadgroup float sg_red[5][4];

    const float rq0 = simd_sum(qv0 * qv0), rk0 = simd_sum(kv0 * kv0);
    const float rq1 = simd_sum(qv1 * qv1), rk1 = simd_sum(kv1 * kv1);
    if (simd_lane == 0u) {
        sg_red[0][simd_id] = rq0; sg_red[1][simd_id] = rk0;
        sg_red[2][simd_id] = rq1; sg_red[3][simd_id] = rk1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_q0 = rsqrt((sg_red[0][0] + sg_red[0][1] + sg_red[0][2] + sg_red[0][3]) + p.eps) * p.q_scale;
    const float inv_k0 = rsqrt((sg_red[1][0] + sg_red[1][1] + sg_red[1][2] + sg_red[1][3]) + p.eps);
    const float inv_q1 = rsqrt((sg_red[2][0] + sg_red[2][1] + sg_red[2][2] + sg_red[2][3]) + p.eps) * p.q_scale;
    const float inv_k1 = rsqrt((sg_red[3][0] + sg_red[3][1] + sg_red[3][2] + sg_red[3][3]) + p.eps);

    const float k0_n = kv0 * inv_k0;
    const float k1_n = kv1 * inv_k1;
    sq0[lid] = qv0 * inv_q0;
    sk0[lid] = k0_n;
    sq1[lid] = qv1 * inv_q1;
    sk1[lid] = k1_n;

    const float alog_h = a_log[h_v];
    const float dtb_h = dt_bias[h_v];
    const float exp_alog = exp(alog_h);
    const float beta0 = 1.0f / (1.0f + exp(-b_in[h_v]));
    const float beta1 = 1.0f / (1.0f + exp(-b_in[p.num_v_heads + h_v]));
    const float decay0 = exp(-exp_alog * q4_stable_softplus_f32(a_in[h_v] + dtb_h));
    const float decay1 = exp(-exp_alog * q4_stable_softplus_f32(a_in[p.num_v_heads + h_v] + dtb_h));

    const float rk01 = simd_sum((k0_n * decay1) * k1_n);
    if (simd_lane == 0u) sg_red[4][simd_id] = rk01;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float dot_k0_k1 = sg_red[4][0] + sg_red[4][1] + sg_red[4][2] + sg_red[4][3];

    device float* S_cur_col = state_cur + (ulong)h_v * 16384ul + (ulong)lid;
    device float* S_alt_col = state_alt + (ulong)h_v * 16384ul + (ulong)lid;

    // PASS 1 (single read of S_cur): compute BOTH `kv_mem0` and `s0_k1` -> BOTH `delta0` and `delta1`!
    float kv_mem0 = 0.0f;
    float s0_k1 = 0.0f;
    for (uint i = 0u; i < 128u; i += 4u) {
        const float sc0 = S_cur_col[(i + 0u) * 128u] * decay0;
        const float sc1 = S_cur_col[(i + 1u) * 128u] * decay0;
        const float sc2 = S_cur_col[(i + 2u) * 128u] * decay0;
        const float sc3 = S_cur_col[(i + 3u) * 128u] * decay0;
        kv_mem0 += sc0 * sk0[i + 0u] + sc1 * sk0[i + 1u] + sc2 * sk0[i + 2u] + sc3 * sk0[i + 3u];
        s0_k1 += (sc0 * decay1) * sk1[i + 0u] + (sc1 * decay1) * sk1[i + 1u]
               + (sc2 * decay1) * sk1[i + 2u] + (sc3 * decay1) * sk1[i + 3u];
    }
    const float delta0 = (vv0 - kv_mem0) * beta0;
    const float kv_mem1 = s0_k1 + delta0 * dot_k0_k1;
    const float delta1 = (vv1 - kv_mem1) * beta1;

    // PASS 2 (single read of S_cur, writes S_cur & S_alt, accumulates BOTH o0 & o1!)
    float o0 = 0.0f, o1 = 0.0f;
    for (uint i = 0u; i < 128u; i += 4u) {
        const float s0_0 = S_cur_col[(i + 0u) * 128u] * decay0 + sk0[i + 0u] * delta0;
        const float s0_1 = S_cur_col[(i + 1u) * 128u] * decay0 + sk0[i + 1u] * delta0;
        const float s0_2 = S_cur_col[(i + 2u) * 128u] * decay0 + sk0[i + 2u] * delta0;
        const float s0_3 = S_cur_col[(i + 3u) * 128u] * decay0 + sk0[i + 3u] * delta0;

        const float s1_0 = s0_0 * decay1 + sk1[i + 0u] * delta1;
        const float s1_1 = s0_1 * decay1 + sk1[i + 1u] * delta1;
        const float s1_2 = s0_2 * decay1 + sk1[i + 2u] * delta1;
        const float s1_3 = s0_3 * decay1 + sk1[i + 3u] * delta1;

        S_cur_col[(i + 0u) * 128u] = s0_0;
        S_cur_col[(i + 1u) * 128u] = s0_1;
        S_cur_col[(i + 2u) * 128u] = s0_2;
        S_cur_col[(i + 3u) * 128u] = s0_3;

        S_alt_col[(i + 0u) * 128u] = s1_0;
        S_alt_col[(i + 1u) * 128u] = s1_1;
        S_alt_col[(i + 2u) * 128u] = s1_2;
        S_alt_col[(i + 3u) * 128u] = s1_3;

        o0 += s0_0 * sq0[i + 0u] + s0_1 * sq0[i + 1u] + s0_2 * sq0[i + 2u] + s0_3 * sq0[i + 3u];
        o1 += s1_0 * sq1[i + 0u] + s1_1 * sq1[i + 1u] + s1_2 * sq1[i + 2u] + s1_3 * sq1[i + 3u];
    }

    const float ro0 = simd_sum(o0 * o0);
    const float ro1 = simd_sum(o1 * o1);
    if (simd_lane == 0u) { sg_red[0][simd_id] = ro0; sg_red[1][simd_id] = ro1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms0 = rsqrt((sg_red[0][0] + sg_red[0][1] + sg_red[0][2] + sg_red[0][3]) / 128.0f + p.norm_eps);
    const float inv_rms1 = rsqrt((sg_red[1][0] + sg_red[1][1] + sg_red[1][2] + sg_red[1][3]) / 128.0f + p.norm_eps);
    const float nw = norm_w[lid];
    const float z0 = z_in[h_v * 128u + lid];
    const float z1 = z_in[val_dim + h_v * 128u + lid];
    const float g0 = (p.gate_mode != 0u) ? (1.0f / (1.0f + exp(-z0))) : (z0 / (1.0f + exp(-z0)));
    const float g1 = (p.gate_mode != 0u) ? (1.0f / (1.0f + exp(-z1))) : (z1 / (1.0f + exp(-z1)));
    out[h_v * 128u + lid] = (o0 * inv_rms0 * nw) * g0;
    out[val_dim + h_v * 128u + lid] = (o1 * inv_rms1 * nw) * g1;
}

// Zero-blit M = 2 Ping-Pong GDN Step for d_k == d_v == 128 (preserves exact `(s * decay) * sk` order!).
// Writes post-step-0 state to `state_cur` and post-step-1 state to `state_alt`.
kernel void qwen4_gdn_step_m2_pingpong_hd128_f32(
    device const float* qkv_conv [[buffer(0)]],
    device const float* z_in     [[buffer(1)]],
    device const float* a_in     [[buffer(2)]],
    device const float* b_in     [[buffer(3)]],
    device const float* a_log    [[buffer(4)]],
    device const float* dt_bias  [[buffer(5)]],
    device const float* norm_w   [[buffer(6)]],
    device float* state_cur      [[buffer(7)]],
    device float* state_alt      [[buffer(8)]],
    device float* out            [[buffer(9)]],
    constant GdnM2StepParams& p  [[buffer(10)]],
    uint h_v                     [[threadgroup_position_in_grid]],
    uint lid                     [[thread_position_in_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    if (h_v >= p.num_v_heads) return;

    const uint key_dim = p.num_k_heads * 128u;
    const uint val_dim = p.num_v_heads * 128u;
    const uint conv_dim = 2u * key_dim + val_dim;
    const uint gva_ratio = p.num_v_heads / p.num_k_heads;
    const uint h_k = h_v / gva_ratio;

    device float* S_cur_col = state_cur + (ulong)h_v * 16384ul + (ulong)lid;
    device float* S_alt_col = state_alt + (ulong)h_v * 16384ul + (ulong)lid;

    threadgroup float sq[128];
    threadgroup float sk[128];
    threadgroup float sg_q[4];
    threadgroup float sg_k[4];
    threadgroup float sg_o[4];

    const float alog_h = a_log[h_v];
    const float dtb_h = dt_bias[h_v];
    const float nw_col = norm_w[lid];

    // Step t = 0: read S_cur -> write S_cur
    {
        const device float* q_ptr = qkv_conv + h_k * 128u;
        const device float* k_ptr = qkv_conv + key_dim + h_k * 128u;
        const device float* v_ptr = qkv_conv + 2u * key_dim + h_v * 128u;
        const device float* z_ptr = z_in + h_v * 128u;
        device float* out_h = out + h_v * 128u;

        const float qv = q_ptr[lid];
        const float kv = k_ptr[lid];
        const float rq = simd_sum(qv * qv);
        const float rk = simd_sum(kv * kv);
        if (simd_lane == 0u) { sg_q[simd_id] = rq; sg_k[simd_id] = rk; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_q = rsqrt((sg_q[0] + sg_q[1] + sg_q[2] + sg_q[3]) + p.eps) * p.q_scale;
        const float inv_k = rsqrt((sg_k[0] + sg_k[1] + sg_k[2] + sg_k[3]) + p.eps);
        sq[lid] = qv * inv_q;
        sk[lid] = kv * inv_k;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float beta = 1.0f / (1.0f + exp(-b_in[h_v]));
        const float g_val = -exp(alog_h) * q4_stable_softplus_f32(a_in[h_v] + dtb_h);
        const float decay = exp(g_val);

        float kv_mem = 0.0f;
        for (uint i = 0u; i < 128u; i += 4u) {
            kv_mem += (S_cur_col[(i + 0u) * 128u] * decay) * sk[i + 0u];
            kv_mem += (S_cur_col[(i + 1u) * 128u] * decay) * sk[i + 1u];
            kv_mem += (S_cur_col[(i + 2u) * 128u] * decay) * sk[i + 2u];
            kv_mem += (S_cur_col[(i + 3u) * 128u] * decay) * sk[i + 3u];
        }
        const float delta_j = (v_ptr[lid] - kv_mem) * beta;

        float o_j = 0.0f;
        for (uint i = 0u; i < 128u; i += 4u) {
            const float s0 = S_cur_col[(i + 0u) * 128u] * decay + sk[i + 0u] * delta_j;
            const float s1 = S_cur_col[(i + 1u) * 128u] * decay + sk[i + 1u] * delta_j;
            const float s2 = S_cur_col[(i + 2u) * 128u] * decay + sk[i + 2u] * delta_j;
            const float s3 = S_cur_col[(i + 3u) * 128u] * decay + sk[i + 3u] * delta_j;
            S_cur_col[(i + 0u) * 128u] = s0;
            S_cur_col[(i + 1u) * 128u] = s1;
            S_cur_col[(i + 2u) * 128u] = s2;
            S_cur_col[(i + 3u) * 128u] = s3;
            o_j += s0 * sq[i + 0u];
            o_j += s1 * sq[i + 1u];
            o_j += s2 * sq[i + 2u];
            o_j += s3 * sq[i + 3u];
        }

        const float ro = simd_sum(o_j * o_j);
        if (simd_lane == 0u) sg_o[simd_id] = ro;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_rms = rsqrt((sg_o[0] + sg_o[1] + sg_o[2] + sg_o[3]) / 128.0f + p.norm_eps);
        const float z_j = z_ptr[lid];
        const float gate_z = (p.gate_mode != 0u) ? (1.0f / (1.0f + exp(-z_j))) : (z_j / (1.0f + exp(-z_j)));
        out_h[lid] = (o_j * inv_rms * nw_col) * gate_z;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Step t = 1: read S_cur (hot in L1/L2!) -> write S_alt
    {
        const device float* qkv_t = qkv_conv + conv_dim;
        const device float* q_ptr = qkv_t + h_k * 128u;
        const device float* k_ptr = qkv_t + key_dim + h_k * 128u;
        const device float* v_ptr = qkv_t + 2u * key_dim + h_v * 128u;
        const device float* z_ptr = z_in + val_dim + h_v * 128u;
        device float* out_h = out + val_dim + h_v * 128u;

        const float qv = q_ptr[lid];
        const float kv = k_ptr[lid];
        const float rq = simd_sum(qv * qv);
        const float rk = simd_sum(kv * kv);
        if (simd_lane == 0u) { sg_q[simd_id] = rq; sg_k[simd_id] = rk; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_q = rsqrt((sg_q[0] + sg_q[1] + sg_q[2] + sg_q[3]) + p.eps) * p.q_scale;
        const float inv_k = rsqrt((sg_k[0] + sg_k[1] + sg_k[2] + sg_k[3]) + p.eps);
        sq[lid] = qv * inv_q;
        sk[lid] = kv * inv_k;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float beta = 1.0f / (1.0f + exp(-b_in[p.num_v_heads + h_v]));
        const float g_val = -exp(alog_h) * q4_stable_softplus_f32(a_in[p.num_v_heads + h_v] + dtb_h);
        const float decay = exp(g_val);

        float kv_mem = 0.0f;
        for (uint i = 0u; i < 128u; i += 4u) {
            kv_mem += (S_cur_col[(i + 0u) * 128u] * decay) * sk[i + 0u];
            kv_mem += (S_cur_col[(i + 1u) * 128u] * decay) * sk[i + 1u];
            kv_mem += (S_cur_col[(i + 2u) * 128u] * decay) * sk[i + 2u];
            kv_mem += (S_cur_col[(i + 3u) * 128u] * decay) * sk[i + 3u];
        }
        const float delta_j = (v_ptr[lid] - kv_mem) * beta;

        float o_j = 0.0f;
        for (uint i = 0u; i < 128u; i += 4u) {
            const float s0 = S_cur_col[(i + 0u) * 128u] * decay + sk[i + 0u] * delta_j;
            const float s1 = S_cur_col[(i + 1u) * 128u] * decay + sk[i + 1u] * delta_j;
            const float s2 = S_cur_col[(i + 2u) * 128u] * decay + sk[i + 2u] * delta_j;
            const float s3 = S_cur_col[(i + 3u) * 128u] * decay + sk[i + 3u] * delta_j;
            S_alt_col[(i + 0u) * 128u] = s0;
            S_alt_col[(i + 1u) * 128u] = s1;
            S_alt_col[(i + 2u) * 128u] = s2;
            S_alt_col[(i + 3u) * 128u] = s3;
            o_j += s0 * sq[i + 0u];
            o_j += s1 * sq[i + 1u];
            o_j += s2 * sq[i + 2u];
            o_j += s3 * sq[i + 3u];
        }

        const float ro = simd_sum(o_j * o_j);
        if (simd_lane == 0u) sg_o[simd_id] = ro;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_rms = rsqrt((sg_o[0] + sg_o[1] + sg_o[2] + sg_o[3]) / 128.0f + p.norm_eps);
        const float z_j = z_ptr[lid];
        const float gate_z = (p.gate_mode != 0u) ? (1.0f / (1.0f + exp(-z_j))) : (z_j / (1.0f + exp(-z_j)));
        out_h[lid] = (o_j * inv_rms * nw_col) * gate_z;
    }
}

// Generic zero-blit M = 2 Ping-Pong GDN Step for arbitrary d_k, d_v <= 256 (used by tiny tests with dk=dv=64).
kernel void qwen4_gdn_step_m2_pingpong_f32(
    device const float* qkv_conv [[buffer(0)]],
    device const float* z_in     [[buffer(1)]],
    device const float* a_in     [[buffer(2)]],
    device const float* b_in     [[buffer(3)]],
    device const float* a_log    [[buffer(4)]],
    device const float* dt_bias  [[buffer(5)]],
    device const float* norm_w   [[buffer(6)]],
    device float* state_cur      [[buffer(7)]],
    device float* state_alt      [[buffer(8)]],
    device float* out            [[buffer(9)]],
    constant GdnM2StepParams& p  [[buffer(10)]],
    uint h_v                     [[threadgroup_position_in_grid]],
    uint lid                     [[thread_position_in_threadgroup]],
    uint tg_size                 [[threads_per_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    if (h_v >= p.num_v_heads) return;

    const uint d_k = p.key_head_dim;
    const uint d_v = p.val_head_dim;
    const uint key_dim = p.num_k_heads * d_k;
    const uint val_dim = p.num_v_heads * d_v;
    const uint conv_dim = 2u * key_dim + val_dim;
    const uint gva_ratio = p.num_v_heads / p.num_k_heads;
    const uint h_k = h_v / gva_ratio;
    const uint num_sg = (tg_size + 31u) >> 5;

    device float* S_cur = state_cur + (ulong)h_v * (ulong)d_k * (ulong)d_v;
    device float* S_alt = state_alt + (ulong)h_v * (ulong)d_k * (ulong)d_v;

    threadgroup float sq[256];
    threadgroup float sk[256];
    threadgroup float red_q[8];
    threadgroup float red_k[8];
    threadgroup float red_o[8];

    const float alog_h = a_log[h_v];
    const float dtb_h = dt_bias[h_v];

    for (uint step = 0u; step < 2u; ++step) {
        const device float* qkv_t = qkv_conv + (ulong)step * (ulong)conv_dim;
        const device float* q_ptr = qkv_t + h_k * d_k;
        const device float* k_ptr = qkv_t + key_dim + h_k * d_k;
        const device float* v_ptr = qkv_t + 2u * key_dim + h_v * d_v;
        const device float* z_ptr = z_in + (ulong)step * (ulong)val_dim + h_v * d_v;
        device float* out_h = out + (ulong)step * (ulong)val_dim + h_v * d_v;
        device float* S_dst = (step == 0u) ? S_cur : S_alt;

        float lq = 0.0f, lk = 0.0f;
        for (uint i = lid; i < d_k; i += tg_size) {
            const float qv = q_ptr[i];
            const float kv = k_ptr[i];
            sq[i] = qv;
            sk[i] = kv;
            lq += qv * qv;
            lk += kv * kv;
        }
        const float rq = simd_sum(lq);
        const float rk = simd_sum(lk);
        if (simd_lane == 0u) { red_q[simd_id] = rq; red_k[simd_id] = rk; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tq = 0.0f, tk = 0.0f;
        for (uint s = 0u; s < num_sg; ++s) { tq += red_q[s]; tk += red_k[s]; }
        const float inv_q = rsqrt(tq + p.eps) * p.q_scale;
        const float inv_k = rsqrt(tk + p.eps);
        for (uint i = lid; i < d_k; i += tg_size) {
            sq[i] *= inv_q;
            sk[i] *= inv_k;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float beta = 1.0f / (1.0f + exp(-b_in[step * p.num_v_heads + h_v]));
        const float g_val = -exp(alog_h) * q4_stable_softplus_f32(a_in[step * p.num_v_heads + h_v] + dtb_h);
        const float decay = exp(g_val);

        float lo = 0.0f;
        for (uint j = lid; j < d_v; j += tg_size) {
            float kv_mem = 0.0f;
            for (uint i = 0u; i < d_k; ++i) {
                kv_mem += (S_cur[i * d_v + j] * decay) * sk[i];
            }
            const float delta_j = (v_ptr[j] - kv_mem) * beta;
            float o_j = 0.0f;
            for (uint i = 0u; i < d_k; ++i) {
                const float s_new = S_cur[i * d_v + j] * decay + sk[i] * delta_j;
                S_dst[i * d_v + j] = s_new;
                o_j += s_new * sq[i];
            }
            out_h[j] = o_j;
            lo += o_j * o_j;
        }
        const float ro = simd_sum(lo);
        if (simd_lane == 0u) red_o[simd_id] = ro;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float to = 0.0f;
        for (uint s = 0u; s < num_sg; ++s) to += red_o[s];
        const float inv_rms = rsqrt(to / (float)d_v + p.norm_eps);
        for (uint j = lid; j < d_v; j += tg_size) {
            const float z_j = z_ptr[j];
            const float gate_z = (p.gate_mode != 0u) ? (1.0f / (1.0f + exp(-z_j))) : (z_j / (1.0f + exp(-z_j)));
            out_h[j] = (out_h[j] * inv_rms * norm_w[j]) * gate_z;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct GdnMultiStepParams {
    uint seq_len;
    uint num_k_heads;
    uint num_v_heads;
    uint key_head_dim;
    uint val_head_dim;
    float eps;
    float norm_eps;
    float q_scale;
    uint gate_mode;
    uint conv_kernel_size;
    uint _pad0;
    uint _pad1;
};

// Exact GDN Conv1d state commit replay for `acc in 1..8`:
// Reads `conv_base` READ-ONLY, shifts by `p.seq_len` using `cap_qkv_in`, writes `conv_alt`.
kernel void qwen4_gdn_conv_commit_replay_f32(
    device const float* cap_qkv_in   [[buffer(0)]],
    device const float* conv_base    [[buffer(1)]],
    device float* conv_alt           [[buffer(2)]],
    constant GdnPrefillConvParams& p [[buffer(3)]],
    uint c                           [[thread_position_in_grid]])
{
    if (c >= p.conv_dim || p.kernel_size <= 1u) return;
    const uint K = p.kernel_size;
    const uint hist_len = K - 1u;
    const uint base_w = c * K;
    const ulong stride = (ulong)p.conv_dim;
    if (p.seq_len >= hist_len) {
        const uint start = p.seq_len - hist_len;
        for (uint j = 0u; j < hist_len; ++j) {
            conv_alt[base_w + j] = cap_qkv_in[(ulong)(start + j) * stride + c];
        }
    } else {
        for (uint j = 0u; j < hist_len; ++j) {
            const float v = (j + p.seq_len < hist_len)
                ? conv_base[base_w + j + p.seq_len]
                : cap_qkv_in[(ulong)(j + p.seq_len - hist_len) * stride + c];
            conv_alt[base_w + j] = v;
        }
    }
}

// Generic M = 2..8 Ping-Pong GDN Conv1d + SiLU (used with non-hd128 fallback):
// Reads `conv_base` READ-ONLY, writes `conv_alt` (post-step-M), `qkv_out`, and `cap_qkv_in`.
kernel void qwen4_gdn_conv1d_silu_multi_pingpong_f32(
    device const float* qkv_in       [[buffer(0)]],
    device const float* conv_w       [[buffer(1)]],
    device const float* conv_base    [[buffer(2)]],
    device float* conv_alt           [[buffer(3)]],
    device float* qkv_out            [[buffer(4)]],
    device float* cap_qkv_in         [[buffer(5)]],
    constant GdnPrefillConvParams& p [[buffer(6)]],
    uint c                           [[thread_position_in_grid]])
{
    if (c >= p.conv_dim || p.kernel_size == 0u || p.seq_len == 0u || p.seq_len > 16u) return;
    const uint K = p.kernel_size;
    const uint hist_len = K - 1u;
    const uint base_w = c * K;
    const ulong stride = (ulong)p.conv_dim;

    float hist[8];
    for (uint j = 0u; j < hist_len; ++j) {
        hist[j] = conv_base[base_w + j];
    }
    float w[8];
    for (uint j = 0u; j < K; ++j) {
        w[j] = conv_w[base_w + j];
    }

    for (uint t = 0u; t < p.seq_len; ++t) {
        const ulong idx = (ulong)t * stride + c;
        const float x = qkv_in[idx];
        cap_qkv_in[idx] = x;
        float acc = 0.0f;
        for (uint j = 0u; j < hist_len; ++j) {
            acc += w[j] * hist[j];
        }
        acc += w[hist_len] * x;
        qkv_out[idx] = acc / (1.0f + exp(-acc));
        for (uint j = 0u; j + 1u < hist_len; ++j) {
            hist[j] = hist[j + 1u];
        }
        if (hist_len > 0u) hist[hist_len - 1u] = x;
    }

    for (uint j = 0u; j < hist_len; ++j) {
        conv_alt[base_w + j] = hist[j];
    }
}

// 128-TG dv-split 1-Pass Register-Resident M = 1 Conv1d(K=4)+SiLU + GDN Step (hd == 128)!
// Grid: (num_v_heads * 4, 1, 1), TG: (128, 1, 1) -> 4 k_parts x 32 cols (32 S floats/thread in regs!).
// - Saturates 100% of 40 cores (128 TGs vs 16 TGs paired-head!).
// - Reads `S` from DRAM ONCE (eliminating +60 MiB/tok double-read regression!).
// - Supports optional fused in-register pending SSM replay (`p.seq_len` = replay_acc in 0..16),
//   eliminating 30 `gdn_commit_replay` dispatches + 120 MiB SSM traffic on partial-accept -> M=1!
// - Outputs raw `o_j` to `raw_out`; RMSNorm + Gate(z) + FWHT-256 fuse into `qwen4_h8_mv_hc_inject_gdn_norm_inline_f32`!
kernel void qwen4_gdn_conv_step_m1_hd128_dvsplit_f32(
    device const float* qkv_in         [[buffer(0)]],
    device const float* conv_w         [[buffer(1)]],
    device const float* conv_state_in  [[buffer(2)]],
    device float* conv_state_out       [[buffer(3)]],
    device const float* a_in           [[buffer(4)]],
    device const float* b_in           [[buffer(5)]],
    device const float* a_log          [[buffer(6)]],
    device const float* dt_bias        [[buffer(7)]],
    device float* state                [[buffer(8)]],
    device float* raw_out              [[buffer(9)]],
    device const float* rep_sk         [[buffer(10)]],
    device const float* rep_delta      [[buffer(11)]],
    device const float* rep_decay      [[buffer(12)]],
    constant GdnMultiStepParams& p     [[buffer(13)]],
    uint tg_id                         [[threadgroup_position_in_grid]],
    uint lid                           [[thread_position_in_threadgroup]],
    uint simd_lane                     [[thread_index_in_simdgroup]],
    uint simd_id                       [[simdgroup_index_in_threadgroup]])
{
    const uint h_v = tg_id >> 2;
    const uint dv_tile = tg_id & 3u;
    if (h_v >= p.num_v_heads) return;

    const uint local_col = lid & 31u;
    const uint k_part = lid >> 5; // 0..3 -> 32 rows of S per thread
    const uint col = dv_tile * 32u + local_col;

    const uint key_dim = p.num_k_heads * 128u;
    const uint gva_ratio = p.num_v_heads / p.num_k_heads;
    const uint h_k = h_v / gva_ratio;
    const bool owns_qk = ((h_v % gva_ratio) == 0u) && (dv_tile == 0u);

    threadgroup float sq[128];
    threadgroup float sk[128];
    threadgroup float sv[32];
    threadgroup float red_kv[4][32];
    threadgroup float red_o[4][32];
    threadgroup float sg_q[4];
    threadgroup float sg_k[4];

    // ALL 128 threads compute q[0..127] and k[0..127] conv1d+SiLU+L2 norm (100% active!)
    {
        const uint cq = h_k * 128u + lid;
        const uint ck = key_dim + h_k * 128u + lid;
        const float4 wq = *reinterpret_cast<device const float4*>(conv_w + cq * 4u);
        const float4 wk = *reinterpret_cast<device const float4*>(conv_w + ck * 4u);
        const float qh0 = conv_state_in[cq * 4u + 0u], qh1 = conv_state_in[cq * 4u + 1u], qh2 = conv_state_in[cq * 4u + 2u];
        const float kh0 = conv_state_in[ck * 4u + 0u], kh1 = conv_state_in[ck * 4u + 1u], kh2 = conv_state_in[ck * 4u + 2u];
        const float q_raw = qkv_in[cq], k_raw = qkv_in[ck];
        const float qa = ((wq.x * qh0 + wq.y * qh1) + wq.z * qh2) + wq.w * q_raw;
        const float ka = ((wk.x * kh0 + wk.y * kh1) + wk.z * kh2) + wk.w * k_raw;
        const float qv = qa / (1.0f + exp(-qa));
        const float kv = ka / (1.0f + exp(-ka));
        if (owns_qk) {
            conv_state_out[cq * 4u + 0u] = qh1; conv_state_out[cq * 4u + 1u] = qh2; conv_state_out[cq * 4u + 2u] = q_raw;
            conv_state_out[ck * 4u + 0u] = kh1; conv_state_out[ck * 4u + 1u] = kh2; conv_state_out[ck * 4u + 2u] = k_raw;
        }
        const float rq = simd_sum(qv * qv);
        const float rk = simd_sum(kv * kv);
        if (simd_lane == 0u) { sg_q[simd_id] = rq; sg_k[simd_id] = rk; }
        sq[lid] = qv;
        sk[lid] = kv;
    }

    if (k_part == 0u) {
        const uint cv = 2u * key_dim + h_v * 128u + col;
        const float4 wv = *reinterpret_cast<device const float4*>(conv_w + cv * 4u);
        const float vh0 = conv_state_in[cv * 4u + 0u], vh1 = conv_state_in[cv * 4u + 1u], vh2 = conv_state_in[cv * 4u + 2u];
        const float v_raw = qkv_in[cv];
        const float va = ((wv.x * vh0 + wv.y * vh1) + wv.z * vh2) + wv.w * v_raw;
        conv_state_out[cv * 4u + 0u] = vh1; conv_state_out[cv * 4u + 1u] = vh2; conv_state_out[cv * 4u + 2u] = v_raw;
        sv[local_col] = va / (1.0f + exp(-va));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        const float inv_q = rsqrt((sg_q[0] + sg_q[1] + sg_q[2] + sg_q[3]) + p.eps) * p.q_scale;
        const float inv_k = rsqrt((sg_k[0] + sg_k[1] + sg_k[2] + sg_k[3]) + p.eps);
        sq[lid] *= inv_q;
        sk[lid] *= inv_k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float beta = 1.0f / (1.0f + exp(-b_in[h_v]));
    const float g_val = -exp(a_log[h_v]) * q4_stable_softplus_f32(a_in[h_v] + dt_bias[h_v]);
    const float decay = exp(g_val);

    device float* S_col = state + (ulong)h_v * 16384ul + (ulong)col;
    const uint k0 = k_part * 32u;
    const uint replay_acc = p.seq_len;

    float s_reg[32];
    float kv_part = 0.0f;
    if (replay_acc == 0u) {
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 32u; ++r) {
            const float sd = S_col[(k0 + r) * 128u] * decay;
            s_reg[r] = sd;
            kv_part += sd * sk[k0 + r];
        }
    } else {
        float r_del[16];
        float r_dec[16];
        for (uint t = 0u; t < replay_acc; ++t) {
            r_del[t] = rep_delta[((ulong)t * (ulong)p.num_v_heads + (ulong)h_v) * 128ul + (ulong)col];
            r_dec[t] = rep_decay[(ulong)t * (ulong)p.num_v_heads + (ulong)h_v];
        }
        for (uint r = 0u; r < 32u; ++r) {
            float s = S_col[(k0 + r) * 128u];
            for (uint t = 0u; t < replay_acc; ++t) {
                const float rsk = rep_sk[((ulong)t * (ulong)p.num_k_heads + (ulong)h_k) * 128ul + (ulong)(k0 + r)];
                s = s * r_dec[t] + rsk * r_del[t];
            }
            const float sd = s * decay;
            s_reg[r] = sd;
            kv_part += sd * sk[k0 + r];
        }
    }
    red_kv[k_part][local_col] = kv_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float kv_mem = (red_kv[0][local_col] + red_kv[1][local_col]) + (red_kv[2][local_col] + red_kv[3][local_col]);
    const float delta_j = (sv[local_col] - kv_mem) * beta;

    float o_part = 0.0f;
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 32u; ++r) {
        const float s_new = s_reg[r] + sk[k0 + r] * delta_j;
        S_col[(k0 + r) * 128u] = s_new;
        o_part += s_new * sq[k0 + r];
    }
    red_o[k_part][local_col] = o_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (k_part == 0u) {
        raw_out[h_v * 128u + col] = (red_o[0][local_col] + red_o[1][local_col]) + (red_o[2][local_col] + red_o[3][local_col]);
    }
}

// Single-Read Multi-Token (M = 1..16) Ping-Pong Fused Conv1d(K=4)+SiLU + 1-Pass Register-Resident GDN Step (hd == 128)!
// Grid: (num_v_heads, 1, 1), TG: (512, 1, 1) -> 4 k_parts x 128 cols (32 S floats/thread in regs!).
// - Reads `state_base` ONCE from DRAM (saves 60 MiB/verify step vs old 2-pass kernel!).
// - Supports optional fused in-register pending SSM replay (`p._pad0 = replay_acc in 0..16`):
//   updates `state_base` to post-replay `S_N` and writes `state_alt` = `S_{N+1, M}` with ZERO separate replay dispatch!
template <uint MAX_M>
struct GdnMultiHd128Shared {
    float sq[MAX_M][128];
    float sk[MAX_M][128];
    float sv[MAX_M][128];
    float sg_red_qk[MAX_M][2][4];
    float kk_sg[(MAX_M > 1u) ? ((MAX_M * (MAX_M - 1u)) >> 1) : 1u][4];
    float red_part[4][128];
    float tg_decay[MAX_M];
    float tg_beta[MAX_M];
};

template <uint FIXED_M, uint SH_M>
static inline void qwen4_gdn_conv_step_multi_pingpong_hd128_impl(
    device const float* qkv_in,
    device const float* conv_w,
    device const float* conv_base,
    device float* conv_alt,
    device const float* z_in,
    device const float* a_in,
    device const float* b_in,
    device const float* a_log,
    device const float* dt_bias,
    device const float* norm_w,
    device float* state_base,
    device float* state_alt,
    device float* out,
    device float* cap_qkv_in,
    device float* cap_sk,
    device float* cap_delta,
    device float* cap_decay,
    device const float* rep_sk,
    device const float* rep_delta,
    device const float* rep_decay,
    constant GdnMultiStepParams& p,
    threadgroup GdnMultiHd128Shared<SH_M>& sh,
    uint h_v,
    uint lid,
    uint simd_lane,
    uint simd_id)
{
    const uint col = lid & 127u;
    const uint k_part = lid >> 7; // 0..3 -> 32 rows of S per thread
    const uint local_sg = col >> 5; // 0..3
    const uint key_dim = p.num_k_heads * 128u;
    const uint val_dim = p.num_v_heads * 128u;
    const uint conv_dim = 2u * key_dim + val_dim;
    const uint gva_ratio = p.num_v_heads / p.num_k_heads;
    const uint h_k = h_v / gva_ratio;
    const bool owns_qk = ((h_v % gva_ratio) == 0u);

    if (k_part == 0u) {
        const uint cq = h_k * 128u + col;
        const uint ck = key_dim + h_k * 128u + col;
        const uint cv = 2u * key_dim + h_v * 128u + col;

        const float4 wq = *reinterpret_cast<device const float4*>(conv_w + cq * 4u);
        const float4 wk = *reinterpret_cast<device const float4*>(conv_w + ck * 4u);
        const float4 wv = *reinterpret_cast<device const float4*>(conv_w + cv * 4u);

        float qh0 = conv_base[cq * 4u + 0u], qh1 = conv_base[cq * 4u + 1u], qh2 = conv_base[cq * 4u + 2u];
        float kh0 = conv_base[ck * 4u + 0u], kh1 = conv_base[ck * 4u + 1u], kh2 = conv_base[ck * 4u + 2u];
        float vh0 = conv_base[cv * 4u + 0u], vh1 = conv_base[cv * 4u + 1u], vh2 = conv_base[cv * 4u + 2u];

        const float alog_h = a_log[h_v];
        const float dtb_h = dt_bias[h_v];
        const float exp_alog = exp(alog_h);

        #pragma clang loop unroll(full)
        for (uint t = 0u; t < FIXED_M; ++t) {
            const ulong row_off = (ulong)t * (ulong)conv_dim;
            const float qr = qkv_in[row_off + cq];
            const float kr = qkv_in[row_off + ck];
            const float vr = qkv_in[row_off + cv];

            if (t + 1u < FIXED_M) {
                if (owns_qk) {
                    cap_qkv_in[row_off + cq] = qr;
                    cap_qkv_in[row_off + ck] = kr;
                }
                cap_qkv_in[row_off + cv] = vr;
            }

            const float qa = ((wq.x * qh0 + wq.y * qh1) + wq.z * qh2) + wq.w * qr;
            const float ka = ((wk.x * kh0 + wk.y * kh1) + wk.z * kh2) + wk.w * kr;
            const float va = ((wv.x * vh0 + wv.y * vh1) + wv.z * vh2) + wv.w * vr;

            qh0 = qh1; qh1 = qh2; qh2 = qr;
            kh0 = kh1; kh1 = kh2; kh2 = kr;
            vh0 = vh1; vh1 = vh2; vh2 = vr;

            const float qv = qa / (1.0f + exp(-qa));
            const float kv = ka / (1.0f + exp(-ka));
            sh.sv[t][col] = va / (1.0f + exp(-va));
            sh.sq[t][col] = qv;
            sh.sk[t][col] = kv;

            const float rq = simd_sum(qv * qv);
            const float rk = simd_sum(kv * kv);
            if (simd_lane == 0u) {
                sh.sg_red_qk[t][0][local_sg] = rq;
                sh.sg_red_qk[t][1][local_sg] = rk;
            }
            if (col == 0u) {
                const float b_t = 1.0f / (1.0f + exp(-b_in[t * p.num_v_heads + h_v]));
                const float d_t = exp(-exp_alog * q4_stable_softplus_f32(a_in[t * p.num_v_heads + h_v] + dtb_h));
                sh.tg_beta[t] = b_t;
                sh.tg_decay[t] = d_t;
                if (t + 1u < FIXED_M) {
                    cap_decay[(ulong)t * (ulong)p.num_v_heads + (ulong)h_v] = d_t;
                }
            }
        }

        if (owns_qk) {
            conv_alt[cq * 4u + 0u] = qh0; conv_alt[cq * 4u + 1u] = qh1; conv_alt[cq * 4u + 2u] = qh2;
            conv_alt[ck * 4u + 0u] = kh0; conv_alt[ck * 4u + 1u] = kh1; conv_alt[ck * 4u + 2u] = kh2;
        }
        conv_alt[cv * 4u + 0u] = vh0; conv_alt[cv * 4u + 1u] = vh1; conv_alt[cv * 4u + 2u] = vh2;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (k_part == 0u) {
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < FIXED_M; ++t) {
            const float inv_q = rsqrt((sh.sg_red_qk[t][0][0] + sh.sg_red_qk[t][0][1] + sh.sg_red_qk[t][0][2] + sh.sg_red_qk[t][0][3]) + p.eps) * p.q_scale;
            const float inv_k = rsqrt((sh.sg_red_qk[t][1][0] + sh.sg_red_qk[t][1][1] + sh.sg_red_qk[t][1][2] + sh.sg_red_qk[t][1][3]) + p.eps);
            const float k_n = sh.sk[t][col] * inv_k;
            sh.sq[t][col] = sh.sq[t][col] * inv_q;
            sh.sk[t][col] = k_n;
            if (owns_qk && (t + 1u < FIXED_M)) {
                cap_sk[((ulong)t * (ulong)p.num_k_heads + (ulong)h_k) * 128ul + (ulong)col] = k_n;
            }
        }
        uint pair = 0u;
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < FIXED_M; ++u) {
            float g_ut = 1.0f;
            const float ku = sh.sk[u][col];
            #pragma clang loop unroll(full)
            for (uint t = u + 1u; t < FIXED_M; ++t) {
                g_ut *= sh.tg_decay[t];
                const float rkk = simd_sum((ku * g_ut) * sh.sk[t][col]);
                if (simd_lane == 0u) sh.kk_sg[pair][local_sg] = rkk;
                pair += 1u;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    float d_reg[FIXED_M];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < FIXED_M; ++t) d_reg[t] = sh.tg_decay[t];

    device float* S_base_col = state_base + (ulong)h_v * 16384ul + (ulong)col;
    device float* S_alt_col = state_alt + (ulong)h_v * 16384ul + (ulong)col;
    const uint k0 = k_part * 32u;
    const uint replay_acc = p._pad0;

    // Single DRAM read of S_base into `s_reg[32]` (+ optional fused in-register replay!)
    float s_reg[32];
    float bk_part[FIXED_M];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < FIXED_M; ++t) bk_part[t] = 0.0f;

    if (replay_acc == 0u) {
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 32u; ++r) {
            float sc = S_base_col[(k0 + r) * 128u];
            s_reg[r] = sc;
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < FIXED_M; ++t) {
                sc *= d_reg[t];
                bk_part[t] += sc * sh.sk[t][k0 + r];
            }
        }
    } else {
        float r_del[16];
        float r_dec[16];
        for (uint u = 0u; u < replay_acc; ++u) {
            r_del[u] = rep_delta[((ulong)u * (ulong)p.num_v_heads + (ulong)h_v) * 128ul + (ulong)col];
            r_dec[u] = rep_decay[(ulong)u * (ulong)p.num_v_heads + (ulong)h_v];
        }
        for (uint r = 0u; r < 32u; ++r) {
            float sc = S_base_col[(k0 + r) * 128u];
            for (uint u = 0u; u < replay_acc; ++u) {
                const float rsk = rep_sk[((ulong)u * (ulong)p.num_k_heads + (ulong)h_k) * 128ul + (ulong)(k0 + r)];
                sc = sc * r_dec[u] + rsk * r_del[u];
            }
            S_base_col[(k0 + r) * 128u] = sc;
            s_reg[r] = sc;
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < FIXED_M; ++t) {
                sc *= d_reg[t];
                bk_part[t] += sc * sh.sk[t][k0 + r];
            }
        }
    }

    // Reduce `bk_part[t]` across 4 k_parts and solve `del[t]` in-place into `sh.sv[t][col]`
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < FIXED_M; ++t) {
        sh.red_part[k_part][col] = bk_part[t];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k_part == 0u) {
            float kv = (sh.red_part[0][col] + sh.red_part[1][col]) + (sh.red_part[2][col] + sh.red_part[3][col]);
            #pragma clang loop unroll(full)
            for (uint u = 0u; u < t; ++u) {
                const uint pr = u * FIXED_M - ((u * (u + 1u)) >> 1) + (t - u - 1u);
                kv += sh.sv[u][col] * (sh.kk_sg[pr][0] + sh.kk_sg[pr][1] + sh.kk_sg[pr][2] + sh.kk_sg[pr][3]);
            }
            const float dl = (sh.sv[t][col] - kv) * sh.tg_beta[t];
            sh.sv[t][col] = dl;
            if (t + 1u < FIXED_M) {
                cap_delta[((ulong)t * (ulong)p.num_v_heads + (ulong)h_v) * 128ul + (ulong)col] = dl;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // PASS 2 (ZERO DRAM reads of S_base — updates `s_reg[32]` directly & writes `S_alt` ONCE!)
    float oo_part[FIXED_M];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < FIXED_M; ++t) oo_part[t] = 0.0f;

    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 32u; ++r) {
        float s = s_reg[r];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < FIXED_M; ++t) {
            s = s * d_reg[t] + sh.sk[t][k0 + r] * sh.sv[t][col];
            oo_part[t] += s * sh.sq[t][k0 + r];
        }
        S_alt_col[(k0 + r) * 128u] = s;
    }

    // Reduce `oo_part[t]` across 4 k_parts -> RMSNorm + gate(z) -> write `out`
    const float nw = (k_part == 0u) ? norm_w[col] : 0.0f;
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < FIXED_M; ++t) {
        sh.red_part[k_part][col] = oo_part[t];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k_part == 0u) {
            const float o_j = (sh.red_part[0][col] + sh.red_part[1][col]) + (sh.red_part[2][col] + sh.red_part[3][col]);
            const float ro = simd_sum(o_j * o_j);
            if (simd_lane == 0u) sh.sg_red_qk[t][0][local_sg] = ro;
            sh.sv[t][col] = o_j;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k_part == 0u) {
            const float inv_rms = rsqrt((sh.sg_red_qk[t][0][0] + sh.sg_red_qk[t][0][1] + sh.sg_red_qk[t][0][2] + sh.sg_red_qk[t][0][3]) / 128.0f + p.norm_eps);
            const ulong oidx = (ulong)t * (ulong)val_dim + (ulong)h_v * 128ul + (ulong)col;
            const float zt = z_in[oidx];
            const float gt = (p.gate_mode != 0u) ? (1.0f / (1.0f + exp(-zt))) : (zt / (1.0f + exp(-zt)));
            out[oidx] = (sh.sv[t][col] * inv_rms * nw) * gt;
        }
    }
}

kernel void qwen4_gdn_conv_step_multi_pingpong_hd128_m3_f32(
    device const float* qkv_in        [[buffer(0)]],
    device const float* conv_w        [[buffer(1)]],
    device const float* conv_base     [[buffer(2)]],
    device float* conv_alt            [[buffer(3)]],
    device const float* z_in          [[buffer(4)]],
    device const float* a_in          [[buffer(5)]],
    device const float* b_in          [[buffer(6)]],
    device const float* a_log         [[buffer(7)]],
    device const float* dt_bias       [[buffer(8)]],
    device const float* norm_w        [[buffer(9)]],
    device float* state_base          [[buffer(10)]],
    device float* state_alt           [[buffer(11)]],
    device float* out                 [[buffer(12)]],
    device float* cap_qkv_in          [[buffer(13)]],
    device float* cap_sk              [[buffer(14)]],
    device float* cap_delta           [[buffer(15)]],
    device float* cap_decay           [[buffer(16)]],
    device const float* rep_sk        [[buffer(17)]],
    device const float* rep_delta     [[buffer(18)]],
    device const float* rep_decay     [[buffer(19)]],
    constant GdnMultiStepParams& p    [[buffer(20)]],
    uint h_v                          [[threadgroup_position_in_grid]],
    uint lid                          [[thread_position_in_threadgroup]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]])
{
    if (h_v >= p.num_v_heads) return;
    threadgroup GdnMultiHd128Shared<3u> sh;
    qwen4_gdn_conv_step_multi_pingpong_hd128_impl<3u, 3u>(
        qkv_in, conv_w, conv_base, conv_alt, z_in, a_in, b_in, a_log, dt_bias, norm_w,
        state_base, state_alt, out, cap_qkv_in, cap_sk, cap_delta, cap_decay,
        rep_sk, rep_delta, rep_decay, p, sh, h_v, lid, simd_lane, simd_id);
}

kernel void qwen4_gdn_conv_step_multi_pingpong_hd128_m4_f32(
    device const float* qkv_in        [[buffer(0)]],
    device const float* conv_w        [[buffer(1)]],
    device const float* conv_base     [[buffer(2)]],
    device float* conv_alt            [[buffer(3)]],
    device const float* z_in          [[buffer(4)]],
    device const float* a_in          [[buffer(5)]],
    device const float* b_in          [[buffer(6)]],
    device const float* a_log         [[buffer(7)]],
    device const float* dt_bias       [[buffer(8)]],
    device const float* norm_w        [[buffer(9)]],
    device float* state_base          [[buffer(10)]],
    device float* state_alt           [[buffer(11)]],
    device float* out                 [[buffer(12)]],
    device float* cap_qkv_in          [[buffer(13)]],
    device float* cap_sk              [[buffer(14)]],
    device float* cap_delta           [[buffer(15)]],
    device float* cap_decay           [[buffer(16)]],
    device const float* rep_sk        [[buffer(17)]],
    device const float* rep_delta     [[buffer(18)]],
    device const float* rep_decay     [[buffer(19)]],
    constant GdnMultiStepParams& p    [[buffer(20)]],
    uint h_v                          [[threadgroup_position_in_grid]],
    uint lid                          [[thread_position_in_threadgroup]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]])
{
    if (h_v >= p.num_v_heads) return;
    threadgroup GdnMultiHd128Shared<4u> sh;
    qwen4_gdn_conv_step_multi_pingpong_hd128_impl<4u, 4u>(
        qkv_in, conv_w, conv_base, conv_alt, z_in, a_in, b_in, a_log, dt_bias, norm_w,
        state_base, state_alt, out, cap_qkv_in, cap_sk, cap_delta, cap_decay,
        rep_sk, rep_delta, rep_decay, p, sh, h_v, lid, simd_lane, simd_id);
}

kernel void qwen4_gdn_conv_step_multi_pingpong_hd128_f32(
    device const float* qkv_in        [[buffer(0)]],
    device const float* conv_w        [[buffer(1)]],
    device const float* conv_base     [[buffer(2)]],
    device float* conv_alt            [[buffer(3)]],
    device const float* z_in          [[buffer(4)]],
    device const float* a_in          [[buffer(5)]],
    device const float* b_in          [[buffer(6)]],
    device const float* a_log         [[buffer(7)]],
    device const float* dt_bias       [[buffer(8)]],
    device const float* norm_w        [[buffer(9)]],
    device float* state_base          [[buffer(10)]],
    device float* state_alt           [[buffer(11)]],
    device float* out                 [[buffer(12)]],
    device float* cap_qkv_in          [[buffer(13)]],
    device float* cap_sk              [[buffer(14)]],
    device float* cap_delta           [[buffer(15)]],
    device float* cap_decay           [[buffer(16)]],
    device const float* rep_sk        [[buffer(17)]],
    device const float* rep_delta     [[buffer(18)]],
    device const float* rep_decay     [[buffer(19)]],
    constant GdnMultiStepParams& p    [[buffer(20)]],
    uint h_v                          [[threadgroup_position_in_grid]],
    uint lid                          [[thread_position_in_threadgroup]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.seq_len;
    if (h_v >= p.num_v_heads || M == 0u || M > 8u) return;
    threadgroup GdnMultiHd128Shared<8u> sh;
    switch (M) {
        case 1u: qwen4_gdn_conv_step_multi_pingpong_hd128_impl<1u, 8u>(qkv_in, conv_w, conv_base, conv_alt, z_in, a_in, b_in, a_log, dt_bias, norm_w, state_base, state_alt, out, cap_qkv_in, cap_sk, cap_delta, cap_decay, rep_sk, rep_delta, rep_decay, p, sh, h_v, lid, simd_lane, simd_id); break;
        case 2u: qwen4_gdn_conv_step_multi_pingpong_hd128_impl<2u, 8u>(qkv_in, conv_w, conv_base, conv_alt, z_in, a_in, b_in, a_log, dt_bias, norm_w, state_base, state_alt, out, cap_qkv_in, cap_sk, cap_delta, cap_decay, rep_sk, rep_delta, rep_decay, p, sh, h_v, lid, simd_lane, simd_id); break;
        case 3u: qwen4_gdn_conv_step_multi_pingpong_hd128_impl<3u, 8u>(qkv_in, conv_w, conv_base, conv_alt, z_in, a_in, b_in, a_log, dt_bias, norm_w, state_base, state_alt, out, cap_qkv_in, cap_sk, cap_delta, cap_decay, rep_sk, rep_delta, rep_decay, p, sh, h_v, lid, simd_lane, simd_id); break;
        case 4u: qwen4_gdn_conv_step_multi_pingpong_hd128_impl<4u, 8u>(qkv_in, conv_w, conv_base, conv_alt, z_in, a_in, b_in, a_log, dt_bias, norm_w, state_base, state_alt, out, cap_qkv_in, cap_sk, cap_delta, cap_decay, rep_sk, rep_delta, rep_decay, p, sh, h_v, lid, simd_lane, simd_id); break;
        case 5u: qwen4_gdn_conv_step_multi_pingpong_hd128_impl<5u, 8u>(qkv_in, conv_w, conv_base, conv_alt, z_in, a_in, b_in, a_log, dt_bias, norm_w, state_base, state_alt, out, cap_qkv_in, cap_sk, cap_delta, cap_decay, rep_sk, rep_delta, rep_decay, p, sh, h_v, lid, simd_lane, simd_id); break;
        case 6u: qwen4_gdn_conv_step_multi_pingpong_hd128_impl<6u, 8u>(qkv_in, conv_w, conv_base, conv_alt, z_in, a_in, b_in, a_log, dt_bias, norm_w, state_base, state_alt, out, cap_qkv_in, cap_sk, cap_delta, cap_decay, rep_sk, rep_delta, rep_decay, p, sh, h_v, lid, simd_lane, simd_id); break;
        case 7u: qwen4_gdn_conv_step_multi_pingpong_hd128_impl<7u, 8u>(qkv_in, conv_w, conv_base, conv_alt, z_in, a_in, b_in, a_log, dt_bias, norm_w, state_base, state_alt, out, cap_qkv_in, cap_sk, cap_delta, cap_decay, rep_sk, rep_delta, rep_decay, p, sh, h_v, lid, simd_lane, simd_id); break;
        default: qwen4_gdn_conv_step_multi_pingpong_hd128_impl<8u, 8u>(qkv_in, conv_w, conv_base, conv_alt, z_in, a_in, b_in, a_log, dt_bias, norm_w, state_base, state_alt, out, cap_qkv_in, cap_sk, cap_delta, cap_decay, rep_sk, rep_delta, rep_decay, p, sh, h_v, lid, simd_lane, simd_id); break;
    }
}

kernel void qwen4_gdn_conv_step_multi_pingpong_hd128_m9to16_f32(
    device const float* qkv_in        [[buffer(0)]],
    device const float* conv_w        [[buffer(1)]],
    device const float* conv_base     [[buffer(2)]],
    device float* conv_alt            [[buffer(3)]],
    device const float* z_in          [[buffer(4)]],
    device const float* a_in          [[buffer(5)]],
    device const float* b_in          [[buffer(6)]],
    device const float* a_log         [[buffer(7)]],
    device const float* dt_bias       [[buffer(8)]],
    device const float* norm_w        [[buffer(9)]],
    device float* state_base          [[buffer(10)]],
    device float* state_alt           [[buffer(11)]],
    device float* out                 [[buffer(12)]],
    device float* cap_qkv_in          [[buffer(13)]],
    device float* cap_sk              [[buffer(14)]],
    device float* cap_delta           [[buffer(15)]],
    device float* cap_decay           [[buffer(16)]],
    device const float* rep_sk        [[buffer(17)]],
    device const float* rep_delta     [[buffer(18)]],
    device const float* rep_decay     [[buffer(19)]],
    constant GdnMultiStepParams& p    [[buffer(20)]],
    uint h_v                          [[threadgroup_position_in_grid]],
    uint lid                          [[thread_position_in_threadgroup]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.seq_len;
    if (h_v >= p.num_v_heads || M < 9u || M > 16u) return;
    threadgroup GdnMultiHd128Shared<16u> sh;
    switch (M) {
        case 9u:  qwen4_gdn_conv_step_multi_pingpong_hd128_impl<9u,  16u>(qkv_in, conv_w, conv_base, conv_alt, z_in, a_in, b_in, a_log, dt_bias, norm_w, state_base, state_alt, out, cap_qkv_in, cap_sk, cap_delta, cap_decay, rep_sk, rep_delta, rep_decay, p, sh, h_v, lid, simd_lane, simd_id); break;
        case 10u: qwen4_gdn_conv_step_multi_pingpong_hd128_impl<10u, 16u>(qkv_in, conv_w, conv_base, conv_alt, z_in, a_in, b_in, a_log, dt_bias, norm_w, state_base, state_alt, out, cap_qkv_in, cap_sk, cap_delta, cap_decay, rep_sk, rep_delta, rep_decay, p, sh, h_v, lid, simd_lane, simd_id); break;
        case 11u: qwen4_gdn_conv_step_multi_pingpong_hd128_impl<11u, 16u>(qkv_in, conv_w, conv_base, conv_alt, z_in, a_in, b_in, a_log, dt_bias, norm_w, state_base, state_alt, out, cap_qkv_in, cap_sk, cap_delta, cap_decay, rep_sk, rep_delta, rep_decay, p, sh, h_v, lid, simd_lane, simd_id); break;
        case 12u: qwen4_gdn_conv_step_multi_pingpong_hd128_impl<12u, 16u>(qkv_in, conv_w, conv_base, conv_alt, z_in, a_in, b_in, a_log, dt_bias, norm_w, state_base, state_alt, out, cap_qkv_in, cap_sk, cap_delta, cap_decay, rep_sk, rep_delta, rep_decay, p, sh, h_v, lid, simd_lane, simd_id); break;
        case 13u: qwen4_gdn_conv_step_multi_pingpong_hd128_impl<13u, 16u>(qkv_in, conv_w, conv_base, conv_alt, z_in, a_in, b_in, a_log, dt_bias, norm_w, state_base, state_alt, out, cap_qkv_in, cap_sk, cap_delta, cap_decay, rep_sk, rep_delta, rep_decay, p, sh, h_v, lid, simd_lane, simd_id); break;
        case 14u: qwen4_gdn_conv_step_multi_pingpong_hd128_impl<14u, 16u>(qkv_in, conv_w, conv_base, conv_alt, z_in, a_in, b_in, a_log, dt_bias, norm_w, state_base, state_alt, out, cap_qkv_in, cap_sk, cap_delta, cap_decay, rep_sk, rep_delta, rep_decay, p, sh, h_v, lid, simd_lane, simd_id); break;
        case 15u: qwen4_gdn_conv_step_multi_pingpong_hd128_impl<15u, 16u>(qkv_in, conv_w, conv_base, conv_alt, z_in, a_in, b_in, a_log, dt_bias, norm_w, state_base, state_alt, out, cap_qkv_in, cap_sk, cap_delta, cap_decay, rep_sk, rep_delta, rep_decay, p, sh, h_v, lid, simd_lane, simd_id); break;
        default:  qwen4_gdn_conv_step_multi_pingpong_hd128_impl<16u, 16u>(qkv_in, conv_w, conv_base, conv_alt, z_in, a_in, b_in, a_log, dt_bias, norm_w, state_base, state_alt, out, cap_qkv_in, cap_sk, cap_delta, cap_decay, rep_sk, rep_delta, rep_decay, p, sh, h_v, lid, simd_lane, simd_id); break;
    }
}

// ============================================================================
// 4b-fwht. Paired-Head GDN Conv1d+Step + Signed FWHT-256 Epilogues (hd == 128)
// Pairs adjacent value heads (2*p, 2*p+1) sharing key head h_k = (2*p)/gva_ratio
// into ONE 256-col FWHT block: halves q/k conv+norm work AND eliminates 30
// standalone rotate/fwht_quantize_i8 dispatches + 30 global barriers + `gdn_out` R/W!
// Requires: (num_v_heads % 2) == 0, ((num_v_heads / num_k_heads) % 2) == 0.
// ============================================================================

// Paired-Head M = 1 Conv1d(K=4)+SiLU + GDN Step + Signed FWHT-256 -> FP32 `x_rot_out`!
// Grid: (num_v_heads / 2, 1, 1), TG: (512, 1, 1) -> 2 heads x 2 k_parts x 128 cols.
kernel void qwen4_gdn_conv_step_m1_hd128_fwht_f32(
    device const float* qkv_in         [[buffer(0)]],
    device const float* conv_w         [[buffer(1)]],
    device const float* conv_state_in  [[buffer(2)]],
    device float* conv_state_out       [[buffer(3)]],
    device const float* z_in           [[buffer(4)]],
    device const float* a_in           [[buffer(5)]],
    device const float* b_in           [[buffer(6)]],
    device const float* a_log          [[buffer(7)]],
    device const float* dt_bias        [[buffer(8)]],
    device const float* norm_w         [[buffer(9)]],
    device float* state                [[buffer(10)]],
    device float* x_rot_out            [[buffer(11)]],
    constant GdnMultiStepParams& p     [[buffer(12)]],
    uint pair                          [[threadgroup_position_in_grid]],
    uint lid                           [[thread_position_in_threadgroup]],
    uint simd_lane                     [[thread_index_in_simdgroup]],
    uint simd_id                       [[simdgroup_index_in_threadgroup]])
{
    if (pair * 2u >= p.num_v_heads) return;

    const uint side = lid >> 8;        // 0 or 1
    const uint sub = lid & 255u;
    const uint k_part = sub >> 7;      // 0 or 1 -> 64 rows of S per thread
    const uint col = sub & 127u;       // 0..127
    const uint local_sg = col >> 5;    // 0..3
    const uint h_v = pair * 2u + side;

    threadgroup float sq[128];
    threadgroup float sk[128];
    threadgroup float sv[2][128];
    threadgroup float red_kv[2][2][128];
    threadgroup float red_o[2][2][128];
    threadgroup float sg_q[4];
    threadgroup float sg_k[4];
    threadgroup float sg_o[2][4];
    threadgroup float tg_out[256];

    if (k_part == 0u) {
        const uint key_dim = p.num_k_heads * 128u;
        const uint gva_ratio = p.num_v_heads / p.num_k_heads;
        const uint h_k = (pair * 2u) / gva_ratio;
        const bool owns_qk = (side == 0u) && (((pair * 2u) % gva_ratio) == 0u);

        if (side == 0u) {
            const uint cq = h_k * 128u + col;
            const uint ck = key_dim + h_k * 128u + col;
            const float4 wq = *reinterpret_cast<device const float4*>(conv_w + cq * 4u);
            const float4 wk = *reinterpret_cast<device const float4*>(conv_w + ck * 4u);
            const float qh0 = conv_state_in[cq * 4u + 0u], qh1 = conv_state_in[cq * 4u + 1u], qh2 = conv_state_in[cq * 4u + 2u];
            const float kh0 = conv_state_in[ck * 4u + 0u], kh1 = conv_state_in[ck * 4u + 1u], kh2 = conv_state_in[ck * 4u + 2u];
            const float q_raw = qkv_in[cq], k_raw = qkv_in[ck];
            const float qa = ((wq.x * qh0 + wq.y * qh1) + wq.z * qh2) + wq.w * q_raw;
            const float ka = ((wk.x * kh0 + wk.y * kh1) + wk.z * kh2) + wk.w * k_raw;
            const float qv = qa / (1.0f + exp(-qa));
            const float kv = ka / (1.0f + exp(-ka));
            if (owns_qk) {
                conv_state_out[cq * 4u + 0u] = qh1; conv_state_out[cq * 4u + 1u] = qh2; conv_state_out[cq * 4u + 2u] = q_raw;
                conv_state_out[ck * 4u + 0u] = kh1; conv_state_out[ck * 4u + 1u] = kh2; conv_state_out[ck * 4u + 2u] = k_raw;
            }
            const float rq = simd_sum(qv * qv);
            const float rk = simd_sum(kv * kv);
            if (simd_lane == 0u) { sg_q[local_sg] = rq; sg_k[local_sg] = rk; }
            sq[col] = qv;
            sk[col] = kv;
        }

        const uint cv = 2u * key_dim + h_v * 128u + col;
        const float4 wv = *reinterpret_cast<device const float4*>(conv_w + cv * 4u);
        const float vh0 = conv_state_in[cv * 4u + 0u], vh1 = conv_state_in[cv * 4u + 1u], vh2 = conv_state_in[cv * 4u + 2u];
        const float v_raw = qkv_in[cv];
        const float va = ((wv.x * vh0 + wv.y * vh1) + wv.z * vh2) + wv.w * v_raw;
        conv_state_out[cv * 4u + 0u] = vh1; conv_state_out[cv * 4u + 1u] = vh2; conv_state_out[cv * 4u + 2u] = v_raw;
        sv[side][col] = va / (1.0f + exp(-va));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (side == 0u && k_part == 0u) {
        const float inv_q = rsqrt((sg_q[0] + sg_q[1] + sg_q[2] + sg_q[3]) + p.eps) * p.q_scale;
        const float inv_k = rsqrt((sg_k[0] + sg_k[1] + sg_k[2] + sg_k[3]) + p.eps);
        sq[col] *= inv_q;
        sk[col] *= inv_k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float beta = 1.0f / (1.0f + exp(-b_in[h_v]));
    const float g_val = -exp(a_log[h_v]) * q4_stable_softplus_f32(a_in[h_v] + dt_bias[h_v]);
    const float decay = exp(g_val);

    device float* S_col = state + (ulong)h_v * 16384ul + (ulong)col;
    const uint k0 = k_part * 64u;

    float kv_part = 0.0f;
    for (uint r = 0u; r < 64u; r += 4u) {
        const float sd0 = S_col[(k0 + r + 0u) * 128u] * decay;
        const float sd1 = S_col[(k0 + r + 1u) * 128u] * decay;
        const float sd2 = S_col[(k0 + r + 2u) * 128u] * decay;
        const float sd3 = S_col[(k0 + r + 3u) * 128u] * decay;
        kv_part += sd0 * sk[k0 + r + 0u] + sd1 * sk[k0 + r + 1u]
                 + sd2 * sk[k0 + r + 2u] + sd3 * sk[k0 + r + 3u];
    }
    red_kv[side][k_part][col] = kv_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float kv_mem = red_kv[side][0][col] + red_kv[side][1][col];
    const float delta_j = (sv[side][col] - kv_mem) * beta;

    float o_part = 0.0f;
    for (uint r = 0u; r < 64u; r += 4u) {
        const float s0 = S_col[(k0 + r + 0u) * 128u] * decay + sk[k0 + r + 0u] * delta_j;
        const float s1 = S_col[(k0 + r + 1u) * 128u] * decay + sk[k0 + r + 1u] * delta_j;
        const float s2 = S_col[(k0 + r + 2u) * 128u] * decay + sk[k0 + r + 2u] * delta_j;
        const float s3 = S_col[(k0 + r + 3u) * 128u] * decay + sk[k0 + r + 3u] * delta_j;
        S_col[(k0 + r + 0u) * 128u] = s0;
        S_col[(k0 + r + 1u) * 128u] = s1;
        S_col[(k0 + r + 2u) * 128u] = s2;
        S_col[(k0 + r + 3u) * 128u] = s3;
        o_part += s0 * sq[k0 + r + 0u] + s1 * sq[k0 + r + 1u]
                + s2 * sq[k0 + r + 2u] + s3 * sq[k0 + r + 3u];
    }
    red_o[side][k_part][col] = o_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (k_part == 0u) {
        const float o_j = red_o[side][0][col] + red_o[side][1][col];
        const float ro = simd_sum(o_j * o_j);
        if (simd_lane == 0u) sg_o[side][local_sg] = ro;
        red_kv[side][0][col] = o_j;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (k_part == 0u) {
        const float o_j = red_kv[side][0][col];
        const float inv_rms = rsqrt((sg_o[side][0] + sg_o[side][1] + sg_o[side][2] + sg_o[side][3]) / 128.0f + p.norm_eps);
        const float z_j = z_in[h_v * 128u + col];
        const float gate_z = (p.gate_mode != 0u) ? (1.0f / (1.0f + exp(-z_j))) : (z_j / (1.0f + exp(-z_j)));
        tg_out[side * 128u + col] = (o_j * inv_rms * norm_w[col]) * gate_z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const uint blk_base = pair * 256u;
        q4_fwht256_tg_store_f32(tg_out, x_rot_out + (ulong)blk_base, blk_base, p._pad0, simd_lane);
    }
}

template <uint FIXED_ACC>
static inline void qwen4_gdn_commit_replay_hd128_impl(
    device const float* state_base,
    device float* state_alt,
    device const float* cap_sk,
    device const float* cap_delta,
    device const float* cap_decay,
    constant GdnMultiStepParams& p,
    threadgroup float (&sk)[16][128],
    uint h_v,
    uint dv_tile,
    uint lid)
{
    const uint gva_ratio = p.num_v_heads / p.num_k_heads;
    const uint h_k = h_v / gva_ratio;
    const uint local_col = lid & 31u;
    const uint k_part = lid >> 5;
    const uint col = dv_tile * 32u + local_col;
    const uint k0 = k_part * 32u;

    float del[FIXED_ACC];
    float dec[FIXED_ACC];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < FIXED_ACC; ++t) {
        sk[t][lid] = cap_sk[((ulong)t * (ulong)p.num_k_heads + (ulong)h_k) * 128ul + (ulong)lid];
        del[t] = cap_delta[((ulong)t * (ulong)p.num_v_heads + (ulong)h_v) * 128ul + (ulong)col];
        dec[t] = cap_decay[(ulong)t * (ulong)p.num_v_heads + (ulong)h_v];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* S_base_col = state_base + (ulong)h_v * 16384ul + (ulong)col;
    device float* S_alt_col = state_alt + (ulong)h_v * 16384ul + (ulong)col;

    for (uint r = 0u; r < 32u; r += 4u) {
        float s0 = S_base_col[(k0 + r + 0u) * 128u];
        float s1 = S_base_col[(k0 + r + 1u) * 128u];
        float s2 = S_base_col[(k0 + r + 2u) * 128u];
        float s3 = S_base_col[(k0 + r + 3u) * 128u];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < FIXED_ACC; ++t) {
            const float dt = dec[t];
            const float dl = del[t];
            s0 = s0 * dt + sk[t][k0 + r + 0u] * dl;
            s1 = s1 * dt + sk[t][k0 + r + 1u] * dl;
            s2 = s2 * dt + sk[t][k0 + r + 2u] * dl;
            s3 = s3 * dt + sk[t][k0 + r + 3u] * dl;
        }
        S_alt_col[(k0 + r + 0u) * 128u] = s0;
        S_alt_col[(k0 + r + 1u) * 128u] = s1;
        S_alt_col[(k0 + r + 2u) * 128u] = s2;
        S_alt_col[(k0 + r + 3u) * 128u] = s3;
    }
}

// 128-TG dv-split Single-pass exact GDN SSM commit replay for `acc in 1..16` (`d_k == d_v == 128`, 4x unrolled!).
// Grid: (num_v_heads * 4, 1, 1), TG: (128, 1, 1).
kernel void qwen4_gdn_commit_replay_hd128_f32(
    device const float* state_base [[buffer(0)]],
    device float* state_alt        [[buffer(1)]],
    device const float* cap_sk     [[buffer(2)]],
    device const float* cap_delta  [[buffer(3)]],
    device const float* cap_decay  [[buffer(4)]],
    constant GdnMultiStepParams& p [[buffer(5)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint lid                       [[thread_position_in_threadgroup]])
{
    const uint acc = p.seq_len;
    const uint h_v = tg_id >> 2;
    const uint dv_tile = tg_id & 3u;
    if (h_v >= p.num_v_heads || acc == 0u || acc > 16u) return;
    threadgroup float sk[16][128];
    switch (acc) {
        case 1u: qwen4_gdn_commit_replay_hd128_impl<1u>(state_base, state_alt, cap_sk, cap_delta, cap_decay, p, sk, h_v, dv_tile, lid); break;
        case 2u: qwen4_gdn_commit_replay_hd128_impl<2u>(state_base, state_alt, cap_sk, cap_delta, cap_decay, p, sk, h_v, dv_tile, lid); break;
        case 3u: qwen4_gdn_commit_replay_hd128_impl<3u>(state_base, state_alt, cap_sk, cap_delta, cap_decay, p, sk, h_v, dv_tile, lid); break;
        case 4u: qwen4_gdn_commit_replay_hd128_impl<4u>(state_base, state_alt, cap_sk, cap_delta, cap_decay, p, sk, h_v, dv_tile, lid); break;
        case 5u: qwen4_gdn_commit_replay_hd128_impl<5u>(state_base, state_alt, cap_sk, cap_delta, cap_decay, p, sk, h_v, dv_tile, lid); break;
        case 6u: qwen4_gdn_commit_replay_hd128_impl<6u>(state_base, state_alt, cap_sk, cap_delta, cap_decay, p, sk, h_v, dv_tile, lid); break;
        case 7u: qwen4_gdn_commit_replay_hd128_impl<7u>(state_base, state_alt, cap_sk, cap_delta, cap_decay, p, sk, h_v, dv_tile, lid); break;
        case 8u: qwen4_gdn_commit_replay_hd128_impl<8u>(state_base, state_alt, cap_sk, cap_delta, cap_decay, p, sk, h_v, dv_tile, lid); break;
        default: {
            const uint gva_ratio = p.num_v_heads / p.num_k_heads;
            const uint h_k = h_v / gva_ratio;
            const uint local_col = lid & 31u;
            const uint k_part = lid >> 5;
            const uint col = dv_tile * 32u + local_col;
            const uint k0 = k_part * 32u;
            float del[16];
            float dec[16];
            for (uint t = 0u; t < acc; ++t) {
                sk[t][lid] = cap_sk[((ulong)t * (ulong)p.num_k_heads + (ulong)h_k) * 128ul + (ulong)lid];
                del[t] = cap_delta[((ulong)t * (ulong)p.num_v_heads + (ulong)h_v) * 128ul + (ulong)col];
                dec[t] = cap_decay[(ulong)t * (ulong)p.num_v_heads + (ulong)h_v];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            device const float* S_base_col = state_base + (ulong)h_v * 16384ul + (ulong)col;
            device float* S_alt_col = state_alt + (ulong)h_v * 16384ul + (ulong)col;
            for (uint r = 0u; r < 32u; r += 4u) {
                float s0 = S_base_col[(k0 + r + 0u) * 128u];
                float s1 = S_base_col[(k0 + r + 1u) * 128u];
                float s2 = S_base_col[(k0 + r + 2u) * 128u];
                float s3 = S_base_col[(k0 + r + 3u) * 128u];
                for (uint t = 0u; t < acc; ++t) {
                    const float dt = dec[t];
                    const float dl = del[t];
                    s0 = s0 * dt + sk[t][k0 + r + 0u] * dl;
                    s1 = s1 * dt + sk[t][k0 + r + 1u] * dl;
                    s2 = s2 * dt + sk[t][k0 + r + 2u] * dl;
                    s3 = s3 * dt + sk[t][k0 + r + 3u] * dl;
                }
                S_alt_col[(k0 + r + 0u) * 128u] = s0;
                S_alt_col[(k0 + r + 1u) * 128u] = s1;
                S_alt_col[(k0 + r + 2u) * 128u] = s2;
                S_alt_col[(k0 + r + 3u) * 128u] = s3;
            }
            break;
        }
    }
}

// Generic M = 2..8 Ping-Pong GDN Step for arbitrary d_k, d_v <= 256 (used by synthetic tests with dk=dv=64).
kernel void qwen4_gdn_step_multi_pingpong_f32(
    device const float* qkv_conv   [[buffer(0)]],
    device const float* z_in       [[buffer(1)]],
    device const float* a_in       [[buffer(2)]],
    device const float* b_in       [[buffer(3)]],
    device const float* a_log      [[buffer(4)]],
    device const float* dt_bias    [[buffer(5)]],
    device const float* norm_w     [[buffer(6)]],
    device const float* state_base [[buffer(7)]],
    device float* state_alt        [[buffer(8)]],
    device float* out              [[buffer(9)]],
    device float* cap_sk           [[buffer(10)]],
    device float* cap_delta        [[buffer(11)]],
    device float* cap_decay        [[buffer(12)]],
    constant GdnMultiStepParams& p [[buffer(13)]],
    uint h_v                       [[threadgroup_position_in_grid]],
    uint lid                       [[thread_position_in_threadgroup]],
    uint tg_size                   [[threads_per_threadgroup]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.seq_len;
    if (h_v >= p.num_v_heads || M == 0u || M > 16u) return;

    const uint d_k = p.key_head_dim;
    const uint d_v = p.val_head_dim;
    const uint key_dim = p.num_k_heads * d_k;
    const uint val_dim = p.num_v_heads * d_v;
    const uint conv_dim = 2u * key_dim + val_dim;
    const uint gva_ratio = p.num_v_heads / p.num_k_heads;
    const uint h_k = h_v / gva_ratio;
    const bool owns_qk = ((h_v % gva_ratio) == 0u);
    const uint num_sg = (tg_size + 31u) >> 5;

    device const float* S_base = state_base + (ulong)h_v * (ulong)d_k * (ulong)d_v;
    device float* S_alt = state_alt + (ulong)h_v * (ulong)d_k * (ulong)d_v;

    threadgroup float sq[256];
    threadgroup float sk[256];
    threadgroup float red_q[8];
    threadgroup float red_k[8];
    threadgroup float red_o[8];

    const float alog_h = a_log[h_v];
    const float dtb_h = dt_bias[h_v];
    const float exp_alog = exp(alog_h);

    for (uint t = 0u; t < M; ++t) {
        device const float* qkv_t = qkv_conv + (ulong)t * (ulong)conv_dim;
        device const float* q_ptr = qkv_t + h_k * d_k;
        device const float* k_ptr = qkv_t + key_dim + h_k * d_k;
        device const float* v_ptr = qkv_t + 2u * key_dim + h_v * d_v;
        device const float* z_ptr = z_in + (ulong)t * (ulong)val_dim + h_v * d_v;
        device float* out_h = out + (ulong)t * (ulong)val_dim + h_v * d_v;
        device const float* S_src = (t == 0u) ? S_base : S_alt;

        float lq = 0.0f, lk = 0.0f;
        for (uint i = lid; i < d_k; i += tg_size) {
            const float qv = q_ptr[i];
            const float kv = k_ptr[i];
            sq[i] = qv;
            sk[i] = kv;
            lq += qv * qv;
            lk += kv * kv;
        }
        const float rq = simd_sum(lq);
        const float rk = simd_sum(lk);
        if (simd_lane == 0u) { red_q[simd_id] = rq; red_k[simd_id] = rk; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tq = 0.0f, tk = 0.0f;
        for (uint s = 0u; s < num_sg; ++s) { tq += red_q[s]; tk += red_k[s]; }
        const float inv_q = rsqrt(tq + p.eps) * p.q_scale;
        const float inv_k = rsqrt(tk + p.eps);
        for (uint i = lid; i < d_k; i += tg_size) {
            sq[i] *= inv_q;
            sk[i] *= inv_k;
            if (owns_qk) {
                cap_sk[((ulong)t * (ulong)p.num_k_heads + (ulong)h_k) * (ulong)d_k + (ulong)i] = sk[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float beta = 1.0f / (1.0f + exp(-b_in[t * p.num_v_heads + h_v]));
        const float decay = exp(-exp_alog * q4_stable_softplus_f32(a_in[t * p.num_v_heads + h_v] + dtb_h));
        if (lid == 0u) {
            cap_decay[(ulong)t * (ulong)p.num_v_heads + (ulong)h_v] = decay;
        }

        float lo = 0.0f;
        for (uint j = lid; j < d_v; j += tg_size) {
            float kv_mem = 0.0f;
            for (uint i = 0u; i < d_k; ++i) {
                kv_mem += (S_src[i * d_v + j] * decay) * sk[i];
            }
            const float delta_j = (v_ptr[j] - kv_mem) * beta;
            cap_delta[((ulong)t * (ulong)p.num_v_heads + (ulong)h_v) * (ulong)d_v + (ulong)j] = delta_j;
            float o_j = 0.0f;
            for (uint i = 0u; i < d_k; ++i) {
                const float s_new = S_src[i * d_v + j] * decay + sk[i] * delta_j;
                S_alt[i * d_v + j] = s_new;
                o_j += s_new * sq[i];
            }
            out_h[j] = o_j;
            lo += o_j * o_j;
        }
        const float ro = simd_sum(lo);
        if (simd_lane == 0u) red_o[simd_id] = ro;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float to = 0.0f;
        for (uint s = 0u; s < num_sg; ++s) to += red_o[s];
        const float inv_rms = rsqrt(to / (float)d_v + p.norm_eps);
        for (uint j = lid; j < d_v; j += tg_size) {
            const float z_j = z_ptr[j];
            const float gate_z = (p.gate_mode != 0u) ? (1.0f / (1.0f + exp(-z_j))) : (z_j / (1.0f + exp(-z_j)));
            out_h[j] = (out_h[j] * inv_rms * norm_w[j]) * gate_z;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Generic single-pass GDN SSM commit replay for arbitrary d_k, d_v <= 256 (`acc in 1..8`).
kernel void qwen4_gdn_commit_replay_f32(
    device const float* state_base [[buffer(0)]],
    device float* state_alt        [[buffer(1)]],
    device const float* cap_sk     [[buffer(2)]],
    device const float* cap_delta  [[buffer(3)]],
    device const float* cap_decay  [[buffer(4)]],
    constant GdnMultiStepParams& p [[buffer(5)]],
    uint h_v                       [[threadgroup_position_in_grid]],
    uint lid                       [[thread_position_in_threadgroup]],
    uint tg_size                   [[threads_per_threadgroup]])
{
    const uint acc = p.seq_len;
    if (h_v >= p.num_v_heads || acc == 0u || acc > 16u) return;

    const uint d_k = p.key_head_dim;
    const uint d_v = p.val_head_dim;
    const uint gva_ratio = p.num_v_heads / p.num_k_heads;
    const uint h_k = h_v / gva_ratio;

    device const float* S_base = state_base + (ulong)h_v * (ulong)d_k * (ulong)d_v;
    device float* S_alt = state_alt + (ulong)h_v * (ulong)d_k * (ulong)d_v;

    for (uint j = lid; j < d_v; j += tg_size) {
        float delta[16];
        float decay[16];
        for (uint t = 0u; t < acc; ++t) {
            delta[t] = cap_delta[((ulong)t * (ulong)p.num_v_heads + (ulong)h_v) * (ulong)d_v + (ulong)j];
            decay[t] = cap_decay[(ulong)t * (ulong)p.num_v_heads + (ulong)h_v];
        }
        for (uint i = 0u; i < d_k; ++i) {
            float s = S_base[i * d_v + j];
            for (uint t = 0u; t < acc; ++t) {
                const float k_it = cap_sk[((ulong)t * (ulong)p.num_k_heads + (ulong)h_k) * (ulong)d_k + (ulong)i];
                s = s * decay[t] + k_it * delta[t];
            }
            S_alt[i * d_v + j] = s;
        }
    }
}

struct GdnGateNormParams {
    uint seq_len;
    uint n_v;
    uint dv;
    uint use_silu;
    float eps;
};

kernel void qwen4_gdn_rms_norm_gated_bf16(
    device float* x               [[buffer(0)]],
    device const float* z         [[buffer(1)]],
    device const ushort* weight   [[buffer(2)]],
    constant GdnGateNormParams& p [[buffer(3)]],
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]])
{
    const uint hv = tg_id.x;
    const uint m = tg_id.y;
    if (hv >= p.n_v || m >= p.seq_len) return;

    const ulong base = ((ulong)m * (ulong)p.n_v + (ulong)hv) * (ulong)p.dv;
    float sq = 0.0f;
    for (uint i = simd_lane; i < p.dv; i += 32u) {
        const float v = x[base + i];
        sq += v * v;
    }
    sq = simd_sum(sq);
    const float inv_rms = rsqrt(sq / (float)p.dv + p.eps);

    for (uint i = simd_lane; i < p.dv; i += 32u) {
        const float normed = x[base + i] * inv_rms * bf16_to_f32(weight[i]);
        const float gv = z[base + i];
        const float act = p.use_silu ? fast_silu(gv) : fast_sigmoid(gv);
        x[base + i] = normed * act;
    }
}

// Ultra-lean 16-TG M=1 Fused GDN RMSNorm (16-lane half-SIMD, dv=128) + Gate(z) + Signed FWHT-256 -> L2 `x_rot_out`!
// Rotates ONCE per token (zero TG SRAM, zero TG barriers) so `h8_mv_hc_inject_f32` runs at 100% DRAM peak!
// Grid: (num_v_heads / 2, 1, 1), TG: (32, 1, 1).
kernel void qwen4_gdn_norm_gate_rotate_h8(
    device const float* gdn_raw     [[buffer(0)]], // [num_v_heads * 128]
    device const float* z_in        [[buffer(1)]], // [num_v_heads * 128]
    device const float* norm_w      [[buffer(2)]], // [128]
    device float* x_rot_out         [[buffer(3)]], // [num_v_heads * 128]
    constant MvHcInjectGdnNormParams& p [[buffer(4)]],
    uint tg_id                      [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]])
{
    if (tg_id >= p.num_blocks) return;
    const uint base = tg_id * 256u + simd_lane * 8u;
    const uint nw_off = (simd_lane & 15u) * 8u;

    const float4 oa = *reinterpret_cast<device const float4*>(gdn_raw + base);
    const float4 ob = *reinterpret_cast<device const float4*>(gdn_raw + base + 4u);
    float ssq = dot(oa, oa) + dot(ob, ob);
    ssq += simd_shuffle_xor(ssq, 1u);
    ssq += simd_shuffle_xor(ssq, 2u);
    ssq += simd_shuffle_xor(ssq, 4u);
    ssq += simd_shuffle_xor(ssq, 8u);
    const float inv_rms = rsqrt(ssq * (1.0f / 128.0f) + p.norm_eps);

    const float4 nw0 = *reinterpret_cast<device const float4*>(norm_w + nw_off);
    const float4 nw1 = *reinterpret_cast<device const float4*>(norm_w + nw_off + 4u);
    const float4 za = *reinterpret_cast<device const float4*>(z_in + base);
    const float4 zb = *reinterpret_cast<device const float4*>(z_in + base + 4u);
    const float4 ga = (p.gate_mode != 0u) ? (1.0f / (1.0f + exp(-za))) : (za / (1.0f + exp(-za)));
    const float4 gb = (p.gate_mode != 0u) ? (1.0f / (1.0f + exp(-zb))) : (zb / (1.0f + exp(-zb)));
    const float4 a4 = (oa * inv_rms * nw0) * ga;
    const float4 b4 = (ob * inv_rms * nw1) * gb;

    float v[8] = {
        a4.x * hadamard_sign_f32(base + 0u, p.seed),
        a4.y * hadamard_sign_f32(base + 1u, p.seed),
        a4.z * hadamard_sign_f32(base + 2u, p.seed),
        a4.w * hadamard_sign_f32(base + 3u, p.seed),
        b4.x * hadamard_sign_f32(base + 4u, p.seed),
        b4.y * hadamard_sign_f32(base + 5u, p.seed),
        b4.z * hadamard_sign_f32(base + 6u, p.seed),
        b4.w * hadamard_sign_f32(base + 7u, p.seed),
    };
    fwht256_in_register(v, simd_lane);
    *reinterpret_cast<device float4*>(x_rot_out + base) = float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<device float4*>(x_rot_out + base + 4u) = float4(v[4], v[5], v[6], v[7]);
}

kernel void qwen4_attn_sigmoid_gate(
    device float* attn_out   [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    constant uint& count     [[buffer(2)]],
    uint gid                 [[thread_position_in_grid]])
{
    if (gid >= count) return;
    attn_out[gid] *= fast_sigmoid(gate[gid]);
}

struct AttnGateRotateParams {
    uint seq_len;
    uint q_dim;
    uint num_blocks; // q_dim / 256
    uint seed;
};

// Fused `attn_out * fast_sigmoid(gate)` + Signed FWHT-256 -> `x_rot_out`!
// Eliminates 11 `rotate_hint8_b256` dispatches + 11 global barriers + 11 `attn_out` DRAM round-trips on QSA!
// Grid: (num_blocks, seq_len, 1), TG: (32, 1, 1).
kernel void qwen4_attn_sigmoid_gate_rotate_h8(
    device const float* attn_out    [[buffer(0)]],
    device const float* gate        [[buffer(1)]],
    device float* x_rot_out         [[buffer(2)]],
    constant AttnGateRotateParams& p [[buffer(3)]],
    uint2 tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]])
{
    const uint blk = tg_id.x;
    const uint m = tg_id.y;
    if (blk >= p.num_blocks || m >= p.seq_len) return;

    const uint local_col = blk * 256u + simd_lane * 8u;
    const ulong off = (ulong)m * (ulong)p.q_dim + (ulong)local_col;

    const float4 a4 = *reinterpret_cast<device const float4*>(attn_out + off);
    const float4 b4 = *reinterpret_cast<device const float4*>(attn_out + off + 4u);
    const float4 ga = *reinterpret_cast<device const float4*>(gate + off);
    const float4 gb = *reinterpret_cast<device const float4*>(gate + off + 4u);

    float v[8] = {
        a4.x * fast_sigmoid(ga.x) * hadamard_sign_f32(local_col + 0u, p.seed),
        a4.y * fast_sigmoid(ga.y) * hadamard_sign_f32(local_col + 1u, p.seed),
        a4.z * fast_sigmoid(ga.z) * hadamard_sign_f32(local_col + 2u, p.seed),
        a4.w * fast_sigmoid(ga.w) * hadamard_sign_f32(local_col + 3u, p.seed),
        b4.x * fast_sigmoid(gb.x) * hadamard_sign_f32(local_col + 4u, p.seed),
        b4.y * fast_sigmoid(gb.y) * hadamard_sign_f32(local_col + 5u, p.seed),
        b4.z * fast_sigmoid(gb.z) * hadamard_sign_f32(local_col + 6u, p.seed),
        b4.w * fast_sigmoid(gb.w) * hadamard_sign_f32(local_col + 7u, p.seed),
    };
    fwht256_in_register(v, simd_lane);
    *reinterpret_cast<device float4*>(x_rot_out + off) = float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<device float4*>(x_rot_out + off + 4u) = float4(v[4], v[5], v[6], v[7]);
}

// Per-row HINT8-PC fused `attn_out * fast_sigmoid(gate)` + Signed FWHT-256 + symmetric INT8 quantization!
// Grid: (seq_len, 1, 1), TG: (256, 1, 1) (8 SGs, up to 32 blocks / q_dim <= 8192 kept in registers!).
kernel void qwen4_attn_sigmoid_gate_fwht_i8_pc(
    device const float* attn_out     [[buffer(0)]],
    device const float* gate         [[buffer(1)]],
    device int8_t* x_i8_out          [[buffer(2)]],
    device float* x_scales_out       [[buffer(3)]],
    constant AttnGateRotateParams& p [[buffer(4)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    const uint m = tg_id;
    if (m >= p.seq_len) return;

    threadgroup float sg_amax[8];
    float v[4][8];
    float local_amax = 0.0f;
    uint nb = 0u;
    for (uint blk = simd_id; blk < p.num_blocks && nb < 4u; blk += 8u, ++nb) {
        const uint local_col = blk * 256u + simd_lane * 8u;
        const ulong off = (ulong)m * (ulong)p.q_dim + (ulong)local_col;
        const float4 a4 = *reinterpret_cast<device const float4*>(attn_out + off);
        const float4 b4 = *reinterpret_cast<device const float4*>(attn_out + off + 4u);
        const float4 ga = *reinterpret_cast<device const float4*>(gate + off);
        const float4 gb = *reinterpret_cast<device const float4*>(gate + off + 4u);
        v[nb][0] = a4.x * fast_sigmoid(ga.x) * hadamard_sign_f32(local_col + 0u, p.seed);
        v[nb][1] = a4.y * fast_sigmoid(ga.y) * hadamard_sign_f32(local_col + 1u, p.seed);
        v[nb][2] = a4.z * fast_sigmoid(ga.z) * hadamard_sign_f32(local_col + 2u, p.seed);
        v[nb][3] = a4.w * fast_sigmoid(ga.w) * hadamard_sign_f32(local_col + 3u, p.seed);
        v[nb][4] = b4.x * fast_sigmoid(gb.x) * hadamard_sign_f32(local_col + 4u, p.seed);
        v[nb][5] = b4.y * fast_sigmoid(gb.y) * hadamard_sign_f32(local_col + 5u, p.seed);
        v[nb][6] = b4.z * fast_sigmoid(gb.z) * hadamard_sign_f32(local_col + 6u, p.seed);
        v[nb][7] = b4.w * fast_sigmoid(gb.w) * hadamard_sign_f32(local_col + 7u, p.seed);
        fwht256_in_register(v[nb], simd_lane);
        const float m0 = max(max(fabs(v[nb][0]), fabs(v[nb][1])), max(fabs(v[nb][2]), fabs(v[nb][3])));
        const float m1 = max(max(fabs(v[nb][4]), fabs(v[nb][5])), max(fabs(v[nb][6]), fabs(v[nb][7])));
        local_amax = max(local_amax, max(m0, m1));
    }
    local_amax = simd_max(local_amax);
    if (simd_lane == 0u) sg_amax[simd_id] = local_amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float row_amax = 0.0f;
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < 8u; ++s) row_amax = max(row_amax, sg_amax[s]);
    const float scale = row_amax / 127.0f;
    const float inv_scale = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    nb = 0u;
    for (uint blk = simd_id; blk < p.num_blocks && nb < 4u; blk += 8u, ++nb) {
        const uint local_col = blk * 256u + simd_lane * 8u;
        const ulong off = (ulong)m * (ulong)p.q_dim + (ulong)local_col;
        *reinterpret_cast<device char4*>(x_i8_out + off) = char4(
            (char)clamp(rint(v[nb][0] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[nb][1] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[nb][2] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[nb][3] * inv_scale), -127.0f, 127.0f));
        *reinterpret_cast<device char4*>(x_i8_out + off + 4u) = char4(
            (char)clamp(rint(v[nb][4] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[nb][5] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[nb][6] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[nb][7] * inv_scale), -127.0f, 127.0f));
    }
    if (simd_id == 0u && simd_lane == 0u) {
        x_scales_out[m] = scale;
    }
}

// ============================================================================
// 5. Sparse MoE Kernels (Router + HINT8 Decode, Dedup Verify & W8A8 NAX Prefill)
// ============================================================================

struct MoeRouterParams {
    uint m;
    uint d;
    uint num_experts;
    uint top_k;
};

kernel void qwen4_moe_router_proj_bf16(
    device const float* x            [[buffer(0)]],
    device const ushort* gate_w      [[buffer(1)]],
    device const ushort* sh_egate_w  [[buffer(2)]],
    device float* router_logits      [[buffer(3)]],
    device float* sh_gate_out        [[buffer(4)]],
    constant MoeRouterParams& p      [[buffer(5)]],
    uint2 tg_id                      [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg_id.x * 4u + simd_id;
    const uint m = tg_id.y;
    if (m >= p.m || row > p.num_experts) return;

    device const float* xm = x + (ulong)m * (ulong)p.d;
    device const ushort* gw = (row < p.num_experts) ? (gate_w + (ulong)row * (ulong)p.d) : sh_egate_w;

    float acc = 0.0f;
    for (uint j = simd_lane * 8u; j < p.d; j += 256u) {
        const ushort4 gb0 = *reinterpret_cast<device const ushort4*>(gw + j);
        const ushort4 gb1 = *reinterpret_cast<device const ushort4*>(gw + j + 4u);
        const float4 xv0 = *reinterpret_cast<device const float4*>(xm + j);
        const float4 xv1 = *reinterpret_cast<device const float4*>(xm + j + 4u);
        const float4 gf0 = float4(bf16_to_f32(gb0.x), bf16_to_f32(gb0.y), bf16_to_f32(gb0.z), bf16_to_f32(gb0.w));
        const float4 gf1 = float4(bf16_to_f32(gb1.x), bf16_to_f32(gb1.y), bf16_to_f32(gb1.z), bf16_to_f32(gb1.w));
        acc += dot(gf0, xv0) + dot(gf1, xv1);
    }
    acc = simd_sum(acc);
    if (simd_lane == 0u) {
        if (row < p.num_experts) {
            router_logits[(ulong)m * (ulong)p.num_experts + (ulong)row] = acc;
        } else {
            sh_gate_out[m] = fast_sigmoid(acc);
        }
    }
}

template <uint FIXED_M>
static inline void qwen4_moe_router_proj_smallm_impl(
    device const float* x,
    device const ushort* gw,
    device float* router_logits,
    device float* sh_gate_out,
    constant MoeRouterParams& p,
    uint row,
    uint simd_lane)
{
    float acc[FIXED_M];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < FIXED_M; ++t) acc[t] = 0.0f;

    // Preserve exact M=1 decode reduction order (`j = simd_lane * 8; j += 256`) across all M=1..8
    // so router logits and shared_expert_gate match M=1 bit-for-bit!
    for (uint j = simd_lane * 8u; j < p.d; j += 256u) {
        const ushort4 gb0 = *reinterpret_cast<device const ushort4*>(gw + j);
        const ushort4 gb1 = *reinterpret_cast<device const ushort4*>(gw + j + 4u);
        const float4 gf0 = float4(bf16_to_f32(gb0.x), bf16_to_f32(gb0.y), bf16_to_f32(gb0.z), bf16_to_f32(gb0.w));
        const float4 gf1 = float4(bf16_to_f32(gb1.x), bf16_to_f32(gb1.y), bf16_to_f32(gb1.z), bf16_to_f32(gb1.w));
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < FIXED_M; ++t) {
            device const float* xt = x + (ulong)t * (ulong)p.d + (ulong)j;
            acc[t] += dot(gf0, *reinterpret_cast<device const float4*>(xt))
                    + dot(gf1, *reinterpret_cast<device const float4*>(xt + 4u));
        }
    }

    float s[FIXED_M];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < FIXED_M; ++t) s[t] = simd_sum(acc[t]);

    if (simd_lane == 0u) {
        if (row < p.num_experts) {
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < FIXED_M; ++t) {
                router_logits[(ulong)t * (ulong)p.num_experts + (ulong)row] = s[t];
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < FIXED_M; ++t) {
                sh_gate_out[t] = fast_sigmoid(s[t]);
            }
        }
    }
}

// Small-M (M = 2..8) BF16 router projection: specialized branchless `<FIXED_M>` (8-BF16/iter for M<=4!).
// Grid: (ceil((num_experts + 1) / 4), 1, 1), TG: (128, 1, 1).
kernel void qwen4_moe_router_proj_smallm_bf16(
    device const float* x            [[buffer(0)]],
    device const ushort* gate_w      [[buffer(1)]],
    device const ushort* sh_egate_w  [[buffer(2)]],
    device float* router_logits      [[buffer(3)]],
    device float* sh_gate_out        [[buffer(4)]],
    constant MoeRouterParams& p      [[buffer(5)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg_id * 4u + simd_id;
    if (row > p.num_experts) return;

    device const ushort* gw = (row < p.num_experts) ? (gate_w + (ulong)row * (ulong)p.d) : sh_egate_w;
    switch (p.m) {
        case 2u: qwen4_moe_router_proj_smallm_impl<2u>(x, gw, router_logits, sh_gate_out, p, row, simd_lane); break;
        case 3u: qwen4_moe_router_proj_smallm_impl<3u>(x, gw, router_logits, sh_gate_out, p, row, simd_lane); break;
        case 4u: qwen4_moe_router_proj_smallm_impl<4u>(x, gw, router_logits, sh_gate_out, p, row, simd_lane); break;
        case 5u: qwen4_moe_router_proj_smallm_impl<5u>(x, gw, router_logits, sh_gate_out, p, row, simd_lane); break;
        case 6u: qwen4_moe_router_proj_smallm_impl<6u>(x, gw, router_logits, sh_gate_out, p, row, simd_lane); break;
        case 7u: qwen4_moe_router_proj_smallm_impl<7u>(x, gw, router_logits, sh_gate_out, p, row, simd_lane); break;
        case 8u: qwen4_moe_router_proj_smallm_impl<8u>(x, gw, router_logits, sh_gate_out, p, row, simd_lane); break;
        default: qwen4_moe_router_proj_smallm_impl<1u>(x, gw, router_logits, sh_gate_out, p, row, simd_lane); break;
    }
}

struct SharedSwiGluParams {
    uint m;
    uint n;
    uint k;
    uint num_blocks;
};

template <uint FIXED_M, bool TWO_ROW>
static inline void qwen4_shared_swiglu_smallm_h8_impl(
    device const float* x_rot,
    device const char* w_gate,
    device const float* s_gate,
    device const char* w_up,
    device const float* s_up,
    device float* out,
    constant SharedSwiGluParams& p,
    uint tg_id,
    uint simd_lane,
    uint simd_id)
{
    const uint r0 = TWO_ROW ? (tg_id * 8u + simd_id * 2u) : (tg_id * 4u + simd_id);
    if (r0 >= p.n) return;
    const bool has_r1 = TWO_ROW && (r0 + 1u < p.n);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    device const uint4* gw0 = reinterpret_cast<device const uint4*>(w_gate + (ulong)r0 * (ulong)p.k);
    device const uint4* uw0 = reinterpret_cast<device const uint4*>(w_up   + (ulong)r0 * (ulong)p.k);
    device const uint4* gw1 = reinterpret_cast<device const uint4*>(w_gate + (ulong)r1 * (ulong)p.k);
    device const uint4* uw1 = reinterpret_cast<device const uint4*>(w_up   + (ulong)r1 * (ulong)p.k);

    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;

    const float sg0 = s_gate[r0], su0 = s_up[r0];
    const float sg1 = (TWO_ROW && has_r1) ? s_gate[r1] : 0.0f;
    const float su1 = (TWO_ROW && has_r1) ? s_up[r1] : 0.0f;

    float g0[FIXED_M], u0[FIXED_M];
    float g1[FIXED_M], u1[FIXED_M];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < FIXED_M; ++t) {
        g0[t] = 0.0f; u0[t] = 0.0f;
        if (TWO_ROW) { g1[t] = 0.0f; u1[t] = 0.0f; }
    }

    for (uint g = 0u; g < p.num_blocks; g += 2u) {
        const uint bg = g + blk_half;
        if (bg < p.num_blocks) {
            const uint w_idx = (bg << 4) + lane_in_blk;
            const uint4 wg0 = gw0[w_idx], wu0 = uw0[w_idx];
            uint4 wg1 = wg0, wu1 = wu0;
            if (TWO_ROW && has_r1) {
                wg1 = gw1[w_idx]; wu1 = uw1[w_idx];
            }
            const uint x_off = (bg << 6) + (lane_in_blk << 2);
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < FIXED_M; ++t) {
                device const float4* xm = reinterpret_cast<device const float4*>(x_rot + (ulong)t * (ulong)p.k);
                const float4 xv0 = xm[x_off + 0u], xv1 = xm[x_off + 1u], xv2 = xm[x_off + 2u], xv3 = xm[x_off + 3u];
                g0[t] += dot_f32x16_u4(xv0, xv1, xv2, xv3, wg0);
                u0[t] += dot_f32x16_u4(xv0, xv1, xv2, xv3, wu0);
                if (TWO_ROW && has_r1) {
                    g1[t] += dot_f32x16_u4(xv0, xv1, xv2, xv3, wg1);
                    u1[t] += dot_f32x16_u4(xv0, xv1, xv2, xv3, wu1);
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint t = 0u; t < FIXED_M; ++t) {
        const float fg0 = simd_reduce_sum_xor(g0[t]) * sg0;
        const float fu0 = simd_reduce_sum_xor(u0[t]) * su0;
        const float fg1 = (TWO_ROW && has_r1) ? (simd_reduce_sum_xor(g1[t]) * sg1) : 0.0f;
        const float fu1 = (TWO_ROW && has_r1) ? (simd_reduce_sum_xor(u1[t]) * su1) : 0.0f;
        if (simd_lane == 0u) {
            const ulong base = (ulong)t * (ulong)p.n;
            out[base + r0] = fast_silu(fg0) * fu0;
            if (TWO_ROW && has_r1) out[base + r1] = fast_silu(fg1) * fu1;
        }
    }
}

// Specialized Small-M (M = 2..8) HINT8 Shared-Expert SwiGLU:
// 2-row/SG for M <= 4 (Grid: ceil(N/8), 2x x_rot reuse!), 1-row/SG for M = 5..8 (Grid: ceil(N/4)), ZERO inner branches!
kernel void qwen4_shared_swiglu_smallm_h8_f32(
    device const float* x_rot     [[buffer(0)]],
    device const char* w_gate     [[buffer(1)]],
    device const float* s_gate    [[buffer(2)]],
    device const char* w_up       [[buffer(3)]],
    device const float* s_up      [[buffer(4)]],
    device float* out             [[buffer(5)]],
    constant SharedSwiGluParams& p [[buffer(6)]],
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    switch (p.m) {
        case 2u: qwen4_shared_swiglu_smallm_h8_impl<2u, true>(x_rot, w_gate, s_gate, w_up, s_up, out, p, tg_id, simd_lane, simd_id); break;
        case 3u: qwen4_shared_swiglu_smallm_h8_impl<3u, true>(x_rot, w_gate, s_gate, w_up, s_up, out, p, tg_id, simd_lane, simd_id); break;
        case 4u: qwen4_shared_swiglu_smallm_h8_impl<4u, true>(x_rot, w_gate, s_gate, w_up, s_up, out, p, tg_id, simd_lane, simd_id); break;
        case 5u: qwen4_shared_swiglu_smallm_h8_impl<5u, false>(x_rot, w_gate, s_gate, w_up, s_up, out, p, tg_id, simd_lane, simd_id); break;
        case 6u: qwen4_shared_swiglu_smallm_h8_impl<6u, false>(x_rot, w_gate, s_gate, w_up, s_up, out, p, tg_id, simd_lane, simd_id); break;
        case 7u: qwen4_shared_swiglu_smallm_h8_impl<7u, false>(x_rot, w_gate, s_gate, w_up, s_up, out, p, tg_id, simd_lane, simd_id); break;
        case 8u: qwen4_shared_swiglu_smallm_h8_impl<8u, false>(x_rot, w_gate, s_gate, w_up, s_up, out, p, tg_id, simd_lane, simd_id); break;
        default: qwen4_shared_swiglu_smallm_h8_impl<1u, true>(x_rot, w_gate, s_gate, w_up, s_up, out, p, tg_id, simd_lane, simd_id); break;
    }
}

struct SharedSwiGluFwhtParams {
    uint m;
    uint n;
    uint k;
    uint num_blocks; // k / 256
    uint seed;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

template <uint FIXED_M, bool TWO_ROW, uint NSG>
static inline void qwen4_shared_swiglu_fwht_h8_impl(
    device const float* x_rot,
    device const char* w_gate,
    device const float* s_gate,
    device const char* w_up,
    device const float* s_up,
    device float* out_rot,
    constant SharedSwiGluFwhtParams& p,
    threadgroup float (&tg_act)[FIXED_M][256],
    uint tg_id,
    uint simd_lane,
    uint simd_id)
{
    const uint blk_base = tg_id * 256u;
    if (blk_base >= p.n) return;

    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    const uint rows_per_step = TWO_ROW ? (NSG * 2u) : NSG;
    const uint num_steps = 256u / rows_per_step;

    for (uint step = 0u; step < num_steps; ++step) {
        const uint local_r0 = step * rows_per_step + (TWO_ROW ? (simd_id * 2u) : simd_id);
        const uint local_r1 = TWO_ROW ? (local_r0 + 1u) : local_r0;
        const uint r0 = blk_base + local_r0;
        const uint r1 = blk_base + local_r1;

        device const uint4* gw0 = reinterpret_cast<device const uint4*>(w_gate + (ulong)r0 * (ulong)p.k);
        device const uint4* uw0 = reinterpret_cast<device const uint4*>(w_up   + (ulong)r0 * (ulong)p.k);
        device const uint4* gw1 = reinterpret_cast<device const uint4*>(w_gate + (ulong)r1 * (ulong)p.k);
        device const uint4* uw1 = reinterpret_cast<device const uint4*>(w_up   + (ulong)r1 * (ulong)p.k);

        const float sg0 = s_gate[r0], su0 = s_up[r0];
        const float sg1 = TWO_ROW ? s_gate[r1] : 0.0f;
        const float su1 = TWO_ROW ? s_up[r1] : 0.0f;

        float g0[FIXED_M], u0[FIXED_M];
        float g1[FIXED_M], u1[FIXED_M];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < FIXED_M; ++t) {
            g0[t] = 0.0f; u0[t] = 0.0f;
            if (TWO_ROW) { g1[t] = 0.0f; u1[t] = 0.0f; }
        }

        for (uint g = 0u; g < p.num_blocks; g += 2u) {
            const uint bg = g + blk_half;
            if (bg < p.num_blocks) {
                const uint w_idx = (bg << 4) + lane_in_blk;
                const uint4 wg0 = gw0[w_idx], wu0 = uw0[w_idx];
                uint4 wg1 = wg0, wu1 = wu0;
                if (TWO_ROW) {
                    wg1 = gw1[w_idx]; wu1 = uw1[w_idx];
                }
                const uint x_off = (bg << 6) + (lane_in_blk << 2);
                #pragma clang loop unroll(full)
                for (uint t = 0u; t < FIXED_M; ++t) {
                    device const float4* xm = reinterpret_cast<device const float4*>(x_rot + (ulong)t * (ulong)p.k);
                    const float4 xv0 = xm[x_off + 0u], xv1 = xm[x_off + 1u], xv2 = xm[x_off + 2u], xv3 = xm[x_off + 3u];
                    g0[t] += dot_f32x16_u4(xv0, xv1, xv2, xv3, wg0);
                    u0[t] += dot_f32x16_u4(xv0, xv1, xv2, xv3, wu0);
                    if (TWO_ROW) {
                        g1[t] += dot_f32x16_u4(xv0, xv1, xv2, xv3, wg1);
                        u1[t] += dot_f32x16_u4(xv0, xv1, xv2, xv3, wu1);
                    }
                }
            }
        }

        #pragma clang loop unroll(full)
        for (uint t = 0u; t < FIXED_M; ++t) {
            const float fg0 = simd_reduce_sum_xor(g0[t]) * sg0;
            const float fu0 = simd_reduce_sum_xor(u0[t]) * su0;
            const float fg1 = TWO_ROW ? (simd_reduce_sum_xor(g1[t]) * sg1) : 0.0f;
            const float fu1 = TWO_ROW ? (simd_reduce_sum_xor(u1[t]) * su1) : 0.0f;
            if (simd_lane == 0u) {
                tg_act[t][local_r0] = fast_silu(fg0) * fu0;
                if (TWO_ROW) tg_act[t][local_r1] = fast_silu(fg1) * fu1;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id < FIXED_M) {
        const ulong base = (ulong)simd_id * (ulong)p.n + (ulong)blk_base;
        q4_fwht256_tg_store_f32(tg_act[simd_id], out_rot + base, blk_base, p.seed, simd_lane);
    }
}

// Fused Decode Shared-Expert SwiGLU + Signed FWHT-256 (M = 1..4, 16 SGs/TG = 512 threads, 1 TG = 256 cols).
// Grid: (N / 256, 1, 1), TG: (512, 1, 1).
kernel void qwen4_shared_swiglu_fwht_m1to4_h8_f32(
    device const float* x_rot         [[buffer(0)]],
    device const char* w_gate         [[buffer(1)]],
    device const float* s_gate        [[buffer(2)]],
    device const char* w_up           [[buffer(3)]],
    device const float* s_up          [[buffer(4)]],
    device float* out_rot             [[buffer(5)]],
    constant SharedSwiGluFwhtParams& p [[buffer(6)]],
    uint tg_id                        [[threadgroup_position_in_grid]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]])
{
    switch (p.m) {
        case 1u: {
            threadgroup float tg_act[1][256];
            qwen4_shared_swiglu_fwht_h8_impl<1u, true, 16u>(x_rot, w_gate, s_gate, w_up, s_up, out_rot, p, tg_act, tg_id, simd_lane, simd_id);
            break;
        }
        case 2u: {
            threadgroup float tg_act[2][256];
            qwen4_shared_swiglu_fwht_h8_impl<2u, true, 16u>(x_rot, w_gate, s_gate, w_up, s_up, out_rot, p, tg_act, tg_id, simd_lane, simd_id);
            break;
        }
        case 3u: {
            threadgroup float tg_act[3][256];
            qwen4_shared_swiglu_fwht_h8_impl<3u, true, 16u>(x_rot, w_gate, s_gate, w_up, s_up, out_rot, p, tg_act, tg_id, simd_lane, simd_id);
            break;
        }
        default: {
            threadgroup float tg_act[4][256];
            qwen4_shared_swiglu_fwht_h8_impl<4u, true, 16u>(x_rot, w_gate, s_gate, w_up, s_up, out_rot, p, tg_act, tg_id, simd_lane, simd_id);
            break;
        }
    }
}

#if QWEN4_HAS_MPP_NAX
// Apple M5+ NAX FP32 Router Projection (`M >= 32`, `D % 64 == 0`):
// Computes `router_logits[M, E] = x[M, D] @ gate_w[E, D]^T` + `sh_gate_out[M] = sigmoid(x @ sh_egate_w)`
// using 32x64x64 FP32 NAX matmul2d tiles for exact parity with M < 32 FP32 routing (zero expert flips!).
// Grid: (ceil((num_experts + 1) / 64), ceil(M / 32), 1), TG: (128, 1, 1).
struct MoeRouterNaxShared {
    float x_tile[32][64];
    float w_tile[64][64];
};

kernel void qwen4_moe_router_proj_bf16_nax(
    device const float* x            [[buffer(0)]],
    device const ushort* gate_w      [[buffer(1)]],
    device const ushort* sh_egate_w  [[buffer(2)]],
    device float* router_logits      [[buffer(3)]],
    device float* sh_gate_out        [[buffer(4)]],
    constant MoeRouterParams& p      [[buffer(5)]],
    uint2 tg_id                      [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    const uint n_base = tg_id.x * 64u;
    const uint m_base = tg_id.y * 32u;
    const uint total_n = p.num_experts + 1u;
    if (n_base >= total_n || m_base >= p.m) return;

    threadgroup MoeRouterNaxShared sh;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;

    auto tX = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(&sh.x_tile[0][0], dextents<int32_t, 2>(64, 32));
    auto tW = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(&sh.w_tile[0][0], dextents<int32_t, 2>(64, 64));
    const int sg_m = (int)((simd_id >> 1) * 16u);
    const int sg_n = (int)((simd_id & 1u) * 32u);
    auto sX = tX.template slice<64, 16>(0, sg_m);
    auto sW = tW.template slice<64, 32>(0, sg_n);
    auto cT = op.template get_destination_cooperative_tensor<decltype(sX), decltype(sW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    const uint lane_k = simd_lane * 2u;
    for (uint k_base = 0u; k_base < p.d; k_base += 64u) {
        for (uint r = simd_id; r < 32u; r += 4u) {
            const uint gm = m_base + r;
            const uint kk = k_base + lane_k;
            if (gm < p.m && kk + 1u < p.d) {
                const float2 xv = *reinterpret_cast<device const float2*>(x + (ulong)gm * (ulong)p.d + (ulong)kk);
                sh.x_tile[r][lane_k + 0u] = xv.x;
                sh.x_tile[r][lane_k + 1u] = xv.y;
            } else {
                sh.x_tile[r][lane_k + 0u] = 0.0f;
                sh.x_tile[r][lane_k + 1u] = 0.0f;
            }
        }
        for (uint r = simd_id; r < 64u; r += 4u) {
            const uint gn = n_base + r;
            const uint kk = k_base + lane_k;
            if (gn < p.num_experts && kk + 1u < p.d) {
                const ushort2 gb = *reinterpret_cast<device const ushort2*>(gate_w + (ulong)gn * (ulong)p.d + (ulong)kk);
                sh.w_tile[r][lane_k + 0u] = bf16_to_f32(gb.x);
                sh.w_tile[r][lane_k + 1u] = bf16_to_f32(gb.y);
            } else if (gn == p.num_experts && kk + 1u < p.d) {
                const ushort2 gb = *reinterpret_cast<device const ushort2*>(sh_egate_w + (ulong)kk);
                sh.w_tile[r][lane_k + 0u] = bf16_to_f32(gb.x);
                sh.w_tile[r][lane_k + 1u] = bf16_to_f32(gb.y);
            } else {
                sh.w_tile[r][lane_k + 0u] = 0.0f;
                sh.w_tile[r][lane_k + 1u] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(sX, sW, cT);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint gm = m_base + (uint)sg_m + (uint)idx[1];
            const uint gn = n_base + (uint)sg_n + (uint)idx[0];
            if (gm < p.m) {
                if (gn < p.num_experts) {
                    router_logits[(ulong)gm * (ulong)p.num_experts + (ulong)gn] = cT[i];
                } else if (gn == p.num_experts) {
                    sh_gate_out[gm] = fast_sigmoid(cT[i]);
                }
            }
        }
    }
}
#endif

// Fused TopK selection + Small-M (M = 2..8, M * top_k <= 64) Deduplication in a SINGLE TG (m * 32 threads)!
// Uses 64-bit `ulong` masks so up to 64 routed slots (M=8, top_k=8) deduplicate in 1 pass.
kernel void qwen4_moe_router_topk_dedup_smallm(
    device const float* router_logits [[buffer(0)]],
    device uint* topk_idx             [[buffer(1)]],
    device float* topk_w              [[buffer(2)]],
    device uint* unique_meta          [[buffer(3)]],
    device ulong* unique_masks        [[buffer(4)]],
    constant MoeRouterParams& p       [[buffer(5)]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]])
{
    const uint m = simd_id;
    const uint E = p.num_experts;
    const uint K = p.top_k;
    threadgroup uint t_idx[64];

    if (m < p.m) {
        device const float* lg = router_logits + (ulong)m * (ulong)E;
        float v0 = (simd_lane +   0u < E) ? lg[simd_lane +   0u] : -FLT_MAX;
        float v1 = (simd_lane +  32u < E) ? lg[simd_lane +  32u] : -FLT_MAX;
        float v2 = (simd_lane +  64u < E) ? lg[simd_lane +  64u] : -FLT_MAX;
        float v3 = (simd_lane +  96u < E) ? lg[simd_lane +  96u] : -FLT_MAX;
        float v4 = (simd_lane + 128u < E) ? lg[simd_lane + 128u] : -FLT_MAX;
        float v5 = (simd_lane + 160u < E) ? lg[simd_lane + 160u] : -FLT_MAX;
        float v6 = (simd_lane + 192u < E) ? lg[simd_lane + 192u] : -FLT_MAX;
        float v7 = (simd_lane + 224u < E) ? lg[simd_lane + 224u] : -FLT_MAX;

        uint my_idx = 0u;
        float my_val = -FLT_MAX;
        for (uint k = 0u; k < K; ++k) {
            float bv = v0; uint be = simd_lane +   0u;
            if (v1 > bv) { bv = v1; be = simd_lane +  32u; }
            if (v2 > bv) { bv = v2; be = simd_lane +  64u; }
            if (v3 > bv) { bv = v3; be = simd_lane +  96u; }
            if (v4 > bv) { bv = v4; be = simd_lane + 128u; }
            if (v5 > bv) { bv = v5; be = simd_lane + 160u; }
            if (v6 > bv) { bv = v6; be = simd_lane + 192u; }
            if (v7 > bv) { bv = v7; be = simd_lane + 224u; }

            const float gmax = simd_max(bv);
            const uint win_e = simd_min((bv == gmax) ? be : 0xffffffffu);

            if (win_e == simd_lane +   0u) v0 = -FLT_MAX;
            if (win_e == simd_lane +  32u) v1 = -FLT_MAX;
            if (win_e == simd_lane +  64u) v2 = -FLT_MAX;
            if (win_e == simd_lane +  96u) v3 = -FLT_MAX;
            if (win_e == simd_lane + 128u) v4 = -FLT_MAX;
            if (win_e == simd_lane + 160u) v5 = -FLT_MAX;
            if (win_e == simd_lane + 192u) v6 = -FLT_MAX;
            if (win_e == simd_lane + 224u) v7 = -FLT_MAX;

            if (simd_lane == k) {
                my_idx = win_e;
                my_val = gmax;
            }
        }

        const float max_v = simd_broadcast(my_val, 0u);
        const float ex = (simd_lane < K) ? exp(my_val - max_v) : 0.0f;
        const float sum_e = simd_sum(ex);
        if (simd_lane < K) {
            const uint slot = m * K + simd_lane;
            topk_idx[slot] = my_idx;
            topk_w[slot] = ex / sum_e;
            t_idx[slot] = my_idx;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 100% SIMD-parallel 32-lane dedup + token-ordered single-slot + popcount-descending multi-slot compaction!
    if (simd_id == 0u) {
        const uint total = p.m * K;
        const uint s0 = simd_lane;
        const uint s1 = simd_lane + 32u;
        const uint e0 = (s0 < total) ? t_idx[s0] : 0xFFFFFFFFu;
        const uint e1 = (s1 < total) ? t_idx[s1] : 0xFFFFFFFFu;

        ulong msk0 = 0ul;
        ulong msk1 = 0ul;
        for (uint j = 0u; j < total; ++j) {
            const uint ej = t_idx[j];
            const ulong bit = (1ul << j);
            if (ej == e0) msk0 |= bit;
            if (total > 32u && ej == e1) msk1 |= bit;
        }

        const bool canon0 = (s0 < total) && ((uint)ctz(msk0) == s0);
        const bool canon1 = (s1 < total) && ((uint)ctz(msk1) == s1);
        const uint pop0 = canon0 ? (uint)popcount(msk0) : 0u;
        const uint pop1 = canon1 ? (uint)popcount(msk1) : 0u;
        const bool is_s0 = (pop0 == 1u);
        const bool is_s1 = (pop1 == 1u);

        const uint off_s0 = simd_prefix_exclusive_sum(is_s0 ? 1u : 0u);
        const uint cnt_s0 = simd_sum(is_s0 ? 1u : 0u);
        const uint off_s1 = cnt_s0 + simd_prefix_exclusive_sum(is_s1 ? 1u : 0u);
        const uint n_single = cnt_s0 + simd_sum(is_s1 ? 1u : 0u);

        if (is_s0) {
            unique_meta[1u + off_s0] = e0;
            unique_masks[off_s0] = msk0;
            unique_meta[74u + off_s0] = s0;
        }
        if (is_s1) {
            unique_meta[1u + off_s1] = e1;
            unique_masks[off_s1] = msk1;
            unique_meta[74u + off_s1] = s1;
        }

        // Exact token-grouped prefix sums `unique_meta[65..65+M]` in 1 cycle via 64-bit ballot!
        const ulong b0 = (ulong)(uint)static_cast<simd_vote::vote_t>(simd_ballot(is_s0));
        const ulong b1 = (ulong)(uint)static_cast<simd_vote::vote_t>(simd_ballot(is_s1));
        const ulong single_slots_mask = b0 | (b1 << 32);
        if (simd_lane <= p.m) {
            const uint cut = simd_lane * K;
            const ulong lo_mask = (cut >= 64u) ? ~0ul : ((1ul << cut) - 1ul);
            unique_meta[65u + simd_lane] = (uint)popcount(single_slots_mask & lo_mask);
        }

        // Popcount-descending multi-slot compaction in parallel (only p.m - 1 <= 7 bucket sweeps!)
        uint multi_run = 0u;
        for (uint tp = p.m; tp >= 2u; --tp) {
            const bool h0 = (pop0 == tp);
            const bool h1 = (pop1 == tp);
            const uint o0 = simd_prefix_exclusive_sum(h0 ? 1u : 0u);
            const uint c0 = simd_sum(h0 ? 1u : 0u);
            const uint o1 = c0 + simd_prefix_exclusive_sum(h1 ? 1u : 0u);
            const uint c1 = simd_sum(h1 ? 1u : 0u);
            if (h0) {
                const uint dst = n_single + multi_run + o0;
                unique_meta[1u + dst] = e0;
                unique_masks[dst] = msk0;
            }
            if (h1) {
                const uint dst = n_single + multi_run + o1;
                unique_meta[1u + dst] = e1;
                unique_masks[dst] = msk1;
            }
            multi_run += c0 + c1;
        }

        if (simd_lane == 0u) {
            const uint n_uniq = n_single + multi_run;
            unique_meta[0] = n_uniq;
            unique_meta[139] = n_single;
            // Indirect MTLDispatchThreadgroupsIndirectArguments (all 16-byte aligned):
            // [140..142]: single-slot 2-row/SG { ceil(moe_ff/8), n_single, 1 }
            // [144..146]: multi-slot  2-row/SG { ceil(moe_ff/8), n_multi,  1 }
            // [148..150]: M==2 dedup  2-row/SG { ceil(moe_ff/8), n_uniq,   1 }
            // [152..154]: single-slot fused FWHT-256 { moe_ff/256, n_single, 1 }
            // [156..158]: multi-slot  fused FWHT-256 { moe_ff/256, n_multi,  1 }
            const uint gx8 = (p.d + 7u) >> 3;
            const uint gx256 = p.d >> 8;
            unique_meta[140] = gx8;
            unique_meta[141] = n_single;
            unique_meta[142] = 1u;
            unique_meta[144] = gx8;
            unique_meta[145] = multi_run;
            unique_meta[146] = 1u;
            unique_meta[148] = gx8;
            unique_meta[149] = n_uniq;
            unique_meta[150] = 1u;
            unique_meta[152] = gx256;
            unique_meta[153] = n_single;
            unique_meta[154] = 1u;
            unique_meta[156] = gx256;
            unique_meta[157] = multi_run;
            unique_meta[158] = 1u;
        }
    }
}

kernel void qwen4_moe_router_topk_select(
    device const float* router_logits [[buffer(0)]],
    device uint* topk_idx             [[buffer(1)]],
    device float* topk_w              [[buffer(2)]],
    constant MoeRouterParams& p       [[buffer(3)]],
    uint m                            [[threadgroup_position_in_grid]],
    uint simd_lane                    [[thread_index_in_simdgroup]])
{
    if (m >= p.m) return;

    const uint E = p.num_experts;
    const uint K = p.top_k;
    device const float* lg = router_logits + (ulong)m * (ulong)E;

    float v0 = (simd_lane +   0u < E) ? lg[simd_lane +   0u] : -FLT_MAX;
    float v1 = (simd_lane +  32u < E) ? lg[simd_lane +  32u] : -FLT_MAX;
    float v2 = (simd_lane +  64u < E) ? lg[simd_lane +  64u] : -FLT_MAX;
    float v3 = (simd_lane +  96u < E) ? lg[simd_lane +  96u] : -FLT_MAX;
    float v4 = (simd_lane + 128u < E) ? lg[simd_lane + 128u] : -FLT_MAX;
    float v5 = (simd_lane + 160u < E) ? lg[simd_lane + 160u] : -FLT_MAX;
    float v6 = (simd_lane + 192u < E) ? lg[simd_lane + 192u] : -FLT_MAX;
    float v7 = (simd_lane + 224u < E) ? lg[simd_lane + 224u] : -FLT_MAX;

    uint my_idx = 0u;
    float my_val = -FLT_MAX;

    for (uint k = 0u; k < K; ++k) {
        float bv = v0; uint be = simd_lane +   0u;
        if (v1 > bv) { bv = v1; be = simd_lane +  32u; }
        if (v2 > bv) { bv = v2; be = simd_lane +  64u; }
        if (v3 > bv) { bv = v3; be = simd_lane +  96u; }
        if (v4 > bv) { bv = v4; be = simd_lane + 128u; }
        if (v5 > bv) { bv = v5; be = simd_lane + 160u; }
        if (v6 > bv) { bv = v6; be = simd_lane + 192u; }
        if (v7 > bv) { bv = v7; be = simd_lane + 224u; }

        const float gmax = simd_max(bv);
        const uint win_e = simd_min((bv == gmax) ? be : 0xffffffffu);

        if (win_e == simd_lane +   0u) v0 = -FLT_MAX;
        if (win_e == simd_lane +  32u) v1 = -FLT_MAX;
        if (win_e == simd_lane +  64u) v2 = -FLT_MAX;
        if (win_e == simd_lane +  96u) v3 = -FLT_MAX;
        if (win_e == simd_lane + 128u) v4 = -FLT_MAX;
        if (win_e == simd_lane + 160u) v5 = -FLT_MAX;
        if (win_e == simd_lane + 192u) v6 = -FLT_MAX;
        if (win_e == simd_lane + 224u) v7 = -FLT_MAX;

        if (simd_lane == k) {
            my_idx = win_e;
            my_val = gmax;
        }
    }

    const float max_v = simd_broadcast(my_val, 0u);
    const float ex = (simd_lane < K) ? exp(my_val - max_v) : 0.0f;
    const float sum_e = simd_sum(ex);
    if (simd_lane < K) {
        topk_idx[(ulong)m * (ulong)K + (ulong)simd_lane] = my_idx;
        topk_w[(ulong)m * (ulong)K + (ulong)simd_lane] = ex / sum_e;
    }
}

struct MoeExpertParams {
    uint m;
    uint d;
    uint moe_ff;
    uint shared_ff;
    uint top_k;
    uint num_experts;
    uint d_blocks;     // d / 256
    uint ff_blocks;    // moe_ff / 256
    uint sh_ff_blocks; // shared_ff / 256
    uint hc_count;
    uint seed;
    uint _pad_e;
};

// M = 1 (or generic small-M) 2-row/SG HINT8 pre-rotated MoE gate + up + SiLU*up.
// Grid: (ceil(moe_ff / 8), top_k, M), TG: (128, 1, 1).
kernel void qwen4_moe_gate_up_silu_h8(
    device const float* x_rot      [[buffer(0)]], // [M, D] pre-rotated
    device const uint* topk_idx    [[buffer(1)]], // [M, top_k]
    device const char* gate_w      [[buffer(2)]], // [E, moe_ff, D]
    device const float* gate_s     [[buffer(3)]], // [E, d_blocks, moe_ff]
    device const char* up_w        [[buffer(4)]], // [E, moe_ff, D]
    device const float* up_s       [[buffer(5)]], // [E, d_blocks, moe_ff]
    device float* act_out          [[buffer(6)]], // [M, top_k, moe_ff]
    constant MoeExpertParams& p    [[buffer(7)]],
    uint3 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tg_id.x * 8u + simd_id * 2u;
    const uint k_slot = tg_id.y;
    const uint m = tg_id.z;
    if (r0 >= p.moe_ff || k_slot >= p.top_k || m >= p.m) return;
    const bool has_r1 = (r0 + 1u < p.moe_ff);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    const uint e = topk_idx[(ulong)m * (ulong)p.top_k + (ulong)k_slot];
    const ulong exp_w_base = (ulong)e * (ulong)p.moe_ff * (ulong)p.d;
    const ulong exp_s_base = (ulong)e * (ulong)p.moe_ff;

    device const float4* x4 = reinterpret_cast<device const float4*>(x_rot + (ulong)m * (ulong)p.d);
    device const uint4* gw0 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r0 * (ulong)p.d);
    device const uint4* uw0 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r0 * (ulong)p.d);
    device const uint4* gw1 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r1 * (ulong)p.d);
    device const uint4* uw1 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r1 * (ulong)p.d);

    const float sc_g0 = gate_s[exp_s_base + r0], sc_u0 = up_s[exp_s_base + r0];
    const float sc_g1 = has_r1 ? gate_s[exp_s_base + r1] : 0.0f;
    const float sc_u1 = has_r1 ? up_s[exp_s_base + r1] : 0.0f;

    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;

    for (uint g = 0u; g < p.d_blocks; g += 2u) {
        const uint bg = g + blk_half;
        if (bg < p.d_blocks) {
            const uint x_off = (bg << 6) + (lane_in_blk << 2);
            const float4 xv0 = x4[x_off + 0u];
            const float4 xv1 = x4[x_off + 1u];
            const float4 xv2 = x4[x_off + 2u];
            const float4 xv3 = x4[x_off + 3u];
            const uint w_idx = (bg << 4) + lane_in_blk;
            const uint4 wg0 = gw0[w_idx], wu0 = uw0[w_idx];
            const uint4 wg1 = has_r1 ? gw1[w_idx] : wg0;
            const uint4 wu1 = has_r1 ? uw1[w_idx] : wu0;
            g0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wg0);
            u0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wu0);
            if (has_r1) {
                g1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wg1);
                u1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wu1);
            }
        }
    }

    const float sg0 = simd_reduce_sum_xor(g0) * sc_g0;
    const float su0 = simd_reduce_sum_xor(u0) * sc_u0;
    const float sg1 = has_r1 ? (simd_reduce_sum_xor(g1) * sc_g1) : 0.0f;
    const float su1 = has_r1 ? (simd_reduce_sum_xor(u1) * sc_u1) : 0.0f;
    if (simd_lane == 0u) {
        const ulong base = ((ulong)m * (ulong)p.top_k + (ulong)k_slot) * (ulong)p.moe_ff;
        act_out[base + r0] = fast_silu(sg0) * su0;
        if (has_r1) act_out[base + r1] = fast_silu(sg1) * su1;
    }
}

// Fused M = 1 Router Top-K Selection (E <= 256, K <= 32) + 2-row/SG HINT8 Routed Gate+Up+SiLU!
// Eliminates 40 standalone 1-TG `qwen4_moe_router_topk_select` dispatches + 40 global barriers/tok by
// computing exact bit-identical Top-K selection in `simd_id == 0` prologue (only `k_slot + 1` iterations
// on non-metadata TGs; TG `(0, 0)` writes `topk_idx[0..K-1]` and softmax-normalized `topk_w[0..K-1]`).
// Grid: (ceil(moe_ff / 8), top_k, 1), TG: (128, 1, 1).
kernel void qwen4_moe_topk_gate_up_silu_h8(
    device const float* x_rot         [[buffer(0)]], // [D] pre-rotated
    device const float* router_logits [[buffer(1)]], // [E]
    device uint* topk_idx             [[buffer(2)]], // [top_k] (written by tg_id.x == 0 && k_slot == 0)
    device float* topk_w              [[buffer(3)]], // [top_k] (written by tg_id.x == 0 && k_slot == 0)
    device const char* gate_w         [[buffer(4)]], // [E, moe_ff, D]
    device const float* gate_s        [[buffer(5)]], // [E, moe_ff]
    device const char* up_w           [[buffer(6)]], // [E, moe_ff, D]
    device const float* up_s          [[buffer(7)]], // [E, moe_ff]
    device float* act_out             [[buffer(8)]], // [top_k, moe_ff]
    constant MoeExpertParams& p       [[buffer(9)]],
    uint2 tg_id                       [[threadgroup_position_in_grid]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]])
{
    const uint k_slot = tg_id.y;
    if (k_slot >= p.top_k) return;

    threadgroup uint tg_e[1];
    if (simd_id == 0u) {
        const uint E = p.num_experts;
        const uint K = p.top_k;
        const bool write_meta = (tg_id.x == 0u && k_slot == 0u);
        const uint n_iters = write_meta ? K : (k_slot + 1u);

        float v0 = (simd_lane +   0u < E) ? router_logits[simd_lane +   0u] : -FLT_MAX;
        float v1 = (simd_lane +  32u < E) ? router_logits[simd_lane +  32u] : -FLT_MAX;
        float v2 = (simd_lane +  64u < E) ? router_logits[simd_lane +  64u] : -FLT_MAX;
        float v3 = (simd_lane +  96u < E) ? router_logits[simd_lane +  96u] : -FLT_MAX;
        float v4 = (simd_lane + 128u < E) ? router_logits[simd_lane + 128u] : -FLT_MAX;
        float v5 = (simd_lane + 160u < E) ? router_logits[simd_lane + 160u] : -FLT_MAX;
        float v6 = (simd_lane + 192u < E) ? router_logits[simd_lane + 192u] : -FLT_MAX;
        float v7 = (simd_lane + 224u < E) ? router_logits[simd_lane + 224u] : -FLT_MAX;

        uint my_idx = 0u;
        float my_val = -FLT_MAX;
        uint chosen_e = 0u;

        for (uint k = 0u; k < n_iters; ++k) {
            float bv = v0; uint be = simd_lane +   0u;
            if (v1 > bv) { bv = v1; be = simd_lane +  32u; }
            if (v2 > bv) { bv = v2; be = simd_lane +  64u; }
            if (v3 > bv) { bv = v3; be = simd_lane +  96u; }
            if (v4 > bv) { bv = v4; be = simd_lane + 128u; }
            if (v5 > bv) { bv = v5; be = simd_lane + 160u; }
            if (v6 > bv) { bv = v6; be = simd_lane + 192u; }
            if (v7 > bv) { bv = v7; be = simd_lane + 224u; }

            const float gmax = simd_max(bv);
            const uint win_e = simd_min((bv == gmax) ? be : 0xffffffffu);

            if (win_e == simd_lane +   0u) v0 = -FLT_MAX;
            if (win_e == simd_lane +  32u) v1 = -FLT_MAX;
            if (win_e == simd_lane +  64u) v2 = -FLT_MAX;
            if (win_e == simd_lane +  96u) v3 = -FLT_MAX;
            if (win_e == simd_lane + 128u) v4 = -FLT_MAX;
            if (win_e == simd_lane + 160u) v5 = -FLT_MAX;
            if (win_e == simd_lane + 192u) v6 = -FLT_MAX;
            if (win_e == simd_lane + 224u) v7 = -FLT_MAX;

            if (k == k_slot) chosen_e = win_e;
            if (write_meta && simd_lane == k) {
                my_idx = win_e;
                my_val = gmax;
            }
        }
        if (simd_lane == 0u) tg_e[0] = chosen_e;
        if (write_meta) {
            const float max_v = simd_broadcast(my_val, 0u);
            const float ex = (simd_lane < K) ? exp(my_val - max_v) : 0.0f;
            const float sum_e = simd_sum(ex);
            if (simd_lane < K) {
                topk_idx[simd_lane] = my_idx;
                topk_w[simd_lane] = ex / sum_e;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r0 = tg_id.x * 8u + simd_id * 2u;
    if (r0 >= p.moe_ff) return;
    const bool has_r1 = (r0 + 1u < p.moe_ff);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    const uint e = tg_e[0];
    const ulong exp_w_base = (ulong)e * (ulong)p.moe_ff * (ulong)p.d;
    const ulong exp_s_base = (ulong)e * (ulong)p.moe_ff;

    device const float4* x4 = reinterpret_cast<device const float4*>(x_rot);
    device const uint4* gw0 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r0 * (ulong)p.d);
    device const uint4* uw0 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r0 * (ulong)p.d);
    device const uint4* gw1 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r1 * (ulong)p.d);
    device const uint4* uw1 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r1 * (ulong)p.d);

    const float sc_g0 = gate_s[exp_s_base + r0], sc_u0 = up_s[exp_s_base + r0];
    const float sc_g1 = has_r1 ? gate_s[exp_s_base + r1] : 0.0f;
    const float sc_u1 = has_r1 ? up_s[exp_s_base + r1] : 0.0f;

    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;

    for (uint g = 0u; g < p.d_blocks; g += 2u) {
        const uint bg = g + blk_half;
        if (bg < p.d_blocks) {
            const uint x_off = (bg << 6) + (lane_in_blk << 2);
            const float4 xv0 = x4[x_off + 0u];
            const float4 xv1 = x4[x_off + 1u];
            const float4 xv2 = x4[x_off + 2u];
            const float4 xv3 = x4[x_off + 3u];
            const uint w_idx = (bg << 4) + lane_in_blk;
            const uint4 wg0 = gw0[w_idx], wu0 = uw0[w_idx];
            const uint4 wg1 = has_r1 ? gw1[w_idx] : wg0;
            const uint4 wu1 = has_r1 ? uw1[w_idx] : wu0;
            g0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wg0);
            u0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wu0);
            if (has_r1) {
                g1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wg1);
                u1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wu1);
            }
        }
    }

    const float sg0 = simd_reduce_sum_xor(g0) * sc_g0;
    const float su0 = simd_reduce_sum_xor(u0) * sc_u0;
    const float sg1 = has_r1 ? (simd_reduce_sum_xor(g1) * sc_g1) : 0.0f;
    const float su1 = has_r1 ? (simd_reduce_sum_xor(u1) * sc_u1) : 0.0f;
    if (simd_lane == 0u) {
        const ulong base = (ulong)k_slot * (ulong)p.moe_ff;
        act_out[base + r0] = fast_silu(sg0) * su0;
        if (has_r1) act_out[base + r1] = fast_silu(sg1) * su1;
    }
}

// Fused M = 1 2-row/SG HINT8 pre-rotated MoE down + weighted reduce + shared expert down + HC inject!
// Grid: (ceil(D / 8), 1, 1), TG: (128, 1, 1).
kernel void qwen4_moe_down_inject_h8(
    device const float* moe_act_rot [[buffer(0)]], // [top_k, moe_ff] pre-rotated
    device const uint* topk_idx     [[buffer(1)]], // [top_k]
    device const float* topk_w      [[buffer(2)]], // [top_k]
    device const char* down_w       [[buffer(3)]], // [E, D, moe_ff]
    device const float* down_s      [[buffer(4)]], // [E, ff_blocks, D]
    device const float* sh_act_rot  [[buffer(5)]], // [shared_ff] pre-rotated
    device const float* sh_gate     [[buffer(6)]], // [1]
    device const char* sh_down_w    [[buffer(7)]], // [D, shared_ff]
    device const float* sh_down_s   [[buffer(8)]], // [sh_ff_blocks, D]
    device const float* hc_inject   [[buffer(9)]], // [hc_count]
    device float* hyper             [[buffer(10)]],// [hc_count, D] in-place
    constant MoeExpertParams& p     [[buffer(11)]],
    uint tg_id                      [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tg_id * 8u + simd_id * 2u;
    if (r0 >= p.d) return;
    const bool has_r1 = (r0 + 1u < p.d);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    float tot0 = 0.0f;
    float tot1 = 0.0f;

    if (p.ff_blocks == 2u && (p.top_k & 1u) == 0u) {
        const uint w_idx = (blk_half << 4) + lane_in_blk;
        const uint x_off = (blk_half << 6) + (lane_in_blk << 2);
        const ulong exp_w_stride = (ulong)p.d * 512ul;
        const ulong exp_s_stride = (ulong)p.d;
        for (uint k_slot = 0u; k_slot < p.top_k; k_slot += 2u) {
            const uint e0 = topk_idx[k_slot];
            const uint e1 = topk_idx[k_slot + 1u];
            const float wt0 = topk_w[k_slot];
            const float wt1 = topk_w[k_slot + 1u];

            const ulong ew0 = (ulong)e0 * exp_w_stride;
            const ulong ew1 = (ulong)e1 * exp_w_stride;
            const ulong es0 = (ulong)e0 * exp_s_stride;
            const ulong es1 = (ulong)e1 * exp_s_stride;

            // Issue BOTH experts' DRAM weight & scale loads together for 2x MLP (zero TG barriers!)
            const uint4 w0_r0 = reinterpret_cast<device const uint4*>(down_w + ew0 + (ulong)r0 * 512ul)[w_idx];
            const uint4 w1_r0 = reinterpret_cast<device const uint4*>(down_w + ew1 + (ulong)r0 * 512ul)[w_idx];
            const float sc0_r0 = down_s[es0 + r0];
            const float sc1_r0 = down_s[es1 + r0];
            const uint4 w0_r1 = has_r1 ? reinterpret_cast<device const uint4*>(down_w + ew0 + (ulong)r1 * 512ul)[w_idx] : w0_r0;
            const uint4 w1_r1 = has_r1 ? reinterpret_cast<device const uint4*>(down_w + ew1 + (ulong)r1 * 512ul)[w_idx] : w1_r0;
            const float sc0_r1 = has_r1 ? down_s[es0 + r1] : 0.0f;
            const float sc1_r1 = has_r1 ? down_s[es1 + r1] : 0.0f;

            device const float4* a0 = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)k_slot * 512ul);
            device const float4* a1 = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)(k_slot + 1u) * 512ul);
            {
                const float4 xv0 = a0[x_off], xv1 = a0[x_off + 1u], xv2 = a0[x_off + 2u], xv3 = a0[x_off + 3u];
                tot0 = fma(wt0 * sc0_r0, dot_f32x16_u4(xv0, xv1, xv2, xv3, w0_r0), tot0);
                if (has_r1) tot1 = fma(wt0 * sc0_r1, dot_f32x16_u4(xv0, xv1, xv2, xv3, w0_r1), tot1);
            }
            {
                const float4 xv0 = a1[x_off], xv1 = a1[x_off + 1u], xv2 = a1[x_off + 2u], xv3 = a1[x_off + 3u];
                tot0 = fma(wt1 * sc1_r0, dot_f32x16_u4(xv0, xv1, xv2, xv3, w1_r0), tot0);
                if (has_r1) tot1 = fma(wt1 * sc1_r1, dot_f32x16_u4(xv0, xv1, xv2, xv3, w1_r1), tot1);
            }
        }
    } else {
        for (uint k_slot = 0u; k_slot < p.top_k; ++k_slot) {
            const uint e = topk_idx[k_slot];
            const float wt = topk_w[k_slot];
            device const float4* a4 = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)k_slot * (ulong)p.moe_ff);
            const ulong exp_w_base = (ulong)e * (ulong)p.d * (ulong)p.moe_ff;
            const ulong exp_s_base = (ulong)e * (ulong)p.d;
            device const uint4* dw0 = reinterpret_cast<device const uint4*>(down_w + exp_w_base + (ulong)r0 * (ulong)p.moe_ff);
            device const uint4* dw1 = reinterpret_cast<device const uint4*>(down_w + exp_w_base + (ulong)r1 * (ulong)p.moe_ff);

            float acc0 = 0.0f, acc1 = 0.0f;
            for (uint g = 0u; g < p.ff_blocks; g += 2u) {
                const uint bg = g + blk_half;
                if (bg < p.ff_blocks) {
                    const uint x_off = (bg << 6) + (lane_in_blk << 2);
                    const float4 xv0 = a4[x_off + 0u];
                    const float4 xv1 = a4[x_off + 1u];
                    const float4 xv2 = a4[x_off + 2u];
                    const float4 xv3 = a4[x_off + 3u];
                    const uint w_idx = (bg << 4) + lane_in_blk;
                    acc0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, dw0[w_idx]);
                    if (has_r1) acc1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, dw1[w_idx]);
                }
            }
            tot0 = fma(wt * down_s[exp_s_base + r0], acc0, tot0);
            if (has_r1) tot1 = fma(wt * down_s[exp_s_base + r1], acc1, tot1);
        }
    }

    // Shared expert down (HINT8-PC)
    {
        device const float4* a4 = reinterpret_cast<device const float4*>(sh_act_rot);
        device const uint4* dw0 = reinterpret_cast<device const uint4*>(sh_down_w + (ulong)r0 * (ulong)p.shared_ff);
        device const uint4* dw1 = reinterpret_cast<device const uint4*>(sh_down_w + (ulong)r1 * (ulong)p.shared_ff);
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint g = 0u; g < p.sh_ff_blocks; g += 2u) {
            const uint bg = g + blk_half;
            if (bg < p.sh_ff_blocks) {
                const uint x_off = (bg << 6) + (lane_in_blk << 2);
                const float4 xv0 = a4[x_off + 0u];
                const float4 xv1 = a4[x_off + 1u];
                const float4 xv2 = a4[x_off + 2u];
                const float4 xv3 = a4[x_off + 3u];
                const uint w_idx = (bg << 4) + lane_in_blk;
                acc0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, dw0[w_idx]);
                if (has_r1) acc1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, dw1[w_idx]);
            }
        }
        const float sg = sh_gate[0];
        tot0 = fma(sg * sh_down_s[r0], acc0, tot0);
        if (has_r1) tot1 = fma(sg * sh_down_s[r1], acc1, tot1);
    }

    const float v0 = simd_reduce_sum_xor(tot0);
    const float v1 = has_r1 ? simd_reduce_sum_xor(tot1) : 0.0f;
    if (simd_lane == 0u) {
        for (uint c = 0u; c < p.hc_count; ++c) {
            const float iv = hc_inject[c];
            hyper[(ulong)c * (ulong)p.d + (ulong)r0] += iv * v0;
            if (has_r1) hyper[(ulong)c * (ulong)p.d + (ulong)r1] += iv * v1;
        }
    }
}

// M = 1 (or generic small-M) 2-row/SG HINT4L (NF4_I8 B256) pre-rotated MoE gate + up + SiLU*up.
// Grid: (ceil(moe_ff / 8), top_k, M), TG: (128, 1, 1).
kernel void qwen4_moe_gate_up_silu_h4l(
    device const float* x_rot      [[buffer(0)]], // [M, D] pre-rotated
    device const uint* topk_idx    [[buffer(1)]], // [M, top_k]
    device const uchar* gate_w     [[buffer(2)]], // [E, moe_ff, D / 2] packed NF4
    device const float* gate_s     [[buffer(3)]], // [E, d_blocks, moe_ff]
    device const uchar* up_w       [[buffer(4)]], // [E, moe_ff, D / 2] packed NF4
    device const float* up_s       [[buffer(5)]], // [E, d_blocks, moe_ff]
    device float* act_out          [[buffer(6)]], // [M, top_k, moe_ff]
    constant MoeExpertParams& p    [[buffer(7)]],
    uint3 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tg_id.x * 8u + simd_id * 2u;
    const uint k_slot = tg_id.y;
    const uint m = tg_id.z;
    if (r0 >= p.moe_ff || k_slot >= p.top_k || m >= p.m) return;
    const bool has_r1 = (r0 + 1u < p.moe_ff);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    const uint e = topk_idx[(ulong)m * (ulong)p.top_k + (ulong)k_slot];
    const ulong packed_d = (ulong)(p.d >> 1);
    const ulong exp_w_base = (ulong)e * (ulong)p.moe_ff * packed_d;
    const ulong exp_s_base = (ulong)e * (ulong)p.d_blocks * (ulong)p.moe_ff;

    device const float4* x4 = reinterpret_cast<device const float4*>(x_rot + (ulong)m * (ulong)p.d);
    device const uint4* gw0 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r0 * packed_d);
    device const uint4* uw0 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r0 * packed_d);
    device const uint4* gw1 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r1 * packed_d);
    device const uint4* uw1 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r1 * packed_d);

    const uint lane_in_blk = simd_lane & 7u;
    const uint blk_q = simd_lane >> 3;
    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;

    for (uint g = 0u; g < p.d_blocks; g += 4u) {
        const uint bg = g + blk_q;
        if (bg < p.d_blocks) {
            const uint w_idx = (bg << 3) + lane_in_blk;
            const ulong s_off = exp_s_base + (ulong)bg * (ulong)p.moe_ff;
            const uint4 wg0 = gw0[w_idx], wu0 = uw0[w_idx];
            const float sg0 = gate_s[s_off + r0], su0 = up_s[s_off + r0];
            const uint4 wg1 = has_r1 ? gw1[w_idx] : wg0;
            const uint4 wu1 = has_r1 ? uw1[w_idx] : wu0;
            const float sg1 = has_r1 ? gate_s[s_off + r1] : 0.0f;
            const float su1 = has_r1 ? up_s[s_off + r1] : 0.0f;
            const uint x_off = (bg << 6) + (lane_in_blk << 3);

            float dg0 = 0.0f, du0 = 0.0f, dg1 = 0.0f, du1 = 0.0f;
            { const float4 xv0 = x4[x_off + 0u], xv1 = x4[x_off + 1u]; dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.x); du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.x); if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.x); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.x); } }
            { const float4 xv0 = x4[x_off + 2u], xv1 = x4[x_off + 3u]; dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.y); du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.y); if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.y); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.y); } }
            { const float4 xv0 = x4[x_off + 4u], xv1 = x4[x_off + 5u]; dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.z); du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.z); if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.z); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.z); } }
            { const float4 xv0 = x4[x_off + 6u], xv1 = x4[x_off + 7u]; dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.w); du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.w); if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.w); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.w); } }
            g0 = fma(dg0, sg0, g0);
            u0 = fma(du0, su0, u0);
            if (has_r1) {
                g1 = fma(dg1, sg1, g1);
                u1 = fma(du1, su1, u1);
            }
        }
    }

    const float fg0 = simd_reduce_sum_xor(g0);
    const float fu0 = simd_reduce_sum_xor(u0);
    const float fg1 = has_r1 ? simd_reduce_sum_xor(g1) : 0.0f;
    const float fu1 = has_r1 ? simd_reduce_sum_xor(u1) : 0.0f;
    if (simd_lane == 0u) {
        const ulong base = ((ulong)m * (ulong)p.top_k + (ulong)k_slot) * (ulong)p.moe_ff;
        act_out[base + r0] = fast_silu(fg0) * fu0;
        if (has_r1) act_out[base + r1] = fast_silu(fg1) * fu1;
    }
}

// Fused M = 1 Router Top-K Selection (E <= 256, K <= 32) + 2-row/SG HINT4L Routed Gate+Up+SiLU.
// Grid: (ceil(moe_ff / 8), top_k, 1), TG: (128, 1, 1).
kernel void qwen4_moe_topk_gate_up_silu_h4l(
    device const float* x_rot         [[buffer(0)]], // [D] pre-rotated
    device const float* router_logits [[buffer(1)]], // [E]
    device uint* topk_idx             [[buffer(2)]], // [top_k]
    device float* topk_w              [[buffer(3)]], // [top_k]
    device const uchar* gate_w        [[buffer(4)]], // [E, moe_ff, D / 2] packed NF4
    device const float* gate_s        [[buffer(5)]], // [E, d_blocks, moe_ff]
    device const uchar* up_w          [[buffer(6)]], // [E, moe_ff, D / 2] packed NF4
    device const float* up_s          [[buffer(7)]], // [E, d_blocks, moe_ff]
    device float* act_out             [[buffer(8)]], // [top_k, moe_ff]
    constant MoeExpertParams& p       [[buffer(9)]],
    uint2 tg_id                       [[threadgroup_position_in_grid]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]])
{
    const uint k_slot = tg_id.y;
    if (k_slot >= p.top_k) return;

    threadgroup uint tg_e[1];
    if (simd_id == 0u) {
        const uint E = p.num_experts;
        const uint K = p.top_k;
        const bool write_meta = (tg_id.x == 0u && k_slot == 0u);
        const uint n_iters = write_meta ? K : (k_slot + 1u);

        float v0 = (simd_lane +   0u < E) ? router_logits[simd_lane +   0u] : -FLT_MAX;
        float v1 = (simd_lane +  32u < E) ? router_logits[simd_lane +  32u] : -FLT_MAX;
        float v2 = (simd_lane +  64u < E) ? router_logits[simd_lane +  64u] : -FLT_MAX;
        float v3 = (simd_lane +  96u < E) ? router_logits[simd_lane +  96u] : -FLT_MAX;
        float v4 = (simd_lane + 128u < E) ? router_logits[simd_lane + 128u] : -FLT_MAX;
        float v5 = (simd_lane + 160u < E) ? router_logits[simd_lane + 160u] : -FLT_MAX;
        float v6 = (simd_lane + 192u < E) ? router_logits[simd_lane + 192u] : -FLT_MAX;
        float v7 = (simd_lane + 224u < E) ? router_logits[simd_lane + 224u] : -FLT_MAX;

        uint my_idx = 0u;
        float my_val = -FLT_MAX;
        uint chosen_e = 0u;

        for (uint k = 0u; k < n_iters; ++k) {
            float bv = v0; uint be = simd_lane +   0u;
            if (v1 > bv) { bv = v1; be = simd_lane +  32u; }
            if (v2 > bv) { bv = v2; be = simd_lane +  64u; }
            if (v3 > bv) { bv = v3; be = simd_lane +  96u; }
            if (v4 > bv) { bv = v4; be = simd_lane + 128u; }
            if (v5 > bv) { bv = v5; be = simd_lane + 160u; }
            if (v6 > bv) { bv = v6; be = simd_lane + 192u; }
            if (v7 > bv) { bv = v7; be = simd_lane + 224u; }

            const float gmax = simd_max(bv);
            const uint win_e = simd_min((bv == gmax) ? be : 0xffffffffu);

            if (win_e == simd_lane +   0u) v0 = -FLT_MAX;
            if (win_e == simd_lane +  32u) v1 = -FLT_MAX;
            if (win_e == simd_lane +  64u) v2 = -FLT_MAX;
            if (win_e == simd_lane +  96u) v3 = -FLT_MAX;
            if (win_e == simd_lane + 128u) v4 = -FLT_MAX;
            if (win_e == simd_lane + 160u) v5 = -FLT_MAX;
            if (win_e == simd_lane + 192u) v6 = -FLT_MAX;
            if (win_e == simd_lane + 224u) v7 = -FLT_MAX;

            if (k == k_slot) chosen_e = win_e;
            if (write_meta && simd_lane == k) {
                my_idx = win_e;
                my_val = gmax;
            }
        }
        if (simd_lane == 0u) tg_e[0] = chosen_e;
        if (write_meta) {
            const float max_v = simd_broadcast(my_val, 0u);
            const float ex = (simd_lane < K) ? exp(my_val - max_v) : 0.0f;
            const float sum_e = simd_sum(ex);
            if (simd_lane < K) {
                topk_idx[simd_lane] = my_idx;
                topk_w[simd_lane] = ex / sum_e;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r0 = tg_id.x * 8u + simd_id * 2u;
    if (r0 >= p.moe_ff) return;
    const bool has_r1 = (r0 + 1u < p.moe_ff);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    const uint e = tg_e[0];
    const ulong packed_d = (ulong)(p.d >> 1);
    const ulong exp_w_base = (ulong)e * (ulong)p.moe_ff * packed_d;
    const ulong exp_s_base = (ulong)e * (ulong)p.d_blocks * (ulong)p.moe_ff;

    device const float4* x4 = reinterpret_cast<device const float4*>(x_rot);
    device const uint4* gw0 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r0 * packed_d);
    device const uint4* uw0 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r0 * packed_d);
    device const uint4* gw1 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r1 * packed_d);
    device const uint4* uw1 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r1 * packed_d);

    const uint lane_in_blk = simd_lane & 7u;
    const uint blk_q = simd_lane >> 3;
    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;

    for (uint g = 0u; g < p.d_blocks; g += 4u) {
        const uint bg = g + blk_q;
        if (bg < p.d_blocks) {
            const uint w_idx = (bg << 3) + lane_in_blk;
            const ulong s_off = exp_s_base + (ulong)bg * (ulong)p.moe_ff;
            const uint4 wg0 = gw0[w_idx], wu0 = uw0[w_idx];
            const float sg0 = gate_s[s_off + r0], su0 = up_s[s_off + r0];
            const uint4 wg1 = has_r1 ? gw1[w_idx] : wg0;
            const uint4 wu1 = has_r1 ? uw1[w_idx] : wu0;
            const float sg1 = has_r1 ? gate_s[s_off + r1] : 0.0f;
            const float su1 = has_r1 ? up_s[s_off + r1] : 0.0f;
            const uint x_off = (bg << 6) + (lane_in_blk << 3);

            float dg0 = 0.0f, du0 = 0.0f, dg1 = 0.0f, du1 = 0.0f;
            { const float4 xv0 = x4[x_off + 0u], xv1 = x4[x_off + 1u]; dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.x); du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.x); if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.x); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.x); } }
            { const float4 xv0 = x4[x_off + 2u], xv1 = x4[x_off + 3u]; dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.y); du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.y); if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.y); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.y); } }
            { const float4 xv0 = x4[x_off + 4u], xv1 = x4[x_off + 5u]; dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.z); du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.z); if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.z); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.z); } }
            { const float4 xv0 = x4[x_off + 6u], xv1 = x4[x_off + 7u]; dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.w); du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.w); if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.w); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.w); } }
            g0 = fma(dg0, sg0, g0);
            u0 = fma(du0, su0, u0);
            if (has_r1) {
                g1 = fma(dg1, sg1, g1);
                u1 = fma(du1, su1, u1);
            }
        }
    }

    const float fg0 = simd_reduce_sum_xor(g0);
    const float fu0 = simd_reduce_sum_xor(u0);
    const float fg1 = has_r1 ? simd_reduce_sum_xor(g1) : 0.0f;
    const float fu1 = has_r1 ? simd_reduce_sum_xor(u1) : 0.0f;
    if (simd_lane == 0u) {
        const ulong base = (ulong)k_slot * (ulong)p.moe_ff;
        act_out[base + r0] = fast_silu(fg0) * fu0;
        if (has_r1) act_out[base + r1] = fast_silu(fg1) * fu1;
    }
}

// Fused M = 1 2-row/SG HINT4L (NF4_I8 B256) routed MoE down + HINT8-PC shared expert down + HC inject.
// Grid: (ceil(D / 8), 1, 1), TG: (128, 1, 1).
kernel void qwen4_moe_down_inject_h4l(
    device const float* moe_act_rot [[buffer(0)]], // [top_k, moe_ff] pre-rotated
    device const uint* topk_idx     [[buffer(1)]], // [top_k]
    device const float* topk_w      [[buffer(2)]], // [top_k]
    device const uchar* down_w      [[buffer(3)]], // [E, D, moe_ff / 2] packed NF4
    device const float* down_s      [[buffer(4)]], // [E, ff_blocks, D]
    device const float* sh_act_rot  [[buffer(5)]], // [shared_ff] pre-rotated
    device const float* sh_gate     [[buffer(6)]], // [1]
    device const char* sh_down_w    [[buffer(7)]], // [D, shared_ff] HINT8-PC
    device const float* sh_down_s   [[buffer(8)]], // [D] HINT8-PC per-channel
    device const float* hc_inject   [[buffer(9)]], // [hc_count]
    device float* hyper             [[buffer(10)]],// [hc_count, D] in-place
    constant MoeExpertParams& p     [[buffer(11)]],
    uint tg_id                      [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tg_id * 8u + simd_id * 2u;
    if (r0 >= p.d) return;
    const bool has_r1 = (r0 + 1u < p.d);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    float tot0 = 0.0f;
    float tot1 = 0.0f;

    if (p.ff_blocks == 2u && (p.top_k & 1u) == 0u) {
        const uint lane_in_blk = simd_lane & 7u;
        const uint blk_in_exp = (simd_lane >> 3) & 1u;
        const uint exp_half = simd_lane >> 4;
        const uint w_idx = (blk_in_exp << 3) + lane_in_blk;
        const uint x_off = (blk_in_exp << 6) + (lane_in_blk << 3);
        const ulong exp_w_stride = (ulong)p.d * 256ul;
        const ulong exp_s_stride = (ulong)p.d * 2ul;
        const ulong s_blk_off = (ulong)blk_in_exp * (ulong)p.d;
        uint k_slot = 0u;
        while (k_slot + 3u < p.top_k) {
            const uint kA = k_slot + exp_half;
            const uint kB = k_slot + 2u + exp_half;
            const uint eA = topk_idx[kA];
            const uint eB = topk_idx[kB];
            const float wtA = topk_w[kA];
            const float wtB = topk_w[kB];

            const ulong ewA = (ulong)eA * exp_w_stride;
            const ulong ewB = (ulong)eB * exp_w_stride;
            const ulong esA = (ulong)eA * exp_s_stride + s_blk_off;
            const ulong esB = (ulong)eB * exp_s_stride + s_blk_off;

            const uint4 wA_r0 = reinterpret_cast<device const uint4*>(down_w + ewA + (ulong)r0 * 256ul)[w_idx];
            const uint4 wB_r0 = reinterpret_cast<device const uint4*>(down_w + ewB + (ulong)r0 * 256ul)[w_idx];
            const float scA_r0 = down_s[esA + r0];
            const float scB_r0 = down_s[esB + r0];
            const uint4 wA_r1 = has_r1 ? reinterpret_cast<device const uint4*>(down_w + ewA + (ulong)r1 * 256ul)[w_idx] : wA_r0;
            const uint4 wB_r1 = has_r1 ? reinterpret_cast<device const uint4*>(down_w + ewB + (ulong)r1 * 256ul)[w_idx] : wB_r0;
            const float scA_r1 = has_r1 ? down_s[esA + r1] : 0.0f;
            const float scB_r1 = has_r1 ? down_s[esB + r1] : 0.0f;

            {
                device const float4* a4 = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)kA * 512ul);
                float d0 = 0.0f, d1 = 0.0f;
                { const float4 xv0 = a4[x_off + 0u], xv1 = a4[x_off + 1u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wA_r0.x); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wA_r1.x); }
                { const float4 xv0 = a4[x_off + 2u], xv1 = a4[x_off + 3u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wA_r0.y); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wA_r1.y); }
                { const float4 xv0 = a4[x_off + 4u], xv1 = a4[x_off + 5u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wA_r0.z); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wA_r1.z); }
                { const float4 xv0 = a4[x_off + 6u], xv1 = a4[x_off + 7u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wA_r0.w); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wA_r1.w); }
                tot0 = fma(wtA * scA_r0, d0, tot0);
                if (has_r1) tot1 = fma(wtA * scA_r1, d1, tot1);
            }
            {
                device const float4* a4 = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)kB * 512ul);
                float d0 = 0.0f, d1 = 0.0f;
                { const float4 xv0 = a4[x_off + 0u], xv1 = a4[x_off + 1u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wB_r0.x); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wB_r1.x); }
                { const float4 xv0 = a4[x_off + 2u], xv1 = a4[x_off + 3u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wB_r0.y); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wB_r1.y); }
                { const float4 xv0 = a4[x_off + 4u], xv1 = a4[x_off + 5u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wB_r0.z); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wB_r1.z); }
                { const float4 xv0 = a4[x_off + 6u], xv1 = a4[x_off + 7u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wB_r0.w); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wB_r1.w); }
                tot0 = fma(wtB * scB_r0, d0, tot0);
                if (has_r1) tot1 = fma(wtB * scB_r1, d1, tot1);
            }
            k_slot += 4u;
        }
        while (k_slot < p.top_k) {
            const uint my_k = k_slot + exp_half;
            const uint my_e = topk_idx[my_k];
            const float wt = topk_w[my_k];
            const ulong ew = (ulong)my_e * exp_w_stride;
            const ulong es = (ulong)my_e * exp_s_stride + s_blk_off;
            const uint4 w_r0 = reinterpret_cast<device const uint4*>(down_w + ew + (ulong)r0 * 256ul)[w_idx];
            const float sc_r0 = down_s[es + r0];
            const uint4 w_r1 = has_r1 ? reinterpret_cast<device const uint4*>(down_w + ew + (ulong)r1 * 256ul)[w_idx] : w_r0;
            const float sc_r1 = has_r1 ? down_s[es + r1] : 0.0f;
            device const float4* a4 = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)my_k * 512ul);
            float d0 = 0.0f, d1 = 0.0f;
            { const float4 xv0 = a4[x_off + 0u], xv1 = a4[x_off + 1u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, w_r0.x); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, w_r1.x); }
            { const float4 xv0 = a4[x_off + 2u], xv1 = a4[x_off + 3u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, w_r0.y); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, w_r1.y); }
            { const float4 xv0 = a4[x_off + 4u], xv1 = a4[x_off + 5u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, w_r0.z); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, w_r1.z); }
            { const float4 xv0 = a4[x_off + 6u], xv1 = a4[x_off + 7u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, w_r0.w); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, w_r1.w); }
            tot0 = fma(wt * sc_r0, d0, tot0);
            if (has_r1) tot1 = fma(wt * sc_r1, d1, tot1);
            k_slot += 2u;
        }
    } else {
        const uint lane_in_blk = simd_lane & 7u;
        const uint blk_q = simd_lane >> 3;
        const ulong packed_ff = (ulong)(p.moe_ff >> 1);
        for (uint k_slot = 0u; k_slot < p.top_k; ++k_slot) {
            const uint e = topk_idx[k_slot];
            const float wt = topk_w[k_slot];
            device const float4* a4 = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)k_slot * (ulong)p.moe_ff);
            const ulong exp_w_base = (ulong)e * (ulong)p.d * packed_ff;
            const ulong exp_s_base = (ulong)e * (ulong)p.ff_blocks * (ulong)p.d;
            device const uint4* dw0 = reinterpret_cast<device const uint4*>(down_w + exp_w_base + (ulong)r0 * packed_ff);
            device const uint4* dw1 = reinterpret_cast<device const uint4*>(down_w + exp_w_base + (ulong)r1 * packed_ff);

            for (uint g = 0u; g < p.ff_blocks; g += 4u) {
                const uint bg = g + blk_q;
                if (bg < p.ff_blocks) {
                    const uint w_idx = (bg << 3) + lane_in_blk;
                    const uint x_off = (bg << 6) + (lane_in_blk << 3);
                    const ulong s_off = exp_s_base + (ulong)bg * (ulong)p.d;
                    const uint4 wv0 = dw0[w_idx];
                    const uint4 wv1 = has_r1 ? dw1[w_idx] : wv0;
                    tot0 = fma(wt * down_s[s_off + r0], dot_f32x32_nf4_u4(a4, x_off, wv0), tot0);
                    if (has_r1) tot1 = fma(wt * down_s[s_off + r1], dot_f32x32_nf4_u4(a4, x_off, wv1), tot1);
                }
            }
        }
    }

    // Shared expert down (HINT8-PC per-channel)
    {
        const uint lane_in_blk = simd_lane & 15u;
        const uint blk_half = simd_lane >> 4;
        device const float4* a4 = reinterpret_cast<device const float4*>(sh_act_rot);
        device const uint4* dw0 = reinterpret_cast<device const uint4*>(sh_down_w + (ulong)r0 * (ulong)p.shared_ff);
        device const uint4* dw1 = reinterpret_cast<device const uint4*>(sh_down_w + (ulong)r1 * (ulong)p.shared_ff);
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint g = 0u; g < p.sh_ff_blocks; g += 2u) {
            const uint bg = g + blk_half;
            if (bg < p.sh_ff_blocks) {
                const uint x_off = (bg << 6) + (lane_in_blk << 2);
                const float4 xv0 = a4[x_off + 0u];
                const float4 xv1 = a4[x_off + 1u];
                const float4 xv2 = a4[x_off + 2u];
                const float4 xv3 = a4[x_off + 3u];
                const uint w_idx = (bg << 4) + lane_in_blk;
                acc0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, dw0[w_idx]);
                if (has_r1) acc1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, dw1[w_idx]);
            }
        }
        const float sg = sh_gate[0];
        tot0 = fma(sg * sh_down_s[r0], acc0, tot0);
        if (has_r1) tot1 = fma(sg * sh_down_s[r1], acc1, tot1);
    }

    const float v0 = simd_reduce_sum_xor(tot0);
    const float v1 = has_r1 ? simd_reduce_sum_xor(tot1) : 0.0f;
    if (simd_lane == 0u) {
        for (uint c = 0u; c < p.hc_count; ++c) {
            const float iv = hc_inject[c];
            hyper[(ulong)c * (ulong)p.d + (ulong)r0] += iv * v0;
            if (has_r1) hyper[(ulong)c * (ulong)p.d + (ulong)r1] += iv * v1;
        }
    }
}

// Fused M = 1 2-row/SG HINT8 Inline TG-SRAM FWHT-256 MoE down + shared down + HC inject!
// Pairs 2 routed experts per step (`ff_blocks == 2` -> 4 blocks rotated simultaneously by all 4 SGs into 4 KiB TG SRAM!),
// enabling 512-TG Wave-3 gate+up + 64-TG Wave-2 shared SwiGLU with ZERO standalone rotate dispatch and 100% FP32 exactness!
// Grid: (ceil(D / 8), 1, 1), TG: (128, 1, 1). Requires ff_blocks == 2, sh_ff_blocks == 2, (top_k & 1) == 0.
kernel void qwen4_moe_down_inject_inline_h8(
    device const float* moe_act     [[buffer(0)]], // [top_k, 512] unrotated FP32
    device const uint* topk_idx     [[buffer(1)]], // [top_k]
    device const float* topk_w      [[buffer(2)]], // [top_k]
    device const char* down_w       [[buffer(3)]], // [E, D, 512]
    device const float* down_s      [[buffer(4)]], // [E, D]
    device const float* sh_act      [[buffer(5)]], // [512] unrotated FP32
    device const float* sh_gate     [[buffer(6)]], // [1]
    device const char* sh_down_w    [[buffer(7)]], // [D, 512]
    device const float* sh_down_s   [[buffer(8)]], // [D]
    device const float* hc_inject   [[buffer(9)]], // [hc_count]
    device float* hyper             [[buffer(10)]],// [hc_count, D] in-place
    constant MoeExpertParams& p     [[buffer(11)]],
    uint tg_id                      [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tg_id * 8u + simd_id * 2u;
    const bool valid_r0 = (r0 < p.d);
    const uint r0_safe = valid_r0 ? r0 : 0u;
    const bool has_r1 = (r0 + 1u < p.d);
    const uint r1 = has_r1 ? (r0 + 1u) : r0_safe;

    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    const uint w_idx = (blk_half << 4) + lane_in_blk;
    const uint x_off = (blk_half << 6) + (lane_in_blk << 2);

    threadgroup float act_tile[2][512]; // 4 KiB TG SRAM (2 experts x 2 blocks = 4 blocks!)
    threadgroup const float4* a0_4 = reinterpret_cast<threadgroup const float4*>(act_tile[0]);
    threadgroup const float4* a1_4 = reinterpret_cast<threadgroup const float4*>(act_tile[1]);

    const uint sg_pair = simd_id >> 1;
    const uint sg_blk = simd_id & 1u;
    const uint rot_col = sg_blk * 256u + simd_lane * 8u;

    const ulong exp_w_stride = (ulong)p.d * 512ul;
    const ulong exp_s_stride = (ulong)p.d;

    float tot0 = 0.0f;
    float tot1 = 0.0f;

    for (uint k_slot = 0u; k_slot < p.top_k; k_slot += 2u) {
        // All 4 SGs rotate 4 blocks (2 experts x 2 blocks) in parallel!
        {
            const uint sl = k_slot + sg_pair;
            device const float* src = moe_act + (ulong)sl * 512ul + (ulong)rot_col;
            const float4 fa = *reinterpret_cast<device const float4*>(src);
            const float4 fb = *reinterpret_cast<device const float4*>(src + 4u);
            float v[8] = {
                fa.x * hadamard_sign_f32(rot_col + 0u, p.seed),
                fa.y * hadamard_sign_f32(rot_col + 1u, p.seed),
                fa.z * hadamard_sign_f32(rot_col + 2u, p.seed),
                fa.w * hadamard_sign_f32(rot_col + 3u, p.seed),
                fb.x * hadamard_sign_f32(rot_col + 4u, p.seed),
                fb.y * hadamard_sign_f32(rot_col + 5u, p.seed),
                fb.z * hadamard_sign_f32(rot_col + 6u, p.seed),
                fb.w * hadamard_sign_f32(rot_col + 7u, p.seed),
            };
            fwht256_in_register(v, simd_lane);
            *reinterpret_cast<threadgroup float4*>(&act_tile[sg_pair][rot_col]) = float4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<threadgroup float4*>(&act_tile[sg_pair][rot_col + 4u]) = float4(v[4], v[5], v[6], v[7]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_r0) {
            const uint e0 = topk_idx[k_slot];
            const uint e1 = topk_idx[k_slot + 1u];
            const float wt0 = topk_w[k_slot];
            const float wt1 = topk_w[k_slot + 1u];
            const ulong ew0 = (ulong)e0 * exp_w_stride;
            const ulong ew1 = (ulong)e1 * exp_w_stride;
            const ulong es0 = (ulong)e0 * exp_s_stride;
            const ulong es1 = (ulong)e1 * exp_s_stride;

            const uint4 w0_r0 = reinterpret_cast<device const uint4*>(down_w + ew0 + (ulong)r0_safe * 512ul)[w_idx];
            const uint4 w1_r0 = reinterpret_cast<device const uint4*>(down_w + ew1 + (ulong)r0_safe * 512ul)[w_idx];
            const float sc0_r0 = down_s[es0 + r0_safe];
            const float sc1_r0 = down_s[es1 + r0_safe];
            const uint4 w0_r1 = has_r1 ? reinterpret_cast<device const uint4*>(down_w + ew0 + (ulong)r1 * 512ul)[w_idx] : w0_r0;
            const uint4 w1_r1 = has_r1 ? reinterpret_cast<device const uint4*>(down_w + ew1 + (ulong)r1 * 512ul)[w_idx] : w1_r0;
            const float sc0_r1 = has_r1 ? down_s[es0 + r1] : 0.0f;
            const float sc1_r1 = has_r1 ? down_s[es1 + r1] : 0.0f;

            {
                const float4 xv0 = a0_4[x_off], xv1 = a0_4[x_off + 1u], xv2 = a0_4[x_off + 2u], xv3 = a0_4[x_off + 3u];
                tot0 = fma(wt0 * sc0_r0, dot_f32x16_u4(xv0, xv1, xv2, xv3, w0_r0), tot0);
                if (has_r1) tot1 = fma(wt0 * sc0_r1, dot_f32x16_u4(xv0, xv1, xv2, xv3, w0_r1), tot1);
            }
            {
                const float4 xv0 = a1_4[x_off], xv1 = a1_4[x_off + 1u], xv2 = a1_4[x_off + 2u], xv3 = a1_4[x_off + 3u];
                tot0 = fma(wt1 * sc1_r0, dot_f32x16_u4(xv0, xv1, xv2, xv3, w1_r0), tot0);
                if (has_r1) tot1 = fma(wt1 * sc1_r1, dot_f32x16_u4(xv0, xv1, xv2, xv3, w1_r1), tot1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Shared expert inline FWHT-256 + down
    if (simd_id < 2u) {
        const uint scol = simd_id * 256u + simd_lane * 8u;
        const float4 fa = *reinterpret_cast<device const float4*>(sh_act + scol);
        const float4 fb = *reinterpret_cast<device const float4*>(sh_act + scol + 4u);
        float v[8] = {
            fa.x * hadamard_sign_f32(scol + 0u, p.seed),
            fa.y * hadamard_sign_f32(scol + 1u, p.seed),
            fa.z * hadamard_sign_f32(scol + 2u, p.seed),
            fa.w * hadamard_sign_f32(scol + 3u, p.seed),
            fb.x * hadamard_sign_f32(scol + 4u, p.seed),
            fb.y * hadamard_sign_f32(scol + 5u, p.seed),
            fb.z * hadamard_sign_f32(scol + 6u, p.seed),
            fb.w * hadamard_sign_f32(scol + 7u, p.seed),
        };
        fwht256_in_register(v, simd_lane);
        *reinterpret_cast<threadgroup float4*>(&act_tile[0][scol]) = float4(v[0], v[1], v[2], v[3]);
        *reinterpret_cast<threadgroup float4*>(&act_tile[0][scol + 4u]) = float4(v[4], v[5], v[6], v[7]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!valid_r0) return;
    {
        const uint4 dw0 = reinterpret_cast<device const uint4*>(sh_down_w + (ulong)r0_safe * 512ul)[w_idx];
        const uint4 dw1 = has_r1 ? reinterpret_cast<device const uint4*>(sh_down_w + (ulong)r1 * 512ul)[w_idx] : dw0;
        const float4 xv0 = a0_4[x_off], xv1 = a0_4[x_off + 1u], xv2 = a0_4[x_off + 2u], xv3 = a0_4[x_off + 3u];
        const float sg = sh_gate[0];
        tot0 = fma(sg * sh_down_s[r0_safe], dot_f32x16_u4(xv0, xv1, xv2, xv3, dw0), tot0);
        if (has_r1) tot1 = fma(sg * sh_down_s[r1], dot_f32x16_u4(xv0, xv1, xv2, xv3, dw1), tot1);
    }

    const float v0 = simd_reduce_sum_xor(tot0);
    const float v1 = has_r1 ? simd_reduce_sum_xor(tot1) : 0.0f;
    if (simd_lane == 0u) {
        for (uint c = 0u; c < p.hc_count; ++c) {
            const float iv = hc_inject[c];
            hyper[(ulong)c * (ulong)p.d + (ulong)r0] += iv * v0;
            if (has_r1) hyper[(ulong)c * (ulong)p.d + (ulong)r1] += iv * v1;
        }
    }
}

// ============================================================================
// 5a. Small-M (M = 2..8) Deduplicated HINT8-B256 MoE Speculative Verify Kernels
// ============================================================================

static inline uint fast_div_topk(uint sl, uint top_k) {
    return (top_k == 8u) ? (sl >> 3) : (sl / top_k);
}

// Ultra-lean Single-Slot (~80% of experts!) 2-row/SG HINT8-B256 MoE gate + up + SiLU*up!
// Indirectly dispatched with exact `(ceil(moe_ff / 8), n_single, 1)` -> ZERO dead TGs, ONLY 4 FP32 accumulators,
// peak M5 Max occupancy!
kernel void qwen4_moe_gate_up_silu_single_h8(
    device const float* x_rot        [[buffer(0)]], // [M, D] pre-rotated
    device const uint* unique_meta   [[buffer(1)]],
    device const char* gate_w        [[buffer(2)]], // [E, moe_ff, D] HINT8
    device const float* gate_s       [[buffer(3)]],
    device const char* up_w          [[buffer(4)]], // [E, moe_ff, D] HINT8
    device const float* up_s         [[buffer(5)]],
    device float* act_out            [[buffer(6)]], // [M * top_k, moe_ff]
    constant MoeExpertParams& p      [[buffer(7)]],
    uint2 tg_id                      [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    const uint u = tg_id.y;
    const uint n_single = unique_meta[139];
    if (u >= n_single) return;

    const uint r0 = tg_id.x * 8u + simd_id * 2u;
    if (r0 >= p.moe_ff) return;
    const bool has_r1 = (r0 + 1u < p.moe_ff);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    const uint e = unique_meta[1u + u];
    const uint sl0 = unique_meta[74u + u];
    const uint m0 = fast_div_topk(sl0, p.top_k);

    const ulong exp_w_base = (ulong)e * (ulong)p.moe_ff * (ulong)p.d;
    const ulong exp_s_base = (ulong)e * (ulong)p.moe_ff;
    device const uint4* gw0 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r0 * (ulong)p.d);
    device const uint4* uw0 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r0 * (ulong)p.d);
    device const uint4* gw1 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r1 * (ulong)p.d);
    device const uint4* uw1 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r1 * (ulong)p.d);
    device const float4* xm0 = reinterpret_cast<device const float4*>(x_rot + (ulong)m0 * (ulong)p.d);

    const float sg0 = gate_s[exp_s_base + r0], su0 = up_s[exp_s_base + r0];
    const float sg1 = has_r1 ? gate_s[exp_s_base + r1] : 0.0f;
    const float su1 = has_r1 ? up_s[exp_s_base + r1] : 0.0f;

    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (uint g = 0u; g < p.d_blocks; g += 2u) {
        const uint bg = g + blk_half;
        if (bg < p.d_blocks) {
            const uint x_off = (bg << 6) + (lane_in_blk << 2);
            const float4 xv0 = xm0[x_off + 0u];
            const float4 xv1 = xm0[x_off + 1u];
            const float4 xv2 = xm0[x_off + 2u];
            const float4 xv3 = xm0[x_off + 3u];
            const uint w_idx = (bg << 4) + lane_in_blk;
            const uint4 wg0 = gw0[w_idx], wu0 = uw0[w_idx];
            const uint4 wg1 = has_r1 ? gw1[w_idx] : wg0;
            const uint4 wu1 = has_r1 ? uw1[w_idx] : wu0;
            g0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wg0);
            u0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wu0);
            if (has_r1) {
                g1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wg1);
                u1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wu1);
            }
        }
    }

    const float fg0 = simd_reduce_sum_xor(g0) * sg0, fu0 = simd_reduce_sum_xor(u0) * su0;
    const float fg1 = has_r1 ? (simd_reduce_sum_xor(g1) * sg1) : 0.0f;
    const float fu1 = has_r1 ? (simd_reduce_sum_xor(u1) * su1) : 0.0f;
    if (simd_lane == 0u) {
        const ulong base = (ulong)sl0 * (ulong)p.moe_ff;
        act_out[base + r0] = fast_silu(fg0) * fu0;
        if (has_r1) act_out[base + r1] = fast_silu(fg1) * fu1;
    }
}

// Multi-Slot 2-row/SG HINT8-B256 MoE gate + up + SiLU*up (runs CONCURRENTLY with `single_h8`!).
// Indirectly dispatched with exact `(ceil(moe_ff / 8), n_multi, 1)` -> 2x x_rot reuse, halves TGs, 1 weight pass for <= 4 slots!
kernel void qwen4_moe_gate_up_silu_dedup_h8(
    device const float* x_rot        [[buffer(0)]], // [M, D] pre-rotated
    device const uint* unique_meta   [[buffer(1)]],
    device const ulong* unique_masks [[buffer(2)]],
    device const char* gate_w        [[buffer(3)]], // [E, moe_ff, D] HINT8
    device const float* gate_s       [[buffer(4)]],
    device const char* up_w          [[buffer(5)]], // [E, moe_ff, D] HINT8
    device const float* up_s         [[buffer(6)]],
    device float* act_out            [[buffer(7)]], // [M * top_k, moe_ff]
    constant MoeExpertParams& p      [[buffer(8)]],
    uint2 tg_id                      [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    const uint n_single = unique_meta[139];
    const uint u = n_single + tg_id.y;
    const uint n_uniq = unique_meta[0];
    if (u >= n_uniq) return;

    const uint r0 = tg_id.x * 8u + simd_id * 2u;
    if (r0 >= p.moe_ff) return;
    const bool has_r1 = (r0 + 1u < p.moe_ff);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    const uint e = unique_meta[1u + u];
    ulong rem = unique_masks[u];

    const ulong exp_w_base = (ulong)e * (ulong)p.moe_ff * (ulong)p.d;
    const ulong exp_s_base = (ulong)e * (ulong)p.moe_ff;
    device const uint4* gw0 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r0 * (ulong)p.d);
    device const uint4* uw0 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r0 * (ulong)p.d);
    device const uint4* gw1 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r1 * (ulong)p.d);
    device const uint4* uw1 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r1 * (ulong)p.d);

    const float sg0 = gate_s[exp_s_base + r0], su0 = up_s[exp_s_base + r0];
    const float sg1 = has_r1 ? gate_s[exp_s_base + r1] : 0.0f;
    const float su1 = has_r1 ? up_s[exp_s_base + r1] : 0.0f;

    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;

    // Process <= 4 active slots x 2 output rows per pass (16 FP32 accs, 1 pass for 95%+ of multi-slot experts!)
    while (rem != 0ul) {
        const uint sl0 = (uint)ctz(rem); rem &= (rem - 1ul);
        const bool hs1 = (rem != 0ul); const uint sl1 = hs1 ? (uint)ctz(rem) : sl0; if (hs1) rem &= (rem - 1ul);
        const bool hs2 = (rem != 0ul); const uint sl2 = hs2 ? (uint)ctz(rem) : sl0; if (hs2) rem &= (rem - 1ul);
        const bool hs3 = (rem != 0ul); const uint sl3 = hs3 ? (uint)ctz(rem) : sl0; if (hs3) rem &= (rem - 1ul);

        const uint m0 = fast_div_topk(sl0, p.top_k);
        const uint m1 = fast_div_topk(sl1, p.top_k);
        const uint m2 = fast_div_topk(sl2, p.top_k);
        const uint m3 = fast_div_topk(sl3, p.top_k);

        float g0_0 = 0.0f, u0_0 = 0.0f, g1_0 = 0.0f, u1_0 = 0.0f;
        float g0_1 = 0.0f, u0_1 = 0.0f, g1_1 = 0.0f, u1_1 = 0.0f;
        float g0_2 = 0.0f, u0_2 = 0.0f, g1_2 = 0.0f, u1_2 = 0.0f;
        float g0_3 = 0.0f, u0_3 = 0.0f, g1_3 = 0.0f, u1_3 = 0.0f;

        for (uint g = 0u; g < p.d_blocks; g += 2u) {
            const uint bg = g + blk_half;
            if (bg < p.d_blocks) {
                const uint w_idx = (bg << 4) + lane_in_blk;
                const uint4 wg0 = gw0[w_idx], wu0 = uw0[w_idx];
                const uint4 wg1 = has_r1 ? gw1[w_idx] : wg0;
                const uint4 wu1 = has_r1 ? uw1[w_idx] : wu0;
                const uint x_off = (bg << 6) + (lane_in_blk << 2);

#define DEDUP_GU2R_H8(COND, MI, AG0, AU0, AG1, AU1) \
                if (COND) { \
                    device const float4* xm = reinterpret_cast<device const float4*>(x_rot + (ulong)(MI) * (ulong)p.d); \
                    const float4 xv0 = xm[x_off + 0u], xv1 = xm[x_off + 1u], xv2 = xm[x_off + 2u], xv3 = xm[x_off + 3u]; \
                    AG0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wg0); \
                    AU0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wu0); \
                    if (has_r1) { \
                        AG1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wg1); \
                        AU1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wu1); \
                    } \
                }
                DEDUP_GU2R_H8(true, m0, g0_0, u0_0, g1_0, u1_0);
                DEDUP_GU2R_H8(hs1,  m1, g0_1, u0_1, g1_1, u1_1);
                DEDUP_GU2R_H8(hs2,  m2, g0_2, u0_2, g1_2, u1_2);
                DEDUP_GU2R_H8(hs3,  m3, g0_3, u0_3, g1_3, u1_3);
#undef DEDUP_GU2R_H8
            }
        }
#define DEDUP_GU2R_WR(COND, SL, AG0, AU0, AG1, AU1) \
        if (COND) { \
            const float fg0 = simd_reduce_sum_xor(AG0) * sg0, fu0 = simd_reduce_sum_xor(AU0) * su0; \
            const float fg1 = has_r1 ? (simd_reduce_sum_xor(AG1) * sg1) : 0.0f; \
            const float fu1 = has_r1 ? (simd_reduce_sum_xor(AU1) * su1) : 0.0f; \
            if (simd_lane == 0u) { \
                const ulong base = (ulong)(SL) * (ulong)p.moe_ff; \
                act_out[base + r0] = fast_silu(fg0) * fu0; \
                if (has_r1) act_out[base + r1] = fast_silu(fg1) * fu1; \
            } \
        }
        DEDUP_GU2R_WR(true, sl0, g0_0, u0_0, g1_0, u1_0);
        DEDUP_GU2R_WR(hs1,  sl1, g0_1, u0_1, g1_1, u1_1);
        DEDUP_GU2R_WR(hs2,  sl2, g0_2, u0_2, g1_2, u1_2);
        DEDUP_GU2R_WR(hs3,  sl3, g0_3, u0_3, g1_3, u1_3);
#undef DEDUP_GU2R_WR
    }
}

// Specialized M = 2 Deduplicated 2-row/SG HINT8-B256 pre-rotated MoE gate + up + SiLU*up!
// Indirectly dispatched with `(ceil(moe_ff / 8), n_uniq, 1)`, TG: (128, 1, 1).
kernel void qwen4_moe_gate_up_silu_dedup_m2_h8(
    device const float* x_rot        [[buffer(0)]], // [2, D] pre-rotated
    device const uint* unique_meta   [[buffer(1)]],
    device const ulong* unique_masks [[buffer(2)]],
    device const char* gate_w        [[buffer(3)]], // [E, moe_ff, D] HINT8
    device const float* gate_s       [[buffer(4)]],
    device const char* up_w          [[buffer(5)]], // [E, moe_ff, D] HINT8
    device const float* up_s         [[buffer(6)]],
    device float* act_out            [[buffer(7)]], // [2 * top_k, moe_ff]
    constant MoeExpertParams& p      [[buffer(8)]],
    uint2 tg_id                      [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    const uint u = tg_id.y;
    const uint n_uniq = unique_meta[0];
    if (u >= n_uniq) return;

    const uint r0 = tg_id.x * 8u + simd_id * 2u;
    if (r0 >= p.moe_ff) return;
    const bool has_r1 = (r0 + 1u < p.moe_ff);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    const uint e = unique_meta[1u + u];
    ulong mask = unique_masks[u];
    const uint sl0 = (uint)ctz(mask); mask &= (mask - 1ul);
    const bool hs1 = (mask != 0ul);
    const uint sl1 = hs1 ? (uint)ctz(mask) : sl0;

    const uint m0 = fast_div_topk(sl0, p.top_k);
    const uint m1 = fast_div_topk(sl1, p.top_k);

    const ulong exp_w_base = (ulong)e * (ulong)p.moe_ff * (ulong)p.d;
    const ulong exp_s_base = (ulong)e * (ulong)p.moe_ff;
    device const uint4* gw0 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r0 * (ulong)p.d);
    device const uint4* uw0 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r0 * (ulong)p.d);
    device const uint4* gw1 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r1 * (ulong)p.d);
    device const uint4* uw1 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r1 * (ulong)p.d);
    device const float4* xm0 = reinterpret_cast<device const float4*>(x_rot + (ulong)m0 * (ulong)p.d);
    device const float4* xm1 = reinterpret_cast<device const float4*>(x_rot + (ulong)m1 * (ulong)p.d);

    const float sg0 = gate_s[exp_s_base + r0], su0 = up_s[exp_s_base + r0];
    const float sg1 = has_r1 ? gate_s[exp_s_base + r1] : 0.0f;
    const float su1 = has_r1 ? up_s[exp_s_base + r1] : 0.0f;

    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;

    float g0_0 = 0.0f, u0_0 = 0.0f, g1_0 = 0.0f, u1_0 = 0.0f;
    float g0_1 = 0.0f, u0_1 = 0.0f, g1_1 = 0.0f, u1_1 = 0.0f;

    for (uint g = 0u; g < p.d_blocks; g += 2u) {
        const uint bg = g + blk_half;
        if (bg < p.d_blocks) {
            const uint w_idx = (bg << 4) + lane_in_blk;
            const uint4 wg0 = gw0[w_idx], wu0 = uw0[w_idx];
            const uint4 wg1 = has_r1 ? gw1[w_idx] : wg0;
            const uint4 wu1 = has_r1 ? uw1[w_idx] : wu0;
            const uint x_off = (bg << 6) + (lane_in_blk << 2);

            {
                const float4 xv0 = xm0[x_off + 0u], xv1 = xm0[x_off + 1u], xv2 = xm0[x_off + 2u], xv3 = xm0[x_off + 3u];
                g0_0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wg0);
                u0_0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wu0);
                if (has_r1) {
                    g1_0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wg1);
                    u1_0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wu1);
                }
            }
            if (hs1) {
                const float4 xv0 = xm1[x_off + 0u], xv1 = xm1[x_off + 1u], xv2 = xm1[x_off + 2u], xv3 = xm1[x_off + 3u];
                g0_1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wg0);
                u0_1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wu0);
                if (has_r1) {
                    g1_1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wg1);
                    u1_1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wu1);
                }
            }
        }
    }

    {
        const float fg0 = simd_reduce_sum_xor(g0_0) * sg0, fu0 = simd_reduce_sum_xor(u0_0) * su0;
        const float fg1 = has_r1 ? (simd_reduce_sum_xor(g1_0) * sg1) : 0.0f;
        const float fu1 = has_r1 ? (simd_reduce_sum_xor(u1_0) * su1) : 0.0f;
        if (simd_lane == 0u) {
            const ulong base = (ulong)sl0 * (ulong)p.moe_ff;
            act_out[base + r0] = fast_silu(fg0) * fu0;
            if (has_r1) act_out[base + r1] = fast_silu(fg1) * fu1;
        }
    }
    if (hs1) {
        const float fg0 = simd_reduce_sum_xor(g0_1) * sg0, fu0 = simd_reduce_sum_xor(u0_1) * su0;
        const float fg1 = has_r1 ? (simd_reduce_sum_xor(g1_1) * sg1) : 0.0f;
        const float fu1 = has_r1 ? (simd_reduce_sum_xor(u1_1) * su1) : 0.0f;
        if (simd_lane == 0u) {
            const ulong base = (ulong)sl1 * (ulong)p.moe_ff;
            act_out[base + r0] = fast_silu(fg0) * fu0;
            if (has_r1) act_out[base + r1] = fast_silu(fg1) * fu1;
        }
    }
}

// Single-Slot (~80% of experts) 2-row/SG HINT4L MoE gate + up + SiLU*up.
// Indirectly dispatched with `(ceil(moe_ff / 8), n_single, 1)`, TG: (128, 1, 1).
kernel void qwen4_moe_gate_up_silu_single_h4l(
    device const float* x_rot        [[buffer(0)]], // [M, D] pre-rotated
    device const uint* unique_meta   [[buffer(1)]],
    device const uchar* gate_w       [[buffer(2)]], // [E, moe_ff, D / 2] packed NF4
    device const float* gate_s       [[buffer(3)]], // [E, d_blocks, moe_ff]
    device const uchar* up_w         [[buffer(4)]], // [E, moe_ff, D / 2] packed NF4
    device const float* up_s         [[buffer(5)]], // [E, d_blocks, moe_ff]
    device float* act_out            [[buffer(6)]], // [M * top_k, moe_ff]
    constant MoeExpertParams& p      [[buffer(7)]],
    uint2 tg_id                      [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    const uint u = tg_id.y;
    const uint n_single = unique_meta[139];
    if (u >= n_single) return;

    const uint r0 = tg_id.x * 8u + simd_id * 2u;
    if (r0 >= p.moe_ff) return;
    const bool has_r1 = (r0 + 1u < p.moe_ff);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    const uint e = unique_meta[1u + u];
    const uint sl0 = unique_meta[74u + u];
    const uint m0 = fast_div_topk(sl0, p.top_k);

    const ulong packed_d = (ulong)(p.d >> 1);
    const ulong exp_w_base = (ulong)e * (ulong)p.moe_ff * packed_d;
    const ulong exp_s_base = (ulong)e * (ulong)p.d_blocks * (ulong)p.moe_ff;
    device const uint4* gw0 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r0 * packed_d);
    device const uint4* uw0 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r0 * packed_d);
    device const uint4* gw1 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r1 * packed_d);
    device const uint4* uw1 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r1 * packed_d);
    device const float4* xm0 = reinterpret_cast<device const float4*>(x_rot + (ulong)m0 * (ulong)p.d);

    const uint lane_in_blk = simd_lane & 7u;
    const uint blk_q = simd_lane >> 3;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (uint g = 0u; g < p.d_blocks; g += 4u) {
        const uint bg = g + blk_q;
        if (bg < p.d_blocks) {
            const uint w_idx = (bg << 3) + lane_in_blk;
            const ulong s_off = exp_s_base + (ulong)bg * (ulong)p.moe_ff;
            const uint4 wg0 = gw0[w_idx], wu0 = uw0[w_idx];
            const float sg0 = gate_s[s_off + r0], su0 = up_s[s_off + r0];
            const uint4 wg1 = has_r1 ? gw1[w_idx] : wg0;
            const uint4 wu1 = has_r1 ? uw1[w_idx] : wu0;
            const float sg1 = has_r1 ? gate_s[s_off + r1] : 0.0f;
            const float su1 = has_r1 ? up_s[s_off + r1] : 0.0f;
            const uint x_off = (bg << 6) + (lane_in_blk << 3);

            float dg0 = 0.0f, du0 = 0.0f, dg1 = 0.0f, du1 = 0.0f;
            { const float4 xv0 = xm0[x_off + 0u], xv1 = xm0[x_off + 1u]; dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.x); du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.x); if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.x); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.x); } }
            { const float4 xv0 = xm0[x_off + 2u], xv1 = xm0[x_off + 3u]; dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.y); du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.y); if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.y); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.y); } }
            { const float4 xv0 = xm0[x_off + 4u], xv1 = xm0[x_off + 5u]; dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.z); du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.z); if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.z); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.z); } }
            { const float4 xv0 = xm0[x_off + 6u], xv1 = xm0[x_off + 7u]; dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.w); du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.w); if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.w); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.w); } }
            g0 = fma(dg0, sg0, g0); u0 = fma(du0, su0, u0);
            if (has_r1) { g1 = fma(dg1, sg1, g1); u1 = fma(du1, su1, u1); }
        }
    }

    const float fg0 = simd_reduce_sum_xor(g0), fu0 = simd_reduce_sum_xor(u0);
    const float fg1 = has_r1 ? simd_reduce_sum_xor(g1) : 0.0f;
    const float fu1 = has_r1 ? simd_reduce_sum_xor(u1) : 0.0f;
    if (simd_lane == 0u) {
        const ulong base = (ulong)sl0 * (ulong)p.moe_ff;
        act_out[base + r0] = fast_silu(fg0) * fu0;
        if (has_r1) act_out[base + r1] = fast_silu(fg1) * fu1;
    }
}

// Multi-Slot 2-row/SG HINT4L MoE gate + up + SiLU*up (runs CONCURRENTLY with `single_h4l`).
// Indirectly dispatched with `(ceil(moe_ff / 8), n_multi, 1)`, TG: (128, 1, 1).
kernel void qwen4_moe_gate_up_silu_dedup_h4l(
    device const float* x_rot        [[buffer(0)]], // [M, D] pre-rotated
    device const uint* unique_meta   [[buffer(1)]],
    device const ulong* unique_masks [[buffer(2)]],
    device const uchar* gate_w       [[buffer(3)]], // [E, moe_ff, D / 2] packed NF4
    device const float* gate_s       [[buffer(4)]], // [E, d_blocks, moe_ff]
    device const uchar* up_w         [[buffer(5)]], // [E, moe_ff, D / 2] packed NF4
    device const float* up_s         [[buffer(6)]], // [E, d_blocks, moe_ff]
    device float* act_out            [[buffer(7)]], // [M * top_k, moe_ff]
    constant MoeExpertParams& p      [[buffer(8)]],
    uint2 tg_id                      [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    const uint n_single = unique_meta[139];
    const uint u = n_single + tg_id.y;
    const uint n_uniq = unique_meta[0];
    if (u >= n_uniq) return;

    const uint r0 = tg_id.x * 8u + simd_id * 2u;
    if (r0 >= p.moe_ff) return;
    const bool has_r1 = (r0 + 1u < p.moe_ff);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    const uint e = unique_meta[1u + u];
    ulong rem = unique_masks[u];

    const ulong packed_d = (ulong)(p.d >> 1);
    const ulong exp_w_base = (ulong)e * (ulong)p.moe_ff * packed_d;
    const ulong exp_s_base = (ulong)e * (ulong)p.d_blocks * (ulong)p.moe_ff;
    device const uint4* gw0 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r0 * packed_d);
    device const uint4* uw0 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r0 * packed_d);
    device const uint4* gw1 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r1 * packed_d);
    device const uint4* uw1 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r1 * packed_d);

    const uint lane_in_blk = simd_lane & 7u;
    const uint blk_q = simd_lane >> 3;

    while (rem != 0ul) {
        const uint sl0 = (uint)ctz(rem); rem &= (rem - 1ul);
        const bool hs1 = (rem != 0ul); const uint sl1 = hs1 ? (uint)ctz(rem) : sl0; if (hs1) rem &= (rem - 1ul);
        const bool hs2 = (rem != 0ul); const uint sl2 = hs2 ? (uint)ctz(rem) : sl0; if (hs2) rem &= (rem - 1ul);
        const bool hs3 = (rem != 0ul); const uint sl3 = hs3 ? (uint)ctz(rem) : sl0; if (hs3) rem &= (rem - 1ul);

        const uint m0 = fast_div_topk(sl0, p.top_k);
        const uint m1 = fast_div_topk(sl1, p.top_k);
        const uint m2 = fast_div_topk(sl2, p.top_k);
        const uint m3 = fast_div_topk(sl3, p.top_k);

        device const float4* xm0 = reinterpret_cast<device const float4*>(x_rot + (ulong)m0 * (ulong)p.d);
        device const float4* xm1 = reinterpret_cast<device const float4*>(x_rot + (ulong)m1 * (ulong)p.d);
        device const float4* xm2 = reinterpret_cast<device const float4*>(x_rot + (ulong)m2 * (ulong)p.d);
        device const float4* xm3 = reinterpret_cast<device const float4*>(x_rot + (ulong)m3 * (ulong)p.d);

        float g0_0 = 0.0f, u0_0 = 0.0f, g1_0 = 0.0f, u1_0 = 0.0f;
        float g0_1 = 0.0f, u0_1 = 0.0f, g1_1 = 0.0f, u1_1 = 0.0f;
        float g0_2 = 0.0f, u0_2 = 0.0f, g1_2 = 0.0f, u1_2 = 0.0f;
        float g0_3 = 0.0f, u0_3 = 0.0f, g1_3 = 0.0f, u1_3 = 0.0f;

        for (uint g = 0u; g < p.d_blocks; g += 4u) {
            const uint bg = g + blk_q;
            if (bg < p.d_blocks) {
                const uint w_idx = (bg << 3) + lane_in_blk;
                const ulong s_off = exp_s_base + (ulong)bg * (ulong)p.moe_ff;
                const uint4 wg0 = gw0[w_idx], wu0 = uw0[w_idx];
                const float sg0 = gate_s[s_off + r0], su0 = up_s[s_off + r0];
                const uint4 wg1 = has_r1 ? gw1[w_idx] : wg0;
                const uint4 wu1 = has_r1 ? uw1[w_idx] : wu0;
                const float sg1 = has_r1 ? gate_s[s_off + r1] : 0.0f;
                const float su1 = has_r1 ? up_s[s_off + r1] : 0.0f;
                const uint x_off = (bg << 6) + (lane_in_blk << 3);

#define UNPACK_DOT_4M(W_U32, OFF0, OFF1, D0, D1, D2, D3) \
                { \
                    float4 wa, wb; \
                    unpack_nf4_u32((W_U32), wa, wb); \
                    (D0) += dot(xm0[x_off + (OFF0)], wa) + dot(xm0[x_off + (OFF1)], wb); \
                    if (hs1) (D1) += dot(xm1[x_off + (OFF0)], wa) + dot(xm1[x_off + (OFF1)], wb); \
                    if (hs2) (D2) += dot(xm2[x_off + (OFF0)], wa) + dot(xm2[x_off + (OFF1)], wb); \
                    if (hs3) (D3) += dot(xm3[x_off + (OFF0)], wa) + dot(xm3[x_off + (OFF1)], wb); \
                }
                {
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    UNPACK_DOT_4M(wg0.x, 0u, 1u, d0, d1, d2, d3);
                    UNPACK_DOT_4M(wg0.y, 2u, 3u, d0, d1, d2, d3);
                    UNPACK_DOT_4M(wg0.z, 4u, 5u, d0, d1, d2, d3);
                    UNPACK_DOT_4M(wg0.w, 6u, 7u, d0, d1, d2, d3);
                    g0_0 = fma(d0, sg0, g0_0);
                    if (hs1) g0_1 = fma(d1, sg0, g0_1);
                    if (hs2) g0_2 = fma(d2, sg0, g0_2);
                    if (hs3) g0_3 = fma(d3, sg0, g0_3);
                }
                {
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    UNPACK_DOT_4M(wu0.x, 0u, 1u, d0, d1, d2, d3);
                    UNPACK_DOT_4M(wu0.y, 2u, 3u, d0, d1, d2, d3);
                    UNPACK_DOT_4M(wu0.z, 4u, 5u, d0, d1, d2, d3);
                    UNPACK_DOT_4M(wu0.w, 6u, 7u, d0, d1, d2, d3);
                    u0_0 = fma(d0, su0, u0_0);
                    if (hs1) u0_1 = fma(d1, su0, u0_1);
                    if (hs2) u0_2 = fma(d2, su0, u0_2);
                    if (hs3) u0_3 = fma(d3, su0, u0_3);
                }
                if (has_r1) {
                    {
                        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                        UNPACK_DOT_4M(wg1.x, 0u, 1u, d0, d1, d2, d3);
                        UNPACK_DOT_4M(wg1.y, 2u, 3u, d0, d1, d2, d3);
                        UNPACK_DOT_4M(wg1.z, 4u, 5u, d0, d1, d2, d3);
                        UNPACK_DOT_4M(wg1.w, 6u, 7u, d0, d1, d2, d3);
                        g1_0 = fma(d0, sg1, g1_0);
                        if (hs1) g1_1 = fma(d1, sg1, g1_1);
                        if (hs2) g1_2 = fma(d2, sg1, g1_2);
                        if (hs3) g1_3 = fma(d3, sg1, g1_3);
                    }
                    {
                        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                        UNPACK_DOT_4M(wu1.x, 0u, 1u, d0, d1, d2, d3);
                        UNPACK_DOT_4M(wu1.y, 2u, 3u, d0, d1, d2, d3);
                        UNPACK_DOT_4M(wu1.z, 4u, 5u, d0, d1, d2, d3);
                        UNPACK_DOT_4M(wu1.w, 6u, 7u, d0, d1, d2, d3);
                        u1_0 = fma(d0, su1, u1_0);
                        if (hs1) u1_1 = fma(d1, su1, u1_1);
                        if (hs2) u1_2 = fma(d2, su1, u1_2);
                        if (hs3) u1_3 = fma(d3, su1, u1_3);
                    }
                }
#undef UNPACK_DOT_4M
            }
        }
#define DEDUP_GU2R_H4L_WR(COND, SL, AG0, AU0, AG1, AU1) \
        if (COND) { \
            const float fg0 = simd_reduce_sum_xor(AG0), fu0 = simd_reduce_sum_xor(AU0); \
            const float fg1 = has_r1 ? simd_reduce_sum_xor(AG1) : 0.0f; \
            const float fu1 = has_r1 ? simd_reduce_sum_xor(AU1) : 0.0f; \
            if (simd_lane == 0u) { \
                const ulong base = (ulong)(SL) * (ulong)p.moe_ff; \
                act_out[base + r0] = fast_silu(fg0) * fu0; \
                if (has_r1) act_out[base + r1] = fast_silu(fg1) * fu1; \
            } \
        }
        DEDUP_GU2R_H4L_WR(true, sl0, g0_0, u0_0, g1_0, u1_0);
        DEDUP_GU2R_H4L_WR(hs1,  sl1, g0_1, u0_1, g1_1, u1_1);
        DEDUP_GU2R_H4L_WR(hs2,  sl2, g0_2, u0_2, g1_2, u1_2);
        DEDUP_GU2R_H4L_WR(hs3,  sl3, g0_3, u0_3, g1_3, u1_3);
#undef DEDUP_GU2R_H4L_WR
    }
}

// Specialized M = 2 Deduplicated 2-row/SG HINT4L pre-rotated MoE gate + up + SiLU*up.
// Indirectly dispatched with `(ceil(moe_ff / 8), n_uniq, 1)`, TG: (128, 1, 1).
kernel void qwen4_moe_gate_up_silu_dedup_m2_h4l(
    device const float* x_rot        [[buffer(0)]], // [2, D] pre-rotated
    device const uint* unique_meta   [[buffer(1)]],
    device const ulong* unique_masks [[buffer(2)]],
    device const uchar* gate_w       [[buffer(3)]], // [E, moe_ff, D / 2] packed NF4
    device const float* gate_s       [[buffer(4)]], // [E, d_blocks, moe_ff]
    device const uchar* up_w         [[buffer(5)]], // [E, moe_ff, D / 2] packed NF4
    device const float* up_s         [[buffer(6)]], // [E, d_blocks, moe_ff]
    device float* act_out            [[buffer(7)]], // [2 * top_k, moe_ff]
    constant MoeExpertParams& p      [[buffer(8)]],
    uint2 tg_id                      [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    const uint u = tg_id.y;
    const uint n_uniq = unique_meta[0];
    if (u >= n_uniq) return;

    const uint r0 = tg_id.x * 8u + simd_id * 2u;
    if (r0 >= p.moe_ff) return;
    const bool has_r1 = (r0 + 1u < p.moe_ff);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    const uint e = unique_meta[1u + u];
    const ulong mask = unique_masks[u];
    const uint sl0 = (uint)ctz(mask);
    const ulong mask_rem = mask & (mask - 1ul);
    const bool has_sl1 = (mask_rem != 0ul);
    const uint sl1 = has_sl1 ? (uint)ctz(mask_rem) : sl0;

    const uint m0 = fast_div_topk(sl0, p.top_k);
    const uint m1 = fast_div_topk(sl1, p.top_k);

    const ulong packed_d = (ulong)(p.d >> 1);
    const ulong exp_w_base = (ulong)e * (ulong)p.moe_ff * packed_d;
    const ulong exp_s_base = (ulong)e * (ulong)p.d_blocks * (ulong)p.moe_ff;
    device const uint4* gw0 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r0 * packed_d);
    device const uint4* uw0 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r0 * packed_d);
    device const uint4* gw1 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r1 * packed_d);
    device const uint4* uw1 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r1 * packed_d);
    device const float4* xm0 = reinterpret_cast<device const float4*>(x_rot + (ulong)m0 * (ulong)p.d);
    device const float4* xm1 = reinterpret_cast<device const float4*>(x_rot + (ulong)m1 * (ulong)p.d);

    const uint lane_in_blk = simd_lane & 7u;
    const uint blk_q = simd_lane >> 3;

    float g0_0 = 0.0f, u0_0 = 0.0f, g1_0 = 0.0f, u1_0 = 0.0f;
    float g0_1 = 0.0f, u0_1 = 0.0f, g1_1 = 0.0f, u1_1 = 0.0f;

    for (uint g = 0u; g < p.d_blocks; g += 4u) {
        const uint bg = g + blk_q;
        if (bg < p.d_blocks) {
            const uint w_idx = (bg << 3) + lane_in_blk;
            const ulong s_off = exp_s_base + (ulong)bg * (ulong)p.moe_ff;
            const uint4 wg0 = gw0[w_idx], wu0 = uw0[w_idx];
            const float sg0 = gate_s[s_off + r0], su0 = up_s[s_off + r0];
            const uint4 wg1 = has_r1 ? gw1[w_idx] : wg0;
            const uint4 wu1 = has_r1 ? uw1[w_idx] : wu0;
            const float sg1 = has_r1 ? gate_s[s_off + r1] : 0.0f;
            const float su1 = has_r1 ? up_s[s_off + r1] : 0.0f;
            const uint x_off = (bg << 6) + (lane_in_blk << 3);

            {
                float dg0 = 0.0f, du0 = 0.0f, dg1 = 0.0f, du1 = 0.0f;
                { const float4 xv0 = xm0[x_off + 0u], xv1 = xm0[x_off + 1u]; dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.x); du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.x); if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.x); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.x); } }
                { const float4 xv0 = xm0[x_off + 2u], xv1 = xm0[x_off + 3u]; dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.y); du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.y); if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.y); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.y); } }
                { const float4 xv0 = xm0[x_off + 4u], xv1 = xm0[x_off + 5u]; dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.z); du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.z); if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.z); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.z); } }
                { const float4 xv0 = xm0[x_off + 6u], xv1 = xm0[x_off + 7u]; dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.w); du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.w); if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.w); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.w); } }
                g0_0 = fma(dg0, sg0, g0_0); u0_0 = fma(du0, su0, u0_0);
                if (has_r1) { g1_0 = fma(dg1, sg1, g1_0); u1_0 = fma(du1, su1, u1_0); }
            }
            if (has_sl1) {
                float dg0 = 0.0f, du0 = 0.0f, dg1 = 0.0f, du1 = 0.0f;
                { const float4 xv0 = xm1[x_off + 0u], xv1 = xm1[x_off + 1u]; dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.x); du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.x); if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.x); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.x); } }
                { const float4 xv0 = xm1[x_off + 2u], xv1 = xm1[x_off + 3u]; dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.y); du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.y); if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.y); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.y); } }
                { const float4 xv0 = xm1[x_off + 4u], xv1 = xm1[x_off + 5u]; dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.z); du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.z); if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.z); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.z); } }
                { const float4 xv0 = xm1[x_off + 6u], xv1 = xm1[x_off + 7u]; dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.w); du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.w); if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.w); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.w); } }
                g0_1 = fma(dg0, sg0, g0_1); u0_1 = fma(du0, su0, u0_1);
                if (has_r1) { g1_1 = fma(dg1, sg1, g1_1); u1_1 = fma(du1, su1, u1_1); }
            }
        }
    }

    {
        const float fg0 = simd_reduce_sum_xor(g0_0), fu0 = simd_reduce_sum_xor(u0_0);
        const float fg1 = has_r1 ? simd_reduce_sum_xor(g1_0) : 0.0f;
        const float fu1 = has_r1 ? simd_reduce_sum_xor(u1_0) : 0.0f;
        if (simd_lane == 0u) {
            const ulong base = (ulong)sl0 * (ulong)p.moe_ff;
            act_out[base + r0] = fast_silu(fg0) * fu0;
            if (has_r1) act_out[base + r1] = fast_silu(fg1) * fu1;
        }
    }
    if (has_sl1) {
        const float fg0 = simd_reduce_sum_xor(g0_1), fu0 = simd_reduce_sum_xor(u0_1);
        const float fg1 = has_r1 ? simd_reduce_sum_xor(g1_1) : 0.0f;
        const float fu1 = has_r1 ? simd_reduce_sum_xor(u1_1) : 0.0f;
        if (simd_lane == 0u) {
            const ulong base = (ulong)sl1 * (ulong)p.moe_ff;
            act_out[base + r0] = fast_silu(fg0) * fu0;
            if (has_r1) act_out[base + r1] = fast_silu(fg1) * fu1;
        }
    }
}

// ============================================================================
// 5a-fwht. Fused Decode MoE Gate+Up+SiLU + Signed FWHT-256 Epilogue (M = 1)
// Eliminates 40 standalone Wave-4 `rotate_hint8_b256` dispatches + 40 global
// GPU barriers + `moe_act` DRAM round-trips per decode step!
// ============================================================================

// Fused M = 1 HINT8-B256 MoE gate + up + SiLU + Signed FWHT-256!
// 1 TG = 1 full 256-col FWHT block (16 SGs = 512 threads, 2 rows/SG x 8 steps = 256 rows, zero spills).
// Grid: (moe_ff / 256, top_k, m), TG: (512, 1, 1).
kernel void qwen4_moe_gate_up_silu_fwht_h8(
    device const float* x_rot      [[buffer(0)]],
    device const uint* topk_idx    [[buffer(1)]],
    device const char* gate_w      [[buffer(2)]],
    device const float* gate_s     [[buffer(3)]],
    device const char* up_w        [[buffer(4)]],
    device const float* up_s       [[buffer(5)]],
    device float* act_rot_out      [[buffer(6)]],
    constant MoeExpertParams& p    [[buffer(7)]],
    uint3 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint blk_base = tg_id.x * 256u;
    const uint k_slot = tg_id.y;
    const uint m = tg_id.z;
    if (blk_base >= p.moe_ff || k_slot >= p.top_k || m >= p.m) return;

    const uint e = topk_idx[(ulong)m * (ulong)p.top_k + (ulong)k_slot];
    const ulong exp_w_base = (ulong)e * (ulong)p.moe_ff * (ulong)p.d;
    const ulong exp_s_base = (ulong)e * (ulong)p.moe_ff;
    device const float4* x4 = reinterpret_cast<device const float4*>(x_rot + (ulong)m * (ulong)p.d);

    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;

    threadgroup float tg_act[256];

    for (uint step = 0u; step < 8u; ++step) {
        const uint local_r0 = step * 32u + simd_id * 2u;
        const uint local_r1 = local_r0 + 1u;
        const uint r0 = blk_base + local_r0;
        const uint r1 = blk_base + local_r1;

        device const uint4* gw0 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r0 * (ulong)p.d);
        device const uint4* uw0 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r0 * (ulong)p.d);
        device const uint4* gw1 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r1 * (ulong)p.d);
        device const uint4* uw1 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r1 * (ulong)p.d);

        const float sg0 = gate_s[exp_s_base + r0], su0 = up_s[exp_s_base + r0];
        const float sg1 = gate_s[exp_s_base + r1], su1 = up_s[exp_s_base + r1];

        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
        for (uint g = 0u; g < p.d_blocks; g += 2u) {
            const uint bg = g + blk_half;
            if (bg < p.d_blocks) {
                const uint x_off = (bg << 6) + (lane_in_blk << 2);
                const float4 xv0 = x4[x_off + 0u];
                const float4 xv1 = x4[x_off + 1u];
                const float4 xv2 = x4[x_off + 2u];
                const float4 xv3 = x4[x_off + 3u];
                const uint w_idx = (bg << 4) + lane_in_blk;
                const uint4 wg0 = gw0[w_idx], wu0 = uw0[w_idx];
                const uint4 wg1 = gw1[w_idx], wu1 = uw1[w_idx];
                g0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wg0);
                u0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wu0);
                g1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wg1);
                u1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wu1);
            }
        }
        const float fg0 = simd_reduce_sum_xor(g0) * sg0, fu0 = simd_reduce_sum_xor(u0) * su0;
        const float fg1 = simd_reduce_sum_xor(g1) * sg1, fu1 = simd_reduce_sum_xor(u1) * su1;
        if (simd_lane == 0u) {
            tg_act[local_r0] = fast_silu(fg0) * fu0;
            tg_act[local_r1] = fast_silu(fg1) * fu1;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        const ulong base = ((ulong)m * (ulong)p.top_k + (ulong)k_slot) * (ulong)p.moe_ff + (ulong)blk_base;
        q4_fwht256_tg_store_f32(tg_act, act_rot_out + base, blk_base, p.seed, simd_lane);
    }
}

// Fused M = 3..8 Single-Slot HINT8 MoE gate+up+SiLU + Signed FWHT-256 -> FP16 `act_rot_out`!
// Indirectly dispatched with `{ moe_ff/256, n_single, 1 }`, TG: (512, 1, 1) -> 42..96 TGs (40-core saturated!).
// Eliminates Wave-4 `rotate_hint8_b256_f16` + Wave-4 global barrier + `moe_act` FP32 DRAM R+W!
kernel void qwen4_moe_gate_up_silu_single_fwht_h8_f16(
    device const float* x_rot      [[buffer(0)]],
    device const uint* unique_meta [[buffer(1)]],
    device const char* gate_w      [[buffer(2)]],
    device const float* gate_s     [[buffer(3)]],
    device const char* up_w        [[buffer(4)]],
    device const float* up_s       [[buffer(5)]],
    device half* act_rot_out       [[buffer(6)]],
    constant MoeExpertParams& p    [[buffer(7)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint blk_base = tg_id.x * 256u;
    const uint u = tg_id.y;
    const uint n_single = unique_meta[139];
    if (blk_base >= p.moe_ff || u >= n_single) return;

    const uint e = unique_meta[1u + u];
    const uint sl0 = unique_meta[74u + u];
    const uint m0 = fast_div_topk(sl0, p.top_k);
    const ulong exp_w_base = (ulong)e * (ulong)p.moe_ff * (ulong)p.d;
    const ulong exp_s_base = (ulong)e * (ulong)p.moe_ff;
    device const float4* x4 = reinterpret_cast<device const float4*>(x_rot + (ulong)m0 * (ulong)p.d);

    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    threadgroup float tg_act[256];

    for (uint step = 0u; step < 8u; ++step) {
        const uint local_r0 = step * 32u + simd_id * 2u;
        const uint local_r1 = local_r0 + 1u;
        const uint r0 = blk_base + local_r0;
        const uint r1 = blk_base + local_r1;

        device const uint4* gw0 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r0 * (ulong)p.d);
        device const uint4* uw0 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r0 * (ulong)p.d);
        device const uint4* gw1 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r1 * (ulong)p.d);
        device const uint4* uw1 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r1 * (ulong)p.d);
        const float sg0 = gate_s[exp_s_base + r0], su0 = up_s[exp_s_base + r0];
        const float sg1 = gate_s[exp_s_base + r1], su1 = up_s[exp_s_base + r1];

        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
        for (uint g = 0u; g < p.d_blocks; g += 2u) {
            const uint bg = g + blk_half;
            if (bg < p.d_blocks) {
                const uint x_off = (bg << 6) + (lane_in_blk << 2);
                const float4 xv0 = x4[x_off], xv1 = x4[x_off + 1u], xv2 = x4[x_off + 2u], xv3 = x4[x_off + 3u];
                const uint w_idx = (bg << 4) + lane_in_blk;
                g0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, gw0[w_idx]);
                u0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, uw0[w_idx]);
                g1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, gw1[w_idx]);
                u1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, uw1[w_idx]);
            }
        }
        const float fg0 = simd_reduce_sum_xor(g0) * sg0, fu0 = simd_reduce_sum_xor(u0) * su0;
        const float fg1 = simd_reduce_sum_xor(g1) * sg1, fu1 = simd_reduce_sum_xor(u1) * su1;
        if (simd_lane == 0u) {
            tg_act[local_r0] = fast_silu(fg0) * fu0;
            tg_act[local_r1] = fast_silu(fg1) * fu1;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        const ulong base = (ulong)sl0 * (ulong)p.moe_ff + (ulong)blk_base;
        q4_fwht256_tg_store_f16(tg_act, act_rot_out + base, blk_base, p.seed, simd_lane);
    }
}

// Fused M = 3..8 Multi-Slot HINT8 MoE gate+up+SiLU + Signed FWHT-256 -> FP16 `act_rot_out`!
// Indirectly dispatched with `{ moe_ff/256, n_multi, 1 }`, TG: (512, 1, 1).
kernel void qwen4_moe_gate_up_silu_dedup_fwht_h8_f16(
    device const float* x_rot        [[buffer(0)]],
    device const uint* unique_meta   [[buffer(1)]],
    device const ulong* unique_masks [[buffer(2)]],
    device const char* gate_w        [[buffer(3)]],
    device const float* gate_s       [[buffer(4)]],
    device const char* up_w          [[buffer(5)]],
    device const float* up_s         [[buffer(6)]],
    device half* act_rot_out         [[buffer(7)]],
    constant MoeExpertParams& p      [[buffer(8)]],
    uint2 tg_id                      [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    const uint blk_base = tg_id.x * 256u;
    const uint n_single = unique_meta[139];
    const uint u = n_single + tg_id.y;
    const uint n_uniq = unique_meta[0];
    if (blk_base >= p.moe_ff || u >= n_uniq) return;

    const uint e = unique_meta[1u + u];
    ulong rem = unique_masks[u];
    const ulong exp_w_base = (ulong)e * (ulong)p.moe_ff * (ulong)p.d;
    const ulong exp_s_base = (ulong)e * (ulong)p.moe_ff;

    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    threadgroup float tg_act[4][256];

    while (rem != 0ul) {
        const uint sl0 = (uint)ctz(rem); rem &= (rem - 1ul);
        const bool hs1 = (rem != 0ul); const uint sl1 = hs1 ? (uint)ctz(rem) : sl0; if (hs1) rem &= (rem - 1ul);
        const bool hs2 = (rem != 0ul); const uint sl2 = hs2 ? (uint)ctz(rem) : sl0; if (hs2) rem &= (rem - 1ul);
        const bool hs3 = (rem != 0ul); const uint sl3 = hs3 ? (uint)ctz(rem) : sl0; if (hs3) rem &= (rem - 1ul);
        const uint n_slots = 1u + (hs1 ? 1u : 0u) + (hs2 ? 1u : 0u) + (hs3 ? 1u : 0u);
        const uint sls[4] = { sl0, sl1, sl2, sl3 };
        const uint m0 = fast_div_topk(sl0, p.top_k);
        const uint m1 = fast_div_topk(sl1, p.top_k);
        const uint m2 = fast_div_topk(sl2, p.top_k);
        const uint m3 = fast_div_topk(sl3, p.top_k);

        for (uint step = 0u; step < 8u; ++step) {
            const uint local_r0 = step * 32u + simd_id * 2u;
            const uint local_r1 = local_r0 + 1u;
            const uint r0 = blk_base + local_r0;
            const uint r1 = blk_base + local_r1;

            device const uint4* gw0 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r0 * (ulong)p.d);
            device const uint4* uw0 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r0 * (ulong)p.d);
            device const uint4* gw1 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r1 * (ulong)p.d);
            device const uint4* uw1 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r1 * (ulong)p.d);
            const float sg0 = gate_s[exp_s_base + r0], su0 = up_s[exp_s_base + r0];
            const float sg1 = gate_s[exp_s_base + r1], su1 = up_s[exp_s_base + r1];

            float g0_0 = 0.0f, u0_0 = 0.0f, g1_0 = 0.0f, u1_0 = 0.0f;
            float g0_1 = 0.0f, u0_1 = 0.0f, g1_1 = 0.0f, u1_1 = 0.0f;
            float g0_2 = 0.0f, u0_2 = 0.0f, g1_2 = 0.0f, u1_2 = 0.0f;
            float g0_3 = 0.0f, u0_3 = 0.0f, g1_3 = 0.0f, u1_3 = 0.0f;

            for (uint g = 0u; g < p.d_blocks; g += 2u) {
                const uint bg = g + blk_half;
                if (bg < p.d_blocks) {
                    const uint w_idx = (bg << 4) + lane_in_blk;
                    const uint4 wg0 = gw0[w_idx], wu0 = uw0[w_idx];
                    const uint4 wg1 = gw1[w_idx], wu1 = uw1[w_idx];
                    const uint x_off = (bg << 6) + (lane_in_blk << 2);
#define DEDUP_FWHT_ACC(COND, MI, AG0, AU0, AG1, AU1) \
                    if (COND) { \
                        device const float4* xm = reinterpret_cast<device const float4*>(x_rot + (ulong)(MI) * (ulong)p.d); \
                        const float4 xv0 = xm[x_off], xv1 = xm[x_off + 1u], xv2 = xm[x_off + 2u], xv3 = xm[x_off + 3u]; \
                        AG0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wg0); \
                        AU0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wu0); \
                        AG1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wg1); \
                        AU1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wu1); \
                    }
                    DEDUP_FWHT_ACC(true, m0, g0_0, u0_0, g1_0, u1_0);
                    DEDUP_FWHT_ACC(hs1,  m1, g0_1, u0_1, g1_1, u1_1);
                    DEDUP_FWHT_ACC(hs2,  m2, g0_2, u0_2, g1_2, u1_2);
                    DEDUP_FWHT_ACC(hs3,  m3, g0_3, u0_3, g1_3, u1_3);
#undef DEDUP_FWHT_ACC
                }
            }
#define DEDUP_FWHT_ST(COND, IDX, AG0, AU0, AG1, AU1) \
            if (COND) { \
                const float fg0 = simd_reduce_sum_xor(AG0) * sg0, fu0 = simd_reduce_sum_xor(AU0) * su0; \
                const float fg1 = simd_reduce_sum_xor(AG1) * sg1, fu1 = simd_reduce_sum_xor(AU1) * su1; \
                if (simd_lane == 0u) { \
                    tg_act[IDX][local_r0] = fast_silu(fg0) * fu0; \
                    tg_act[IDX][local_r1] = fast_silu(fg1) * fu1; \
                } \
            }
            DEDUP_FWHT_ST(true, 0u, g0_0, u0_0, g1_0, u1_0);
            DEDUP_FWHT_ST(hs1,  1u, g0_1, u0_1, g1_1, u1_1);
            DEDUP_FWHT_ST(hs2,  2u, g0_2, u0_2, g1_2, u1_2);
            DEDUP_FWHT_ST(hs3,  3u, g0_3, u0_3, g1_3, u1_3);
#undef DEDUP_FWHT_ST
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id < n_slots) {
            const ulong base = (ulong)sls[simd_id] * (ulong)p.moe_ff + (ulong)blk_base;
            q4_fwht256_tg_store_f16(tg_act[simd_id], act_rot_out + base, blk_base, p.seed, simd_lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Lean High-Occupancy 1-row/SG Small-M (M = 3..8) HINT8-B256 MoE down + HINT8 shared down + HC inject!
// 512 TGs (2048 SGs), 0 B TG SRAM + flat 4-expert-MLP unroll across ALL single-slot AND popcount-sorted multi-slot
// experts + fast_div_topk + branchless predicated accumulation (ZERO `if/else` divergence, ZERO TG-SRAM RMW!)
// Grid: (ceil(D / 4), 1, 1), TG: (128, 1, 1).
kernel void qwen4_moe_down_inject_dedup_h8(
    device const float* moe_act_rot  [[buffer(0)]], // [M * top_k, moe_ff] pre-rotated
    device const uint* unique_meta   [[buffer(1)]],
    device const ulong* unique_masks [[buffer(2)]],
    device const float* topk_w       [[buffer(3)]], // [M * top_k]
    device const char* down_w        [[buffer(4)]], // [E, D, moe_ff] HINT8
    device const float* down_s       [[buffer(5)]], // [E, ff_blocks, D]
    device const float* sh_act_rot   [[buffer(6)]], // [M, shared_ff] pre-rotated
    device const float* sh_gate      [[buffer(7)]], // [M]
    device const char* sh_down_w     [[buffer(8)]], // [D, shared_ff] HINT8
    device const float* sh_down_s    [[buffer(9)]], // [sh_ff_blocks, D]
    device const float* hc_inject    [[buffer(10)]],// [M, hc_count]
    device float* hyper              [[buffer(11)]],// [M, hc_count, D] in-place
    constant MoeExpertParams& p      [[buffer(12)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg_id * 4u + simd_id;
    if (row >= p.d) return;

    const uint M = p.m;
    const uint hc_dim = p.hc_count * p.d;
    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;

    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    float t4 = 0.0f, t5 = 0.0f, t6 = 0.0f, t7 = 0.0f;

    // 1. Shared expert down (HINT8-PC — read ONCE across all M tokens!)
    {
        device const uint4* dw = reinterpret_cast<device const uint4*>(sh_down_w + (ulong)row * (ulong)p.shared_ff);
        const float sc = sh_down_s[row];
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        for (uint g = 0u; g < p.sh_ff_blocks; g += 2u) {
            const uint bg = g + blk_half;
            if (bg < p.sh_ff_blocks) {
                const uint w_idx = (bg << 4) + lane_in_blk;
                const uint4 wv = dw[w_idx];
                const uint x_off = (bg << 6) + (lane_in_blk << 2);
#define SHD_H8_M8(COND, MI, ACC) \
                if (COND) { \
                    device const float4* am = reinterpret_cast<device const float4*>(sh_act_rot + (ulong)(MI) * (ulong)p.shared_ff); \
                    ACC += dot_f32x16_u4(am[x_off], am[x_off + 1u], am[x_off + 2u], am[x_off + 3u], wv); \
                }
                SHD_H8_M8(true,   0u, s0); SHD_H8_M8(M > 1u, 1u, s1); SHD_H8_M8(M > 2u, 2u, s2); SHD_H8_M8(M > 3u, 3u, s3);
                SHD_H8_M8(M > 4u, 4u, s4); SHD_H8_M8(M > 5u, 5u, s5); SHD_H8_M8(M > 6u, 6u, s6); SHD_H8_M8(M > 7u, 7u, s7);
#undef SHD_H8_M8
            }
        }
        t0 = (sh_gate[0] * sc) * s0;
        if (M > 1u) t1 = (sh_gate[1] * sc) * s1;
        if (M > 2u) t2 = (sh_gate[2] * sc) * s2;
        if (M > 3u) t3 = (sh_gate[3] * sc) * s3;
        if (M > 4u) t4 = (sh_gate[4] * sc) * s4;
        if (M > 5u) t5 = (sh_gate[5] * sc) * s5;
        if (M > 6u) t6 = (sh_gate[6] * sc) * s6;
        if (M > 7u) t7 = (sh_gate[7] * sc) * s7;
    }

    // 2. Deduplicated routed experts (HINT8-PC — flat 4-expert MLP unroll + branchless accumulation!)
    const uint n_uniq = unique_meta[0];
    const uint n_single = unique_meta[139];

#define ACC_PRED(MI, VAL) \
    { \
        const float _v = (VAL); \
        t0 += ((MI) == 0u) ? _v : 0.0f; \
        t1 += ((MI) == 1u) ? _v : 0.0f; \
        t2 += ((MI) == 2u) ? _v : 0.0f; \
        t3 += ((MI) == 3u) ? _v : 0.0f; \
        if (M > 4u) { \
            t4 += ((MI) == 4u) ? _v : 0.0f; \
            t5 += ((MI) == 5u) ? _v : 0.0f; \
            t6 += ((MI) == 6u) ? _v : 0.0f; \
            t7 += ((MI) == 7u) ? _v : 0.0f; \
        } \
    }

    if (p.ff_blocks == 2u) {
        const uint w_idx = simd_lane;
        const uint x_off = simd_lane << 2;
        const ulong exp_w_stride = (ulong)p.d * 512ul;
        const ulong exp_s_stride = (ulong)p.d;

        // 2a. Flat 4-expert MLP loop across ALL single-slot experts (~80% of all work, 100% 32-lane utilization!)
        uint u = 0u;
        while (u + 3u < n_single) {
            const uint e0 = unique_meta[1u + u + 0u];
            const uint e1 = unique_meta[1u + u + 1u];
            const uint e2 = unique_meta[1u + u + 2u];
            const uint e3 = unique_meta[1u + u + 3u];
            const uint sl0 = unique_meta[74u + u + 0u];
            const uint sl1 = unique_meta[74u + u + 1u];
            const uint sl2 = unique_meta[74u + u + 2u];
            const uint sl3 = unique_meta[74u + u + 3u];

            const uint4 w0 = reinterpret_cast<device const uint4*>(down_w + (ulong)e0 * exp_w_stride + (ulong)row * 512ul)[w_idx];
            const uint4 w1 = reinterpret_cast<device const uint4*>(down_w + (ulong)e1 * exp_w_stride + (ulong)row * 512ul)[w_idx];
            const uint4 w2 = reinterpret_cast<device const uint4*>(down_w + (ulong)e2 * exp_w_stride + (ulong)row * 512ul)[w_idx];
            const uint4 w3 = reinterpret_cast<device const uint4*>(down_w + (ulong)e3 * exp_w_stride + (ulong)row * 512ul)[w_idx];
            const float sc0 = down_s[(ulong)e0 * exp_s_stride + row];
            const float sc1 = down_s[(ulong)e1 * exp_s_stride + row];
            const float sc2 = down_s[(ulong)e2 * exp_s_stride + row];
            const float sc3 = down_s[(ulong)e3 * exp_s_stride + row];

            {
                const uint mi = fast_div_topk(sl0, p.top_k);
                device const float4* am = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)sl0 * 512ul);
                ACC_PRED(mi, (topk_w[sl0] * sc0) * dot_f32x16_u4(am[x_off], am[x_off + 1u], am[x_off + 2u], am[x_off + 3u], w0));
            }
            {
                const uint mi = fast_div_topk(sl1, p.top_k);
                device const float4* am = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)sl1 * 512ul);
                ACC_PRED(mi, (topk_w[sl1] * sc1) * dot_f32x16_u4(am[x_off], am[x_off + 1u], am[x_off + 2u], am[x_off + 3u], w1));
            }
            {
                const uint mi = fast_div_topk(sl2, p.top_k);
                device const float4* am = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)sl2 * 512ul);
                ACC_PRED(mi, (topk_w[sl2] * sc2) * dot_f32x16_u4(am[x_off], am[x_off + 1u], am[x_off + 2u], am[x_off + 3u], w2));
            }
            {
                const uint mi = fast_div_topk(sl3, p.top_k);
                device const float4* am = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)sl3 * 512ul);
                ACC_PRED(mi, (topk_w[sl3] * sc3) * dot_f32x16_u4(am[x_off], am[x_off + 1u], am[x_off + 2u], am[x_off + 3u], w3));
            }
            u += 4u;
        }
        while (u < n_single) {
            const uint e = unique_meta[1u + u];
            const uint sl = unique_meta[74u + u];
            const uint4 wv = reinterpret_cast<device const uint4*>(down_w + (ulong)e * exp_w_stride + (ulong)row * 512ul)[w_idx];
            const float sc = down_s[(ulong)e * exp_s_stride + row];
            const uint mi = fast_div_topk(sl, p.top_k);
            device const float4* am = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)sl * 512ul);
            ACC_PRED(mi, (topk_w[sl] * sc) * dot_f32x16_u4(am[x_off], am[x_off + 1u], am[x_off + 2u], am[x_off + 3u], wv));
            u += 1u;
        }

        // 2b. Popcount-sorted multi-slot experts (~20% of experts): 4-expert MLP + branchless accumulate!
        u = n_single;
        while (u + 3u < n_uniq) {
            const uint e0 = unique_meta[1u + u + 0u];
            const uint e1 = unique_meta[1u + u + 1u];
            const uint e2 = unique_meta[1u + u + 2u];
            const uint e3 = unique_meta[1u + u + 3u];
            const uint4 w0 = reinterpret_cast<device const uint4*>(down_w + (ulong)e0 * exp_w_stride + (ulong)row * 512ul)[w_idx];
            const uint4 w1 = reinterpret_cast<device const uint4*>(down_w + (ulong)e1 * exp_w_stride + (ulong)row * 512ul)[w_idx];
            const uint4 w2 = reinterpret_cast<device const uint4*>(down_w + (ulong)e2 * exp_w_stride + (ulong)row * 512ul)[w_idx];
            const uint4 w3 = reinterpret_cast<device const uint4*>(down_w + (ulong)e3 * exp_w_stride + (ulong)row * 512ul)[w_idx];
            const float sc0 = down_s[(ulong)e0 * exp_s_stride + row];
            const float sc1 = down_s[(ulong)e1 * exp_s_stride + row];
            const float sc2 = down_s[(ulong)e2 * exp_s_stride + row];
            const float sc3 = down_s[(ulong)e3 * exp_s_stride + row];

#define ACC_MULTI_H8(U_IDX, WV, SC) \
            { \
                ulong _m = unique_masks[U_IDX]; \
                while (_m != 0ul) { \
                    const uint sl = (uint)ctz(_m); _m &= (_m - 1ul); \
                    const uint mi = fast_div_topk(sl, p.top_k); \
                    device const float4* am = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)sl * 512ul); \
                    ACC_PRED(mi, (topk_w[sl] * (SC)) * dot_f32x16_u4(am[x_off], am[x_off + 1u], am[x_off + 2u], am[x_off + 3u], WV)); \
                } \
            }
            ACC_MULTI_H8(u + 0u, w0, sc0);
            ACC_MULTI_H8(u + 1u, w1, sc1);
            ACC_MULTI_H8(u + 2u, w2, sc2);
            ACC_MULTI_H8(u + 3u, w3, sc3);
#undef ACC_MULTI_H8
            u += 4u;
        }
        while (u < n_uniq) {
            const uint e = unique_meta[1u + u];
            const uint4 wv = reinterpret_cast<device const uint4*>(down_w + (ulong)e * exp_w_stride + (ulong)row * 512ul)[w_idx];
            const float sc = down_s[(ulong)e * exp_s_stride + row];
            ulong msk = unique_masks[u];
            while (msk != 0ul) {
                const uint sl = (uint)ctz(msk); msk &= (msk - 1ul);
                const uint mi = fast_div_topk(sl, p.top_k);
                device const float4* am = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)sl * 512ul);
                ACC_PRED(mi, (topk_w[sl] * sc) * dot_f32x16_u4(am[x_off], am[x_off + 1u], am[x_off + 2u], am[x_off + 3u], wv));
            }
            u += 1u;
        }
    } else {
        for (uint u = 0u; u < n_uniq; ++u) {
            const uint e = unique_meta[1u + u];
            const ulong exp_w_base = (ulong)e * (ulong)p.d * (ulong)p.moe_ff;
            const float sc = down_s[(ulong)e * (ulong)p.d + (ulong)row];
            device const uint4* dw = reinterpret_cast<device const uint4*>(down_w + exp_w_base + (ulong)row * (ulong)p.moe_ff);
            for (uint g = 0u; g < p.ff_blocks; g += 2u) {
                const uint bg = g + blk_half;
                if (bg < p.ff_blocks) {
                    const uint w_idx = (bg << 4) + lane_in_blk;
                    const uint x_off = (bg << 6) + (lane_in_blk << 2);
                    const uint4 wv = dw[w_idx];
                    ulong msk = unique_masks[u];
                    while (msk != 0ul) {
                        const uint sl = (uint)ctz(msk); msk &= (msk - 1ul);
                        const uint mi = fast_div_topk(sl, p.top_k);
                        device const float4* am = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)sl * (ulong)p.moe_ff);
                        ACC_PRED(mi, (topk_w[sl] * sc) * dot_f32x16_u4(am[x_off], am[x_off + 1u], am[x_off + 2u], am[x_off + 3u], wv));
                    }
                }
            }
        }
    }
#undef ACC_PRED

    const float v0 = simd_reduce_sum_xor(t0);
    const float v1 = (M > 1u) ? simd_reduce_sum_xor(t1) : 0.0f;
    const float v2 = (M > 2u) ? simd_reduce_sum_xor(t2) : 0.0f;
    const float v3 = (M > 3u) ? simd_reduce_sum_xor(t3) : 0.0f;
    const float v4 = (M > 4u) ? simd_reduce_sum_xor(t4) : 0.0f;
    const float v5 = (M > 5u) ? simd_reduce_sum_xor(t5) : 0.0f;
    const float v6 = (M > 6u) ? simd_reduce_sum_xor(t6) : 0.0f;
    const float v7 = (M > 7u) ? simd_reduce_sum_xor(t7) : 0.0f;

    if (simd_lane == 0u) {
        for (uint c = 0u; c < p.hc_count; ++c) {
            hyper[(ulong)c * (ulong)p.d + (ulong)row] += hc_inject[c] * v0;
            if (M > 1u) hyper[(ulong)(1u * hc_dim) + (ulong)c * (ulong)p.d + (ulong)row] += hc_inject[1u * p.hc_count + c] * v1;
            if (M > 2u) hyper[(ulong)(2u * hc_dim) + (ulong)c * (ulong)p.d + (ulong)row] += hc_inject[2u * p.hc_count + c] * v2;
            if (M > 3u) hyper[(ulong)(3u * hc_dim) + (ulong)c * (ulong)p.d + (ulong)row] += hc_inject[3u * p.hc_count + c] * v3;
            if (M > 4u) hyper[(ulong)(4u * hc_dim) + (ulong)c * (ulong)p.d + (ulong)row] += hc_inject[4u * p.hc_count + c] * v4;
            if (M > 5u) hyper[(ulong)(5u * hc_dim) + (ulong)c * (ulong)p.d + (ulong)row] += hc_inject[5u * p.hc_count + c] * v5;
            if (M > 6u) hyper[(ulong)(6u * hc_dim) + (ulong)c * (ulong)p.d + (ulong)row] += hc_inject[6u * p.hc_count + c] * v6;
            if (M > 7u) hyper[(ulong)(7u * hc_dim) + (ulong)c * (ulong)p.d + (ulong)row] += hc_inject[7u * p.hc_count + c] * v7;
        }
    }
}

// Specialized M = 2 Deduplicated 2-row/SG HINT8-B256 pre-rotated MoE down + HINT8 shared down + HC inject!
// Pairs 2 experts per step when `ff_blocks == 2` for 2x DRAM MLP with ZERO TG barriers!
// Grid: (ceil(D / 8), 1, 1), TG: (128, 1, 1).
kernel void qwen4_moe_down_inject_dedup_m2_h8(
    device const float* moe_act_rot  [[buffer(0)]], // [2 * top_k, moe_ff] pre-rotated
    device const uint* unique_meta   [[buffer(1)]],
    device const ulong* unique_masks [[buffer(2)]],
    device const float* topk_w       [[buffer(3)]], // [2 * top_k]
    device const char* down_w        [[buffer(4)]], // [E, D, moe_ff] HINT8
    device const float* down_s       [[buffer(5)]], // [E, ff_blocks, D]
    device const float* sh_act_rot   [[buffer(6)]], // [2, shared_ff] pre-rotated
    device const float* sh_gate      [[buffer(7)]], // [2]
    device const char* sh_down_w     [[buffer(8)]], // [D, shared_ff] HINT8
    device const float* sh_down_s    [[buffer(9)]], // [sh_ff_blocks, D]
    device const float* hc_inject    [[buffer(10)]],// [2, hc_count]
    device float* hyper              [[buffer(11)]],// [2, hc_count, D] in-place
    constant MoeExpertParams& p      [[buffer(12)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tg_id * 8u + simd_id * 2u;
    if (r0 >= p.d) return;
    const bool has_r1 = (r0 + 1u < p.d);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    const uint hc_dim = p.hc_count * p.d;
    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    float t0_0 = 0.0f, t0_1 = 0.0f;
    float t1_0 = 0.0f, t1_1 = 0.0f;

    // 1. Shared expert down (HINT8-PC — read ONCE across both tokens!)
    {
        device const uint4* dw0 = reinterpret_cast<device const uint4*>(sh_down_w + (ulong)r0 * (ulong)p.shared_ff);
        device const uint4* dw1 = reinterpret_cast<device const uint4*>(sh_down_w + (ulong)r1 * (ulong)p.shared_ff);
        device const float4* am0 = reinterpret_cast<device const float4*>(sh_act_rot);
        device const float4* am1 = reinterpret_cast<device const float4*>(sh_act_rot + (ulong)p.shared_ff);
        const float sc0 = sh_down_s[r0];
        const float sc1 = has_r1 ? sh_down_s[r1] : 0.0f;
        float s0_0 = 0.0f, s0_1 = 0.0f;
        float s1_0 = 0.0f, s1_1 = 0.0f;
        for (uint g = 0u; g < p.sh_ff_blocks; g += 2u) {
            const uint bg = g + blk_half;
            if (bg < p.sh_ff_blocks) {
                const uint w_idx = (bg << 4) + lane_in_blk;
                const uint4 wv0 = dw0[w_idx];
                const uint4 wv1 = has_r1 ? dw1[w_idx] : wv0;
                const uint x_off = (bg << 6) + (lane_in_blk << 2);
                {
                    const float4 xv0 = am0[x_off], xv1 = am0[x_off + 1u], xv2 = am0[x_off + 2u], xv3 = am0[x_off + 3u];
                    s0_0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0);
                    if (has_r1) s1_0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1);
                }
                {
                    const float4 xv0 = am1[x_off], xv1 = am1[x_off + 1u], xv2 = am1[x_off + 2u], xv3 = am1[x_off + 3u];
                    s0_1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0);
                    if (has_r1) s1_1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1);
                }
            }
        }
        const float sg0 = sh_gate[0], sg1 = sh_gate[1];
        t0_0 = (sg0 * sc0) * s0_0; t1_0 = (sg0 * sc1) * s1_0;
        t0_1 = (sg1 * sc0) * s0_1; t1_1 = (sg1 * sc1) * s1_1;
    }

    // 2. Deduplicated routed experts (HINT8-PC — at most 2 slots per unique expert for M = 2!)
    const uint n_uniq = unique_meta[0];
    if (p.ff_blocks == 2u) {
        const uint w_idx = simd_lane;
        const uint x_off = simd_lane << 2;
        const ulong exp_w_stride = (ulong)p.d * 512ul;
        const ulong exp_s_stride = (ulong)p.d;
        uint u = 0u;
        while (u < n_uniq) {
            if (u + 1u < n_uniq) {
                const uint e0 = unique_meta[1u + u];
                const uint e1 = unique_meta[2u + u];
                const ulong ew0 = (ulong)e0 * exp_w_stride;
                const ulong ew1 = (ulong)e1 * exp_w_stride;
                const ulong es0 = (ulong)e0 * exp_s_stride;
                const ulong es1 = (ulong)e1 * exp_s_stride;

                // Issue BOTH experts' DRAM weight loads simultaneously!
                const uint4 w0_r0 = reinterpret_cast<device const uint4*>(down_w + ew0 + (ulong)r0 * 512ul)[w_idx];
                const uint4 w1_r0 = reinterpret_cast<device const uint4*>(down_w + ew1 + (ulong)r0 * 512ul)[w_idx];
                const float sc0_r0 = down_s[es0 + r0];
                const float sc1_r0 = down_s[es1 + r0];
                const uint4 w0_r1 = has_r1 ? reinterpret_cast<device const uint4*>(down_w + ew0 + (ulong)r1 * 512ul)[w_idx] : w0_r0;
                const uint4 w1_r1 = has_r1 ? reinterpret_cast<device const uint4*>(down_w + ew1 + (ulong)r1 * 512ul)[w_idx] : w1_r0;
                const float sc0_r1 = has_r1 ? down_s[es0 + r1] : 0.0f;
                const float sc1_r1 = has_r1 ? down_s[es1 + r1] : 0.0f;

                {
                    ulong m0 = unique_masks[u];
                    const uint sl0 = (uint)ctz(m0); m0 &= (m0 - 1ul);
                    const bool hs1 = (m0 != 0ul);
                    const uint sl1 = hs1 ? (uint)ctz(m0) : sl0;
                    const float wt0 = topk_w[sl0];
                    device const float4* am0 = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)sl0 * 512ul);
                    const float4 xv0 = am0[x_off], xv1 = am0[x_off + 1u], xv2 = am0[x_off + 2u], xv3 = am0[x_off + 3u];
                    const float d0 = (wt0 * sc0_r0) * dot_f32x16_u4(xv0, xv1, xv2, xv3, w0_r0);
                    const float d1 = has_r1 ? ((wt0 * sc0_r1) * dot_f32x16_u4(xv0, xv1, xv2, xv3, w0_r1)) : 0.0f;
                    if (sl0 < p.top_k) { t0_0 += d0; t1_0 += d1; } else { t0_1 += d0; t1_1 += d1; }
                    if (hs1) {
                        const float wt1 = topk_w[sl1];
                        device const float4* am1 = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)sl1 * 512ul);
                        const float4 yv0 = am1[x_off], yv1 = am1[x_off + 1u], yv2 = am1[x_off + 2u], yv3 = am1[x_off + 3u];
                        t0_1 = fma(wt1 * sc0_r0, dot_f32x16_u4(yv0, yv1, yv2, yv3, w0_r0), t0_1);
                        if (has_r1) t1_1 = fma(wt1 * sc0_r1, dot_f32x16_u4(yv0, yv1, yv2, yv3, w0_r1), t1_1);
                    }
                }
                {
                    ulong m1 = unique_masks[u + 1u];
                    const uint sl0 = (uint)ctz(m1); m1 &= (m1 - 1ul);
                    const bool hs1 = (m1 != 0ul);
                    const uint sl1 = hs1 ? (uint)ctz(m1) : sl0;
                    const float wt0 = topk_w[sl0];
                    device const float4* am0 = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)sl0 * 512ul);
                    const float4 xv0 = am0[x_off], xv1 = am0[x_off + 1u], xv2 = am0[x_off + 2u], xv3 = am0[x_off + 3u];
                    const float d0 = (wt0 * sc1_r0) * dot_f32x16_u4(xv0, xv1, xv2, xv3, w1_r0);
                    const float d1 = has_r1 ? ((wt0 * sc1_r1) * dot_f32x16_u4(xv0, xv1, xv2, xv3, w1_r1)) : 0.0f;
                    if (sl0 < p.top_k) { t0_0 += d0; t1_0 += d1; } else { t0_1 += d0; t1_1 += d1; }
                    if (hs1) {
                        const float wt1 = topk_w[sl1];
                        device const float4* am1 = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)sl1 * 512ul);
                        const float4 yv0 = am1[x_off], yv1 = am1[x_off + 1u], yv2 = am1[x_off + 2u], yv3 = am1[x_off + 3u];
                        t0_1 = fma(wt1 * sc1_r0, dot_f32x16_u4(yv0, yv1, yv2, yv3, w1_r0), t0_1);
                        if (has_r1) t1_1 = fma(wt1 * sc1_r1, dot_f32x16_u4(yv0, yv1, yv2, yv3, w1_r1), t1_1);
                    }
                }
                u += 2u;
            } else {
                const uint e = unique_meta[1u + u];
                ulong mask = unique_masks[u];
                const uint sl0 = (uint)ctz(mask); mask &= (mask - 1ul);
                const bool hs1 = (mask != 0ul);
                const uint sl1 = hs1 ? (uint)ctz(mask) : sl0;
                const ulong ew = (ulong)e * exp_w_stride;
                const ulong es = (ulong)e * exp_s_stride;
                const uint4 wv0 = reinterpret_cast<device const uint4*>(down_w + ew + (ulong)r0 * 512ul)[w_idx];
                const float sc0 = down_s[es + r0];
                const uint4 wv1 = has_r1 ? reinterpret_cast<device const uint4*>(down_w + ew + (ulong)r1 * 512ul)[w_idx] : wv0;
                const float sc1 = has_r1 ? down_s[es + r1] : 0.0f;
                const float wt0 = topk_w[sl0];
                device const float4* am0 = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)sl0 * 512ul);
                const float4 xv0 = am0[x_off], xv1 = am0[x_off + 1u], xv2 = am0[x_off + 2u], xv3 = am0[x_off + 3u];
                const float d0 = (wt0 * sc0) * dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0);
                const float d1 = has_r1 ? ((wt0 * sc1) * dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1)) : 0.0f;
                if (sl0 < p.top_k) { t0_0 += d0; t1_0 += d1; } else { t0_1 += d0; t1_1 += d1; }
                if (hs1) {
                    const float wt1 = topk_w[sl1];
                    device const float4* am1 = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)sl1 * 512ul);
                    const float4 yv0 = am1[x_off], yv1 = am1[x_off + 1u], yv2 = am1[x_off + 2u], yv3 = am1[x_off + 3u];
                    t0_1 = fma(wt1 * sc0, dot_f32x16_u4(yv0, yv1, yv2, yv3, wv0), t0_1);
                    if (has_r1) t1_1 = fma(wt1 * sc1, dot_f32x16_u4(yv0, yv1, yv2, yv3, wv1), t1_1);
                }
                u += 1u;
            }
        }
    } else {
        for (uint u = 0u; u < n_uniq; ++u) {
            const uint e = unique_meta[1u + u];
            ulong mask = unique_masks[u];
            const uint sl0 = (uint)ctz(mask); mask &= (mask - 1ul);
            const bool hs1 = (mask != 0ul);
            const uint sl1 = hs1 ? (uint)ctz(mask) : sl0;

            const ulong exp_w_base = (ulong)e * (ulong)p.d * (ulong)p.moe_ff;
            const ulong exp_s_base = (ulong)e * (ulong)p.d;
            const float sc0 = down_s[exp_s_base + r0];
            const float sc1 = has_r1 ? down_s[exp_s_base + r1] : 0.0f;
            device const uint4* dw0 = reinterpret_cast<device const uint4*>(down_w + exp_w_base + (ulong)r0 * (ulong)p.moe_ff);
            device const uint4* dw1 = reinterpret_cast<device const uint4*>(down_w + exp_w_base + (ulong)r1 * (ulong)p.moe_ff);
            device const float4* am0 = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)sl0 * (ulong)p.moe_ff);
            device const float4* am1 = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)sl1 * (ulong)p.moe_ff);

            float a0_0 = 0.0f, a1_0 = 0.0f;
            float a0_1 = 0.0f, a1_1 = 0.0f;
            for (uint g = 0u; g < p.ff_blocks; g += 2u) {
                const uint bg = g + blk_half;
                if (bg < p.ff_blocks) {
                    const uint w_idx = (bg << 4) + lane_in_blk;
                    const uint4 wv0 = dw0[w_idx];
                    const uint4 wv1 = has_r1 ? dw1[w_idx] : wv0;
                    const uint x_off = (bg << 6) + (lane_in_blk << 2);
                    {
                        const float4 xv0 = am0[x_off], xv1 = am0[x_off + 1u], xv2 = am0[x_off + 2u], xv3 = am0[x_off + 3u];
                        a0_0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0);
                        if (has_r1) a1_0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1);
                    }
                    if (hs1) {
                        const float4 xv0 = am1[x_off], xv1 = am1[x_off + 1u], xv2 = am1[x_off + 2u], xv3 = am1[x_off + 3u];
                        a0_1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0);
                        if (has_r1) a1_1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1);
                    }
                }
            }

            const float wt0 = topk_w[sl0];
            if (sl0 < p.top_k) {
                t0_0 = fma(wt0 * sc0, a0_0, t0_0);
                if (has_r1) t1_0 = fma(wt0 * sc1, a1_0, t1_0);
            } else {
                t0_1 = fma(wt0 * sc0, a0_0, t0_1);
                if (has_r1) t1_1 = fma(wt0 * sc1, a1_0, t1_1);
            }
            if (hs1) {
                const float wt1 = topk_w[sl1];
                t0_1 = fma(wt1 * sc0, a0_1, t0_1);
                if (has_r1) t1_1 = fma(wt1 * sc1, a1_1, t1_1);
            }
        }
    }

    const float v0_0 = simd_reduce_sum_xor(t0_0), v1_0 = has_r1 ? simd_reduce_sum_xor(t1_0) : 0.0f;
    const float v0_1 = simd_reduce_sum_xor(t0_1), v1_1 = has_r1 ? simd_reduce_sum_xor(t1_1) : 0.0f;

    if (simd_lane == 0u) {
        for (uint c = 0u; c < p.hc_count; ++c) {
            const float iv0 = hc_inject[c];
            const float iv1 = hc_inject[p.hc_count + c];
            hyper[(ulong)c * (ulong)p.d + (ulong)r0] += iv0 * v0_0;
            hyper[(ulong)hc_dim + (ulong)c * (ulong)p.d + (ulong)r0] += iv1 * v0_1;
            if (has_r1) {
                hyper[(ulong)c * (ulong)p.d + (ulong)r1] += iv0 * v1_0;
                hyper[(ulong)hc_dim + (ulong)c * (ulong)p.d + (ulong)r1] += iv1 * v1_1;
            }
        }
    }
}

// Specialized M = 2 Deduplicated 2-row/SG HINT8 Inline TG-SRAM FWHT-256 MoE down + shared down + HC inject!
// All 4 SGs rotate 4 blocks (2 slots x 2 blocks) simultaneously into 4 KiB TG SRAM ->
// kills Wave-4 `rotate_hint8_b256_f16` + Wave-4 global barrier + shared rotate while preserving 960-TG Wave-3 occupancy!
// Grid: (ceil(D / 8), 1, 1), TG: (128, 1, 1). Requires ff_blocks == 2, sh_ff_blocks == 2.
kernel void qwen4_moe_down_inject_dedup_m2_inline_h8(
    device const float* moe_act      [[buffer(0)]], // [2 * top_k, 512] unrotated FP32
    device const uint* unique_meta   [[buffer(1)]],
    device const ulong* unique_masks [[buffer(2)]],
    device const float* topk_w       [[buffer(3)]], // [2 * top_k]
    device const char* down_w        [[buffer(4)]], // [E, D, 512]
    device const float* down_s       [[buffer(5)]], // [E, D]
    device const float* sh_act       [[buffer(6)]], // [2, 512] unrotated FP32
    device const float* sh_gate      [[buffer(7)]], // [2]
    device const char* sh_down_w     [[buffer(8)]], // [D, 512]
    device const float* sh_down_s    [[buffer(9)]], // [D]
    device const float* hc_inject    [[buffer(10)]],// [2, hc_count]
    device float* hyper              [[buffer(11)]],// [2, hc_count, D] in-place
    constant MoeExpertParams& p      [[buffer(12)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tg_id * 8u + simd_id * 2u;
    const bool valid_r0 = (r0 < p.d);
    const uint r0_safe = valid_r0 ? r0 : 0u;
    const bool has_r1 = (r0 + 1u < p.d);
    const uint r1 = has_r1 ? (r0 + 1u) : r0_safe;

    const uint hc_dim = p.hc_count * p.d;
    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    const uint w_idx = (blk_half << 4) + lane_in_blk;
    const uint x_off = (blk_half << 6) + (lane_in_blk << 2);

    threadgroup float act_tile[2][512]; // 4 KiB TG SRAM (2 slots x 2 blocks = 4 blocks!)
    threadgroup const float4* a0_4 = reinterpret_cast<threadgroup const float4*>(act_tile[0]);
    threadgroup const float4* a1_4 = reinterpret_cast<threadgroup const float4*>(act_tile[1]);

    const uint sg_pair = simd_id >> 1;
    const uint sg_blk = simd_id & 1u;
    const uint rot_col = sg_blk * 256u + simd_lane * 8u;

    float t0_0 = 0.0f, t0_1 = 0.0f;
    float t1_0 = 0.0f, t1_1 = 0.0f;

    // 1. Shared expert (2 tokens x 2 blocks = 4 blocks rotated simultaneously by all 4 SGs!)
    {
        device const float* src = sh_act + (ulong)sg_pair * 512ul + (ulong)rot_col;
        const float4 fa = *reinterpret_cast<device const float4*>(src);
        const float4 fb = *reinterpret_cast<device const float4*>(src + 4u);
        float v[8] = {
            fa.x * hadamard_sign_f32(rot_col + 0u, p.seed),
            fa.y * hadamard_sign_f32(rot_col + 1u, p.seed),
            fa.z * hadamard_sign_f32(rot_col + 2u, p.seed),
            fa.w * hadamard_sign_f32(rot_col + 3u, p.seed),
            fb.x * hadamard_sign_f32(rot_col + 4u, p.seed),
            fb.y * hadamard_sign_f32(rot_col + 5u, p.seed),
            fb.z * hadamard_sign_f32(rot_col + 6u, p.seed),
            fb.w * hadamard_sign_f32(rot_col + 7u, p.seed),
        };
        fwht256_in_register(v, simd_lane);
        *reinterpret_cast<threadgroup float4*>(&act_tile[sg_pair][rot_col]) = float4(v[0], v[1], v[2], v[3]);
        *reinterpret_cast<threadgroup float4*>(&act_tile[sg_pair][rot_col + 4u]) = float4(v[4], v[5], v[6], v[7]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_r0) {
        const uint4 wv0 = reinterpret_cast<device const uint4*>(sh_down_w + (ulong)r0_safe * 512ul)[w_idx];
        const uint4 wv1 = has_r1 ? reinterpret_cast<device const uint4*>(sh_down_w + (ulong)r1 * 512ul)[w_idx] : wv0;
        const float sc0 = sh_down_s[r0_safe];
        const float sc1 = has_r1 ? sh_down_s[r1] : 0.0f;
        const float sg0 = sh_gate[0], sg1 = sh_gate[1];
        {
            const float4 xv0 = a0_4[x_off], xv1 = a0_4[x_off + 1u], xv2 = a0_4[x_off + 2u], xv3 = a0_4[x_off + 3u];
            t0_0 = (sg0 * sc0) * dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0);
            if (has_r1) t1_0 = (sg0 * sc1) * dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1);
        }
        {
            const float4 xv0 = a1_4[x_off], xv1 = a1_4[x_off + 1u], xv2 = a1_4[x_off + 2u], xv3 = a1_4[x_off + 3u];
            t0_1 = (sg1 * sc0) * dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0);
            if (has_r1) t1_1 = (sg1 * sc1) * dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Deduplicated routed experts
    const uint n_uniq = unique_meta[0];
    const uint n_single = unique_meta[139];
    const ulong exp_w_stride = (ulong)p.d * 512ul;
    const ulong exp_s_stride = (ulong)p.d;

    // 2a. Single-slot experts paired 2-at-a-time (all 4 SGs rotate both slots in parallel!)
    uint u = 0u;
    while (u + 1u < n_single) {
        const uint sl0 = unique_meta[74u + u];
        const uint sl1 = unique_meta[75u + u];
        {
            const uint sl = (sg_pair == 0u) ? sl0 : sl1;
            device const float* src = moe_act + (ulong)sl * 512ul + (ulong)rot_col;
            const float4 fa = *reinterpret_cast<device const float4*>(src);
            const float4 fb = *reinterpret_cast<device const float4*>(src + 4u);
            float v[8] = {
                fa.x * hadamard_sign_f32(rot_col + 0u, p.seed),
                fa.y * hadamard_sign_f32(rot_col + 1u, p.seed),
                fa.z * hadamard_sign_f32(rot_col + 2u, p.seed),
                fa.w * hadamard_sign_f32(rot_col + 3u, p.seed),
                fb.x * hadamard_sign_f32(rot_col + 4u, p.seed),
                fb.y * hadamard_sign_f32(rot_col + 5u, p.seed),
                fb.z * hadamard_sign_f32(rot_col + 6u, p.seed),
                fb.w * hadamard_sign_f32(rot_col + 7u, p.seed),
            };
            fwht256_in_register(v, simd_lane);
            *reinterpret_cast<threadgroup float4*>(&act_tile[sg_pair][rot_col]) = float4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<threadgroup float4*>(&act_tile[sg_pair][rot_col + 4u]) = float4(v[4], v[5], v[6], v[7]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_r0) {
            const uint e0 = unique_meta[1u + u];
            const uint e1 = unique_meta[2u + u];
            const ulong ew0 = (ulong)e0 * exp_w_stride;
            const ulong ew1 = (ulong)e1 * exp_w_stride;
            const ulong es0 = (ulong)e0 * exp_s_stride;
            const ulong es1 = (ulong)e1 * exp_s_stride;

            const uint4 w0_r0 = reinterpret_cast<device const uint4*>(down_w + ew0 + (ulong)r0_safe * 512ul)[w_idx];
            const uint4 w1_r0 = reinterpret_cast<device const uint4*>(down_w + ew1 + (ulong)r0_safe * 512ul)[w_idx];
            const float sc0_r0 = down_s[es0 + r0_safe];
            const float sc1_r0 = down_s[es1 + r0_safe];
            const uint4 w0_r1 = has_r1 ? reinterpret_cast<device const uint4*>(down_w + ew0 + (ulong)r1 * 512ul)[w_idx] : w0_r0;
            const uint4 w1_r1 = has_r1 ? reinterpret_cast<device const uint4*>(down_w + ew1 + (ulong)r1 * 512ul)[w_idx] : w1_r0;
            const float sc0_r1 = has_r1 ? down_s[es0 + r1] : 0.0f;
            const float sc1_r1 = has_r1 ? down_s[es1 + r1] : 0.0f;

            {
                const float wt0 = topk_w[sl0];
                const float4 xv0 = a0_4[x_off], xv1 = a0_4[x_off + 1u], xv2 = a0_4[x_off + 2u], xv3 = a0_4[x_off + 3u];
                const float d0 = (wt0 * sc0_r0) * dot_f32x16_u4(xv0, xv1, xv2, xv3, w0_r0);
                const float d1 = has_r1 ? ((wt0 * sc0_r1) * dot_f32x16_u4(xv0, xv1, xv2, xv3, w0_r1)) : 0.0f;
                if (sl0 < p.top_k) { t0_0 += d0; t1_0 += d1; } else { t0_1 += d0; t1_1 += d1; }
            }
            {
                const float wt1 = topk_w[sl1];
                const float4 xv0 = a1_4[x_off], xv1 = a1_4[x_off + 1u], xv2 = a1_4[x_off + 2u], xv3 = a1_4[x_off + 3u];
                const float d0 = (wt1 * sc1_r0) * dot_f32x16_u4(xv0, xv1, xv2, xv3, w1_r0);
                const float d1 = has_r1 ? ((wt1 * sc1_r1) * dot_f32x16_u4(xv0, xv1, xv2, xv3, w1_r1)) : 0.0f;
                if (sl1 < p.top_k) { t0_0 += d0; t1_0 += d1; } else { t0_1 += d0; t1_1 += d1; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        u += 2u;
    }
    if (u < n_single) {
        const uint sl0 = unique_meta[74u + u];
        if (sg_pair == 0u) {
            device const float* src = moe_act + (ulong)sl0 * 512ul + (ulong)rot_col;
            const float4 fa = *reinterpret_cast<device const float4*>(src);
            const float4 fb = *reinterpret_cast<device const float4*>(src + 4u);
            float v[8] = {
                fa.x * hadamard_sign_f32(rot_col + 0u, p.seed),
                fa.y * hadamard_sign_f32(rot_col + 1u, p.seed),
                fa.z * hadamard_sign_f32(rot_col + 2u, p.seed),
                fa.w * hadamard_sign_f32(rot_col + 3u, p.seed),
                fb.x * hadamard_sign_f32(rot_col + 4u, p.seed),
                fb.y * hadamard_sign_f32(rot_col + 5u, p.seed),
                fb.z * hadamard_sign_f32(rot_col + 6u, p.seed),
                fb.w * hadamard_sign_f32(rot_col + 7u, p.seed),
            };
            fwht256_in_register(v, simd_lane);
            *reinterpret_cast<threadgroup float4*>(&act_tile[0][rot_col]) = float4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<threadgroup float4*>(&act_tile[0][rot_col + 4u]) = float4(v[4], v[5], v[6], v[7]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_r0) {
            const uint e0 = unique_meta[1u + u];
            const ulong ew0 = (ulong)e0 * exp_w_stride;
            const ulong es0 = (ulong)e0 * exp_s_stride;
            const uint4 wv0 = reinterpret_cast<device const uint4*>(down_w + ew0 + (ulong)r0_safe * 512ul)[w_idx];
            const float sc0 = down_s[es0 + r0_safe];
            const uint4 wv1 = has_r1 ? reinterpret_cast<device const uint4*>(down_w + ew0 + (ulong)r1 * 512ul)[w_idx] : wv0;
            const float sc1 = has_r1 ? down_s[es0 + r1] : 0.0f;
            const float wt0 = topk_w[sl0];
            const float4 xv0 = a0_4[x_off], xv1 = a0_4[x_off + 1u], xv2 = a0_4[x_off + 2u], xv3 = a0_4[x_off + 3u];
            const float d0 = (wt0 * sc0) * dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0);
            const float d1 = has_r1 ? ((wt0 * sc1) * dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1)) : 0.0f;
            if (sl0 < p.top_k) { t0_0 += d0; t1_0 += d1; } else { t0_1 += d0; t1_1 += d1; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2b. Multi-slot experts (always 2 slots in M=2 -> all 4 SGs rotate both slots simultaneously!)
    for (u = n_single; u < n_uniq; ++u) {
        ulong msk = unique_masks[u];
        const uint sl0 = (uint)ctz(msk); msk &= (msk - 1ul);
        const uint sl1 = (uint)ctz(msk);
        {
            const uint sl = (sg_pair == 0u) ? sl0 : sl1;
            device const float* src = moe_act + (ulong)sl * 512ul + (ulong)rot_col;
            const float4 fa = *reinterpret_cast<device const float4*>(src);
            const float4 fb = *reinterpret_cast<device const float4*>(src + 4u);
            float v[8] = {
                fa.x * hadamard_sign_f32(rot_col + 0u, p.seed),
                fa.y * hadamard_sign_f32(rot_col + 1u, p.seed),
                fa.z * hadamard_sign_f32(rot_col + 2u, p.seed),
                fa.w * hadamard_sign_f32(rot_col + 3u, p.seed),
                fb.x * hadamard_sign_f32(rot_col + 4u, p.seed),
                fb.y * hadamard_sign_f32(rot_col + 5u, p.seed),
                fb.z * hadamard_sign_f32(rot_col + 6u, p.seed),
                fb.w * hadamard_sign_f32(rot_col + 7u, p.seed),
            };
            fwht256_in_register(v, simd_lane);
            *reinterpret_cast<threadgroup float4*>(&act_tile[sg_pair][rot_col]) = float4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<threadgroup float4*>(&act_tile[sg_pair][rot_col + 4u]) = float4(v[4], v[5], v[6], v[7]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_r0) {
            const uint e = unique_meta[1u + u];
            const ulong ew = (ulong)e * exp_w_stride;
            const ulong es = (ulong)e * exp_s_stride;
            const uint4 wv0 = reinterpret_cast<device const uint4*>(down_w + ew + (ulong)r0_safe * 512ul)[w_idx];
            const float sc0 = down_s[es + r0_safe];
            const uint4 wv1 = has_r1 ? reinterpret_cast<device const uint4*>(down_w + ew + (ulong)r1 * 512ul)[w_idx] : wv0;
            const float sc1 = has_r1 ? down_s[es + r1] : 0.0f;
            {
                const float wt0 = topk_w[sl0];
                const float4 xv0 = a0_4[x_off], xv1 = a0_4[x_off + 1u], xv2 = a0_4[x_off + 2u], xv3 = a0_4[x_off + 3u];
                t0_0 = fma(wt0 * sc0, dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0), t0_0);
                if (has_r1) t1_0 = fma(wt0 * sc1, dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1), t1_0);
            }
            {
                const float wt1 = topk_w[sl1];
                const float4 xv0 = a1_4[x_off], xv1 = a1_4[x_off + 1u], xv2 = a1_4[x_off + 2u], xv3 = a1_4[x_off + 3u];
                t0_1 = fma(wt1 * sc0, dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0), t0_1);
                if (has_r1) t1_1 = fma(wt1 * sc1, dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1), t1_1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!valid_r0) return;
    const float v0_0 = simd_reduce_sum_xor(t0_0), v1_0 = has_r1 ? simd_reduce_sum_xor(t1_0) : 0.0f;
    const float v0_1 = simd_reduce_sum_xor(t0_1), v1_1 = has_r1 ? simd_reduce_sum_xor(t1_1) : 0.0f;
    if (simd_lane == 0u) {
        for (uint c = 0u; c < p.hc_count; ++c) {
            const float iv0 = hc_inject[c];
            const float iv1 = hc_inject[p.hc_count + c];
            hyper[(ulong)c * (ulong)p.d + (ulong)r0] += iv0 * v0_0;
            hyper[(ulong)hc_dim + (ulong)c * (ulong)p.d + (ulong)r0] += iv1 * v0_1;
            if (has_r1) {
                hyper[(ulong)c * (ulong)p.d + (ulong)r1] += iv0 * v1_0;
                hyper[(ulong)hc_dim + (ulong)c * (ulong)p.d + (ulong)r1] += iv1 * v1_1;
            }
        }
    }
}

// ============================================================================
// 5a-f16. FP16-Activation (`half4`) MoE Down + Shared Down + HC Inject Kernels (M = 2..8)
// Halves `moe_act_rot` L1/L2 footprint (32 KiB at M=4, 64 KiB at M=8) & activation loads
// (2x uint4 vs 4x float4), using zero-cost f16->f32 unpack + native int8->f32 FMA!
// ============================================================================

// Specialized 2-row/SG M = 3..4 FP16-activation MoE down + shared down + HC inject!
// Halves `moe_act_rot`, `unique_meta`, `unique_masks`, `topk_w` L1 reads across 2 output rows/SG
// with only 8 FP32 accumulators (t0_0..t0_3, t1_0..t1_3) and ZERO TG SRAM / ZERO barriers!
// Grid: (ceil(D / 8), 1, 1), TG: (128, 1, 1).
kernel void qwen4_moe_down_inject_dedup_m3to4_h8_f16(
    device const half* moe_act_rot   [[buffer(0)]], // [M * top_k, moe_ff] pre-rotated f16
    device const uint* unique_meta   [[buffer(1)]],
    device const ulong* unique_masks [[buffer(2)]],
    device const float* topk_w       [[buffer(3)]],
    device const char* down_w        [[buffer(4)]],
    device const float* down_s       [[buffer(5)]],
    device const half* sh_act_rot    [[buffer(6)]], // [M, shared_ff] pre-rotated f16
    device const float* sh_gate      [[buffer(7)]],
    device const char* sh_down_w     [[buffer(8)]],
    device const float* sh_down_s    [[buffer(9)]],
    device const float* hc_inject    [[buffer(10)]],
    device float* hyper              [[buffer(11)]],
    constant MoeExpertParams& p      [[buffer(12)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tg_id * 8u + simd_id * 2u;
    if (r0 >= p.d) return;
    const bool has_r1 = (r0 + 1u < p.d);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    const uint M = p.m;
    const uint hc_dim = p.hc_count * p.d;
    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;

    float t0_0 = 0.0f, t0_1 = 0.0f, t0_2 = 0.0f, t0_3 = 0.0f;
    float t1_0 = 0.0f, t1_1 = 0.0f, t1_2 = 0.0f, t1_3 = 0.0f;

    // 1. Shared expert down (read ONCE across all M <= 4 tokens & 2 output rows!)
    {
        device const uint4* dw0 = reinterpret_cast<device const uint4*>(sh_down_w + (ulong)r0 * (ulong)p.shared_ff);
        device const uint4* dw1 = reinterpret_cast<device const uint4*>(sh_down_w + (ulong)r1 * (ulong)p.shared_ff);
        const float sc0 = sh_down_s[r0];
        const float sc1 = has_r1 ? sh_down_s[r1] : 0.0f;
        float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
        float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
        for (uint g = 0u; g < p.sh_ff_blocks; g += 2u) {
            const uint bg = g + blk_half;
            if (bg < p.sh_ff_blocks) {
                const uint w_idx = (bg << 4) + lane_in_blk;
                const uint a_off = w_idx << 1;
                const uint4 wv0 = dw0[w_idx];
                const uint4 wv1 = has_r1 ? dw1[w_idx] : wv0;
#define SHD_M34_F16(COND, MI, A0, A1) \
                if (COND) { \
                    device const uint4* am = reinterpret_cast<device const uint4*>(sh_act_rot + (ulong)(MI) * (ulong)p.shared_ff); \
                    const uint4 x0 = am[a_off], x1 = am[a_off + 1u]; \
                    A0 += dot_f16x16_u4(x0, x1, wv0); \
                    if (has_r1) A1 += dot_f16x16_u4(x0, x1, wv1); \
                }
                SHD_M34_F16(true,   0u, s0_0, s1_0);
                SHD_M34_F16(M > 1u, 1u, s0_1, s1_1);
                SHD_M34_F16(M > 2u, 2u, s0_2, s1_2);
                SHD_M34_F16(M > 3u, 3u, s0_3, s1_3);
#undef SHD_M34_F16
            }
        }
        const float sg0 = sh_gate[0]; t0_0 = (sg0 * sc0) * s0_0; t1_0 = (sg0 * sc1) * s1_0;
        if (M > 1u) { const float sg1 = sh_gate[1]; t0_1 = (sg1 * sc0) * s0_1; t1_1 = (sg1 * sc1) * s1_1; }
        if (M > 2u) { const float sg2 = sh_gate[2]; t0_2 = (sg2 * sc0) * s0_2; t1_2 = (sg2 * sc1) * s1_2; }
        if (M > 3u) { const float sg3 = sh_gate[3]; t0_3 = (sg3 * sc0) * s0_3; t1_3 = (sg3 * sc1) * s1_3; }
    }

    // 2. Deduplicated routed experts (2-expert paired weight MLP + 2 rows/SG!)
    const uint n_uniq = unique_meta[0];
    const uint n_single = unique_meta[139];

#define ACC_PRED_M34(MI, V0, V1) \
    { \
        const float _v0 = (V0); \
        t0_0 += ((MI) == 0u) ? _v0 : 0.0f; \
        t0_1 += ((MI) == 1u) ? _v0 : 0.0f; \
        t0_2 += ((MI) == 2u) ? _v0 : 0.0f; \
        t0_3 += ((MI) == 3u) ? _v0 : 0.0f; \
        if (has_r1) { \
            const float _v1 = (V1); \
            t1_0 += ((MI) == 0u) ? _v1 : 0.0f; \
            t1_1 += ((MI) == 1u) ? _v1 : 0.0f; \
            t1_2 += ((MI) == 2u) ? _v1 : 0.0f; \
            t1_3 += ((MI) == 3u) ? _v1 : 0.0f; \
        } \
    }

    if (p.ff_blocks == 2u) {
        const uint w_idx = simd_lane;
        const uint a_off = simd_lane << 1;
        const ulong exp_w_stride = (ulong)p.d * 512ul;
        const ulong exp_s_stride = (ulong)p.d;

        // 2a. Single-slot experts paired 2-at-a-time (4 uint4 DRAM loads in flight!)
        uint u = 0u;
        while (u + 1u < n_single) {
            const uint e0 = unique_meta[1u + u];
            const uint e1 = unique_meta[2u + u];
            const uint sl0 = unique_meta[74u + u];
            const uint sl1 = unique_meta[75u + u];
            const ulong ew0 = (ulong)e0 * exp_w_stride;
            const ulong ew1 = (ulong)e1 * exp_w_stride;
            const ulong es0 = (ulong)e0 * exp_s_stride;
            const ulong es1 = (ulong)e1 * exp_s_stride;

            const uint4 w0_r0 = reinterpret_cast<device const uint4*>(down_w + ew0 + (ulong)r0 * 512ul)[w_idx];
            const uint4 w1_r0 = reinterpret_cast<device const uint4*>(down_w + ew1 + (ulong)r0 * 512ul)[w_idx];
            const float sc0_r0 = down_s[es0 + r0];
            const float sc1_r0 = down_s[es1 + r0];
            const uint4 w0_r1 = has_r1 ? reinterpret_cast<device const uint4*>(down_w + ew0 + (ulong)r1 * 512ul)[w_idx] : w0_r0;
            const uint4 w1_r1 = has_r1 ? reinterpret_cast<device const uint4*>(down_w + ew1 + (ulong)r1 * 512ul)[w_idx] : w1_r0;
            const float sc0_r1 = has_r1 ? down_s[es0 + r1] : 0.0f;
            const float sc1_r1 = has_r1 ? down_s[es1 + r1] : 0.0f;

            {
                const uint mi = fast_div_topk(sl0, p.top_k);
                const float wt = topk_w[sl0];
                device const uint4* am = reinterpret_cast<device const uint4*>(moe_act_rot + (ulong)sl0 * 512ul);
                const uint4 x0 = am[a_off], x1 = am[a_off + 1u];
                ACC_PRED_M34(mi, (wt * sc0_r0) * dot_f16x16_u4(x0, x1, w0_r0), (wt * sc0_r1) * dot_f16x16_u4(x0, x1, w0_r1));
            }
            {
                const uint mi = fast_div_topk(sl1, p.top_k);
                const float wt = topk_w[sl1];
                device const uint4* am = reinterpret_cast<device const uint4*>(moe_act_rot + (ulong)sl1 * 512ul);
                const uint4 x0 = am[a_off], x1 = am[a_off + 1u];
                ACC_PRED_M34(mi, (wt * sc1_r0) * dot_f16x16_u4(x0, x1, w1_r0), (wt * sc1_r1) * dot_f16x16_u4(x0, x1, w1_r1));
            }
            u += 2u;
        }
        if (u < n_single) {
            const uint e = unique_meta[1u + u];
            const uint sl = unique_meta[74u + u];
            const ulong ew = (ulong)e * exp_w_stride;
            const ulong es = (ulong)e * exp_s_stride;
            const uint4 wv0 = reinterpret_cast<device const uint4*>(down_w + ew + (ulong)r0 * 512ul)[w_idx];
            const float sc0 = down_s[es + r0];
            const uint4 wv1 = has_r1 ? reinterpret_cast<device const uint4*>(down_w + ew + (ulong)r1 * 512ul)[w_idx] : wv0;
            const float sc1 = has_r1 ? down_s[es + r1] : 0.0f;
            const uint mi = fast_div_topk(sl, p.top_k);
            const float wt = topk_w[sl];
            device const uint4* am = reinterpret_cast<device const uint4*>(moe_act_rot + (ulong)sl * 512ul);
            const uint4 x0 = am[a_off], x1 = am[a_off + 1u];
            ACC_PRED_M34(mi, (wt * sc0) * dot_f16x16_u4(x0, x1, wv0), (wt * sc1) * dot_f16x16_u4(x0, x1, wv1));
        }

        // 2b. Multi-slot experts paired 2-at-a-time
        u = n_single;
        while (u + 1u < n_uniq) {
            const uint e0 = unique_meta[1u + u];
            const uint e1 = unique_meta[2u + u];
            const ulong ew0 = (ulong)e0 * exp_w_stride;
            const ulong ew1 = (ulong)e1 * exp_w_stride;
            const ulong es0 = (ulong)e0 * exp_s_stride;
            const ulong es1 = (ulong)e1 * exp_s_stride;

            const uint4 w0_r0 = reinterpret_cast<device const uint4*>(down_w + ew0 + (ulong)r0 * 512ul)[w_idx];
            const uint4 w1_r0 = reinterpret_cast<device const uint4*>(down_w + ew1 + (ulong)r0 * 512ul)[w_idx];
            const float sc0_r0 = down_s[es0 + r0];
            const float sc1_r0 = down_s[es1 + r0];
            const uint4 w0_r1 = has_r1 ? reinterpret_cast<device const uint4*>(down_w + ew0 + (ulong)r1 * 512ul)[w_idx] : w0_r0;
            const uint4 w1_r1 = has_r1 ? reinterpret_cast<device const uint4*>(down_w + ew1 + (ulong)r1 * 512ul)[w_idx] : w1_r0;
            const float sc0_r1 = has_r1 ? down_s[es0 + r1] : 0.0f;
            const float sc1_r1 = has_r1 ? down_s[es1 + r1] : 0.0f;

            {
                ulong msk = unique_masks[u];
                while (msk != 0ul) {
                    const uint sl = (uint)ctz(msk); msk &= (msk - 1ul);
                    const uint mi = fast_div_topk(sl, p.top_k);
                    const float wt = topk_w[sl];
                    device const uint4* am = reinterpret_cast<device const uint4*>(moe_act_rot + (ulong)sl * 512ul);
                    const uint4 x0 = am[a_off], x1 = am[a_off + 1u];
                    ACC_PRED_M34(mi, (wt * sc0_r0) * dot_f16x16_u4(x0, x1, w0_r0), (wt * sc0_r1) * dot_f16x16_u4(x0, x1, w0_r1));
                }
            }
            {
                ulong msk = unique_masks[u + 1u];
                while (msk != 0ul) {
                    const uint sl = (uint)ctz(msk); msk &= (msk - 1ul);
                    const uint mi = fast_div_topk(sl, p.top_k);
                    const float wt = topk_w[sl];
                    device const uint4* am = reinterpret_cast<device const uint4*>(moe_act_rot + (ulong)sl * 512ul);
                    const uint4 x0 = am[a_off], x1 = am[a_off + 1u];
                    ACC_PRED_M34(mi, (wt * sc1_r0) * dot_f16x16_u4(x0, x1, w1_r0), (wt * sc1_r1) * dot_f16x16_u4(x0, x1, w1_r1));
                }
            }
            u += 2u;
        }
        if (u < n_uniq) {
            const uint e = unique_meta[1u + u];
            const ulong ew = (ulong)e * exp_w_stride;
            const ulong es = (ulong)e * exp_s_stride;
            const uint4 wv0 = reinterpret_cast<device const uint4*>(down_w + ew + (ulong)r0 * 512ul)[w_idx];
            const float sc0 = down_s[es + r0];
            const uint4 wv1 = has_r1 ? reinterpret_cast<device const uint4*>(down_w + ew + (ulong)r1 * 512ul)[w_idx] : wv0;
            const float sc1 = has_r1 ? down_s[es + r1] : 0.0f;
            ulong msk = unique_masks[u];
            while (msk != 0ul) {
                const uint sl = (uint)ctz(msk); msk &= (msk - 1ul);
                const uint mi = fast_div_topk(sl, p.top_k);
                const float wt = topk_w[sl];
                device const uint4* am = reinterpret_cast<device const uint4*>(moe_act_rot + (ulong)sl * 512ul);
                const uint4 x0 = am[a_off], x1 = am[a_off + 1u];
                ACC_PRED_M34(mi, (wt * sc0) * dot_f16x16_u4(x0, x1, wv0), (wt * sc1) * dot_f16x16_u4(x0, x1, wv1));
            }
        }
    } else {
        for (uint u = 0u; u < n_uniq; ++u) {
            const uint e = unique_meta[1u + u];
            const ulong exp_w_base = (ulong)e * (ulong)p.d * (ulong)p.moe_ff;
            const ulong exp_s_base = (ulong)e * (ulong)p.d;
            const float sc0 = down_s[exp_s_base + r0];
            const float sc1 = has_r1 ? down_s[exp_s_base + r1] : 0.0f;
            device const uint4* dw0 = reinterpret_cast<device const uint4*>(down_w + exp_w_base + (ulong)r0 * (ulong)p.moe_ff);
            device const uint4* dw1 = reinterpret_cast<device const uint4*>(down_w + exp_w_base + (ulong)r1 * (ulong)p.moe_ff);
            for (uint g = 0u; g < p.ff_blocks; g += 2u) {
                const uint bg = g + blk_half;
                if (bg < p.ff_blocks) {
                    const uint w_idx = (bg << 4) + lane_in_blk;
                    const uint a_off = w_idx << 1;
                    const uint4 wv0 = dw0[w_idx];
                    const uint4 wv1 = has_r1 ? dw1[w_idx] : wv0;
                    ulong msk = unique_masks[u];
                    while (msk != 0ul) {
                        const uint sl = (uint)ctz(msk); msk &= (msk - 1ul);
                        const uint mi = fast_div_topk(sl, p.top_k);
                        const float wt = topk_w[sl];
                        device const uint4* am = reinterpret_cast<device const uint4*>(moe_act_rot + (ulong)sl * (ulong)p.moe_ff);
                        const uint4 x0 = am[a_off], x1 = am[a_off + 1u];
                        ACC_PRED_M34(mi, (wt * sc0) * dot_f16x16_u4(x0, x1, wv0), (wt * sc1) * dot_f16x16_u4(x0, x1, wv1));
                    }
                }
            }
        }
    }
#undef ACC_PRED_M34

    const float v0_0 = simd_reduce_sum_xor(t0_0), v1_0 = has_r1 ? simd_reduce_sum_xor(t1_0) : 0.0f;
    const float v0_1 = (M > 1u) ? simd_reduce_sum_xor(t0_1) : 0.0f, v1_1 = (has_r1 && M > 1u) ? simd_reduce_sum_xor(t1_1) : 0.0f;
    const float v0_2 = (M > 2u) ? simd_reduce_sum_xor(t0_2) : 0.0f, v1_2 = (has_r1 && M > 2u) ? simd_reduce_sum_xor(t1_2) : 0.0f;
    const float v0_3 = (M > 3u) ? simd_reduce_sum_xor(t0_3) : 0.0f, v1_3 = (has_r1 && M > 3u) ? simd_reduce_sum_xor(t1_3) : 0.0f;

    if (simd_lane == 0u) {
        for (uint c = 0u; c < p.hc_count; ++c) {
            const float iv0 = hc_inject[c];
            hyper[(ulong)c * (ulong)p.d + (ulong)r0] += iv0 * v0_0;
            if (has_r1) hyper[(ulong)c * (ulong)p.d + (ulong)r1] += iv0 * v1_0;
            if (M > 1u) {
                const float iv1 = hc_inject[1u * p.hc_count + c];
                hyper[(ulong)(1u * hc_dim) + (ulong)c * (ulong)p.d + (ulong)r0] += iv1 * v0_1;
                if (has_r1) hyper[(ulong)(1u * hc_dim) + (ulong)c * (ulong)p.d + (ulong)r1] += iv1 * v1_1;
            }
            if (M > 2u) {
                const float iv2 = hc_inject[2u * p.hc_count + c];
                hyper[(ulong)(2u * hc_dim) + (ulong)c * (ulong)p.d + (ulong)r0] += iv2 * v0_2;
                if (has_r1) hyper[(ulong)(2u * hc_dim) + (ulong)c * (ulong)p.d + (ulong)r1] += iv2 * v1_2;
            }
            if (M > 3u) {
                const float iv3 = hc_inject[3u * p.hc_count + c];
                hyper[(ulong)(3u * hc_dim) + (ulong)c * (ulong)p.d + (ulong)r0] += iv3 * v0_3;
                if (has_r1) hyper[(ulong)(3u * hc_dim) + (ulong)c * (ulong)p.d + (ulong)r1] += iv3 * v1_3;
            }
        }
    }
}

kernel void qwen4_moe_down_inject_dedup_h8_f16(
    device const half* moe_act_rot   [[buffer(0)]], // [M * top_k, moe_ff] pre-rotated f16
    device const uint* unique_meta   [[buffer(1)]],
    device const ulong* unique_masks [[buffer(2)]],
    device const float* topk_w       [[buffer(3)]],
    device const char* down_w        [[buffer(4)]],
    device const float* down_s       [[buffer(5)]],
    device const half* sh_act_rot    [[buffer(6)]], // [M, shared_ff] pre-rotated f16
    device const float* sh_gate      [[buffer(7)]],
    device const char* sh_down_w     [[buffer(8)]],
    device const float* sh_down_s    [[buffer(9)]],
    device const float* hc_inject    [[buffer(10)]],
    device float* hyper              [[buffer(11)]],
    constant MoeExpertParams& p      [[buffer(12)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg_id * 4u + simd_id;
    if (row >= p.d) return;

    const uint M = p.m;
    const uint hc_dim = p.hc_count * p.d;
    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;

    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    float t4 = 0.0f, t5 = 0.0f, t6 = 0.0f, t7 = 0.0f;

    {
        device const uint4* dw = reinterpret_cast<device const uint4*>(sh_down_w + (ulong)row * (ulong)p.shared_ff);
        const float sc = sh_down_s[row];
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        for (uint g = 0u; g < p.sh_ff_blocks; g += 2u) {
            const uint bg = g + blk_half;
            if (bg < p.sh_ff_blocks) {
                const uint w_idx = (bg << 4) + lane_in_blk;
                const uint a_off = w_idx << 1;
                const uint4 wv = dw[w_idx];
#define SHD_F16_M8(COND, MI, ACC) \
                if (COND) { \
                    device const uint4* am = reinterpret_cast<device const uint4*>(sh_act_rot + (ulong)(MI) * (ulong)p.shared_ff); \
                    ACC += dot_f16x16_u4(am[a_off], am[a_off + 1u], wv); \
                }
                SHD_F16_M8(true,   0u, s0); SHD_F16_M8(M > 1u, 1u, s1); SHD_F16_M8(M > 2u, 2u, s2); SHD_F16_M8(M > 3u, 3u, s3);
                SHD_F16_M8(M > 4u, 4u, s4); SHD_F16_M8(M > 5u, 5u, s5); SHD_F16_M8(M > 6u, 6u, s6); SHD_F16_M8(M > 7u, 7u, s7);
#undef SHD_F16_M8
            }
        }
        t0 = (sh_gate[0] * sc) * s0;
        if (M > 1u) t1 = (sh_gate[1] * sc) * s1;
        if (M > 2u) t2 = (sh_gate[2] * sc) * s2;
        if (M > 3u) t3 = (sh_gate[3] * sc) * s3;
        if (M > 4u) t4 = (sh_gate[4] * sc) * s4;
        if (M > 5u) t5 = (sh_gate[5] * sc) * s5;
        if (M > 6u) t6 = (sh_gate[6] * sc) * s6;
        if (M > 7u) t7 = (sh_gate[7] * sc) * s7;
    }

    const uint n_uniq = unique_meta[0];
    const uint n_single = unique_meta[139];

#define ACC_PRED_F16(MI, VAL) \
    { \
        const float _v = (VAL); \
        t0 += ((MI) == 0u) ? _v : 0.0f; \
        t1 += ((MI) == 1u) ? _v : 0.0f; \
        t2 += ((MI) == 2u) ? _v : 0.0f; \
        t3 += ((MI) == 3u) ? _v : 0.0f; \
        t4 += ((MI) == 4u) ? _v : 0.0f; \
        t5 += ((MI) == 5u) ? _v : 0.0f; \
        t6 += ((MI) == 6u) ? _v : 0.0f; \
        t7 += ((MI) == 7u) ? _v : 0.0f; \
    }

    if (p.ff_blocks == 2u) {
        const uint w_idx = simd_lane;
        const uint a_off = simd_lane << 1;
        const ulong exp_w_stride = (ulong)p.d * 512ul;
        const ulong exp_s_stride = (ulong)p.d;

        uint u = 0u;
        while (u + 3u < n_single) {
            const uint e0 = unique_meta[1u + u + 0u];
            const uint e1 = unique_meta[1u + u + 1u];
            const uint e2 = unique_meta[1u + u + 2u];
            const uint e3 = unique_meta[1u + u + 3u];
            const uint sl0 = unique_meta[74u + u + 0u];
            const uint sl1 = unique_meta[74u + u + 1u];
            const uint sl2 = unique_meta[74u + u + 2u];
            const uint sl3 = unique_meta[74u + u + 3u];

            const uint4 w0 = reinterpret_cast<device const uint4*>(down_w + (ulong)e0 * exp_w_stride + (ulong)row * 512ul)[w_idx];
            const uint4 w1 = reinterpret_cast<device const uint4*>(down_w + (ulong)e1 * exp_w_stride + (ulong)row * 512ul)[w_idx];
            const uint4 w2 = reinterpret_cast<device const uint4*>(down_w + (ulong)e2 * exp_w_stride + (ulong)row * 512ul)[w_idx];
            const uint4 w3 = reinterpret_cast<device const uint4*>(down_w + (ulong)e3 * exp_w_stride + (ulong)row * 512ul)[w_idx];
            const float sc0 = down_s[(ulong)e0 * exp_s_stride + row];
            const float sc1 = down_s[(ulong)e1 * exp_s_stride + row];
            const float sc2 = down_s[(ulong)e2 * exp_s_stride + row];
            const float sc3 = down_s[(ulong)e3 * exp_s_stride + row];

            {
                const uint mi = fast_div_topk(sl0, p.top_k);
                device const uint4* am = reinterpret_cast<device const uint4*>(moe_act_rot + (ulong)sl0 * 512ul);
                ACC_PRED_F16(mi, (topk_w[sl0] * sc0) * dot_f16x16_u4(am[a_off], am[a_off + 1u], w0));
            }
            {
                const uint mi = fast_div_topk(sl1, p.top_k);
                device const uint4* am = reinterpret_cast<device const uint4*>(moe_act_rot + (ulong)sl1 * 512ul);
                ACC_PRED_F16(mi, (topk_w[sl1] * sc1) * dot_f16x16_u4(am[a_off], am[a_off + 1u], w1));
            }
            {
                const uint mi = fast_div_topk(sl2, p.top_k);
                device const uint4* am = reinterpret_cast<device const uint4*>(moe_act_rot + (ulong)sl2 * 512ul);
                ACC_PRED_F16(mi, (topk_w[sl2] * sc2) * dot_f16x16_u4(am[a_off], am[a_off + 1u], w2));
            }
            {
                const uint mi = fast_div_topk(sl3, p.top_k);
                device const uint4* am = reinterpret_cast<device const uint4*>(moe_act_rot + (ulong)sl3 * 512ul);
                ACC_PRED_F16(mi, (topk_w[sl3] * sc3) * dot_f16x16_u4(am[a_off], am[a_off + 1u], w3));
            }
            u += 4u;
        }
        while (u < n_single) {
            const uint e = unique_meta[1u + u];
            const uint sl = unique_meta[74u + u];
            const uint4 wv = reinterpret_cast<device const uint4*>(down_w + (ulong)e * exp_w_stride + (ulong)row * 512ul)[w_idx];
            const float sc = down_s[(ulong)e * exp_s_stride + row];
            const uint mi = fast_div_topk(sl, p.top_k);
            device const uint4* am = reinterpret_cast<device const uint4*>(moe_act_rot + (ulong)sl * 512ul);
            ACC_PRED_F16(mi, (topk_w[sl] * sc) * dot_f16x16_u4(am[a_off], am[a_off + 1u], wv));
            u += 1u;
        }

        u = n_single;
        while (u + 3u < n_uniq) {
            const uint e0 = unique_meta[1u + u + 0u];
            const uint e1 = unique_meta[1u + u + 1u];
            const uint e2 = unique_meta[1u + u + 2u];
            const uint e3 = unique_meta[1u + u + 3u];
            const uint4 w0 = reinterpret_cast<device const uint4*>(down_w + (ulong)e0 * exp_w_stride + (ulong)row * 512ul)[w_idx];
            const uint4 w1 = reinterpret_cast<device const uint4*>(down_w + (ulong)e1 * exp_w_stride + (ulong)row * 512ul)[w_idx];
            const uint4 w2 = reinterpret_cast<device const uint4*>(down_w + (ulong)e2 * exp_w_stride + (ulong)row * 512ul)[w_idx];
            const uint4 w3 = reinterpret_cast<device const uint4*>(down_w + (ulong)e3 * exp_w_stride + (ulong)row * 512ul)[w_idx];
            const float sc0 = down_s[(ulong)e0 * exp_s_stride + row];
            const float sc1 = down_s[(ulong)e1 * exp_s_stride + row];
            const float sc2 = down_s[(ulong)e2 * exp_s_stride + row];
            const float sc3 = down_s[(ulong)e3 * exp_s_stride + row];

#define ACC_MULTI_F16(U_IDX, WV, SC) \
            { \
                ulong _m = unique_masks[U_IDX]; \
                while (_m != 0ul) { \
                    const uint sl = (uint)ctz(_m); _m &= (_m - 1ul); \
                    const uint mi = fast_div_topk(sl, p.top_k); \
                    device const uint4* am = reinterpret_cast<device const uint4*>(moe_act_rot + (ulong)sl * 512ul); \
                    ACC_PRED_F16(mi, (topk_w[sl] * (SC)) * dot_f16x16_u4(am[a_off], am[a_off + 1u], WV)); \
                } \
            }
            ACC_MULTI_F16(u + 0u, w0, sc0);
            ACC_MULTI_F16(u + 1u, w1, sc1);
            ACC_MULTI_F16(u + 2u, w2, sc2);
            ACC_MULTI_F16(u + 3u, w3, sc3);
#undef ACC_MULTI_F16
            u += 4u;
        }
        while (u < n_uniq) {
            const uint e = unique_meta[1u + u];
            const uint4 wv = reinterpret_cast<device const uint4*>(down_w + (ulong)e * exp_w_stride + (ulong)row * 512ul)[w_idx];
            const float sc = down_s[(ulong)e * exp_s_stride + row];
            ulong msk = unique_masks[u];
            while (msk != 0ul) {
                const uint sl = (uint)ctz(msk); msk &= (msk - 1ul);
                const uint mi = fast_div_topk(sl, p.top_k);
                device const uint4* am = reinterpret_cast<device const uint4*>(moe_act_rot + (ulong)sl * 512ul);
                ACC_PRED_F16(mi, (topk_w[sl] * sc) * dot_f16x16_u4(am[a_off], am[a_off + 1u], wv));
            }
            u += 1u;
        }
    } else {
        for (uint u = 0u; u < n_uniq; ++u) {
            const uint e = unique_meta[1u + u];
            const ulong exp_w_base = (ulong)e * (ulong)p.d * (ulong)p.moe_ff;
            const float sc = down_s[(ulong)e * (ulong)p.d + (ulong)row];
            device const uint4* dw = reinterpret_cast<device const uint4*>(down_w + exp_w_base + (ulong)row * (ulong)p.moe_ff);
            for (uint g = 0u; g < p.ff_blocks; g += 2u) {
                const uint bg = g + blk_half;
                if (bg < p.ff_blocks) {
                    const uint w_idx = (bg << 4) + lane_in_blk;
                    const uint a_off = w_idx << 1;
                    const uint4 wv = dw[w_idx];
                    ulong msk = unique_masks[u];
                    while (msk != 0ul) {
                        const uint sl = (uint)ctz(msk); msk &= (msk - 1ul);
                        const uint mi = fast_div_topk(sl, p.top_k);
                        device const uint4* am = reinterpret_cast<device const uint4*>(moe_act_rot + (ulong)sl * (ulong)p.moe_ff);
                        ACC_PRED_F16(mi, (topk_w[sl] * sc) * dot_f16x16_u4(am[a_off], am[a_off + 1u], wv));
                    }
                }
            }
        }
    }
#undef ACC_PRED_F16

    const float v0 = simd_reduce_sum_xor(t0);
    const float v1 = (M > 1u) ? simd_reduce_sum_xor(t1) : 0.0f;
    const float v2 = (M > 2u) ? simd_reduce_sum_xor(t2) : 0.0f;
    const float v3 = (M > 3u) ? simd_reduce_sum_xor(t3) : 0.0f;
    const float v4 = (M > 4u) ? simd_reduce_sum_xor(t4) : 0.0f;
    const float v5 = (M > 5u) ? simd_reduce_sum_xor(t5) : 0.0f;
    const float v6 = (M > 6u) ? simd_reduce_sum_xor(t6) : 0.0f;
    const float v7 = (M > 7u) ? simd_reduce_sum_xor(t7) : 0.0f;

    if (simd_lane == 0u) {
        for (uint c = 0u; c < p.hc_count; ++c) {
            hyper[(ulong)c * (ulong)p.d + (ulong)row] += hc_inject[c] * v0;
            if (M > 1u) hyper[(ulong)(1u * hc_dim) + (ulong)c * (ulong)p.d + (ulong)row] += hc_inject[1u * p.hc_count + c] * v1;
            if (M > 2u) hyper[(ulong)(2u * hc_dim) + (ulong)c * (ulong)p.d + (ulong)row] += hc_inject[2u * p.hc_count + c] * v2;
            if (M > 3u) hyper[(ulong)(3u * hc_dim) + (ulong)c * (ulong)p.d + (ulong)row] += hc_inject[3u * p.hc_count + c] * v3;
            if (M > 4u) hyper[(ulong)(4u * hc_dim) + (ulong)c * (ulong)p.d + (ulong)row] += hc_inject[4u * p.hc_count + c] * v4;
            if (M > 5u) hyper[(ulong)(5u * hc_dim) + (ulong)c * (ulong)p.d + (ulong)row] += hc_inject[5u * p.hc_count + c] * v5;
            if (M > 6u) hyper[(ulong)(6u * hc_dim) + (ulong)c * (ulong)p.d + (ulong)row] += hc_inject[6u * p.hc_count + c] * v6;
            if (M > 7u) hyper[(ulong)(7u * hc_dim) + (ulong)c * (ulong)p.d + (ulong)row] += hc_inject[7u * p.hc_count + c] * v7;
        }
    }
}

kernel void qwen4_moe_down_inject_dedup_m2_h8_f16(
    device const half* moe_act_rot   [[buffer(0)]], // [2 * top_k, moe_ff] pre-rotated f16
    device const uint* unique_meta   [[buffer(1)]],
    device const ulong* unique_masks [[buffer(2)]],
    device const float* topk_w       [[buffer(3)]],
    device const char* down_w        [[buffer(4)]],
    device const float* down_s       [[buffer(5)]],
    device const half* sh_act_rot    [[buffer(6)]], // [2, shared_ff] pre-rotated f16
    device const float* sh_gate      [[buffer(7)]],
    device const char* sh_down_w     [[buffer(8)]],
    device const float* sh_down_s    [[buffer(9)]],
    device const float* hc_inject    [[buffer(10)]],
    device float* hyper              [[buffer(11)]],
    constant MoeExpertParams& p      [[buffer(12)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tg_id * 8u + simd_id * 2u;
    if (r0 >= p.d) return;
    const bool has_r1 = (r0 + 1u < p.d);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    const uint hc_dim = p.hc_count * p.d;
    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    float t0_0 = 0.0f, t0_1 = 0.0f;
    float t1_0 = 0.0f, t1_1 = 0.0f;

    {
        device const uint4* dw0 = reinterpret_cast<device const uint4*>(sh_down_w + (ulong)r0 * (ulong)p.shared_ff);
        device const uint4* dw1 = reinterpret_cast<device const uint4*>(sh_down_w + (ulong)r1 * (ulong)p.shared_ff);
        device const uint4* am0 = reinterpret_cast<device const uint4*>(sh_act_rot);
        device const uint4* am1 = reinterpret_cast<device const uint4*>(sh_act_rot + (ulong)p.shared_ff);
        const float sc0 = sh_down_s[r0];
        const float sc1 = has_r1 ? sh_down_s[r1] : 0.0f;
        float s0_0 = 0.0f, s0_1 = 0.0f;
        float s1_0 = 0.0f, s1_1 = 0.0f;
        for (uint g = 0u; g < p.sh_ff_blocks; g += 2u) {
            const uint bg = g + blk_half;
            if (bg < p.sh_ff_blocks) {
                const uint w_idx = (bg << 4) + lane_in_blk;
                const uint a_off = w_idx << 1;
                const uint4 wv0 = dw0[w_idx];
                const uint4 wv1 = has_r1 ? dw1[w_idx] : wv0;
                {
                    const uint4 x0 = am0[a_off], x1 = am0[a_off + 1u];
                    s0_0 += dot_f16x16_u4(x0, x1, wv0);
                    if (has_r1) s1_0 += dot_f16x16_u4(x0, x1, wv1);
                }
                {
                    const uint4 x0 = am1[a_off], x1 = am1[a_off + 1u];
                    s0_1 += dot_f16x16_u4(x0, x1, wv0);
                    if (has_r1) s1_1 += dot_f16x16_u4(x0, x1, wv1);
                }
            }
        }
        const float sg0 = sh_gate[0], sg1 = sh_gate[1];
        t0_0 = (sg0 * sc0) * s0_0; t1_0 = (sg0 * sc1) * s1_0;
        t0_1 = (sg1 * sc0) * s0_1; t1_1 = (sg1 * sc1) * s1_1;
    }

    const uint n_uniq = unique_meta[0];
    if (p.ff_blocks == 2u) {
        const uint w_idx = simd_lane;
        const uint a_off = simd_lane << 1;
        const ulong exp_w_stride = (ulong)p.d * 512ul;
        const ulong exp_s_stride = (ulong)p.d;
        uint u = 0u;
        while (u + 1u < n_uniq) {
            const uint e0 = unique_meta[1u + u];
            const uint e1 = unique_meta[2u + u];
            const ulong ew0 = (ulong)e0 * exp_w_stride;
            const ulong ew1 = (ulong)e1 * exp_w_stride;
            const ulong es0 = (ulong)e0 * exp_s_stride;
            const ulong es1 = (ulong)e1 * exp_s_stride;

            const uint4 w0_r0 = reinterpret_cast<device const uint4*>(down_w + ew0 + (ulong)r0 * 512ul)[w_idx];
            const uint4 w1_r0 = reinterpret_cast<device const uint4*>(down_w + ew1 + (ulong)r0 * 512ul)[w_idx];
            const float sc0_r0 = down_s[es0 + r0];
            const float sc1_r0 = down_s[es1 + r0];
            const uint4 w0_r1 = has_r1 ? reinterpret_cast<device const uint4*>(down_w + ew0 + (ulong)r1 * 512ul)[w_idx] : w0_r0;
            const uint4 w1_r1 = has_r1 ? reinterpret_cast<device const uint4*>(down_w + ew1 + (ulong)r1 * 512ul)[w_idx] : w1_r0;
            const float sc0_r1 = has_r1 ? down_s[es0 + r1] : 0.0f;
            const float sc1_r1 = has_r1 ? down_s[es1 + r1] : 0.0f;

            {
                ulong m0 = unique_masks[u];
                const uint sl0 = (uint)ctz(m0); m0 &= (m0 - 1ul);
                const bool hs1 = (m0 != 0ul);
                const uint sl1 = hs1 ? (uint)ctz(m0) : sl0;
                const float wt0 = topk_w[sl0];
                device const uint4* am0 = reinterpret_cast<device const uint4*>(moe_act_rot + (ulong)sl0 * 512ul);
                const uint4 x0 = am0[a_off], x1 = am0[a_off + 1u];
                const float d0 = (wt0 * sc0_r0) * dot_f16x16_u4(x0, x1, w0_r0);
                const float d1 = has_r1 ? ((wt0 * sc0_r1) * dot_f16x16_u4(x0, x1, w0_r1)) : 0.0f;
                if (sl0 < p.top_k) { t0_0 += d0; t1_0 += d1; } else { t0_1 += d0; t1_1 += d1; }
                if (hs1) {
                    const float wt1 = topk_w[sl1];
                    device const uint4* am1 = reinterpret_cast<device const uint4*>(moe_act_rot + (ulong)sl1 * 512ul);
                    const uint4 y0 = am1[a_off], y1 = am1[a_off + 1u];
                    t0_1 = fma(wt1 * sc0_r0, dot_f16x16_u4(y0, y1, w0_r0), t0_1);
                    if (has_r1) t1_1 = fma(wt1 * sc0_r1, dot_f16x16_u4(y0, y1, w0_r1), t1_1);
                }
            }
            {
                ulong m1 = unique_masks[u + 1u];
                const uint sl0 = (uint)ctz(m1); m1 &= (m1 - 1ul);
                const bool hs1 = (m1 != 0ul);
                const uint sl1 = hs1 ? (uint)ctz(m1) : sl0;
                const float wt0 = topk_w[sl0];
                device const uint4* am0 = reinterpret_cast<device const uint4*>(moe_act_rot + (ulong)sl0 * 512ul);
                const uint4 x0 = am0[a_off], x1 = am0[a_off + 1u];
                const float d0 = (wt0 * sc1_r0) * dot_f16x16_u4(x0, x1, w1_r0);
                const float d1 = has_r1 ? ((wt0 * sc1_r1) * dot_f16x16_u4(x0, x1, w1_r1)) : 0.0f;
                if (sl0 < p.top_k) { t0_0 += d0; t1_0 += d1; } else { t0_1 += d0; t1_1 += d1; }
                if (hs1) {
                    const float wt1 = topk_w[sl1];
                    device const uint4* am1 = reinterpret_cast<device const uint4*>(moe_act_rot + (ulong)sl1 * 512ul);
                    const uint4 y0 = am1[a_off], y1 = am1[a_off + 1u];
                    t0_1 = fma(wt1 * sc1_r0, dot_f16x16_u4(y0, y1, w1_r0), t0_1);
                    if (has_r1) t1_1 = fma(wt1 * sc1_r1, dot_f16x16_u4(y0, y1, w1_r1), t1_1);
                }
            }
            u += 2u;
        }
        if (u < n_uniq) {
            const uint e = unique_meta[1u + u];
            ulong mask = unique_masks[u];
            const uint sl0 = (uint)ctz(mask); mask &= (mask - 1ul);
            const bool hs1 = (mask != 0ul);
            const uint sl1 = hs1 ? (uint)ctz(mask) : sl0;
            const ulong ew = (ulong)e * exp_w_stride;
            const ulong es = (ulong)e * exp_s_stride;
            const uint4 wv0 = reinterpret_cast<device const uint4*>(down_w + ew + (ulong)r0 * 512ul)[w_idx];
            const float sc0 = down_s[es + r0];
            const uint4 wv1 = has_r1 ? reinterpret_cast<device const uint4*>(down_w + ew + (ulong)r1 * 512ul)[w_idx] : wv0;
            const float sc1 = has_r1 ? down_s[es + r1] : 0.0f;
            const float wt0 = topk_w[sl0];
            device const uint4* am0 = reinterpret_cast<device const uint4*>(moe_act_rot + (ulong)sl0 * 512ul);
            const uint4 x0 = am0[a_off], x1 = am0[a_off + 1u];
            const float d0 = (wt0 * sc0) * dot_f16x16_u4(x0, x1, wv0);
            const float d1 = has_r1 ? ((wt0 * sc1) * dot_f16x16_u4(x0, x1, wv1)) : 0.0f;
            if (sl0 < p.top_k) { t0_0 += d0; t1_0 += d1; } else { t0_1 += d0; t1_1 += d1; }
            if (hs1) {
                const float wt1 = topk_w[sl1];
                device const uint4* am1 = reinterpret_cast<device const uint4*>(moe_act_rot + (ulong)sl1 * 512ul);
                const uint4 y0 = am1[a_off], y1 = am1[a_off + 1u];
                t0_1 = fma(wt1 * sc0, dot_f16x16_u4(y0, y1, wv0), t0_1);
                if (has_r1) t1_1 = fma(wt1 * sc1, dot_f16x16_u4(y0, y1, wv1), t1_1);
            }
        }
    } else {
        for (uint u = 0u; u < n_uniq; ++u) {
            const uint e = unique_meta[1u + u];
            ulong mask = unique_masks[u];
            const uint sl0 = (uint)ctz(mask); mask &= (mask - 1ul);
            const bool hs1 = (mask != 0ul);
            const uint sl1 = hs1 ? (uint)ctz(mask) : sl0;
            const ulong exp_w_base = (ulong)e * (ulong)p.d * (ulong)p.moe_ff;
            const ulong exp_s_base = (ulong)e * (ulong)p.d;
            const float sc0 = down_s[exp_s_base + r0];
            const float sc1 = has_r1 ? down_s[exp_s_base + r1] : 0.0f;
            device const uint4* dw0 = reinterpret_cast<device const uint4*>(down_w + exp_w_base + (ulong)r0 * (ulong)p.moe_ff);
            device const uint4* dw1 = reinterpret_cast<device const uint4*>(down_w + exp_w_base + (ulong)r1 * (ulong)p.moe_ff);
            device const uint4* am0 = reinterpret_cast<device const uint4*>(moe_act_rot + (ulong)sl0 * (ulong)p.moe_ff);
            device const uint4* am1 = reinterpret_cast<device const uint4*>(moe_act_rot + (ulong)sl1 * (ulong)p.moe_ff);
            float a0_0 = 0.0f, a1_0 = 0.0f, a0_1 = 0.0f, a1_1 = 0.0f;
            for (uint g = 0u; g < p.ff_blocks; g += 2u) {
                const uint bg = g + blk_half;
                if (bg < p.ff_blocks) {
                    const uint w_idx = (bg << 4) + lane_in_blk;
                    const uint a_off = w_idx << 1;
                    const uint4 wv0 = dw0[w_idx];
                    const uint4 wv1 = has_r1 ? dw1[w_idx] : wv0;
                    {
                        const uint4 x0 = am0[a_off], x1 = am0[a_off + 1u];
                        a0_0 += dot_f16x16_u4(x0, x1, wv0);
                        if (has_r1) a1_0 += dot_f16x16_u4(x0, x1, wv1);
                    }
                    if (hs1) {
                        const uint4 x0 = am1[a_off], x1 = am1[a_off + 1u];
                        a0_1 += dot_f16x16_u4(x0, x1, wv0);
                        if (has_r1) a1_1 += dot_f16x16_u4(x0, x1, wv1);
                    }
                }
            }
            const float wt0 = topk_w[sl0];
            if (sl0 < p.top_k) { t0_0 = fma(wt0 * sc0, a0_0, t0_0); if (has_r1) t1_0 = fma(wt0 * sc1, a1_0, t1_0); }
            else { t0_1 = fma(wt0 * sc0, a0_0, t0_1); if (has_r1) t1_1 = fma(wt0 * sc1, a1_0, t1_1); }
            if (hs1) {
                const float wt1 = topk_w[sl1];
                t0_1 = fma(wt1 * sc0, a0_1, t0_1);
                if (has_r1) t1_1 = fma(wt1 * sc1, a1_1, t1_1);
            }
        }
    }

    const float v0_0 = simd_reduce_sum_xor(t0_0), v1_0 = has_r1 ? simd_reduce_sum_xor(t1_0) : 0.0f;
    const float v0_1 = simd_reduce_sum_xor(t0_1), v1_1 = has_r1 ? simd_reduce_sum_xor(t1_1) : 0.0f;
    if (simd_lane == 0u) {
        for (uint c = 0u; c < p.hc_count; ++c) {
            const float iv0 = hc_inject[c];
            const float iv1 = hc_inject[p.hc_count + c];
            hyper[(ulong)c * (ulong)p.d + (ulong)r0] += iv0 * v0_0;
            hyper[(ulong)hc_dim + (ulong)c * (ulong)p.d + (ulong)r0] += iv1 * v0_1;
            if (has_r1) {
                hyper[(ulong)c * (ulong)p.d + (ulong)r1] += iv0 * v1_0;
                hyper[(ulong)hc_dim + (ulong)c * (ulong)p.d + (ulong)r1] += iv1 * v1_1;
            }
        }
    }
}

// Specialized M = 3..4 Deduplicated 2-row/SG HINT4L (NF4_I8 B256) MoE down + HINT8-PC shared down + HC inject (FP16 activations).
// Grid: (ceil(D / 8), 1, 1), TG: (128, 1, 1).
kernel void qwen4_moe_down_inject_dedup_m3to4_h4l_f16(
    device const half* moe_act_rot   [[buffer(0)]], // [M * top_k, moe_ff] pre-rotated f16
    device const uint* unique_meta   [[buffer(1)]],
    device const ulong* unique_masks [[buffer(2)]],
    device const float* topk_w       [[buffer(3)]],
    device const uchar* down_w       [[buffer(4)]], // [E, D, moe_ff / 2] packed NF4
    device const float* down_s       [[buffer(5)]], // [E, ff_blocks, D]
    device const half* sh_act_rot    [[buffer(6)]], // [M, shared_ff] pre-rotated f16
    device const float* sh_gate      [[buffer(7)]],
    device const char* sh_down_w     [[buffer(8)]], // [D, shared_ff] HINT8-PC
    device const float* sh_down_s    [[buffer(9)]], // [D] HINT8-PC per-channel
    device const float* hc_inject    [[buffer(10)]],
    device float* hyper              [[buffer(11)]],
    constant MoeExpertParams& p      [[buffer(12)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tg_id * 8u + simd_id * 2u;
    if (r0 >= p.d) return;
    const bool has_r1 = (r0 + 1u < p.d);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    const uint M = p.m;
    const uint hc_dim = p.hc_count * p.d;

    float t0_0 = 0.0f, t0_1 = 0.0f, t0_2 = 0.0f, t0_3 = 0.0f;
    float t1_0 = 0.0f, t1_1 = 0.0f, t1_2 = 0.0f, t1_3 = 0.0f;

    // 1. Shared expert down (HINT8-PC per-channel)
    {
        const uint lane_in_blk = simd_lane & 15u;
        const uint blk_half = simd_lane >> 4;
        device const uint4* dw0 = reinterpret_cast<device const uint4*>(sh_down_w + (ulong)r0 * (ulong)p.shared_ff);
        device const uint4* dw1 = reinterpret_cast<device const uint4*>(sh_down_w + (ulong)r1 * (ulong)p.shared_ff);
        const float sc0 = sh_down_s[r0];
        const float sc1 = has_r1 ? sh_down_s[r1] : 0.0f;
        float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
        float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
        for (uint g = 0u; g < p.sh_ff_blocks; g += 2u) {
            const uint bg = g + blk_half;
            if (bg < p.sh_ff_blocks) {
                const uint w_idx = (bg << 4) + lane_in_blk;
                const uint a_off = w_idx << 1;
                const uint4 wv0 = dw0[w_idx];
                const uint4 wv1 = has_r1 ? dw1[w_idx] : wv0;
#define SHD_M34_H4L_F16(COND, MI, A0, A1) \
                if (COND) { \
                    device const uint4* am = reinterpret_cast<device const uint4*>(sh_act_rot + (ulong)(MI) * (ulong)p.shared_ff); \
                    const uint4 x0 = am[a_off], x1 = am[a_off + 1u]; \
                    A0 += dot_f16x16_u4(x0, x1, wv0); \
                    if (has_r1) A1 += dot_f16x16_u4(x0, x1, wv1); \
                }
                SHD_M34_H4L_F16(true,   0u, s0_0, s1_0);
                SHD_M34_H4L_F16(M > 1u, 1u, s0_1, s1_1);
                SHD_M34_H4L_F16(M > 2u, 2u, s0_2, s1_2);
                SHD_M34_H4L_F16(M > 3u, 3u, s0_3, s1_3);
#undef SHD_M34_H4L_F16
            }
        }
        const float sg0 = sh_gate[0]; t0_0 = (sg0 * sc0) * s0_0; t1_0 = (sg0 * sc1) * s1_0;
        if (M > 1u) { const float sg1 = sh_gate[1]; t0_1 = (sg1 * sc0) * s0_1; t1_1 = (sg1 * sc1) * s1_1; }
        if (M > 2u) { const float sg2 = sh_gate[2]; t0_2 = (sg2 * sc0) * s0_2; t1_2 = (sg2 * sc1) * s1_2; }
        if (M > 3u) { const float sg3 = sh_gate[3]; t0_3 = (sg3 * sc0) * s0_3; t1_3 = (sg3 * sc1) * s1_3; }
    }

    // 2. Deduplicated routed experts (HINT4L NF4_I8 B256)
    // Use 16 lanes per 256-element block (2 blocks/iter -> 100% of all 32 SIMD lanes active for moe_ff=512!)
    // + register-file simd_shuffle LUT + unpack-once across shared tokens.
    const uint n_uniq = unique_meta[0];
    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    const ulong packed_ff = (ulong)(p.moe_ff >> 1);

#define ACC_PRED_M34_H4L(MI, V0, V1) \
    { \
        const float _v0 = (V0); \
        t0_0 += ((MI) == 0u) ? _v0 : 0.0f; \
        t0_1 += ((MI) == 1u) ? _v0 : 0.0f; \
        t0_2 += ((MI) == 2u) ? _v0 : 0.0f; \
        t0_3 += ((MI) == 3u) ? _v0 : 0.0f; \
        if (has_r1) { \
            const float _v1 = (V1); \
            t1_0 += ((MI) == 0u) ? _v1 : 0.0f; \
            t1_1 += ((MI) == 1u) ? _v1 : 0.0f; \
            t1_2 += ((MI) == 2u) ? _v1 : 0.0f; \
            t1_3 += ((MI) == 3u) ? _v1 : 0.0f; \
        } \
    }

    for (uint u = 0u; u < n_uniq; ++u) {
        const uint e = unique_meta[1u + u];
        const ulong exp_w_base = (ulong)e * (ulong)p.d * packed_ff;
        const ulong exp_s_base = (ulong)e * (ulong)p.ff_blocks * (ulong)p.d;
        device const uint2* dw0 = reinterpret_cast<device const uint2*>(down_w + exp_w_base + (ulong)r0 * packed_ff);
        device const uint2* dw1 = reinterpret_cast<device const uint2*>(down_w + exp_w_base + (ulong)r1 * packed_ff);

        for (uint g = 0u; g < p.ff_blocks; g += 2u) {
            const uint bg = g + blk_half;
            if (bg < p.ff_blocks) {
                const uint w_idx = (bg << 4) + lane_in_blk;
                const uint a_off = (bg << 5) + (lane_in_blk << 1);
                const ulong s_off = exp_s_base + (ulong)bg * (ulong)p.d;
                const uint2 wv0 = dw0[w_idx];
                const uint2 wv1 = has_r1 ? dw1[w_idx] : wv0;
                const float sc0 = down_s[s_off + r0];
                const float sc1 = has_r1 ? down_s[s_off + r1] : 0.0f;
                float4 w0a, w0b, w0c, w0d;
                unpack_nf4_u32(wv0.x, w0a, w0b);
                unpack_nf4_u32(wv0.y, w0c, w0d);
                float4 w1a = float4(0.0f), w1b = float4(0.0f), w1c = float4(0.0f), w1d = float4(0.0f);
                if (has_r1) {
                    unpack_nf4_u32(wv1.x, w1a, w1b);
                    unpack_nf4_u32(wv1.y, w1c, w1d);
                }
                ulong rem = unique_masks[u];
                while (rem != 0ul) {
                    const uint sl = (uint)ctz(rem);
                    rem &= (rem - 1ul);
                    const uint mi = fast_div_topk(sl, p.top_k);
                    const float wt = topk_w[sl];
                    device const uint4* am = reinterpret_cast<device const uint4*>(moe_act_rot + (ulong)sl * (ulong)p.moe_ff);
                    const uint4 a0 = am[a_off + 0u];
                    const uint4 a1 = am[a_off + 1u];
                    const float4 xa = float4(as_type<half4>(a0.xy));
                    const float4 xb = float4(as_type<half4>(a0.zw));
                    const float4 xc = float4(as_type<half4>(a1.xy));
                    const float4 xd = float4(as_type<half4>(a1.zw));
                    const float d0 = dot(xa, w0a) + dot(xb, w0b) + dot(xc, w0c) + dot(xd, w0d);
                    const float d1 = has_r1 ? (dot(xa, w1a) + dot(xb, w1b) + dot(xc, w1c) + dot(xd, w1d)) : 0.0f;
                    ACC_PRED_M34_H4L(mi, (wt * sc0) * d0, (wt * sc1) * d1);
                }
            }
        }
    }
#undef ACC_PRED_M34_H4L

#define HC_INJ_M34_H4L(COND, MI, A0, A1) \
    if (COND) { \
        const float v0 = simd_reduce_sum_xor(A0); \
        const float v1 = has_r1 ? simd_reduce_sum_xor(A1) : 0.0f; \
        if (simd_lane == 0u) { \
            const ulong m_off = (ulong)(MI) * (ulong)hc_dim; \
            for (uint c = 0u; c < p.hc_count; ++c) { \
                const float iv = hc_inject[(MI) * p.hc_count + c]; \
                hyper[m_off + (ulong)c * (ulong)p.d + (ulong)r0] += iv * v0; \
                if (has_r1) hyper[m_off + (ulong)c * (ulong)p.d + (ulong)r1] += iv * v1; \
            } \
        } \
    }
    HC_INJ_M34_H4L(true,   0u, t0_0, t1_0);
    HC_INJ_M34_H4L(M > 1u, 1u, t0_1, t1_1);
    HC_INJ_M34_H4L(M > 2u, 2u, t0_2, t1_2);
    HC_INJ_M34_H4L(M > 3u, 3u, t0_3, t1_3);
#undef HC_INJ_M34_H4L
}

// Generic M = 2..8 Deduplicated 1-row/SG HINT4L (NF4_I8 B256) MoE down + HINT8-PC shared down + HC inject (FP16 activations).
// Grid: (ceil(D / 4), 1, 1), TG: (128, 1, 1).
kernel void qwen4_moe_down_inject_dedup_h4l_f16(
    device const half* moe_act_rot   [[buffer(0)]], // [M * top_k, moe_ff] pre-rotated f16
    device const uint* unique_meta   [[buffer(1)]],
    device const ulong* unique_masks [[buffer(2)]],
    device const float* topk_w       [[buffer(3)]],
    device const uchar* down_w       [[buffer(4)]], // [E, D, moe_ff / 2] packed NF4
    device const float* down_s       [[buffer(5)]], // [E, ff_blocks, D]
    device const half* sh_act_rot    [[buffer(6)]], // [M, shared_ff] pre-rotated f16
    device const float* sh_gate      [[buffer(7)]],
    device const char* sh_down_w     [[buffer(8)]], // [D, shared_ff] HINT8-PC
    device const float* sh_down_s    [[buffer(9)]], // [D] HINT8-PC per-channel
    device const float* hc_inject    [[buffer(10)]],
    device float* hyper              [[buffer(11)]],
    constant MoeExpertParams& p      [[buffer(12)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg_id * 4u + simd_id;
    if (row >= p.d) return;

    const uint M = p.m;
    const uint hc_dim = p.hc_count * p.d;

    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    float t4 = 0.0f, t5 = 0.0f, t6 = 0.0f, t7 = 0.0f;

    // 1. Shared expert down (HINT8-PC per-channel)
    {
        const uint lane_in_blk = simd_lane & 15u;
        const uint blk_half = simd_lane >> 4;
        device const uint4* dw = reinterpret_cast<device const uint4*>(sh_down_w + (ulong)row * (ulong)p.shared_ff);
        const float sc = sh_down_s[row];
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        for (uint g = 0u; g < p.sh_ff_blocks; g += 2u) {
            const uint bg = g + blk_half;
            if (bg < p.sh_ff_blocks) {
                const uint w_idx = (bg << 4) + lane_in_blk;
                const uint a_off = w_idx << 1;
                const uint4 wv = dw[w_idx];
#define SHD_H4L_F16_M8(COND, MI, ACC) \
                if (COND) { \
                    device const uint4* am = reinterpret_cast<device const uint4*>(sh_act_rot + (ulong)(MI) * (ulong)p.shared_ff); \
                    ACC += dot_f16x16_u4(am[a_off], am[a_off + 1u], wv); \
                }
                SHD_H4L_F16_M8(true,   0u, s0); SHD_H4L_F16_M8(M > 1u, 1u, s1); SHD_H4L_F16_M8(M > 2u, 2u, s2); SHD_H4L_F16_M8(M > 3u, 3u, s3);
                SHD_H4L_F16_M8(M > 4u, 4u, s4); SHD_H4L_F16_M8(M > 5u, 5u, s5); SHD_H4L_F16_M8(M > 6u, 6u, s6); SHD_H4L_F16_M8(M > 7u, 7u, s7);
#undef SHD_H4L_F16_M8
            }
        }
        t0 = (sh_gate[0] * sc) * s0;
        if (M > 1u) t1 = (sh_gate[1] * sc) * s1;
        if (M > 2u) t2 = (sh_gate[2] * sc) * s2;
        if (M > 3u) t3 = (sh_gate[3] * sc) * s3;
        if (M > 4u) t4 = (sh_gate[4] * sc) * s4;
        if (M > 5u) t5 = (sh_gate[5] * sc) * s5;
        if (M > 6u) t6 = (sh_gate[6] * sc) * s6;
        if (M > 7u) t7 = (sh_gate[7] * sc) * s7;
    }

    // 2. Deduplicated routed experts (HINT4L NF4_I8 B256)
    const uint n_uniq = unique_meta[0];
    const uint lane_in_blk = simd_lane & 7u;
    const uint blk_q = simd_lane >> 3;
    const ulong packed_ff = (ulong)(p.moe_ff >> 1);

#define ACC_PRED_H4L_F16(MI, VAL) \
    { \
        const float _v = (VAL); \
        t0 += ((MI) == 0u) ? _v : 0.0f; \
        t1 += ((MI) == 1u) ? _v : 0.0f; \
        t2 += ((MI) == 2u) ? _v : 0.0f; \
        t3 += ((MI) == 3u) ? _v : 0.0f; \
        t4 += ((MI) == 4u) ? _v : 0.0f; \
        t5 += ((MI) == 5u) ? _v : 0.0f; \
        t6 += ((MI) == 6u) ? _v : 0.0f; \
        t7 += ((MI) == 7u) ? _v : 0.0f; \
    }

    for (uint u = 0u; u < n_uniq; ++u) {
        const uint e = unique_meta[1u + u];
        const ulong exp_w_base = (ulong)e * (ulong)p.d * packed_ff;
        const ulong exp_s_base = (ulong)e * (ulong)p.ff_blocks * (ulong)p.d;
        device const uint4* dw = reinterpret_cast<device const uint4*>(down_w + exp_w_base + (ulong)row * packed_ff);

        for (uint g = 0u; g < p.ff_blocks; g += 4u) {
            const uint bg = g + blk_q;
            if (bg < p.ff_blocks) {
                const uint w_idx = (bg << 3) + lane_in_blk;
                const uint a_off = (bg << 5) + (lane_in_blk << 2);
                const uint4 wv = dw[w_idx];
                const float sc = down_s[exp_s_base + (ulong)bg * (ulong)p.d + (ulong)row];
                ulong rem = unique_masks[u];
                while (rem != 0ul) {
                    const uint sl = (uint)ctz(rem);
                    rem &= (rem - 1ul);
                    const uint mi = fast_div_topk(sl, p.top_k);
                    const float wt = topk_w[sl];
                    device const uint4* am = reinterpret_cast<device const uint4*>(moe_act_rot + (ulong)sl * (ulong)p.moe_ff);
                    ACC_PRED_H4L_F16(mi, (wt * sc) * dot_f16x32_nf4_u4(am, a_off, wv));
                }
            }
        }
    }
#undef ACC_PRED_H4L_F16

#define HC_INJ_H4L_F16(COND, MI, ACC) \
    if (COND) { \
        const float val = simd_reduce_sum_xor(ACC); \
        if (simd_lane == 0u) { \
            const ulong m_off = (ulong)(MI) * (ulong)hc_dim; \
            for (uint c = 0u; c < p.hc_count; ++c) { \
                hyper[m_off + (ulong)c * (ulong)p.d + (ulong)row] += hc_inject[(MI) * p.hc_count + c] * val; \
            } \
        } \
    }
    HC_INJ_H4L_F16(true,   0u, t0); HC_INJ_H4L_F16(M > 1u, 1u, t1); HC_INJ_H4L_F16(M > 2u, 2u, t2); HC_INJ_H4L_F16(M > 3u, 3u, t3);
    HC_INJ_H4L_F16(M > 4u, 4u, t4); HC_INJ_H4L_F16(M > 5u, 5u, t5); HC_INJ_H4L_F16(M > 6u, 6u, t6); HC_INJ_H4L_F16(M > 7u, 7u, t7);
#undef HC_INJ_H4L_F16
}

// Specialized M = 2 Deduplicated 2-row/SG HINT4L (NF4_I8 B256) MoE down + HINT8-PC shared down + HC inject (FP16 activations).
// Grid: (ceil(D / 8), 1, 1), TG: (128, 1, 1).
kernel void qwen4_moe_down_inject_dedup_m2_h4l_f16(
    device const half* moe_act_rot   [[buffer(0)]], // [2 * top_k, moe_ff] pre-rotated f16
    device const uint* unique_meta   [[buffer(1)]],
    device const ulong* unique_masks [[buffer(2)]],
    device const float* topk_w       [[buffer(3)]],
    device const uchar* down_w       [[buffer(4)]], // [E, D, moe_ff / 2] packed NF4
    device const float* down_s       [[buffer(5)]], // [E, ff_blocks, D]
    device const half* sh_act_rot    [[buffer(6)]], // [2, shared_ff] pre-rotated f16
    device const float* sh_gate      [[buffer(7)]],
    device const char* sh_down_w     [[buffer(8)]], // [D, shared_ff] HINT8-PC
    device const float* sh_down_s    [[buffer(9)]], // [D] HINT8-PC per-channel
    device const float* hc_inject    [[buffer(10)]],
    device float* hyper              [[buffer(11)]],
    constant MoeExpertParams& p      [[buffer(12)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tg_id * 8u + simd_id * 2u;
    if (r0 >= p.d) return;
    const bool has_r1 = (r0 + 1u < p.d);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    const uint hc_dim = p.hc_count * p.d;
    float t0_0 = 0.0f, t0_1 = 0.0f;
    float t1_0 = 0.0f, t1_1 = 0.0f;

    // 1. Shared expert down (HINT8-PC per-channel)
    {
        const uint lane_in_blk = simd_lane & 15u;
        const uint blk_half = simd_lane >> 4;
        device const uint4* dw0 = reinterpret_cast<device const uint4*>(sh_down_w + (ulong)r0 * (ulong)p.shared_ff);
        device const uint4* dw1 = reinterpret_cast<device const uint4*>(sh_down_w + (ulong)r1 * (ulong)p.shared_ff);
        device const uint4* am0 = reinterpret_cast<device const uint4*>(sh_act_rot);
        device const uint4* am1 = reinterpret_cast<device const uint4*>(sh_act_rot + (ulong)p.shared_ff);
        const float sc0 = sh_down_s[r0];
        const float sc1 = has_r1 ? sh_down_s[r1] : 0.0f;
        float s0_0 = 0.0f, s0_1 = 0.0f;
        float s1_0 = 0.0f, s1_1 = 0.0f;
        for (uint g = 0u; g < p.sh_ff_blocks; g += 2u) {
            const uint bg = g + blk_half;
            if (bg < p.sh_ff_blocks) {
                const uint w_idx = (bg << 4) + lane_in_blk;
                const uint a_off = w_idx << 1;
                const uint4 wv0 = dw0[w_idx];
                const uint4 wv1 = has_r1 ? dw1[w_idx] : wv0;
                {
                    const uint4 x0 = am0[a_off], x1 = am0[a_off + 1u];
                    s0_0 += dot_f16x16_u4(x0, x1, wv0);
                    if (has_r1) s1_0 += dot_f16x16_u4(x0, x1, wv1);
                }
                {
                    const uint4 x0 = am1[a_off], x1 = am1[a_off + 1u];
                    s0_1 += dot_f16x16_u4(x0, x1, wv0);
                    if (has_r1) s1_1 += dot_f16x16_u4(x0, x1, wv1);
                }
            }
        }
        const float sg0 = sh_gate[0], sg1 = sh_gate[1];
        t0_0 = (sg0 * sc0) * s0_0; t1_0 = (sg0 * sc1) * s1_0;
        t0_1 = (sg1 * sc0) * s0_1; t1_1 = (sg1 * sc1) * s1_1;
    }

    // 2. Deduplicated routed experts (HINT4L NF4_I8 B256)
    const uint n_uniq = unique_meta[0];
    const uint lane_in_blk = simd_lane & 7u;
    const uint blk_q = simd_lane >> 3;
    const ulong packed_ff = (ulong)(p.moe_ff >> 1);

    for (uint u = 0u; u < n_uniq; ++u) {
        const uint e = unique_meta[1u + u];
        const ulong exp_w_base = (ulong)e * (ulong)p.d * packed_ff;
        const ulong exp_s_base = (ulong)e * (ulong)p.ff_blocks * (ulong)p.d;
        device const uint4* dw0 = reinterpret_cast<device const uint4*>(down_w + exp_w_base + (ulong)r0 * packed_ff);
        device const uint4* dw1 = reinterpret_cast<device const uint4*>(down_w + exp_w_base + (ulong)r1 * packed_ff);

        for (uint g = 0u; g < p.ff_blocks; g += 4u) {
            const uint bg = g + blk_q;
            if (bg < p.ff_blocks) {
                const uint w_idx = (bg << 3) + lane_in_blk;
                const uint a_off = (bg << 5) + (lane_in_blk << 2);
                const ulong s_off = exp_s_base + (ulong)bg * (ulong)p.d;
                const uint4 wv0 = dw0[w_idx];
                const uint4 wv1 = has_r1 ? dw1[w_idx] : wv0;
                const float sc0 = down_s[s_off + r0];
                const float sc1 = has_r1 ? down_s[s_off + r1] : 0.0f;
                ulong rem = unique_masks[u];
                while (rem != 0ul) {
                    const uint sl = (uint)ctz(rem);
                    rem &= (rem - 1ul);
                    const uint mi = fast_div_topk(sl, p.top_k);
                    const float wt = topk_w[sl];
                    device const uint4* am = reinterpret_cast<device const uint4*>(moe_act_rot + (ulong)sl * (ulong)p.moe_ff);
                    const float v0 = (wt * sc0) * dot_f16x32_nf4_u4(am, a_off, wv0);
                    t0_0 += (mi == 0u) ? v0 : 0.0f;
                    t0_1 += (mi != 0u) ? v0 : 0.0f;
                    if (has_r1) {
                        const float v1 = (wt * sc1) * dot_f16x32_nf4_u4(am, a_off, wv1);
                        t1_0 += (mi == 0u) ? v1 : 0.0f;
                        t1_1 += (mi != 0u) ? v1 : 0.0f;
                    }
                }
            }
        }
    }

    const float v0_0 = simd_reduce_sum_xor(t0_0), v1_0 = has_r1 ? simd_reduce_sum_xor(t1_0) : 0.0f;
    const float v0_1 = simd_reduce_sum_xor(t0_1), v1_1 = has_r1 ? simd_reduce_sum_xor(t1_1) : 0.0f;
    if (simd_lane == 0u) {
        for (uint c = 0u; c < p.hc_count; ++c) {
            const float iv0 = hc_inject[c];
            const float iv1 = hc_inject[p.hc_count + c];
            hyper[(ulong)c * (ulong)p.d + (ulong)r0] += iv0 * v0_0;
            hyper[(ulong)hc_dim + (ulong)c * (ulong)p.d + (ulong)r0] += iv1 * v0_1;
            if (has_r1) {
                hyper[(ulong)c * (ulong)p.d + (ulong)r1] += iv0 * v1_0;
                hyper[(ulong)hc_dim + (ulong)c * (ulong)p.d + (ulong)r1] += iv1 * v1_1;
            }
        }
    }
}

// ============================================================================
// 5b. Batched Prefill Grouped MoE — Native W8A8 INT8 NAX (Zero TG Memory / Zero Barriers!)
// ============================================================================

kernel void qwen4_moe_bucket_sort(
    device const uint* topk_idx  [[buffer(0)]],
    device uint* exp_offsets     [[buffer(1)]],
    device uint* sorted_slots    [[buffer(2)]],
    device uint* slot_to_sorted  [[buffer(3)]],
    device uint2* worklist       [[buffer(4)]], // flattened (expert_id, tile_start) 32-tok tiles
    constant MoeRouterParams& p  [[buffer(5)]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint tg_size                 [[threads_per_threadgroup]])
{
    threadgroup atomic_uint counts[512];
    threadgroup atomic_uint cursors[512];
    threadgroup uint tile_starts[512];
    const uint total = p.m * p.top_k;

    for (uint e = tid; e < p.num_experts; e += tg_size) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total; i += tg_size) {
        atomic_fetch_add_explicit(&counts[topk_idx[i]], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint running = 0u;
        uint running_tiles = 0u;
        for (uint e = 0u; e < p.num_experts; ++e) {
            const uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            exp_offsets[e] = running;
            atomic_store_explicit(&cursors[e], running, memory_order_relaxed);
            tile_starts[e] = running_tiles;
            running += c;
            running_tiles += (c + 31u) >> 5;
        }
        exp_offsets[p.num_experts] = running;
        exp_offsets[p.num_experts + 1u] = running_tiles;
        if (p.d != 0u) {
            const uint ind_base = (p.num_experts + 5u) & ~3u; // 16-byte aligned u32 index
            exp_offsets[ind_base + 0u] = p.d & 0x3FFu;
            exp_offsets[ind_base + 1u] = running_tiles;
            exp_offsets[ind_base + 2u] = 1u;
            exp_offsets[ind_base + 3u] = 0u;
            exp_offsets[ind_base + 4u] = (p.d >> 10) & 0x3FFu;
            exp_offsets[ind_base + 5u] = running_tiles;
            exp_offsets[ind_base + 6u] = 1u;
            exp_offsets[ind_base + 7u] = 0u;
            exp_offsets[ind_base + 8u] = (p.d >> 20) & 0x3FFu;
            exp_offsets[ind_base + 9u] = running_tiles;
            exp_offsets[ind_base + 10u] = 1u;
            exp_offsets[ind_base + 11u] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Build flattened (expert_id, tile_start) 32-token worklist in parallel across experts!
    for (uint e = tid; e < p.num_experts; e += tg_size) {
        const uint start = exp_offsets[e];
        const uint end = exp_offsets[e + 1u];
        uint t_out = tile_starts[e];
        for (uint pos = start; pos < end; pos += 32u) {
            worklist[t_out++] = uint2(e, pos);
        }
    }

    for (uint i = tid; i < total; i += tg_size) {
        const uint e = topk_idx[i];
        const uint dst = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
        sorted_slots[dst] = i;
        slot_to_sorted[i] = dst;
    }
}

// Gathers `x_i8 [M, D]` and per-row `x_scales [M]` into contiguous expert-sorted
// `sorted_x_i8 [M * top_k + 32, D]` and `sorted_x_scales [M * top_k]`.
// Grid: (ceil(D / 16), M * top_k, 1), TG: (128, 1, 1) (each thread copies uint4 = 16 bytes!).
kernel void qwen4_moe_gather_x_i8(
    device const int8_t* x_i8       [[buffer(0)]],
    device const float* x_scales    [[buffer(1)]],
    device const uint* sorted_slots [[buffer(2)]],
    device int8_t* sorted_x_i8      [[buffer(3)]],
    device float* sorted_x_scales   [[buffer(4)]],
    constant MoeExpertParams& p     [[buffer(5)]],
    uint2 gid                       [[thread_position_in_grid]])
{
    const uint total_pairs = p.m * p.top_k;
    const uint s_pos = gid.y;
    const uint col16 = gid.x;
    const uint d16 = p.d >> 4;
    if (s_pos >= total_pairs || col16 >= d16) return;

    const uint tok = (p.top_k == 8u) ? (sorted_slots[s_pos] >> 3) : (sorted_slots[s_pos] / p.top_k);
    device const uint4* src = reinterpret_cast<device const uint4*>(x_i8 + (ulong)tok * (ulong)p.d);
    device uint4* dst = reinterpret_cast<device uint4*>(sorted_x_i8 + (ulong)s_pos * (ulong)p.d);
    dst[col16] = src[col16];

    if (col16 == 0u) {
        sorted_x_scales[s_pos] = x_scales[tok];
    }
}

#if QWEN4_HAS_MPP_NAX
// General HINT8-PC native `int8_t x int8_t -> int32_t` NAX Grouped MoE Gate + Up + SiLU*Up (for any `moe_ff % 32 == 0`).
// Grid: (ceil(moe_ff / 128), max_tiles, 1), TG: (128, 1, 1).
kernel void qwen4_moe_grouped_gate_up_silu_w8a8_nax(
    device const int8_t* sorted_x_i8    [[buffer(0)]], // [M * top_k + 32, D]
    device const float* sorted_x_scales [[buffer(1)]], // [M * top_k]
    device const uint* exp_offsets      [[buffer(2)]], // [E + 2] (exp_offsets[E+1] = num_tiles)
    device const uint2* worklist        [[buffer(3)]], // [num_tiles] (e, pos)
    device const int8_t* gate_w         [[buffer(4)]], // [E, moe_ff, D]
    device const float* gate_s          [[buffer(5)]], // [E, moe_ff]
    device const int8_t* up_w           [[buffer(6)]], // [E, moe_ff, D]
    device const float* up_s            [[buffer(7)]], // [E, moe_ff]
    device float* sorted_act            [[buffer(8)]], // [M * top_k, moe_ff]
    constant MoeExpertParams& p         [[buffer(9)]],
    uint2 tg_id                         [[threadgroup_position_in_grid]],
    uint simd_lane                      [[thread_index_in_simdgroup]],
    uint simd_id                        [[simdgroup_index_in_threadgroup]])
{
    constexpr int SG_M = 32;
    constexpr int SG_N = 32;
    constexpr uint16_t MAX_COOP_CAP = 32u;

    const uint tile_idx = tg_id.y;
    if (tile_idx >= exp_offsets[p.num_experts + 1u]) return;
    const uint block_n = tg_id.x * 128u + simd_id * 32u;
    if (block_n >= p.moe_ff) return;

    const uint2 item = worklist[tile_idx];
    const uint e = item.x;
    const uint pos = item.y;
    const uint end = exp_offsets[e + 1u];
    const uint cnt = min(32u, end - pos);

    const uint total_pairs = p.m * p.top_k;
    const int K = (int)p.d;
    const int N = (int)p.moe_ff;
    const ulong exp_w_off = (ulong)e * (ulong)p.moe_ff * (ulong)p.d;
    const ulong exp_s_off = (ulong)e * (ulong)p.moe_ff;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;

    auto tA  = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(sorted_x_i8), dextents<int32_t, 2>(K, (int)(total_pairs + 32u)));
    auto tBg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(gate_w + exp_w_off), dextents<int32_t, 2>(K, N));
    auto tBu = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(up_w + exp_w_off), dextents<int32_t, 2>(K, N));

    auto sA  = tA.template slice<dynamic_extent, SG_M>(0, (int)pos);
    auto sBg = tBg.template slice<dynamic_extent, SG_N>(0, (int)block_n);
    auto cT = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sBg), int32_t>();
    op.run(sA, sBg, cT);

    const float xs_lane = (simd_lane < cnt) ? sorted_x_scales[pos + simd_lane] : 0.0f;
    const float wsg_lane = gate_s[exp_s_off + (ulong)(block_n + simd_lane)];
    const float wsu_lane = up_s[exp_s_off + (ulong)(block_n + simd_lane)];

    float act[MAX_COOP_CAP];
    const uint16_t cap = min(cT.get_capacity(), MAX_COOP_CAP);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cap; ++i) {
        const bool valid = cT.is_valid_element(i);
        auto idx = cT.get_multidimensional_index(i);
        const ushort r = valid ? (ushort)idx[1] : 0u;
        const ushort c = valid ? (ushort)idx[0] : 0u;
        const float xs_v  = simd_shuffle(xs_lane, r);
        const float wsg_v = simd_shuffle(wsg_lane, c);
        act[i] = valid ? fast_silu(float(cT[i]) * (xs_v * wsg_v)) : 0.0f;
    }

    auto sBu = tBu.template slice<dynamic_extent, SG_N>(0, (int)block_n);
    op.run(sA, sBu, cT);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cap; ++i) {
        const bool valid = cT.is_valid_element(i);
        auto idx = cT.get_multidimensional_index(i);
        const ushort r = valid ? (ushort)idx[1] : 0u;
        const ushort c = valid ? (ushort)idx[0] : 0u;
        const float xs_v  = simd_shuffle(xs_lane, r);
        const float wsu_v = simd_shuffle(wsu_lane, c);
        if (valid && (uint)r < cnt && block_n + (uint)c < p.moe_ff) {
            sorted_act[(ulong)(pos + (uint)r) * (ulong)p.moe_ff + (ulong)(block_n + (uint)c)] = act[i] * (float(cT[i]) * (xs_v * wsu_v));
        }
    }
}

// HINT8-PC Fused Grouped MoE Gate + Up + SiLU*Up + Full-512 Per-Row FWHT-256 + INT8 Quantization!
// 8 SGs (256 threads) cover ALL 512 cols of `moe_ff` (64 cols/SG, 2x NAX arithmetic intensity + 2x fewer sA reads!),
// using 2 full-K `dynamic_extent` NAX calls instead of 16 block-K calls, and 16 KiB `tg_act[8][512]` epilogue.
// Grid: (1, num_tiles, 1), TG: (256, 1, 1).
kernel void qwen4_moe_grouped_gate_up_silu_fwht_i8_w8a8_nax_pc(
    device const int8_t* sorted_x_i8    [[buffer(0)]],
    device const float* sorted_x_scales [[buffer(1)]],
    device const uint* exp_offsets      [[buffer(2)]],
    device const uint2* worklist        [[buffer(3)]],
    device const int8_t* gate_w         [[buffer(4)]],
    device const float* gate_s          [[buffer(5)]],
    device const int8_t* up_w           [[buffer(6)]],
    device const float* up_s            [[buffer(7)]],
    device int8_t* sorted_act_i8        [[buffer(8)]],
    device float* sorted_act_scales     [[buffer(9)]],
    constant MoeExpertParams& p         [[buffer(10)]],
    uint2 tg_id                         [[threadgroup_position_in_grid]],
    uint simd_lane                      [[thread_index_in_simdgroup]],
    uint simd_id                        [[simdgroup_index_in_threadgroup]])
{
    constexpr int SG_M = 32;
    constexpr int SG_N = 64;
    constexpr uint16_t MAX_COOP_CAP = 64u;

    const uint tile_idx = tg_id.y;
    if (tile_idx >= exp_offsets[p.num_experts + 1u]) return;
    const uint block_n = simd_id * 64u;

    const uint2 item = worklist[tile_idx];
    const uint e = item.x;
    const uint pos = item.y;
    const uint end = exp_offsets[e + 1u];
    const uint cnt = min(32u, end - pos);

    const uint total_pairs = p.m * p.top_k;
    const int K = (int)p.d;
    const int N = (int)p.moe_ff;
    const ulong exp_w_off = (ulong)e * (ulong)p.moe_ff * (ulong)p.d;
    const ulong exp_s_off = (ulong)e * (ulong)p.moe_ff;

    threadgroup float tg_act[8][512];

    constexpr auto desc_full = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_full, execution_simdgroup> op;

    auto tA  = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(sorted_x_i8), dextents<int32_t, 2>(K, (int)(total_pairs + 32u)));
    auto tBg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(gate_w + exp_w_off), dextents<int32_t, 2>(K, N));
    auto tBu = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(up_w + exp_w_off), dextents<int32_t, 2>(K, N));

    auto sA  = tA.template slice<dynamic_extent, SG_M>(0, (int)pos);
    auto sBg = tBg.template slice<dynamic_extent, SG_N>(0, (int)block_n);
    auto cT = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sBg), int32_t>();
    op.run(sA, sBg, cT);

    const bool is_canon = q4_nax_is_canonical_ct<2, 4>(cT, simd_lane);
    const ushort r0 = (ushort)(((simd_lane >> 1) & 3u) | ((simd_lane >> 2) & 4u));
    const ushort c0 = (ushort)(((simd_lane & 1u) << 2) | (simd_lane & 8u));
    const uint16_t cap = min(cT.get_capacity(), MAX_COOP_CAP);

    const float xs_lane = (simd_lane < cnt) ? sorted_x_scales[(ulong)(pos + simd_lane)] : 0.0f;
    const float wsg_lo = gate_s[exp_s_off + (ulong)(block_n + simd_lane)];
    const float wsg_hi = gate_s[exp_s_off + (ulong)(block_n + simd_lane + 32u)];

    float act[MAX_COOP_CAP];
    if (is_canon) {
        const float xs0 = simd_shuffle(xs_lane, r0);
        const float xs1 = simd_shuffle(xs_lane, r0 + 8u);
        const float xs2 = simd_shuffle(xs_lane, r0 + 16u);
        const float xs3 = simd_shuffle(xs_lane, r0 + 24u);
        #pragma clang loop unroll(full)
        for (uint16_t nc = 0u; nc < 4u; ++nc) {
            const float ws_src = (nc < 2u) ? wsg_lo : wsg_hi;
            const ushort col_base = c0 + (ushort)((nc & 1u) * 16u);
            const uint16_t b0 = nc * 8u;
            const uint16_t b1 = 32u + nc * 8u;
            #pragma clang loop unroll(full)
            for (uint16_t q = 0u; q < 4u; ++q) {
                const float w = simd_shuffle(ws_src, col_base + q);
                act[b0 + q]      = fast_silu(float(cT[b0 + q])      * (xs0 * w));
                act[b0 + 4u + q] = fast_silu(float(cT[b0 + 4u + q]) * (xs1 * w));
                act[b1 + q]      = fast_silu(float(cT[b1 + q])      * (xs2 * w));
                act[b1 + 4u + q] = fast_silu(float(cT[b1 + 4u + q]) * (xs3 * w));
            }
        }

        auto sBu = tBu.template slice<dynamic_extent, SG_N>(0, (int)block_n);
        op.run(sA, sBu, cT);

        const float wsu_lo = up_s[exp_s_off + (ulong)(block_n + simd_lane)];
        const float wsu_hi = up_s[exp_s_off + (ulong)(block_n + simd_lane + 32u)];
        #pragma clang loop unroll(full)
        for (uint16_t nc = 0u; nc < 4u; ++nc) {
            const float ws_src = (nc < 2u) ? wsu_lo : wsu_hi;
            const ushort col_base = c0 + (ushort)((nc & 1u) * 16u);
            const uint16_t b0 = nc * 8u;
            const uint16_t b1 = 32u + nc * 8u;
            #pragma clang loop unroll(full)
            for (uint16_t q = 0u; q < 4u; ++q) {
                const float w = simd_shuffle(ws_src, col_base + q);
                act[b0 + q]      *= float(cT[b0 + q])      * (xs0 * w);
                act[b0 + 4u + q] *= float(cT[b0 + 4u + q]) * (xs1 * w);
                act[b1 + q]      *= float(cT[b1 + q])      * (xs2 * w);
                act[b1 + 4u + q] *= float(cT[b1 + 4u + q]) * (xs3 * w);
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cap; ++i) {
            const bool valid = cT.is_valid_element(i);
            auto idx = cT.get_multidimensional_index(i);
            const ushort r = valid ? (ushort)idx[1] : 0u;
            const ushort c = valid ? (ushort)idx[0] : 0u;
            const float xs_v = simd_shuffle(xs_lane, r);
            const float w_v = (c < 32u) ? simd_shuffle(wsg_lo, c & 31u) : simd_shuffle(wsg_hi, c & 31u);
            act[i] = valid ? fast_silu(float(cT[i]) * (xs_v * w_v)) : 0.0f;
        }
        auto sBu = tBu.template slice<dynamic_extent, SG_N>(0, (int)block_n);
        op.run(sA, sBu, cT);
        const float wsu_lo = up_s[exp_s_off + (ulong)(block_n + simd_lane)];
        const float wsu_hi = up_s[exp_s_off + (ulong)(block_n + simd_lane + 32u)];
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cap; ++i) {
            const bool valid = cT.is_valid_element(i);
            auto idx = cT.get_multidimensional_index(i);
            const ushort r = valid ? (ushort)idx[1] : 0u;
            const ushort c = valid ? (ushort)idx[0] : 0u;
            const float xs_v = simd_shuffle(xs_lane, r);
            const float w_v = (c < 32u) ? simd_shuffle(wsu_lo, c & 31u) : simd_shuffle(wsu_hi, c & 31u);
            if (valid) act[i] *= float(cT[i]) * (xs_v * w_v);
        }
    }

    const uint local_col = simd_lane * 8u;
    const uint col_tg0 = block_n + (uint)c0;
    for (uint pass = 0u; pass < 4u; ++pass) {
        const uint m_base = pass * 8u;
        if (m_base >= cnt) break;
        const uint sub_cnt = min(8u, cnt - m_base);

        if (is_canon) {
            if ((uint)r0 < sub_cnt) {
                const uint16_t r_off = ((pass & 2u) != 0u ? 32u : 0u) + ((pass & 1u) != 0u ? 4u : 0u);
                #pragma clang loop unroll(full)
                for (uint16_t nc = 0u; nc < 4u; ++nc) {
                    const uint16_t bi = r_off + nc * 8u;
                    *reinterpret_cast<threadgroup float4*>(&tg_act[(uint)r0][col_tg0 + (uint)nc * 16u]) =
                        float4(act[bi + 0u], act[bi + 1u], act[bi + 2u], act[bi + 3u]);
                }
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cap; ++i) {
                if (cT.is_valid_element(i)) {
                    auto idx = cT.get_multidimensional_index(i);
                    const uint r = (uint)idx[1];
                    const uint c = (uint)idx[0];
                    if (r >= m_base && r < m_base + sub_cnt) {
                        tg_act[r - m_base][block_n + c] = act[i];
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint rl = simd_id;
        if (rl < sub_cnt) {
            const float4 a0 = *reinterpret_cast<threadgroup const float4*>(&tg_act[rl][local_col]);
            const float4 a1 = *reinterpret_cast<threadgroup const float4*>(&tg_act[rl][local_col + 4u]);
            const float4 b0 = *reinterpret_cast<threadgroup const float4*>(&tg_act[rl][256u + local_col]);
            const float4 b1 = *reinterpret_cast<threadgroup const float4*>(&tg_act[rl][256u + local_col + 4u]);
            float v0[8] = {
                a0.x * hadamard_sign_f32(local_col + 0u, p.seed),
                a0.y * hadamard_sign_f32(local_col + 1u, p.seed),
                a0.z * hadamard_sign_f32(local_col + 2u, p.seed),
                a0.w * hadamard_sign_f32(local_col + 3u, p.seed),
                a1.x * hadamard_sign_f32(local_col + 4u, p.seed),
                a1.y * hadamard_sign_f32(local_col + 5u, p.seed),
                a1.z * hadamard_sign_f32(local_col + 6u, p.seed),
                a1.w * hadamard_sign_f32(local_col + 7u, p.seed),
            };
            float v1[8] = {
                b0.x * hadamard_sign_f32(256u + local_col + 0u, p.seed),
                b0.y * hadamard_sign_f32(256u + local_col + 1u, p.seed),
                b0.z * hadamard_sign_f32(256u + local_col + 2u, p.seed),
                b0.w * hadamard_sign_f32(256u + local_col + 3u, p.seed),
                b1.x * hadamard_sign_f32(256u + local_col + 4u, p.seed),
                b1.y * hadamard_sign_f32(256u + local_col + 5u, p.seed),
                b1.z * hadamard_sign_f32(256u + local_col + 6u, p.seed),
                b1.w * hadamard_sign_f32(256u + local_col + 7u, p.seed),
            };
            fwht256_in_register(v0, simd_lane);
            fwht256_in_register(v1, simd_lane);
            const float m0 = max(max(max(fabs(v0[0]), fabs(v0[1])), max(fabs(v0[2]), fabs(v0[3]))),
                                 max(max(fabs(v0[4]), fabs(v0[5])), max(fabs(v0[6]), fabs(v0[7]))));
            const float m1 = max(max(max(fabs(v1[0]), fabs(v1[1])), max(fabs(v1[2]), fabs(v1[3]))),
                                 max(max(fabs(v1[4]), fabs(v1[5])), max(fabs(v1[6]), fabs(v1[7]))));
            const float amax = simd_max(max(m0, m1));
            const float scale = amax / 127.0f;
            const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const uint dst_row = pos + m_base + rl;
            const ulong dst_off = (ulong)dst_row * 512ul + (ulong)local_col;
            *reinterpret_cast<device char4*>(sorted_act_i8 + dst_off) = char4(
                (char)clamp(rint(v0[0] * inv_scale), -127.0f, 127.0f),
                (char)clamp(rint(v0[1] * inv_scale), -127.0f, 127.0f),
                (char)clamp(rint(v0[2] * inv_scale), -127.0f, 127.0f),
                (char)clamp(rint(v0[3] * inv_scale), -127.0f, 127.0f));
            *reinterpret_cast<device char4*>(sorted_act_i8 + dst_off + 4u) = char4(
                (char)clamp(rint(v0[4] * inv_scale), -127.0f, 127.0f),
                (char)clamp(rint(v0[5] * inv_scale), -127.0f, 127.0f),
                (char)clamp(rint(v0[6] * inv_scale), -127.0f, 127.0f),
                (char)clamp(rint(v0[7] * inv_scale), -127.0f, 127.0f));
            *reinterpret_cast<device char4*>(sorted_act_i8 + dst_off + 256u) = char4(
                (char)clamp(rint(v1[0] * inv_scale), -127.0f, 127.0f),
                (char)clamp(rint(v1[1] * inv_scale), -127.0f, 127.0f),
                (char)clamp(rint(v1[2] * inv_scale), -127.0f, 127.0f),
                (char)clamp(rint(v1[3] * inv_scale), -127.0f, 127.0f));
            *reinterpret_cast<device char4*>(sorted_act_i8 + dst_off + 260u) = char4(
                (char)clamp(rint(v1[4] * inv_scale), -127.0f, 127.0f),
                (char)clamp(rint(v1[5] * inv_scale), -127.0f, 127.0f),
                (char)clamp(rint(v1[6] * inv_scale), -127.0f, 127.0f),
                (char)clamp(rint(v1[7] * inv_scale), -127.0f, 127.0f));
            if (simd_lane == 0u) {
                sorted_act_scales[(ulong)dst_row] = scale;
            }
        }
        if (pass < 3u && m_base + 8u < cnt) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// HINT8-PC Grouped MoE Down Projection: static BLOCK_K=256 `mode::multiply_accumulate` across double-buffered
// `tg_a[2]` (ZERO `float acc[64]` array, ZERO K-loop dequant, single epilogue dequant + `half4` store!).
// Grid: (ceil(D / 256), num_tiles, 1), TG: (128, 1, 1).
kernel void qwen4_moe_grouped_down_w8a8_nax_pc(
    device const int8_t* sorted_act_i8     [[buffer(0)]],
    device const float* sorted_act_scales  [[buffer(1)]],
    device const uint* exp_offsets         [[buffer(2)]],
    device const uint2* worklist           [[buffer(3)]],
    device const int8_t* down_w            [[buffer(4)]],
    device const float* down_s             [[buffer(5)]],
    device half* sorted_down               [[buffer(6)]],
    constant MoeExpertParams& p            [[buffer(7)]],
    uint2 tg_id                            [[threadgroup_position_in_grid]],
    uint simd_lane                         [[thread_index_in_simdgroup]],
    uint simd_id                           [[simdgroup_index_in_threadgroup]])
{
    constexpr int SG_M = 32;
    constexpr int SG_N = 64;
    constexpr int BLOCK_K = 256;

    const uint tile_idx = tg_id.y;
    if (tile_idx >= exp_offsets[p.num_experts + 1u]) return;
    if (tg_id.x * 256u >= p.d) return;
    const uint block_n = tg_id.x * 256u + simd_id * 64u;

    const uint2 item = worklist[tile_idx];
    const uint e = item.x;
    const uint pos = item.y;
    const uint end = exp_offsets[e + 1u];
    const uint cnt = min(32u, end - pos);

    const int K = (int)p.moe_ff;
    const int N = (int)p.d;
    const ulong exp_w_off = (ulong)e * (ulong)p.d * (ulong)p.moe_ff;
    const ulong exp_s_off = (ulong)e * (ulong)p.d;

    union MoeDownTgA {
        uint4 u4[2][32 * 16];
        int8_t i8[2][32 * 256];
    };
    threadgroup MoeDownTgA tg_a;

    constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, BLOCK_K, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    constexpr auto desc_mac = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, BLOCK_K, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroup> op_mul;
    mpp::tensor_ops::matmul2d<desc_mac, execution_simdgroup> op_mac;

    auto tA_tg0 = tensor<threadgroup int8_t, extents<int32_t, BLOCK_K, SG_M>, tensor_inline>(
        tg_a.i8[0], extents<int32_t, BLOCK_K, SG_M>());
    auto tA_tg1 = tensor<threadgroup int8_t, extents<int32_t, BLOCK_K, SG_M>, tensor_inline>(
        tg_a.i8[1], extents<int32_t, BLOCK_K, SG_M>());
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(down_w + exp_w_off), dextents<int32_t, 2>(K, N));

    auto sB0 = tB.template slice<BLOCK_K, SG_N>(0, (int)min(block_n, p.d - 64u));
    auto cT = op_mul.template get_destination_cooperative_tensor<decltype(tA_tg0), decltype(sB0), int32_t>();

    const uint tid = simd_id * 32u + simd_lane;
    const uint st_c4 = tid & 15u;
    const uint st_r0 = tid >> 4;
    const ulong k_u4 = (ulong)(p.moe_ff >> 4);
    device const uint4* sa_u4 = reinterpret_cast<device const uint4*>(sorted_act_i8);
    const bool active_sg = (block_n < p.d);

    if (p.ff_blocks > 0u) {
        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < 4u; ++rr) {
            const uint r = st_r0 + rr * 8u;
            tg_a.u4[0][r * 16u + st_c4] = (r < cnt) ? sa_u4[(ulong)(pos + r) * k_u4 + (ulong)st_c4] : uint4(0u);
        }
    }

    for (uint g = 0u; g < p.ff_blocks; ++g) {
        const uint cur = g & 1u;
        const uint nxt = cur ^ 1u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint4 next_v[4];
        if (g + 1u < p.ff_blocks) {
            const ulong next_k0_u4 = (ulong)((g + 1u) * 16u);
            #pragma clang loop unroll(full)
            for (uint rr = 0u; rr < 4u; ++rr) {
                const uint r = st_r0 + rr * 8u;
                next_v[rr] = (r < cnt) ? sa_u4[(ulong)(pos + r) * k_u4 + next_k0_u4 + (ulong)st_c4] : uint4(0u);
            }
        }

        if (active_sg) {
            const int k0 = (int)(g * 256u);
            auto sB = tB.template slice<BLOCK_K, SG_N>(k0, (int)block_n);
            if (g == 0u) {
                op_mul.run(tA_tg0, sB, cT);
            } else if (cur == 0u) {
                op_mac.run(tA_tg0, sB, cT);
            } else {
                op_mac.run(tA_tg1, sB, cT);
            }
        }

        if (g + 1u < p.ff_blocks) {
            #pragma clang loop unroll(full)
            for (uint rr = 0u; rr < 4u; ++rr) {
                const uint r = st_r0 + rr * 8u;
                tg_a.u4[nxt][r * 16u + st_c4] = next_v[rr];
            }
        }
    }

    if (!active_sg) return;
    const float xs_lane = (simd_lane < cnt) ? sorted_act_scales[(ulong)(pos + simd_lane)] : 0.0f;
    const float ws_lo = down_s[exp_s_off + (ulong)(block_n + simd_lane)];
    const float ws_hi = down_s[exp_s_off + (ulong)(block_n + simd_lane + 32u)];

    if (q4_nax_is_canonical_ct<2, 4>(cT, simd_lane)) {
        const ushort r0 = (ushort)(((simd_lane >> 1) & 3u) | ((simd_lane >> 2) & 4u));
        const ushort c0 = (ushort)(((simd_lane & 1u) << 2) | (simd_lane & 8u));
        const float xs0 = simd_shuffle(xs_lane, r0);
        const float xs1 = simd_shuffle(xs_lane, r0 + 8u);
        const float xs2 = simd_shuffle(xs_lane, r0 + 16u);
        const float xs3 = simd_shuffle(xs_lane, r0 + 24u);
        const ulong d_u = (ulong)p.d;
        const ulong col0 = (ulong)(block_n + (uint)c0);
        const bool ok0 = (uint)r0 < cnt;
        const bool ok1 = (uint)r0 + 8u < cnt;
        const bool ok2 = (uint)r0 + 16u < cnt;
        const bool ok3 = (uint)r0 + 24u < cnt;
        device half* out0 = sorted_down + (ulong)(pos + (uint)r0) * d_u + col0;
        device half* out1 = out0 + 8u * d_u;
        device half* out2 = out0 + 16u * d_u;
        device half* out3 = out0 + 24u * d_u;
        #pragma clang loop unroll(full)
        for (uint16_t nc = 0u; nc < 4u; ++nc) {
            const float ws_src = (nc < 2u) ? ws_lo : ws_hi;
            const ushort col_base = c0 + (ushort)((nc & 1u) * 16u);
            const uint16_t b0 = nc * 8u;
            const uint16_t b1 = 32u + nc * 8u;
            const uint co = (uint)nc * 16u;
            const float4 wv = float4(
                simd_shuffle(ws_src, col_base + 0u),
                simd_shuffle(ws_src, col_base + 1u),
                simd_shuffle(ws_src, col_base + 2u),
                simd_shuffle(ws_src, col_base + 3u));
            if (block_n + (uint)c0 + co + 3u < p.d) {
                if (ok0) *reinterpret_cast<device half4*>(out0 + co) = half4(float4(float(cT[b0 + 0u]), float(cT[b0 + 1u]), float(cT[b0 + 2u]), float(cT[b0 + 3u])) * (xs0 * wv));
                if (ok1) *reinterpret_cast<device half4*>(out1 + co) = half4(float4(float(cT[b0 + 4u]), float(cT[b0 + 5u]), float(cT[b0 + 6u]), float(cT[b0 + 7u])) * (xs1 * wv));
                if (ok2) *reinterpret_cast<device half4*>(out2 + co) = half4(float4(float(cT[b1 + 0u]), float(cT[b1 + 1u]), float(cT[b1 + 2u]), float(cT[b1 + 3u])) * (xs2 * wv));
                if (ok3) *reinterpret_cast<device half4*>(out3 + co) = half4(float4(float(cT[b1 + 4u]), float(cT[b1 + 5u]), float(cT[b1 + 6u]), float(cT[b1 + 7u])) * (xs3 * wv));
            }
        }
        return;
    }

    const uint16_t cap = cT.get_capacity();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cap; ++i) {
        const bool valid = cT.is_valid_element(i);
        auto idx = cT.get_multidimensional_index(i);
        const ushort r = valid ? (ushort)idx[1] : 0u;
        const ushort c = valid ? (ushort)idx[0] : 0u;
        const float xs_v = simd_shuffle(xs_lane, r);
        const float ws_v = (c < 32u) ? simd_shuffle(ws_lo, c & 31u) : simd_shuffle(ws_hi, c & 31u);
        if (valid && (uint)r < cnt && block_n + (uint)c < p.d) {
            sorted_down[(ulong)(pos + (uint)r) * (ulong)p.d + (ulong)(block_n + (uint)c)] = half(float(cT[i]) * (xs_v * ws_v));
        }
    }
}
#endif

// Baseline non-NAX Grouped MoE HINT8 gate+up+SiLU*up (for Apple7..Apple9 fallback).
kernel void qwen4_moe_grouped_gate_up_silu_h8(
    device const float* x_rot       [[buffer(0)]],
    device const uint* exp_offsets  [[buffer(1)]],
    device const uint* sorted_slots [[buffer(2)]],
    device const char* gate_w       [[buffer(3)]],
    device const float* gate_s      [[buffer(4)]],
    device const char* up_w         [[buffer(5)]],
    device const float* up_s        [[buffer(6)]],
    device float* sorted_act        [[buffer(7)]],
    constant MoeExpertParams& p     [[buffer(8)]],
    uint2 tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg_id.x * 4u + simd_id;
    const uint e = tg_id.y;
    if (row >= p.moe_ff || e >= p.num_experts) return;

    const uint start = exp_offsets[e];
    const uint end = exp_offsets[e + 1u];
    if (start >= end) return;

    const ulong exp_w_base = (ulong)e * (ulong)p.moe_ff * (ulong)p.d;
    const ulong exp_s_base = (ulong)e * (ulong)p.moe_ff;
    const float sc_g = gate_s[exp_s_base + (ulong)row];
    const float sc_u = up_s[exp_s_base + (ulong)row];
    device const uint4* gw = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)row * (ulong)p.d);
    device const uint4* uw = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)row * (ulong)p.d);
    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;

    for (uint pos = start; pos < end; ++pos) {
        const uint tok = sorted_slots[pos] / p.top_k;
        device const float4* xm = reinterpret_cast<device const float4*>(x_rot + (ulong)tok * (ulong)p.d);
        float ag = 0.0f, au = 0.0f;
        for (uint g = 0u; g < p.d_blocks; g += 2u) {
            const uint bg = g + blk_half;
            if (bg < p.d_blocks) {
                const uint x_off = (bg << 6) + (lane_in_blk << 2);
                const float4 xv0 = xm[x_off], xv1 = xm[x_off + 1u], xv2 = xm[x_off + 2u], xv3 = xm[x_off + 3u];
                const uint w_idx = (bg << 4) + lane_in_blk;
                ag += dot_f32x16_u4(xv0, xv1, xv2, xv3, gw[w_idx]);
                au += dot_f32x16_u4(xv0, xv1, xv2, xv3, uw[w_idx]);
            }
        }
        const float fg = simd_reduce_sum_xor(ag) * sc_g;
        const float fu = simd_reduce_sum_xor(au) * sc_u;
        if (simd_lane == 0u) sorted_act[(ulong)pos * (ulong)p.moe_ff + (ulong)row] = fast_silu(fg) * fu;
    }
}

// Baseline non-NAX Grouped MoE HINT8-PC down projection (writes FP16 `sorted_down`).
kernel void qwen4_moe_grouped_down_h8(
    device const float* sorted_act_rot [[buffer(0)]],
    device const uint* exp_offsets     [[buffer(1)]],
    device const char* down_w          [[buffer(2)]],
    device const float* down_s         [[buffer(3)]],
    device half* sorted_down           [[buffer(4)]],
    constant MoeExpertParams& p        [[buffer(5)]],
    uint2 tg_id                        [[threadgroup_position_in_grid]],
    uint simd_lane                     [[thread_index_in_simdgroup]],
    uint simd_id                       [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg_id.x * 4u + simd_id;
    const uint e = tg_id.y;
    if (row >= p.d || e >= p.num_experts) return;

    const uint start = exp_offsets[e];
    const uint end = exp_offsets[e + 1u];
    if (start >= end) return;

    const ulong exp_w_base = (ulong)e * (ulong)p.d * (ulong)p.moe_ff;
    const float sc = down_s[(ulong)e * (ulong)p.d + (ulong)row];
    device const uint4* dw = reinterpret_cast<device const uint4*>(down_w + exp_w_base + (ulong)row * (ulong)p.moe_ff);
    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;

    for (uint pos = start; pos < end; ++pos) {
        device const float4* am = reinterpret_cast<device const float4*>(sorted_act_rot + (ulong)pos * (ulong)p.moe_ff);
        float acc = 0.0f;
        for (uint g = 0u; g < p.ff_blocks; g += 2u) {
            const uint bg = g + blk_half;
            if (bg < p.ff_blocks) {
                const uint x_off = (bg << 6) + (lane_in_blk << 2);
                const float4 xv0 = am[x_off], xv1 = am[x_off + 1u], xv2 = am[x_off + 2u], xv3 = am[x_off + 3u];
                const uint w_idx = (bg << 4) + lane_in_blk;
                acc += dot_f32x16_u4(xv0, xv1, xv2, xv3, dw[w_idx]);
            }
        }
        const float val = simd_reduce_sum_xor(acc) * sc;
        if (simd_lane == 0u) sorted_down[(ulong)pos * (ulong)p.d + (ulong)row] = half(val);
    }
}

#if QWEN4_HAS_MPP_NAX
// Unpacks a 32x128 (`SG_N x SUB_K`) NF4 tile for one SIMDgroup into its private `b_tile[32][128]` slice.
// 32 lanes = 8 rows x 4 `uint4` chunks (64 consecutive packed bytes/row -> 128 unpacked int8s/row).
static inline void unpack_sg_nf4_32x128(
    device const uchar* w_packed,
    ulong exp_w_off,
    uint block_n,
    uint n_limit,
    uint packed_k,
    uint k_start,
    uint simd_lane,
    threadgroup int8_t (&b_tile)[32][128])
{
    const uint r_local = simd_lane >> 2;
    const uint c_chunk = simd_lane & 3u;
    const ulong k_byte = (ulong)(k_start >> 1) + (ulong)(c_chunk * 16u);
    #pragma clang loop unroll(full)
    for (uint r_base = 0u; r_base < 32u; r_base += 8u) {
        const uint r = r_base + r_local;
        const uint gr = block_n + r;
        const uint4 w4 = (gr < n_limit)
            ? *reinterpret_cast<device const uint4*>(w_packed + exp_w_off + (ulong)gr * (ulong)packed_k + k_byte)
            : uint4(0u);
        unpack_nf4_u4_to_tg_i8(w4, &b_tile[r][c_chunk * 32u]);
    }
}

// HINT4L (NF4_I8 B256) W4A8 NAX Grouped MoE Gate + Up + SiLU*Up (per-row `sorted_x_scales`, indirect dispatch slot 1).
// Grid: (ceil(moe_ff / 128), num_tiles, 1), TG: (128, 1, 1).
kernel void qwen4_moe_grouped_gate_up_silu_w4a8_nax(
    device const int8_t* sorted_x_i8    [[buffer(0)]], // [M * top_k + 32, D]
    device const float* sorted_x_scales [[buffer(1)]], // [M * top_k] per-row
    device const uint* exp_offsets      [[buffer(2)]], // [E + 2] (exp_offsets[E+1] = num_tiles)
    device const uint2* worklist        [[buffer(3)]], // [num_tiles] (e, pos)
    device const uchar* gate_w          [[buffer(4)]], // [E, moe_ff, D / 2] packed NF4
    device const float* gate_s          [[buffer(5)]], // [E, d_blocks, moe_ff]
    device const uchar* up_w            [[buffer(6)]], // [E, moe_ff, D / 2] packed NF4
    device const float* up_s            [[buffer(7)]], // [E, d_blocks, moe_ff]
    device float* sorted_act            [[buffer(8)]], // [M * top_k, moe_ff]
    constant MoeExpertParams& p         [[buffer(9)]],
    uint2 tg_id                         [[threadgroup_position_in_grid]],
    uint simd_lane                      [[thread_index_in_simdgroup]],
    uint simd_id                        [[simdgroup_index_in_threadgroup]])
{
    constexpr int SG_M = 32;
    constexpr int SG_N = 32;
    constexpr int SUB_K = 128;
    constexpr uint16_t MAX_COOP_CAP = 32u;

    const uint tile_idx = tg_id.y;
    if (tile_idx >= exp_offsets[p.num_experts + 1u]) return;
    const uint block_n = tg_id.x * 128u + simd_id * 32u;
    if (block_n >= p.moe_ff) return;

    threadgroup int8_t b_tile[4][32][128];

    const uint2 item = worklist[tile_idx];
    const uint e = item.x;
    const uint pos = item.y;
    const uint end = exp_offsets[e + 1u];
    const uint cnt = min(32u, end - pos);

    const uint total_pairs = p.m * p.top_k;
    const int K = (int)p.d;
    const uint packed_k = p.d >> 1;
    const ulong exp_w_off = (ulong)e * (ulong)p.moe_ff * (ulong)packed_k;
    const ulong exp_s_off = (ulong)e * (ulong)p.d_blocks * (ulong)p.moe_ff;

    constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, SUB_K, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, SUB_K, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroup> op_mul;
    mpp::tensor_ops::matmul2d<desc_acc, execution_simdgroup> op_acc;

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(sorted_x_i8), dextents<int32_t, 2>(K, (int)(total_pairs + 32u)));
    auto tB = tensor<threadgroup int8_t, extents<int32_t, SUB_K, SG_N>, tensor_inline>(
        &b_tile[simd_id][0][0], extents<int32_t, SUB_K, SG_N>());

    auto sA0 = tA.template slice<SUB_K, SG_M>(0, 0);
    auto cT = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB), int32_t>();
    const uint16_t cap = min(cT.get_capacity(), MAX_COOP_CAP);

    const float xs_lane = (simd_lane < cnt) ? sorted_x_scales[pos + simd_lane] : 0.0f;

    float acc_g[MAX_COOP_CAP];
    float acc_u[MAX_COOP_CAP];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < MAX_COOP_CAP; ++i) {
        acc_g[i] = 0.0f;
        acc_u[i] = 0.0f;
    }

    for (uint g = 0u; g < p.d_blocks; ++g) {
        const ulong ws_base = exp_s_off + (ulong)g * (ulong)p.moe_ff + (ulong)block_n;
        const float wsg_lane = gate_s[ws_base + simd_lane];
        const float wsu_lane = up_s[ws_base + simd_lane];

        const uint k0 = g * 256u;
        const uint k1 = k0 + 128u;
        auto sAk0 = tA.template slice<SUB_K, SG_M>((int)k0, (int)pos);
        auto sAk1 = tA.template slice<SUB_K, SG_M>((int)k1, (int)pos);

        unpack_sg_nf4_32x128(gate_w, exp_w_off, block_n, p.moe_ff, packed_k, k0, simd_lane, b_tile[simd_id]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        op_mul.run(sAk0, tB, cT);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        unpack_sg_nf4_32x128(gate_w, exp_w_off, block_n, p.moe_ff, packed_k, k1, simd_lane, b_tile[simd_id]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        op_acc.run(sAk1, tB, cT);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cap; ++i) {
            const bool valid = cT.is_valid_element(i);
            auto idx = cT.get_multidimensional_index(i);
            const ushort r = valid ? (ushort)idx[1] : 0u;
            const ushort c = valid ? (ushort)idx[0] : 0u;
            const float xs_v  = simd_shuffle(xs_lane, r);
            const float wsg_v = simd_shuffle(wsg_lane, c);
            if (valid) acc_g[i] = fma(float(cT[i]), xs_v * wsg_v, acc_g[i]);
        }

        unpack_sg_nf4_32x128(up_w, exp_w_off, block_n, p.moe_ff, packed_k, k0, simd_lane, b_tile[simd_id]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        op_mul.run(sAk0, tB, cT);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        unpack_sg_nf4_32x128(up_w, exp_w_off, block_n, p.moe_ff, packed_k, k1, simd_lane, b_tile[simd_id]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        op_acc.run(sAk1, tB, cT);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cap; ++i) {
            const bool valid = cT.is_valid_element(i);
            auto idx = cT.get_multidimensional_index(i);
            const ushort r = valid ? (ushort)idx[1] : 0u;
            const ushort c = valid ? (ushort)idx[0] : 0u;
            const float xs_v  = simd_shuffle(xs_lane, r);
            const float wsu_v = simd_shuffle(wsu_lane, c);
            if (valid) acc_u[i] = fma(float(cT[i]), xs_v * wsu_v, acc_u[i]);
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cap; ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint r = (uint)idx[1];
            const uint c = (uint)idx[0];
            if (r < cnt && block_n + c < p.moe_ff) {
                sorted_act[(ulong)(pos + r) * (ulong)p.moe_ff + (ulong)(block_n + c)] = fast_silu(acc_g[i]) * acc_u[i];
            }
        }
    }
}

// HINT4L (NF4_I8 B256) W4A8 NAX Grouped MoE Down Projection (per-row `sorted_act_scales`, indirect dispatch slot 2: 256 cols/TG).
// Grid: (ceil(D / 256), num_tiles, 1), TG: (128, 1, 1).
kernel void qwen4_moe_grouped_down_w4a8_nax(
    device const int8_t* sorted_act_i8     [[buffer(0)]], // [M * top_k + 32, moe_ff]
    device const float* sorted_act_scales  [[buffer(1)]], // [M * top_k] per-row
    device const uint* exp_offsets         [[buffer(2)]], // [E + 2]
    device const uint2* worklist           [[buffer(3)]], // [num_tiles]
    device const uchar* down_w             [[buffer(4)]], // [E, D, moe_ff / 2] packed NF4
    device const float* down_s             [[buffer(5)]], // [E, ff_blocks, D]
    device half* sorted_down               [[buffer(6)]], // [M * top_k, D] FP16
    constant MoeExpertParams& p            [[buffer(7)]],
    uint2 tg_id                            [[threadgroup_position_in_grid]],
    uint simd_lane                         [[thread_index_in_simdgroup]],
    uint simd_id                           [[simdgroup_index_in_threadgroup]])
{
    constexpr int SG_M = 32;
    constexpr int SG_N = 32;
    constexpr int SUB_K = 128;
    constexpr uint16_t MAX_COOP_CAP = 32u;

    const uint tile_idx = tg_id.y;
    if (tile_idx >= exp_offsets[p.num_experts + 1u]) return;
    if (tg_id.x * 256u >= p.d) return;

    threadgroup int8_t b_tile[4][32][128];

    const uint2 item = worklist[tile_idx];
    const uint e = item.x;
    const uint pos = item.y;
    const uint end = exp_offsets[e + 1u];
    const uint cnt = min(32u, end - pos);

    const uint total_pairs = p.m * p.top_k;
    const int K = (int)p.moe_ff;
    const uint packed_k = p.moe_ff >> 1;
    const ulong exp_w_off = (ulong)e * (ulong)p.d * (ulong)packed_k;
    const ulong exp_s_off = (ulong)e * (ulong)p.ff_blocks * (ulong)p.d;

    constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, SUB_K, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, SUB_K, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroup> op_mul;
    mpp::tensor_ops::matmul2d<desc_acc, execution_simdgroup> op_acc;

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(sorted_act_i8), dextents<int32_t, 2>(K, (int)(total_pairs + 32u)));
    auto tB = tensor<threadgroup int8_t, extents<int32_t, SUB_K, SG_N>, tensor_inline>(
        &b_tile[simd_id][0][0], extents<int32_t, SUB_K, SG_N>());

    auto sA0 = tA.template slice<SUB_K, SG_M>(0, 0);
    auto cT = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB), int32_t>();
    const uint16_t cap = min(cT.get_capacity(), MAX_COOP_CAP);

    const float xs_lane = (simd_lane < cnt) ? sorted_act_scales[pos + simd_lane] : 0.0f;

    for (uint sub_n = 0u; sub_n < 2u; ++sub_n) {
        const uint block_n = tg_id.x * 256u + simd_id * 64u + sub_n * 32u;
        if (block_n >= p.d) break;

        float acc[MAX_COOP_CAP];
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < MAX_COOP_CAP; ++i) acc[i] = 0.0f;

        for (uint g = 0u; g < p.ff_blocks; ++g) {
            const float ws_lane = (block_n + simd_lane < p.d)
                ? down_s[exp_s_off + (ulong)g * (ulong)p.d + (ulong)(block_n + simd_lane)]
                : 0.0f;

            const uint k0 = g * 256u;
            const uint k1 = k0 + 128u;
            auto sAk0 = tA.template slice<SUB_K, SG_M>((int)k0, (int)pos);
            auto sAk1 = tA.template slice<SUB_K, SG_M>((int)k1, (int)pos);

            unpack_sg_nf4_32x128(down_w, exp_w_off, block_n, p.d, packed_k, k0, simd_lane, b_tile[simd_id]);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            op_mul.run(sAk0, tB, cT);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            unpack_sg_nf4_32x128(down_w, exp_w_off, block_n, p.d, packed_k, k1, simd_lane, b_tile[simd_id]);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            op_acc.run(sAk1, tB, cT);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cap; ++i) {
                const bool valid = cT.is_valid_element(i);
                auto idx = cT.get_multidimensional_index(i);
                const ushort r = valid ? (ushort)idx[1] : 0u;
                const ushort c = valid ? (ushort)idx[0] : 0u;
                const float xs_v = simd_shuffle(xs_lane, r);
                const float ws_v = simd_shuffle(ws_lane, c);
                if (valid) acc[i] = fma(float(cT[i]), xs_v * ws_v, acc[i]);
            }
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const uint r = (uint)idx[1];
                const uint c = (uint)idx[0];
                if (r < cnt && block_n + c < p.d) {
                    sorted_down[(ulong)(pos + r) * (ulong)p.d + (ulong)(block_n + c)] = half(acc[i]);
                }
            }
        }
    }
}
#endif

// Baseline non-NAX Grouped MoE HINT4L gate+up+SiLU*up (for Apple7..Apple9 fallback).
kernel void qwen4_moe_grouped_gate_up_silu_h4l(
    device const float* x_rot       [[buffer(0)]],
    device const uint* exp_offsets  [[buffer(1)]],
    device const uint* sorted_slots [[buffer(2)]],
    device const uchar* gate_w      [[buffer(3)]],
    device const float* gate_s      [[buffer(4)]],
    device const uchar* up_w        [[buffer(5)]],
    device const float* up_s        [[buffer(6)]],
    device float* sorted_act        [[buffer(7)]],
    constant MoeExpertParams& p     [[buffer(8)]],
    uint2 tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg_id.x * 4u + simd_id;
    const uint e = tg_id.y;
    if (row >= p.moe_ff || e >= p.num_experts) return;

    const uint start = exp_offsets[e];
    const uint end = exp_offsets[e + 1u];
    if (start >= end) return;

    const ulong packed_d = (ulong)(p.d >> 1);
    const ulong exp_w_base = (ulong)e * (ulong)p.moe_ff * packed_d;
    const ulong exp_s_base = (ulong)e * (ulong)p.d_blocks * (ulong)p.moe_ff;
    device const uint4* gw = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)row * packed_d);
    device const uint4* uw = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)row * packed_d);
    const uint lane_in_blk = simd_lane & 7u;
    const uint blk_q = simd_lane >> 3;

    for (uint pos = start; pos < end; ++pos) {
        const uint tok = sorted_slots[pos] / p.top_k;
        device const float4* xm = reinterpret_cast<device const float4*>(x_rot + (ulong)tok * (ulong)p.d);
        float ag = 0.0f, au = 0.0f;
        for (uint g = 0u; g < p.d_blocks; g += 4u) {
            const uint bg = g + blk_q;
            if (bg < p.d_blocks) {
                const uint w_idx = (bg << 3) + lane_in_blk;
                const uint x_off = (bg << 6) + (lane_in_blk << 3);
                const ulong s_off = exp_s_base + (ulong)bg * (ulong)p.moe_ff + (ulong)row;
                const uint4 wg = gw[w_idx];
                const uint4 wu = uw[w_idx];
                float dg = 0.0f, du = 0.0f;
                { const float4 xv0 = xm[x_off + 0u], xv1 = xm[x_off + 1u]; dg += dot_f32x8_nf4_u32(xv0, xv1, wg.x); du += dot_f32x8_nf4_u32(xv0, xv1, wu.x); }
                { const float4 xv0 = xm[x_off + 2u], xv1 = xm[x_off + 3u]; dg += dot_f32x8_nf4_u32(xv0, xv1, wg.y); du += dot_f32x8_nf4_u32(xv0, xv1, wu.y); }
                { const float4 xv0 = xm[x_off + 4u], xv1 = xm[x_off + 5u]; dg += dot_f32x8_nf4_u32(xv0, xv1, wg.z); du += dot_f32x8_nf4_u32(xv0, xv1, wu.z); }
                { const float4 xv0 = xm[x_off + 6u], xv1 = xm[x_off + 7u]; dg += dot_f32x8_nf4_u32(xv0, xv1, wg.w); du += dot_f32x8_nf4_u32(xv0, xv1, wu.w); }
                ag = fma(dg, gate_s[s_off], ag);
                au = fma(du, up_s[s_off], au);
            }
        }
        const float fg = simd_reduce_sum_xor(ag);
        const float fu = simd_reduce_sum_xor(au);
        if (simd_lane == 0u) sorted_act[(ulong)pos * (ulong)p.moe_ff + (ulong)row] = fast_silu(fg) * fu;
    }
}

// Baseline non-NAX Grouped MoE HINT4L down projection (writes FP16 `sorted_down`).
kernel void qwen4_moe_grouped_down_h4l(
    device const float* sorted_act_rot [[buffer(0)]],
    device const uint* exp_offsets     [[buffer(1)]],
    device const uchar* down_w         [[buffer(2)]],
    device const float* down_s         [[buffer(3)]],
    device half* sorted_down           [[buffer(4)]],
    constant MoeExpertParams& p        [[buffer(5)]],
    uint2 tg_id                        [[threadgroup_position_in_grid]],
    uint simd_lane                     [[thread_index_in_simdgroup]],
    uint simd_id                       [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg_id.x * 4u + simd_id;
    const uint e = tg_id.y;
    if (row >= p.d || e >= p.num_experts) return;

    const uint start = exp_offsets[e];
    const uint end = exp_offsets[e + 1u];
    if (start >= end) return;

    const ulong packed_ff = (ulong)(p.moe_ff >> 1);
    const ulong exp_w_base = (ulong)e * (ulong)p.d * packed_ff;
    const ulong exp_s_base = (ulong)e * (ulong)p.ff_blocks * (ulong)p.d;
    device const uint4* dw = reinterpret_cast<device const uint4*>(down_w + exp_w_base + (ulong)row * packed_ff);
    const uint lane_in_blk = simd_lane & 7u;
    const uint blk_q = simd_lane >> 3;

    for (uint pos = start; pos < end; ++pos) {
        device const float4* am = reinterpret_cast<device const float4*>(sorted_act_rot + (ulong)pos * (ulong)p.moe_ff);
        float acc = 0.0f;
        for (uint g = 0u; g < p.ff_blocks; g += 4u) {
            const uint bg = g + blk_q;
            if (bg < p.ff_blocks) {
                const uint w_idx = (bg << 3) + lane_in_blk;
                const uint x_off = (bg << 6) + (lane_in_blk << 3);
                acc = fma(dot_f32x32_nf4_u4(am, x_off, dw[w_idx]),
                          down_s[exp_s_base + (ulong)bg * (ulong)p.d + (ulong)row], acc);
            }
        }
        const float val = simd_reduce_sum_xor(acc);
        if (simd_lane == 0u) sorted_down[(ulong)pos * (ulong)p.d + (ulong)row] = half(val);
    }
}

// Vectorized Fused MoE Gather-Reduce (`half4` `sorted_down`) + HyperConnection residual inject!
// Grid: (ceil(D / 4), M, 1), TG: (min(256, ceil(D / 4)), 1, 1).
kernel void qwen4_moe_gather_reduce_hc_inject_f16(
    device const half* sorted_down    [[buffer(0)]],
    device const uint* slot_to_sorted [[buffer(1)]],
    device const float* topk_w        [[buffer(2)]],
    device const float* sh_down_out   [[buffer(3)]],
    device const float* sh_gate       [[buffer(4)]],
    device const float* hc_inject     [[buffer(5)]],
    device float* hyper               [[buffer(6)]],
    constant MoeExpertParams& p       [[buffer(7)]],
    uint2 gid                         [[thread_position_in_grid]])
{
    const uint col = gid.x * 4u;
    const uint m = gid.y;
    if (col >= p.d || m >= p.m) return;

    const ulong base = (ulong)m * (ulong)(p.hc_count * p.d);
    const ulong ibase = (ulong)m * (ulong)p.hc_count;
    if (col + 3u < p.d) {
        float4 acc = float4(sh_gate[m]) * *reinterpret_cast<device const float4*>(sh_down_out + (ulong)m * (ulong)p.d + (ulong)col);
        const uint slot_base = m * p.top_k;
        for (uint k = 0u; k < p.top_k; ++k) {
            const uint s_pos = slot_to_sorted[slot_base + k];
            const float w = topk_w[slot_base + k];
            const half4 sd = *reinterpret_cast<device const half4*>(sorted_down + (ulong)s_pos * (ulong)p.d + (ulong)col);
            acc = fma(float4(w), float4(sd), acc);
        }
        for (uint c = 0u; c < p.hc_count; ++c) {
            device float4* hp = reinterpret_cast<device float4*>(hyper + base + (ulong)c * (ulong)p.d + (ulong)col);
            *hp = fma(float4(hc_inject[ibase + c]), acc, *hp);
        }
    } else {
        for (uint j = col; j < p.d && j < col + 4u; ++j) {
            float acc = sh_gate[m] * sh_down_out[(ulong)m * (ulong)p.d + (ulong)j];
            for (uint k = 0u; k < p.top_k; ++k) {
                const uint slot = m * p.top_k + k;
                const uint s_pos = slot_to_sorted[slot];
                acc += topk_w[slot] * float(sorted_down[(ulong)s_pos * (ulong)p.d + (ulong)j]);
            }
            for (uint c = 0u; c < p.hc_count; ++c) {
                hyper[base + (ulong)c * (ulong)p.d + (ulong)j] += hc_inject[ibase + c] * acc;
            }
        }
    }
}

// Vectorized FP16-Hyper variant of `qwen4_moe_gather_reduce_hc_inject_f16` (`half4` RMW on FP16 `hyper_buf`!).
kernel void qwen4_moe_gather_reduce_hc_inject_f16_hyper(
    device const half* sorted_down    [[buffer(0)]],
    device const uint* slot_to_sorted [[buffer(1)]],
    device const float* topk_w        [[buffer(2)]],
    device const float* sh_down_out   [[buffer(3)]],
    device const float* sh_gate       [[buffer(4)]],
    device const float* hc_inject     [[buffer(5)]],
    device half* hyper                [[buffer(6)]],
    constant MoeExpertParams& p       [[buffer(7)]],
    uint2 gid                         [[thread_position_in_grid]])
{
    const uint col = gid.x * 4u;
    const uint m = gid.y;
    if (col >= p.d || m >= p.m) return;

    const ulong base = (ulong)m * (ulong)(p.hc_count * p.d);
    const ulong ibase = (ulong)m * (ulong)p.hc_count;
    if (col + 3u < p.d) {
        float4 acc = float4(sh_gate[m]) * *reinterpret_cast<device const float4*>(sh_down_out + (ulong)m * (ulong)p.d + (ulong)col);
        const uint slot_base = m * p.top_k;
        for (uint k = 0u; k < p.top_k; ++k) {
            const uint s_pos = slot_to_sorted[slot_base + k];
            const float w = topk_w[slot_base + k];
            const half4 sd = *reinterpret_cast<device const half4*>(sorted_down + (ulong)s_pos * (ulong)p.d + (ulong)col);
            acc = fma(float4(w), float4(sd), acc);
        }
        for (uint c = 0u; c < p.hc_count; ++c) {
            device half4* hp = reinterpret_cast<device half4*>(hyper + base + (ulong)c * (ulong)p.d + (ulong)col);
            const float4 nv = fma(float4(hc_inject[ibase + c]), acc, float4(*hp));
            *hp = half4(clamp(nv, float4(-65504.0f), float4(65504.0f)));
        }
    } else {
        for (uint j = col; j < p.d && j < col + 4u; ++j) {
            float acc = sh_gate[m] * sh_down_out[(ulong)m * (ulong)p.d + (ulong)j];
            for (uint k = 0u; k < p.top_k; ++k) {
                const uint slot = m * p.top_k + k;
                const uint s_pos = slot_to_sorted[slot];
                acc += topk_w[slot] * float(sorted_down[(ulong)s_pos * (ulong)p.d + (ulong)j]);
            }
            for (uint c = 0u; c < p.hc_count; ++c) {
                const ulong idx = base + (ulong)c * (ulong)p.d + (ulong)j;
                hyper[idx] = half(clamp(float(hyper[idx]) + hc_inject[ibase + c] * acc, -65504.0f, 65504.0f));
            }
        }
    }
}

// ============================================================================
// 6. QSA (Qwen Sparse Attention) Prep with 3D Interleaved M-RoPE, Indexer & SDPA
// ============================================================================

static inline uint select_mrope_pos(
    uint pair_idx, uint half_rot, uint3 pos_thw,
    uint sec_t, uint sec_h, uint sec_w, uint mrope_interleaved)
{
    if (sec_t + sec_h + sec_w == half_rot) {
        if (mrope_interleaved != 0u) {
            const uint rem = pair_idx % 3u;
            if (rem == 1u && pair_idx < 3u * sec_h) return pos_thw.y;
            if (rem == 2u && pair_idx < 3u * sec_w) return pos_thw.z;
            return pos_thw.x;
        } else {
            if (pair_idx < sec_t) return pos_thw.x;
            if (pair_idx < sec_t + sec_h) return pos_thw.y;
            return pos_thw.z;
        }
    }
    return pos_thw.x;
}

struct QsaPrepParams {
    uint seq_len;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint rotary_dim;
    uint pos_offset;
    float rope_theta;
    float eps;
    uint use_mrope;
    uint mrope_interleaved;
    uint mrope_sec_t;
    uint mrope_sec_h;
    uint mrope_sec_w;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

kernel void qwen4_qsa_prep_q_bf16(
    device const float* q_gate  [[buffer(0)]],
    device const ushort* q_norm [[buffer(1)]],
    device float* q_out         [[buffer(2)]],
    device float* gate_out      [[buffer(3)]],
    device const uint* pos_thw  [[buffer(4)]], // [seq_len * 3] when use_mrope != 0
    constant QsaPrepParams& p   [[buffer(5)]],
    uint2 tg_id                 [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]])
{
    const uint h = tg_id.x;
    const uint m = tg_id.y;
    if (h >= p.n_heads || m >= p.seq_len) return;

    const ulong src_base = ((ulong)m * (ulong)p.n_heads + (ulong)h) * (ulong)(2u * p.head_dim);
    const ulong dst_base = ((ulong)m * (ulong)p.n_heads + (ulong)h) * (ulong)p.head_dim;

    float sq = 0.0f;
    for (uint i = simd_lane; i < p.head_dim; i += 32u) {
        const float qv = q_gate[src_base + i];
        sq += qv * qv;
        gate_out[dst_base + i] = q_gate[src_base + p.head_dim + i];
    }
    sq = simd_sum(sq);
    const float inv_rms = rsqrt(sq / (float)p.head_dim + p.eps);

    const uint half_r = p.rotary_dim >> 1;
    const uint scalar_pos = p.pos_offset + m;
    const uint3 thw = (p.use_mrope != 0u)
        ? uint3(pos_thw[m * 3u + 0u], pos_thw[m * 3u + 1u], pos_thw[m * 3u + 2u])
        : uint3(scalar_pos, scalar_pos, scalar_pos);
    const float log_theta = log(p.rope_theta);
    const float inv_rdim = 1.0f / (float)p.rotary_dim;

    for (uint i = simd_lane; i < half_r; i += 32u) {
        const float x0 = q_gate[src_base + i] * inv_rms * bf16_to_f32(q_norm[i]);
        const float x1 = q_gate[src_base + half_r + i] * inv_rms * bf16_to_f32(q_norm[half_r + i]);
        const uint p_i = (p.use_mrope != 0u)
            ? select_mrope_pos(i, half_r, thw, p.mrope_sec_t, p.mrope_sec_h, p.mrope_sec_w, p.mrope_interleaved)
            : scalar_pos;
        const float freq = exp(-((float)(2u * i) * inv_rdim) * log_theta);
        const float ang = (float)p_i * freq;
        const float c = cos(ang);
        const float s = sin(ang);
        q_out[dst_base + i] = x0 * c - x1 * s;
        q_out[dst_base + half_r + i] = x0 * s + x1 * c;
    }
    for (uint i = p.rotary_dim + simd_lane; i < p.head_dim; i += 32u) {
        q_out[dst_base + i] = q_gate[src_base + i] * inv_rms * bf16_to_f32(q_norm[i]);
    }
}

kernel void qwen4_qsa_prep_k_bf16(
    device float* k             [[buffer(0)]],
    device const ushort* k_norm [[buffer(1)]],
    device const uint* pos_thw  [[buffer(2)]],
    constant QsaPrepParams& p   [[buffer(3)]],
    uint2 tg_id                 [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]])
{
    const uint h = tg_id.x;
    const uint m = tg_id.y;
    if (h >= p.n_kv_heads || m >= p.seq_len) return;

    const ulong base = ((ulong)m * (ulong)p.n_kv_heads + (ulong)h) * (ulong)p.head_dim;
    float sq = 0.0f;
    for (uint i = simd_lane; i < p.head_dim; i += 32u) {
        const float kv = k[base + i];
        sq += kv * kv;
    }
    sq = simd_sum(sq);
    const float inv_rms = rsqrt(sq / (float)p.head_dim + p.eps);

    const uint half_r = p.rotary_dim >> 1;
    const uint scalar_pos = p.pos_offset + m;
    const uint3 thw = (p.use_mrope != 0u)
        ? uint3(pos_thw[m * 3u + 0u], pos_thw[m * 3u + 1u], pos_thw[m * 3u + 2u])
        : uint3(scalar_pos, scalar_pos, scalar_pos);
    const float log_theta = log(p.rope_theta);
    const float inv_rdim = 1.0f / (float)p.rotary_dim;

    for (uint i = simd_lane; i < half_r; i += 32u) {
        const float x0 = k[base + i] * inv_rms * bf16_to_f32(k_norm[i]);
        const float x1 = k[base + half_r + i] * inv_rms * bf16_to_f32(k_norm[half_r + i]);
        const uint p_i = (p.use_mrope != 0u)
            ? select_mrope_pos(i, half_r, thw, p.mrope_sec_t, p.mrope_sec_h, p.mrope_sec_w, p.mrope_interleaved)
            : scalar_pos;
        const float freq = exp(-((float)(2u * i) * inv_rdim) * log_theta);
        const float ang = (float)p_i * freq;
        const float c = cos(ang);
        const float s = sin(ang);
        k[base + i] = x0 * c - x1 * s;
        k[base + half_r + i] = x0 * s + x1 * c;
    }
    for (uint i = p.rotary_dim + simd_lane; i < p.head_dim; i += 32u) {
        k[base + i] = k[base + i] * inv_rms * bf16_to_f32(k_norm[i]);
    }
}

struct QsaIndexerParams {
    uint seq_len;
    uint idx_n_heads;
    uint idx_head_dim;
    uint rotary_dim;
    uint compress_ratio;
    uint block_topk;
    uint pos_offset;
    uint kv_len;
    uint first_blk;
    uint num_new_blks;
    float rope_theta;
    float eps;
    uint rope_pos_offset;
    uint use_mrope;
    uint mrope_interleaved;
    uint mrope_sec_t;
    uint mrope_sec_h;
    uint mrope_sec_w;
    uint _pad0;
    uint _pad1;
};

kernel void qwen4_qsa_indexer_prep(
    device const float* idx_qk   [[buffer(0)]],
    device const ushort* q_norm  [[buffer(1)]],
    device float* iq_out         [[buffer(2)]],
    device half* raw_k_cache     [[buffer(3)]],
    device const uint* pos_thw   [[buffer(4)]],
    constant QsaIndexerParams& p [[buffer(5)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint simd_lane               [[thread_index_in_simdgroup]])
{
    const uint h = tg_id.x;
    const uint m = tg_id.y;
    if (h > p.idx_n_heads || m >= p.seq_len) return;

    const uint stride = (p.idx_n_heads + 1u) * p.idx_head_dim;
    const ulong src_base = (ulong)m * (ulong)stride + (ulong)h * (ulong)p.idx_head_dim;

    if (h == p.idx_n_heads) {
        const ulong dst_base = (ulong)(p.pos_offset + m) * (ulong)p.idx_head_dim;
        for (uint i = simd_lane; i < p.idx_head_dim; i += 32u) {
            raw_k_cache[dst_base + i] = half(idx_qk[src_base + i]);
        }
        return;
    }

    const ulong dst_base = ((ulong)m * (ulong)p.idx_n_heads + (ulong)h) * (ulong)p.idx_head_dim;
    float sq = 0.0f;
    for (uint i = simd_lane; i < p.idx_head_dim; i += 32u) {
        const float v = idx_qk[src_base + i];
        sq += v * v;
    }
    sq = simd_sum(sq);
    const float inv_rms = rsqrt(sq / (float)p.idx_head_dim + p.eps);

    const uint half_r = p.rotary_dim >> 1;
    const uint scalar_pos = p.rope_pos_offset + m;
    const uint3 thw = (p.use_mrope != 0u)
        ? uint3(pos_thw[m * 3u + 0u], pos_thw[m * 3u + 1u], pos_thw[m * 3u + 2u])
        : uint3(scalar_pos, scalar_pos, scalar_pos);
    const float log_theta = log(p.rope_theta);
    const float inv_rdim = 1.0f / (float)p.rotary_dim;

    for (uint i = simd_lane; i < half_r; i += 32u) {
        const float x0 = idx_qk[src_base + i] * inv_rms * bf16_to_f32(q_norm[i]);
        const float x1 = idx_qk[src_base + half_r + i] * inv_rms * bf16_to_f32(q_norm[half_r + i]);
        const uint p_i = (p.use_mrope != 0u)
            ? select_mrope_pos(i, half_r, thw, p.mrope_sec_t, p.mrope_sec_h, p.mrope_sec_w, p.mrope_interleaved)
            : scalar_pos;
        const float freq = exp(-((float)(2u * i) * inv_rdim) * log_theta);
        const float ang = (float)p_i * freq;
        const float c = cos(ang);
        const float s = sin(ang);
        iq_out[dst_base + i] = x0 * c - x1 * s;
        iq_out[dst_base + half_r + i] = x0 * s + x1 * c;
    }
    for (uint i = p.rotary_dim + simd_lane; i < p.idx_head_dim; i += 32u) {
        iq_out[dst_base + i] = idx_qk[src_base + i] * inv_rms * bf16_to_f32(q_norm[i]);
    }
}

kernel void qwen4_qsa_update_block_keys(
    device const half* raw_k_cache [[buffer(0)]],
    device const ushort* k_norm    [[buffer(1)]],
    device half* block_k_cache     [[buffer(2)]],
    constant QsaIndexerParams& p   [[buffer(3)]],
    uint bi                        [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]])
{
    if (bi >= p.num_new_blks) return;
    const uint blk = p.first_blk + bi;
    const uint r = p.compress_ratio;
    const uint hd = p.idx_head_dim;
    const float inv_r = 1.0f / (float)r;

    float pooled[8];
    float sq = 0.0f;
    uint k_idx = 0u;
    for (uint i = simd_lane; i < hd; i += 32u) {
        float acc = 0.0f;
        for (uint t = 0u; t < r; ++t) {
            acc += float(raw_k_cache[(ulong)(bi * r + t) * (ulong)hd + (ulong)i]);
        }
        const float m_val = acc * inv_r;
        pooled[k_idx++] = m_val;
        sq += m_val * m_val;
    }
    sq = simd_sum(sq);
    const float inv_rms = rsqrt(sq / (float)hd + p.eps);

    threadgroup float s_norm[256];
    k_idx = 0u;
    for (uint i = simd_lane; i < hd; i += 32u) {
        s_norm[i] = pooled[k_idx++] * inv_rms * bf16_to_f32(k_norm[i]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint half_r = p.rotary_dim >> 1;
    const float pos_f = (float)(blk * r);
    const float log_theta = log(p.rope_theta);
    const float inv_rdim = 1.0f / (float)p.rotary_dim;
    const ulong dst_base = (ulong)blk * (ulong)hd;

    for (uint i = simd_lane; i < half_r; i += 32u) {
        const float x0 = s_norm[i];
        const float x1 = s_norm[half_r + i];
        const float freq = exp(-((float)(2u * i) * inv_rdim) * log_theta);
        const float ang = pos_f * freq;
        const float c = cos(ang);
        const float s = sin(ang);
        block_k_cache[dst_base + i] = half(x0 * c - x1 * s);
        block_k_cache[dst_base + half_r + i] = half(x0 * s + x1 * c);
    }
    for (uint i = p.rotary_dim + simd_lane; i < hd; i += 32u) {
        block_k_cache[dst_base + i] = half(s_norm[i]);
    }
}

kernel void qwen4_copy_f16_rows(
    device const half* src [[buffer(0)]],
    device half* dst       [[buffer(1)]],
    constant uint4& p      [[buffer(2)]], // x=src_row_off, y=dst_row_off, z=n_rows, w=row_elems
    uint2 tg_id            [[threadgroup_position_in_grid]],
    uint tid               [[thread_index_in_threadgroup]])
{
    const uint r = tg_id.y;
    if (r >= p.z) return;
    const ulong src_base = (ulong)(p.x + r) * (ulong)p.w;
    const ulong dst_base = (ulong)(p.y + r) * (ulong)p.w;
    for (uint i = tid; i < p.w; i += 32u) {
        dst[dst_base + i] = src[src_base + i];
    }
}

kernel void qwen4_qsa_score_blocks(
    device const float* iq         [[buffer(0)]],
    device const half* block_k     [[buffer(1)]],
    device float* scores           [[buffer(2)]],
    constant QsaIndexerParams& p   [[buffer(3)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint blk = tg_id.x * 4u + simd_id;
    const uint m = tg_id.y;
    const uint max_complete = p.kv_len / p.compress_ratio;
    if (blk >= max_complete || m >= p.seq_len) return;

    const uint n_complete = (p.pos_offset + m + 1u) / p.compress_ratio;
    if (blk >= n_complete) {
        if (simd_lane == 0u) scores[(ulong)m * (ulong)max_complete + (ulong)blk] = -FLT_MAX;
        return;
    }

    const uint hd = p.idx_head_dim;
    device const half* bk = block_k + (ulong)blk * (ulong)hd;
    if (hd == 128u && p.idx_n_heads == 4u) {
        const float4 b4 = float4(*reinterpret_cast<device const half4*>(bk + simd_lane * 4u));
        const ulong q_row_base = (ulong)m * 512ul + (ulong)(simd_lane * 4u);
        const float4 q0 = *reinterpret_cast<device const float4*>(iq + q_row_base + 0ul);
        const float4 q1 = *reinterpret_cast<device const float4*>(iq + q_row_base + 128ul);
        const float4 q2 = *reinterpret_cast<device const float4*>(iq + q_row_base + 256ul);
        const float4 q3 = *reinterpret_cast<device const float4*>(iq + q_row_base + 384ul);
        const float d0 = simd_sum(dot(q0, b4));
        const float d1 = simd_sum(dot(q1, b4));
        const float d2 = simd_sum(dot(q2, b4));
        const float d3 = simd_sum(dot(q3, b4));
        if (simd_lane == 0u) {
            const float total = max(d0, 0.0f) + max(d1, 0.0f) + max(d2, 0.0f) + max(d3, 0.0f);
            scores[(ulong)m * (ulong)max_complete + (ulong)blk] = total * rsqrt(128.0f);
        }
        return;
    }
    float total = 0.0f;
    for (uint h = 0u; h < p.idx_n_heads; ++h) {
        device const float* qh = iq + ((ulong)m * (ulong)p.idx_n_heads + (ulong)h) * (ulong)hd;
        float dot_h = 0.0f;
        for (uint i = simd_lane; i < hd; i += 32u) {
            dot_h += qh[i] * float(bk[i]);
        }
        dot_h = simd_sum(dot_h);
        if (dot_h > 0.0f) total += dot_h;
    }
    if (simd_lane == 0u) {
        scores[(ulong)m * (ulong)max_complete + (ulong)blk] = total * rsqrt((float)hd);
    }
}

// Batched QSA Indexer Block Scoring for M = 2..8 verify (hd == 128, idx_n_heads == 4):
// Loads each `block_k[blk]` ONCE as a vectorized `half4` and scores all M queries x 4 heads!
// Grid: (ceil(max_complete / 4), 1, 1), TG: (128, 1, 1).
kernel void qwen4_qsa_score_blocks_batched_hd128(
    device const float* iq         [[buffer(0)]],
    device const half* block_k     [[buffer(1)]],
    device float* scores           [[buffer(2)]],
    constant QsaIndexerParams& p   [[buffer(3)]],
    uint tg_x                      [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint blk = tg_x * 4u + simd_id;
    const uint max_complete = p.kv_len / p.compress_ratio;
    if (blk >= max_complete) return;

    const float4 b4 = float4(*reinterpret_cast<device const half4*>(block_k + (ulong)blk * 128ul + (ulong)(simd_lane * 4u)));
    const float inv_sqrt = rsqrt(128.0f);

    for (uint m = 0u; m < p.seq_len; ++m) {
        const uint n_complete = (p.pos_offset + m + 1u) / p.compress_ratio;
        if (blk >= n_complete) {
            if (simd_lane == 0u) scores[(ulong)m * (ulong)max_complete + (ulong)blk] = -FLT_MAX;
            continue;
        }
        const ulong q_row_base = (ulong)m * 512ul + (ulong)(simd_lane * 4u);
        const float4 q0 = *reinterpret_cast<device const float4*>(iq + q_row_base + 0ul);
        const float4 q1 = *reinterpret_cast<device const float4*>(iq + q_row_base + 128ul);
        const float4 q2 = *reinterpret_cast<device const float4*>(iq + q_row_base + 256ul);
        const float4 q3 = *reinterpret_cast<device const float4*>(iq + q_row_base + 384ul);
        const float d0 = simd_sum(dot(q0, b4));
        const float d1 = simd_sum(dot(q1, b4));
        const float d2 = simd_sum(dot(q2, b4));
        const float d3 = simd_sum(dot(q3, b4));
        if (simd_lane == 0u) {
            const float total = max(d0, 0.0f) + max(d1, 0.0f) + max(d2, 0.0f) + max(d3, 0.0f);
            scores[(ulong)m * (ulong)max_complete + (ulong)blk] = total * inv_sqrt;
        }
    }
}

#if QWEN4_HAS_MPP_NAX
// Tiled FP16 NAX QSA Indexer Block Scoring: `iq[M, idx_hd] @ block_k[B, idx_hd]^T` with fused ReLU-sum
// across `idx_n_heads` and 2x causal upper-triangle early-out!
// Tile: BM=32 queries x BN=64 blocks x BK=128 (4 independent per-SG 16x32x128 NAX tiles).
// Grid: (ceil(max_complete / 64), ceil(seq_len / 32), 1), TG: (128, 1, 1).
struct QsaScoreNaxShared {
    half k_tile[64][128];
    half q_tile[32][128];
};

kernel void qwen4_qsa_score_blocks_nax(
    device const float* iq         [[buffer(0)]],
    device const half* block_k     [[buffer(1)]],
    device float* scores           [[buffer(2)]],
    constant QsaIndexerParams& p   [[buffer(3)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint max_complete = p.kv_len / p.compress_ratio;
    const uint blk_base = tg_id.x * 64u;
    const uint m_base = tg_id.y * 32u;
    if (blk_base >= max_complete || m_base >= p.seq_len) return;

    const uint last_m = min(p.seq_len, m_base + 32u) - 1u;
    const uint max_n_complete = (p.pos_offset + last_m + 1u) / p.compress_ratio;

    // Causal upper-triangle early-out: every (m, blk) in this 32x64 tile has blk >= n_complete!
    if (blk_base >= max_n_complete) {
        const uint lid = simd_id * 32u + simd_lane;
        const uint m_end = min(p.seq_len, m_base + 32u);
        const uint blk_end = min(max_complete, blk_base + 64u);
        const uint cols = blk_end - blk_base;
        const uint rows = m_end - m_base;
        const uint total = rows * cols;
        for (uint idx = lid; idx < total; idx += 128u) {
            const uint r = idx / cols;
            const uint c = idx - r * cols;
            scores[(ulong)(m_base + r) * (ulong)max_complete + (ulong)(blk_base + c)] = -FLT_MAX;
        }
        return;
    }

    threadgroup QsaScoreNaxShared sh;
    const uint hd = p.idx_head_dim;

    // 1. Load K tile [64, 128] FP16 ONCE and reuse across all `idx_n_heads`!
    for (uint r = simd_id; r < 64u; r += 4u) {
        const uint blk = blk_base + r;
        threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.k_tile[r]);
        if (blk < max_complete && hd == 128u) {
            device const half4* src4 = reinterpret_cast<device const half4*>(block_k + (ulong)blk * 128ul);
            dst4[simd_lane] = src4[simd_lane];
        } else if (blk < max_complete) {
            const ulong base = (ulong)blk * (ulong)hd;
            for (uint d = simd_lane; d < 128u; d += 32u) {
                sh.k_tile[r][d] = (d < hd) ? block_k[base + d] : half(0.0h);
            }
        } else {
            dst4[simd_lane] = half4(0.0h);
        }
    }

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;

    auto tQ = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.q_tile[0][0], dextents<int32_t, 2>(128, 32));
    auto tK = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.k_tile[0][0], dextents<int32_t, 2>(128, 64));
    const int sg_m = (int)((simd_id >> 1) * 16u);
    const int sg_n = (int)((simd_id & 1u) * 32u);
    auto sQ = tQ.template slice<128, 16>(0, sg_m);
    auto sK = tK.template slice<128, 32>(0, sg_n);
    auto cT = op.template get_destination_cooperative_tensor<decltype(sQ), decltype(sK), float>();
    constexpr uint16_t MAX_COOP_CAP = 32u;
    const uint16_t cap = min(cT.get_capacity(), MAX_COOP_CAP);

    float total_acc[MAX_COOP_CAP];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < MAX_COOP_CAP; ++i) total_acc[i] = 0.0f;

    // 2. Accumulate ReLU(iq_h @ block_k^T) across all indexer heads
    for (uint h = 0u; h < p.idx_n_heads; ++h) {
        for (uint r = simd_id; r < 32u; r += 4u) {
            const uint gm = m_base + r;
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.q_tile[r]);
            if (gm < p.seq_len && hd == 128u) {
                device const float4* src4 = reinterpret_cast<device const float4*>(
                    iq + ((ulong)gm * (ulong)p.idx_n_heads + (ulong)h) * 128ul);
                dst4[simd_lane] = half4(src4[simd_lane]);
            } else if (gm < p.seq_len) {
                const ulong base = ((ulong)gm * (ulong)p.idx_n_heads + (ulong)h) * (ulong)hd;
                for (uint d = simd_lane; d < 128u; d += 32u) {
                    sh.q_tile[r][d] = (d < hd) ? half(iq[base + d]) : half(0.0h);
                }
            } else {
                dst4[simd_lane] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(sQ, sK, cT);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                total_acc[i] += max(0.0f, cT[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_sqrt_hd = rsqrt((float)hd);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cap; ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint gm = m_base + (uint)sg_m + (uint)idx[1];
            const uint gblk = blk_base + (uint)sg_n + (uint)idx[0];
            if (gm < p.seq_len && gblk < max_complete) {
                const uint n_complete = (p.pos_offset + gm + 1u) / p.compress_ratio;
                scores[(ulong)gm * (ulong)max_complete + (ulong)gblk] =
                    (gblk < n_complete) ? (total_acc[i] * inv_sqrt_hd) : -FLT_MAX;
            }
        }
    }
}
#endif

static inline uint q4_float_to_ord(float f) {
    const uint bits = as_type<uint>(f);
    return ((bits & 0x80000000u) != 0u) ? (~bits) : (bits ^ 0x80000000u);
}

static inline uint q4_tg256_prefix_excl(
    uint val,
    threadgroup uint (&sg_tot)[8],
    uint simd_lane,
    uint simd_id)
{
    const uint sg_ex = simd_prefix_exclusive_sum(val);
    const uint sg_sum = simd_sum(val);
    if (simd_lane == 0u) sg_tot[simd_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        const uint v = (simd_lane < 8u) ? sg_tot[simd_lane] : 0u;
        const uint ex = simd_prefix_exclusive_sum(v);
        if (simd_lane < 8u) sg_tot[simd_lane] = ex;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sg_tot[simd_id] + sg_ex;
}

// Fast SIMD-prefix-sum Monotonic-Order QSA Block Top-K Selection!
// - For n_complete <= 8192 (up to 32K ctx): reads `scores` ONCE into registers `ord_reg[32]` (6x less mem traffic!),
//   4-bank histogram (4x less TG atomic contention), 10-instruction parallel SIMD suffix sum (zero tid==0 serial loop!),
//   and strictly monotonic ascending `sel_blocks` compaction (sequential DRAM/L2 KV cache streaming!).
// - For n_complete > 8192: streaming fallback with identical parallel SIMD suffix sum + monotonic output.
kernel void qwen4_qsa_select_topk(
    device const float* scores   [[buffer(0)]],
    device uint* sel_blocks      [[buffer(1)]],
    device uint* num_selected    [[buffer(2)]],
    constant QsaIndexerParams& p [[buffer(3)]],
    uint m                       [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    if (m >= p.seq_len) return;

    const uint max_complete = p.kv_len / p.compress_ratio;
    const uint n_complete = (p.pos_offset + m + 1u) / p.compress_ratio;
    const uint K = p.block_topk;
    const uint max_out = K + 1u;
    device uint* out_b = sel_blocks + (ulong)m * (ulong)max_out;

    if (n_complete <= K) {
        for (uint b = tid; b < n_complete; b += 256u) {
            out_b[b] = b;
        }
        if (tid == 0u) {
            out_b[n_complete] = n_complete;
            num_selected[m] = n_complete + 1u;
        }
        return;
    }

    device const float* sc = scores + (ulong)m * (ulong)max_complete;
    threadgroup atomic_uint hist[4][256];
    threadgroup uint sg_tot[8];
    threadgroup uint target_prefix;
    threadgroup uint need_in_bucket;

    const uint bank = simd_id & 3u;
    const uint chunk = (n_complete + 255u) / 256u;
    const uint b_start = tid * chunk;
    const uint b_end = min(b_start + chunk, n_complete);
    const uint n_local = (b_start < b_end) ? (b_end - b_start) : 0u;

    uint prefix_val = 0u;
    uint remaining_k = K;

    if (chunk <= 32u) {
        uint ord_reg[32];
        for (uint i = 0u; i < n_local; ++i) {
            ord_reg[i] = q4_float_to_ord(sc[b_start + i]);
        }

        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint shift = 24u - pass * 8u;
            const uint mask = (pass == 0u) ? 0u : (~0u << (32u - pass * 8u));
            atomic_store_explicit(&hist[0][tid], 0u, memory_order_relaxed);
            atomic_store_explicit(&hist[1][tid], 0u, memory_order_relaxed);
            atomic_store_explicit(&hist[2][tid], 0u, memory_order_relaxed);
            atomic_store_explicit(&hist[3][tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint i = 0u; i < n_local; ++i) {
                const uint ord = ord_reg[i];
                if ((ord & mask) == prefix_val) {
                    const uint bin = (ord >> shift) & 0xFFu;
                    atomic_fetch_add_explicit(&hist[bank][bin], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Parallel descending suffix sum across all 256 bins (bin = 255 - tid)
            const uint desc_bin = 255u - tid;
            const uint c = atomic_load_explicit(&hist[0][desc_bin], memory_order_relaxed)
                         + atomic_load_explicit(&hist[1][desc_bin], memory_order_relaxed)
                         + atomic_load_explicit(&hist[2][desc_bin], memory_order_relaxed)
                         + atomic_load_explicit(&hist[3][desc_bin], memory_order_relaxed);
            const uint prev_exc = q4_tg256_prefix_excl(c, sg_tot, simd_lane, simd_id);
            const uint tot_inc = prev_exc + c;
            if (prev_exc < remaining_k && tot_inc >= remaining_k) {
                target_prefix = prefix_val | (desc_bin << shift);
                need_in_bucket = remaining_k - prev_exc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            prefix_val = target_prefix;
            remaining_k = need_in_bucket;
        }

        // Monotonic ascending compaction (ZERO atomics!)
        uint my_gt = 0u;
        uint my_eq = 0u;
        for (uint i = 0u; i < n_local; ++i) {
            const uint ord = ord_reg[i];
            if (ord > prefix_val) my_gt++;
            else if (ord == prefix_val) my_eq++;
        }
        const uint eq_off = q4_tg256_prefix_excl(my_eq, sg_tot, simd_lane, simd_id);
        uint eq_take = (eq_off < remaining_k) ? min(my_eq, remaining_k - eq_off) : 0u;
        const uint my_sel = my_gt + eq_take;
        uint dst = q4_tg256_prefix_excl(my_sel, sg_tot, simd_lane, simd_id);

        for (uint i = 0u; i < n_local; ++i) {
            const uint ord = ord_reg[i];
            if (ord > prefix_val) {
                if (dst < K) out_b[dst++] = b_start + i;
            } else if (ord == prefix_val && eq_take > 0u) {
                if (dst < K) out_b[dst++] = b_start + i;
                eq_take--;
            }
        }
    } else {
        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint shift = 24u - pass * 8u;
            const uint mask = (pass == 0u) ? 0u : (~0u << (32u - pass * 8u));
            atomic_store_explicit(&hist[0][tid], 0u, memory_order_relaxed);
            atomic_store_explicit(&hist[1][tid], 0u, memory_order_relaxed);
            atomic_store_explicit(&hist[2][tid], 0u, memory_order_relaxed);
            atomic_store_explicit(&hist[3][tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint b = b_start; b < b_end; ++b) {
                const uint ord = q4_float_to_ord(sc[b]);
                if ((ord & mask) == prefix_val) {
                    const uint bin = (ord >> shift) & 0xFFu;
                    atomic_fetch_add_explicit(&hist[bank][bin], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint desc_bin = 255u - tid;
            const uint c = atomic_load_explicit(&hist[0][desc_bin], memory_order_relaxed)
                         + atomic_load_explicit(&hist[1][desc_bin], memory_order_relaxed)
                         + atomic_load_explicit(&hist[2][desc_bin], memory_order_relaxed)
                         + atomic_load_explicit(&hist[3][desc_bin], memory_order_relaxed);
            const uint prev_exc = q4_tg256_prefix_excl(c, sg_tot, simd_lane, simd_id);
            const uint tot_inc = prev_exc + c;
            if (prev_exc < remaining_k && tot_inc >= remaining_k) {
                target_prefix = prefix_val | (desc_bin << shift);
                need_in_bucket = remaining_k - prev_exc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            prefix_val = target_prefix;
            remaining_k = need_in_bucket;
        }

        uint my_gt = 0u;
        uint my_eq = 0u;
        for (uint b = b_start; b < b_end; ++b) {
            const uint ord = q4_float_to_ord(sc[b]);
            if (ord > prefix_val) my_gt++;
            else if (ord == prefix_val) my_eq++;
        }
        const uint eq_off = q4_tg256_prefix_excl(my_eq, sg_tot, simd_lane, simd_id);
        uint eq_take = (eq_off < remaining_k) ? min(my_eq, remaining_k - eq_off) : 0u;
        const uint my_sel = my_gt + eq_take;
        uint dst = q4_tg256_prefix_excl(my_sel, sg_tot, simd_lane, simd_id);

        for (uint b = b_start; b < b_end; ++b) {
            const uint ord = q4_float_to_ord(sc[b]);
            if (ord > prefix_val) {
                if (dst < K) out_b[dst++] = b;
            } else if (ord == prefix_val && eq_take > 0u) {
                if (dst < K) out_b[dst++] = b;
                eq_take--;
            }
        }
    }

    if (tid == 0u) {
        out_b[K] = n_complete;
        num_selected[m] = K + 1u;
    }
}

// Stage 1 of 16-TG Multi-TG Monotonic QSA Block Top-K (for n_complete > 8192, K <= 512, up to 1M ctx!).
// Each of 16 TGs extracts exact local Top-K in strictly ascending block order into `part_blks` / `part_scores`.
// Grid: (16, seq_len, 1), TG: (256, 1, 1).
kernel void qwen4_qsa_select_topk_multi_stage1(
    device const float* scores   [[buffer(0)]],
    device uint* part_blks       [[buffer(1)]], // [seq_len, 16, K]
    device float* part_scores    [[buffer(2)]], // [seq_len, 16, K]
    device uint* part_counts     [[buffer(3)]], // [seq_len, 16]
    constant QsaIndexerParams& p [[buffer(4)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    const uint split = tg_id.x;
    const uint m = tg_id.y;
    if (split >= 16u || m >= p.seq_len) return;

    const uint max_complete = p.kv_len / p.compress_ratio;
    const uint n_complete = (p.pos_offset + m + 1u) / p.compress_ratio;
    const uint K = p.block_topk;
    const uint split_chunk = (n_complete + 15u) / 16u;
    const uint sb_beg = split * split_chunk;
    const uint sb_end = min(sb_beg + split_chunk, n_complete);
    const uint s_len = (sb_beg < sb_end) ? (sb_end - sb_beg) : 0u;

    const ulong out_base = ((ulong)m * 16ul + (ulong)split) * (ulong)K;
    device uint* dst_b = part_blks + out_base;
    device float* dst_s = part_scores + out_base;
    device const float* sc = scores + (ulong)m * (ulong)max_complete;

    if (s_len <= K) {
        for (uint i = tid; i < s_len; i += 256u) {
            const uint b = sb_beg + i;
            dst_b[i] = b;
            dst_s[i] = sc[b];
        }
        if (tid == 0u) part_counts[m * 16u + split] = s_len;
        return;
    }

    threadgroup atomic_uint hist[4][256];
    threadgroup uint sg_tot[8];
    threadgroup uint target_prefix;
    threadgroup uint need_in_bucket;

    const uint bank = simd_id & 3u;
    const uint chunk = (s_len + 255u) / 256u;
    const uint b_start = sb_beg + tid * chunk;
    const uint b_end = min(b_start + chunk, sb_end);
    const uint n_local = (b_start < b_end) ? (b_end - b_start) : 0u;

    uint prefix_val = 0u;
    uint remaining_k = K;

    if (chunk <= 32u) {
        uint ord_reg[32];
        for (uint i = 0u; i < n_local; ++i) {
            ord_reg[i] = q4_float_to_ord(sc[b_start + i]);
        }
        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint shift = 24u - pass * 8u;
            const uint mask = (pass == 0u) ? 0u : (~0u << (32u - pass * 8u));
            atomic_store_explicit(&hist[0][tid], 0u, memory_order_relaxed);
            atomic_store_explicit(&hist[1][tid], 0u, memory_order_relaxed);
            atomic_store_explicit(&hist[2][tid], 0u, memory_order_relaxed);
            atomic_store_explicit(&hist[3][tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = 0u; i < n_local; ++i) {
                const uint ord = ord_reg[i];
                if ((ord & mask) == prefix_val) {
                    const uint bin = (ord >> shift) & 0xFFu;
                    atomic_fetch_add_explicit(&hist[bank][bin], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint desc_bin = 255u - tid;
            const uint c = atomic_load_explicit(&hist[0][desc_bin], memory_order_relaxed)
                         + atomic_load_explicit(&hist[1][desc_bin], memory_order_relaxed)
                         + atomic_load_explicit(&hist[2][desc_bin], memory_order_relaxed)
                         + atomic_load_explicit(&hist[3][desc_bin], memory_order_relaxed);
            const uint prev_exc = q4_tg256_prefix_excl(c, sg_tot, simd_lane, simd_id);
            if (prev_exc < remaining_k && (prev_exc + c) >= remaining_k) {
                target_prefix = prefix_val | (desc_bin << shift);
                need_in_bucket = remaining_k - prev_exc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            prefix_val = target_prefix;
            remaining_k = need_in_bucket;
        }
        uint my_gt = 0u, my_eq = 0u;
        for (uint i = 0u; i < n_local; ++i) {
            if (ord_reg[i] > prefix_val) my_gt++;
            else if (ord_reg[i] == prefix_val) my_eq++;
        }
        const uint eq_off = q4_tg256_prefix_excl(my_eq, sg_tot, simd_lane, simd_id);
        uint eq_take = (eq_off < remaining_k) ? min(my_eq, remaining_k - eq_off) : 0u;
        uint dst = q4_tg256_prefix_excl(my_gt + eq_take, sg_tot, simd_lane, simd_id);
        for (uint i = 0u; i < n_local; ++i) {
            const uint ord = ord_reg[i];
            if (ord > prefix_val) {
                if (dst < K) { const uint b = b_start + i; dst_b[dst] = b; dst_s[dst] = sc[b]; dst++; }
            } else if (ord == prefix_val && eq_take > 0u) {
                if (dst < K) { const uint b = b_start + i; dst_b[dst] = b; dst_s[dst] = sc[b]; dst++; }
                eq_take--;
            }
        }
    } else {
        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint shift = 24u - pass * 8u;
            const uint mask = (pass == 0u) ? 0u : (~0u << (32u - pass * 8u));
            atomic_store_explicit(&hist[0][tid], 0u, memory_order_relaxed);
            atomic_store_explicit(&hist[1][tid], 0u, memory_order_relaxed);
            atomic_store_explicit(&hist[2][tid], 0u, memory_order_relaxed);
            atomic_store_explicit(&hist[3][tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint b = b_start; b < b_end; ++b) {
                const uint ord = q4_float_to_ord(sc[b]);
                if ((ord & mask) == prefix_val) {
                    const uint bin = (ord >> shift) & 0xFFu;
                    atomic_fetch_add_explicit(&hist[bank][bin], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint desc_bin = 255u - tid;
            const uint c = atomic_load_explicit(&hist[0][desc_bin], memory_order_relaxed)
                         + atomic_load_explicit(&hist[1][desc_bin], memory_order_relaxed)
                         + atomic_load_explicit(&hist[2][desc_bin], memory_order_relaxed)
                         + atomic_load_explicit(&hist[3][desc_bin], memory_order_relaxed);
            const uint prev_exc = q4_tg256_prefix_excl(c, sg_tot, simd_lane, simd_id);
            if (prev_exc < remaining_k && (prev_exc + c) >= remaining_k) {
                target_prefix = prefix_val | (desc_bin << shift);
                need_in_bucket = remaining_k - prev_exc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            prefix_val = target_prefix;
            remaining_k = need_in_bucket;
        }
        uint my_gt = 0u, my_eq = 0u;
        for (uint b = b_start; b < b_end; ++b) {
            const uint ord = q4_float_to_ord(sc[b]);
            if (ord > prefix_val) my_gt++;
            else if (ord == prefix_val) my_eq++;
        }
        const uint eq_off = q4_tg256_prefix_excl(my_eq, sg_tot, simd_lane, simd_id);
        uint eq_take = (eq_off < remaining_k) ? min(my_eq, remaining_k - eq_off) : 0u;
        uint dst = q4_tg256_prefix_excl(my_gt + eq_take, sg_tot, simd_lane, simd_id);
        for (uint b = b_start; b < b_end; ++b) {
            const uint ord = q4_float_to_ord(sc[b]);
            if (ord > prefix_val) {
                if (dst < K) { dst_b[dst] = b; dst_s[dst] = sc[b]; dst++; }
            } else if (ord == prefix_val && eq_take > 0u) {
                if (dst < K) { dst_b[dst] = b; dst_s[dst] = sc[b]; dst++; }
                eq_take--;
            }
        }
    }
    if (tid == 0u) part_counts[m * 16u + split] = K;
}

// Stage 2 of 16-TG Multi-TG Monotonic QSA Block Top-K: merges <= 8192 sorted candidates into exact ascending `sel_blocks`!
// Grid: (1, seq_len, 1), TG: (256, 1, 1).
kernel void qwen4_qsa_select_topk_multi_stage2(
    device const uint* part_blks   [[buffer(0)]],
    device const float* part_scores[[buffer(1)]],
    device const uint* part_counts [[buffer(2)]],
    device uint* sel_blocks        [[buffer(3)]],
    device uint* num_selected      [[buffer(4)]],
    constant QsaIndexerParams& p   [[buffer(5)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint m = tg_id.y;
    if (m >= p.seq_len) return;

    const uint n_complete = (p.pos_offset + m + 1u) / p.compress_ratio;
    const uint K = p.block_topk;
    const uint max_out = K + 1u;
    device uint* out_b = sel_blocks + (ulong)m * (ulong)max_out;

    threadgroup uint split_off[17];
    if (tid == 0u) {
        uint run = 0u;
        split_off[0] = 0u;
        for (uint s = 0u; s < 16u; ++s) {
            run += part_counts[m * 16u + s];
            split_off[s + 1u] = run;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint total_cands = split_off[16];
    const ulong row_base = (ulong)m * 16ul * (ulong)K;

    if (total_cands <= K) {
        for (uint ci = tid; ci < total_cands; ci += 256u) {
            uint s = 0u;
            while (s < 15u && ci >= split_off[s + 1u]) s++;
            const uint loc = ci - split_off[s];
            out_b[ci] = part_blks[row_base + (ulong)s * (ulong)K + (ulong)loc];
        }
        if (tid == 0u) {
            out_b[total_cands] = n_complete;
            num_selected[m] = total_cands + 1u;
        }
        return;
    }

    const uint chunk = (total_cands + 255u) / 256u; // <= 32 for K <= 512
    const uint c_beg = tid * chunk;
    const uint c_end = min(c_beg + chunk, total_cands);
    const uint n_local = (c_beg < c_end) ? (c_end - c_beg) : 0u;

    uint ord_reg[32];
    uint blk_reg[32];
    {
        uint s = 0u;
        while (s < 15u && c_beg >= split_off[s + 1u]) s++;
        for (uint i = 0u; i < n_local; ++i) {
            const uint ci = c_beg + i;
            while (s < 15u && ci >= split_off[s + 1u]) s++;
            const uint loc = ci - split_off[s];
            const ulong idx = row_base + (ulong)s * (ulong)K + (ulong)loc;
            blk_reg[i] = part_blks[idx];
            ord_reg[i] = q4_float_to_ord(part_scores[idx]);
        }
    }

    threadgroup atomic_uint hist[4][256];
    threadgroup uint sg_tot[8];
    threadgroup uint target_prefix;
    threadgroup uint need_in_bucket;

    const uint bank = simd_id & 3u;
    uint prefix_val = 0u;
    uint remaining_k = K;

    for (uint pass = 0u; pass < 4u; ++pass) {
        const uint shift = 24u - pass * 8u;
        const uint mask = (pass == 0u) ? 0u : (~0u << (32u - pass * 8u));
        atomic_store_explicit(&hist[0][tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&hist[1][tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&hist[2][tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&hist[3][tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < n_local; ++i) {
            const uint ord = ord_reg[i];
            if ((ord & mask) == prefix_val) {
                const uint bin = (ord >> shift) & 0xFFu;
                atomic_fetch_add_explicit(&hist[bank][bin], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint desc_bin = 255u - tid;
        const uint c = atomic_load_explicit(&hist[0][desc_bin], memory_order_relaxed)
                     + atomic_load_explicit(&hist[1][desc_bin], memory_order_relaxed)
                     + atomic_load_explicit(&hist[2][desc_bin], memory_order_relaxed)
                     + atomic_load_explicit(&hist[3][desc_bin], memory_order_relaxed);
        const uint prev_exc = q4_tg256_prefix_excl(c, sg_tot, simd_lane, simd_id);
        if (prev_exc < remaining_k && (prev_exc + c) >= remaining_k) {
            target_prefix = prefix_val | (desc_bin << shift);
            need_in_bucket = remaining_k - prev_exc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix_val = target_prefix;
        remaining_k = need_in_bucket;
    }

    uint my_gt = 0u, my_eq = 0u;
    for (uint i = 0u; i < n_local; ++i) {
        if (ord_reg[i] > prefix_val) my_gt++;
        else if (ord_reg[i] == prefix_val) my_eq++;
    }
    const uint eq_off = q4_tg256_prefix_excl(my_eq, sg_tot, simd_lane, simd_id);
    uint eq_take = (eq_off < remaining_k) ? min(my_eq, remaining_k - eq_off) : 0u;
    uint dst = q4_tg256_prefix_excl(my_gt + eq_take, sg_tot, simd_lane, simd_id);
    for (uint i = 0u; i < n_local; ++i) {
        const uint ord = ord_reg[i];
        if (ord > prefix_val) {
            if (dst < K) out_b[dst++] = blk_reg[i];
        } else if (ord == prefix_val && eq_take > 0u) {
            if (dst < K) out_b[dst++] = blk_reg[i];
            eq_take--;
        }
    }
    if (tid == 0u) {
        out_b[K] = n_complete;
        num_selected[m] = K + 1u;
    }
}

struct QsaKvWriteParams {
    uint seq_len;
    uint n_kv_heads;
    uint head_dim;
    uint pos_offset;
    uint max_seq;
    uint n_groups; // (head_dim + 63) / 64 (4 for head_dim=256)
    uint _pad0;
    uint _pad1;
};

// Group-64 Symmetric INT8 KV Cache Writer (isolates RoPE [0..63] from NoPE [64..255]!).
// Stores `k_scales/v_scales [n_kv_heads, max_seq, n_groups]` in FP16 (`half4` load for head_dim=256!).
// Grid: (n_kv_heads, seq_len, 1), TG: (n_groups * 32, 1, 1) — 0 TG memory, 0 barriers!
static inline ulong q4_mflash_tok_idx(
    ulong head_tok_base,
    uint tp,
    device const uint* blk_to_slot)
{
    const uint slot = blk_to_slot[tp >> 4];
    const uint phys = (slot << 4) | (tp & 15u);
    return head_tok_base + (ulong)phys;
}

template <int USE_MFLASH>
static inline void qwen4_qsa_kv_write_i8_g64_impl(
    device const float* k_in,
    device const float* v_in,
    device char* k_cache,
    device char* v_cache,
    device half* k_scales,
    device half* v_scales,
    device const uint* blk_to_slot,
    constant QsaKvWriteParams& p,
    uint2 tg_id,
    uint simd_lane,
    uint simd_id)
{
    const uint h = tg_id.x;
    const uint m = tg_id.y;
    const uint g = simd_id;
    if (h >= p.n_kv_heads || m >= p.seq_len || g >= p.n_groups) return;

    const uint d0 = g * 64u + simd_lane * 2u;
    const uint d1 = d0 + 1u;
    const ulong src_base = ((ulong)m * (ulong)p.n_kv_heads + (ulong)h) * (ulong)p.head_dim;
    const uint log_tp = p.pos_offset + m;
    const ulong tok_idx = (USE_MFLASH != 0)
        ? q4_mflash_tok_idx((ulong)h * (ulong)p.max_seq, log_tp, blk_to_slot)
        : ((ulong)h * (ulong)p.max_seq + (ulong)log_tp);
    const ulong dst_base = tok_idx * (ulong)p.head_dim;

    const float k0 = (d0 < p.head_dim) ? k_in[src_base + d0] : 0.0f;
    const float k1 = (d1 < p.head_dim) ? k_in[src_base + d1] : 0.0f;
    const float v0 = (d0 < p.head_dim) ? v_in[src_base + d0] : 0.0f;
    const float v1 = (d1 < p.head_dim) ? v_in[src_base + d1] : 0.0f;

    const float k_amax = simd_max(max(fabs(k0), fabs(k1)));
    const float v_amax = simd_max(max(fabs(v0), fabs(v1)));

    const half ks_h = half(k_amax / 127.0f);
    const half vs_h = half(v_amax / 127.0f);
    const float ks_f = float(ks_h);
    const float vs_f = float(vs_h);
    const float k_inv = (ks_f > 0.0f) ? (1.0f / ks_f) : 0.0f;
    const float v_inv = (vs_f > 0.0f) ? (1.0f / vs_f) : 0.0f;

    if (d0 < p.head_dim) {
        k_cache[dst_base + d0] = (char)clamp(rint(k0 * k_inv), -127.0f, 127.0f);
        v_cache[dst_base + d0] = (char)clamp(rint(v0 * v_inv), -127.0f, 127.0f);
    }
    if (d1 < p.head_dim) {
        k_cache[dst_base + d1] = (char)clamp(rint(k1 * k_inv), -127.0f, 127.0f);
        v_cache[dst_base + d1] = (char)clamp(rint(v1 * v_inv), -127.0f, 127.0f);
    }
    if (simd_lane == 0u) {
        const ulong sc_off = tok_idx * (ulong)p.n_groups + (ulong)g;
        k_scales[sc_off] = ks_h;
        v_scales[sc_off] = vs_h;
    }
}

kernel void qwen4_qsa_kv_write_i8_g64(
    device const float* k_in     [[buffer(0)]], // [seq_len, n_kv_heads, head_dim]
    device const float* v_in     [[buffer(1)]], // [seq_len, n_kv_heads, head_dim]
    device char* k_cache         [[buffer(2)]], // [n_kv_heads, max_seq, head_dim]
    device char* v_cache         [[buffer(3)]], // [n_kv_heads, max_seq, head_dim]
    device half* k_scales        [[buffer(4)]], // [n_kv_heads, max_seq, n_groups]
    device half* v_scales        [[buffer(5)]], // [n_kv_heads, max_seq, n_groups]
    constant QsaKvWriteParams& p [[buffer(6)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    qwen4_qsa_kv_write_i8_g64_impl<0>(
        k_in, v_in, k_cache, v_cache, k_scales, v_scales, nullptr, p, tg_id, simd_lane, simd_id);
}

kernel void qwen4_qsa_kv_write_i8_g64_mflash(
    device const float* k_in      [[buffer(0)]],
    device const float* v_in      [[buffer(1)]],
    device char* k_cache          [[buffer(2)]],
    device char* v_cache          [[buffer(3)]],
    device half* k_scales         [[buffer(4)]],
    device half* v_scales         [[buffer(5)]],
    device const uint* blk_to_slot [[buffer(6)]],
    constant QsaKvWriteParams& p  [[buffer(7)]],
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    qwen4_qsa_kv_write_i8_g64_impl<1>(
        k_in, v_in, k_cache, v_cache, k_scales, v_scales, blk_to_slot, p, tg_id, simd_lane, simd_id);
}

kernel void qwen4_qsa_kv_write_f32_mflash(
    device const float* k_in      [[buffer(0)]],
    device const float* v_in      [[buffer(1)]],
    device float* k_cache         [[buffer(2)]],
    device float* v_cache         [[buffer(3)]],
    device const uint* blk_to_slot [[buffer(4)]],
    constant QsaKvWriteParams& p  [[buffer(5)]],
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]])
{
    const uint h = tg_id.x;
    const uint m = tg_id.y;
    if (h >= p.n_kv_heads || m >= p.seq_len) return;
    const ulong src_base = ((ulong)m * (ulong)p.n_kv_heads + (ulong)h) * (ulong)p.head_dim;
    const ulong tok_idx = q4_mflash_tok_idx((ulong)h * (ulong)p.max_seq, p.pos_offset + m, blk_to_slot);
    const ulong dst_base = tok_idx * (ulong)p.head_dim;
    for (uint d = simd_lane; d < p.head_dim; d += 32u) {
        k_cache[dst_base + d] = k_in[src_base + d];
        v_cache[dst_base + d] = v_in[src_base + d];
    }
}

struct QsaPrepKKvWriteParams {
    uint seq_len;
    uint n_kv_heads;
    uint head_dim;     // 256
    uint rotary_dim;   // 64
    uint kv_pos_offset;
    uint rope_pos_offset;
    uint max_seq;
    uint use_mrope;
    uint mrope_interleaved;
    uint mrope_sec_t;
    uint mrope_sec_h;
    uint mrope_sec_w;
    float rope_theta;
    float eps;
    uint _pad0;
    uint _pad1;
};

// Fused K-RMSNorm + 3D Interleaved M-RoPE + Group-64 Symmetric INT8 KV Cache Write (hd == 256, rotary_dim == 64)!
// Runs concurrently with PrepQ and IndexerPrep: kills 10 dispatches/tok + 10 global barriers on 3 of 4 decode tokens!
// Grid: (n_kv_heads, seq_len, 1), TG: (128, 1, 1) -> 4 SGs = 4 groups of 64 (SG 0 = RoPE [0..63], SGs 1..3 = NoPE).
template <int USE_MFLASH>
static inline void qwen4_qsa_prep_k_kv_write_i8_g64_impl(
    device const float* k_in,
    device const float* v_in,
    device const ushort* k_norm,
    device char* k_cache,
    device char* v_cache,
    device half* k_scales,
    device half* v_scales,
    device const uint* pos_thw,
    device const uint* blk_to_slot,
    constant QsaPrepKKvWriteParams& p,
    threadgroup float* tg_sq,
    uint2 tg_id,
    uint simd_lane,
    uint simd_id)
{
    const uint h = tg_id.x;
    const uint m = tg_id.y;
    if (h >= p.n_kv_heads || m >= p.seq_len) return;

    const ulong src_base = ((ulong)m * (ulong)p.n_kv_heads + (ulong)h) * 256ul;
    const uint log_tp = p.kv_pos_offset + m;
    const ulong tok_idx = (USE_MFLASH != 0)
        ? q4_mflash_tok_idx((ulong)h * (ulong)p.max_seq, log_tp, blk_to_slot)
        : ((ulong)h * (ulong)p.max_seq + (ulong)log_tp);
    const ulong dst_base = tok_idx * 256ul;

    // SG 0 owns RoPE pairs (simd_lane, 32 + simd_lane); SGs 1..3 own NoPE (g*64 + lane*2, +1)
    const uint d0 = (simd_id == 0u) ? simd_lane : (simd_id * 64u + simd_lane * 2u);
    const uint d1 = (simd_id == 0u) ? (32u + simd_lane) : (d0 + 1u);

    const float rk0 = k_in[src_base + d0];
    const float rk1 = k_in[src_base + d1];
    const float rv0 = v_in[src_base + d0];
    const float rv1 = v_in[src_base + d1];

    const float sg_sq = simd_sum(rk0 * rk0 + rk1 * rk1);
    if (simd_lane == 0u) tg_sq[simd_id] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = rsqrt(((tg_sq[0] + tg_sq[1]) + (tg_sq[2] + tg_sq[3])) * (1.0f / 256.0f) + p.eps);
    float k0 = rk0 * inv_rms * bf16_to_f32(k_norm[d0]);
    float k1 = rk1 * inv_rms * bf16_to_f32(k_norm[d1]);

    if (simd_id == 0u) {
        const uint scalar_pos = p.rope_pos_offset + m;
        const uint3 thw = (p.use_mrope != 0u)
            ? uint3(pos_thw[m * 3u + 0u], pos_thw[m * 3u + 1u], pos_thw[m * 3u + 2u])
            : uint3(scalar_pos, scalar_pos, scalar_pos);
        const uint p_i = (p.use_mrope != 0u)
            ? select_mrope_pos(simd_lane, 32u, thw, p.mrope_sec_t, p.mrope_sec_h, p.mrope_sec_w, p.mrope_interleaved)
            : scalar_pos;
        const float freq = exp(-((float)(2u * simd_lane) * (1.0f / 64.0f)) * log(p.rope_theta));
        const float ang = (float)p_i * freq;
        const float c = cos(ang);
        const float s = sin(ang);
        const float x0 = k0, x1 = k1;
        k0 = x0 * c - x1 * s;
        k1 = x0 * s + x1 * c;
    }

    const float k_amax = simd_max(max(fabs(k0), fabs(k1)));
    const float v_amax = simd_max(max(fabs(rv0), fabs(rv1)));
    const half ks_h = half(k_amax / 127.0f);
    const half vs_h = half(v_amax / 127.0f);
    const float ks_f = float(ks_h);
    const float vs_f = float(vs_h);
    const float k_inv = (ks_f > 0.0f) ? (1.0f / ks_f) : 0.0f;
    const float v_inv = (vs_f > 0.0f) ? (1.0f / vs_f) : 0.0f;

    k_cache[dst_base + d0] = (char)clamp(rint(k0 * k_inv), -127.0f, 127.0f);
    k_cache[dst_base + d1] = (char)clamp(rint(k1 * k_inv), -127.0f, 127.0f);
    v_cache[dst_base + d0] = (char)clamp(rint(rv0 * v_inv), -127.0f, 127.0f);
    v_cache[dst_base + d1] = (char)clamp(rint(rv1 * v_inv), -127.0f, 127.0f);

    if (simd_lane == 0u) {
        const ulong sc_off = tok_idx * 4ul + (ulong)simd_id;
        k_scales[sc_off] = ks_h;
        v_scales[sc_off] = vs_h;
    }
}

kernel void qwen4_qsa_prep_k_kv_write_i8_g64(
    device const float* k_in        [[buffer(0)]],
    device const float* v_in        [[buffer(1)]],
    device const ushort* k_norm     [[buffer(2)]],
    device char* k_cache            [[buffer(3)]],
    device char* v_cache            [[buffer(4)]],
    device half* k_scales           [[buffer(5)]],
    device half* v_scales           [[buffer(6)]],
    device const uint* pos_thw      [[buffer(7)]],
    constant QsaPrepKKvWriteParams& p [[buffer(8)]],
    uint2 tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tg_sq[4];
    qwen4_qsa_prep_k_kv_write_i8_g64_impl<0>(
        k_in, v_in, k_norm, k_cache, v_cache, k_scales, v_scales, pos_thw, nullptr, p, tg_sq, tg_id, simd_lane, simd_id);
}

kernel void qwen4_qsa_prep_k_kv_write_i8_g64_mflash(
    device const float* k_in        [[buffer(0)]],
    device const float* v_in        [[buffer(1)]],
    device const ushort* k_norm     [[buffer(2)]],
    device char* k_cache            [[buffer(3)]],
    device char* v_cache            [[buffer(4)]],
    device half* k_scales           [[buffer(5)]],
    device half* v_scales           [[buffer(6)]],
    device const uint* pos_thw      [[buffer(7)]],
    device const uint* blk_to_slot  [[buffer(8)]],
    constant QsaPrepKKvWriteParams& p [[buffer(9)]],
    uint2 tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tg_sq[4];
    qwen4_qsa_prep_k_kv_write_i8_g64_impl<1>(
        k_in, v_in, k_norm, k_cache, v_cache, k_scales, v_scales, pos_thw, blk_to_slot, p, tg_sq, tg_id, simd_lane, simd_id);
}

struct QsaUnionParams {
    uint q_len;
    uint max_selected;
    uint bq;        // 2 or 4
    uint max_union; // bq * max_selected
};

// Deduplicates `sel_blocks` across `bq` (<= 4) adjacent queries into packed `(qmask << 28) | blk` entries!
// Uses a 4096-slot (16 KiB) lock-free atomic hash table in TG SRAM: ~15 us/layer, cuts KV DRAM reads 3-4x!
// Grid: (ceil(q_len / bq), 1, 1), TG: (128, 1, 1).
kernel void qwen4_qsa_build_block_union(
    device const uint* sel_blocks  [[buffer(0)]],
    device const uint* num_sel     [[buffer(1)]],
    device uint* union_blks        [[buffer(2)]], // [ceil(q_len/bq), max_union]
    device uint* union_counts      [[buffer(3)]], // [ceil(q_len/bq)]
    constant QsaUnionParams& p     [[buffer(4)]],
    uint grp                       [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint simd_lane                 [[thread_index_in_simdgroup]])
{
    const uint q_base = grp * p.bq;
    if (q_base >= p.q_len) return;
    const uint q_cnt = min(p.bq, p.q_len - q_base);

    threadgroup atomic_uint ht[4096];
    threadgroup uint sg_cnts[4];

    for (uint i = tid; i < 4096u; i += 128u) {
        atomic_store_explicit(&ht[i], 0xFFFFFFFFu, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint qi = 0u; qi < q_cnt; ++qi) {
        const uint q_idx = q_base + qi;
        const uint n_sel = num_sel[q_idx];
        device const uint* sp = sel_blocks + (ulong)q_idx * (ulong)p.max_selected;
        const uint qbit = (1u << qi) << 28;
        for (uint j = tid; j < n_sel; j += 128u) {
            const uint blk = sp[j] & 0x0FFFFFFFu;
            uint h = (blk * 2654435761u) & 4095u;
            while (true) {
                uint cur = atomic_load_explicit(&ht[h], memory_order_relaxed);
                while (cur == 0xFFFFFFFFu) {
                    const uint desired = qbit | blk;
                    if (atomic_compare_exchange_weak_explicit(
                            &ht[h], &cur, desired, memory_order_relaxed, memory_order_relaxed)) {
                        cur = desired;
                        break;
                    }
                }
                if ((cur & 0x0FFFFFFFu) == blk) {
                    if ((cur & qbit) == 0u) {
                        atomic_fetch_or_explicit(&ht[h], qbit, memory_order_relaxed);
                    }
                    break;
                }
                h = (h + 1u) & 4095u;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint* dst = union_blks + (ulong)grp * (ulong)p.max_union;
    uint running_base = 0u;
    for (uint base = 0u; base < 4096u; base += 128u) {
        const uint val = atomic_load_explicit(&ht[base + tid], memory_order_relaxed);
        const bool occ = (val != 0xFFFFFFFFu);
        const uint off = simd_prefix_exclusive_sum(occ ? 1u : 0u);
        const uint sg_cnt = simd_sum(occ ? 1u : 0u);
        const uint sg_id = tid >> 5;
        if (simd_lane == 0u) sg_cnts[sg_id] = sg_cnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (occ) {
            uint sg_off = 0u;
            for (uint s = 0u; s < sg_id; ++s) sg_off += sg_cnts[s];
            const uint dst_i = running_base + sg_off + off;
            if (dst_i < p.max_union) dst[dst_i] = val;
        }
        running_base += sg_cnts[0] + sg_cnts[1] + sg_cnts[2] + sg_cnts[3];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint cnt = min(running_base, p.max_union);
    if (cnt > 1u) {
        uint p2 = 1u;
        while (p2 < cnt && p2 < 4096u) p2 <<= 1;
        for (uint i = tid; i < p2; i += 128u) {
            atomic_store_explicit(&ht[i], (i < cnt) ? dst[i] : 0xFFFFFFFFu, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 2u; k <= p2; k <<= 1) {
            for (uint j = k >> 1; j > 0u; j >>= 1) {
                for (uint i = tid; i < p2; i += 128u) {
                    const uint ixj = i ^ j;
                    if (ixj > i) {
                        const uint a = atomic_load_explicit(&ht[i], memory_order_relaxed);
                        const uint b = atomic_load_explicit(&ht[ixj], memory_order_relaxed);
                        const uint ka = (a == 0xFFFFFFFFu) ? 0xFFFFFFFFu : (a & 0x0FFFFFFFu);
                        const uint kb = (b == 0xFFFFFFFFu) ? 0xFFFFFFFFu : (b & 0x0FFFFFFFu);
                        const bool asc = ((i & k) == 0u);
                        if ((asc && ka > kb) || (!asc && ka < kb)) {
                            atomic_store_explicit(&ht[i], b, memory_order_relaxed);
                            atomic_store_explicit(&ht[ixj], a, memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        for (uint i = tid; i < cnt; i += 128u) {
            dst[i] = atomic_load_explicit(&ht[i], memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        union_counts[grp] = cnt;
    }
}

struct QsaSdpaParams {
    uint q_len;
    uint kv_len;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint q_pos_offset;
    uint compress_ratio;
    uint max_seq;
    uint max_selected;
    uint num_splits;
    float scale;
    uint _pad;
    uint step_start;
    uint step_end;
    uint resume_mode;
    uint split_start;
};

struct QsaSplitkShared {
    float tg_max[8];
    float tg_sum[8];
    float tg_factor[8];
    float inv_total_sum;
    float tg_acc[4][256];
};

#if QWEN4_HAS_MPP_NAX
// Apple M5+ NAX GQA-8 QSA Sparse FlashAttention Prefill:
//   - Launches (n_kv_heads, q_len, 1): ALL GQA Q-heads (8 on 35B) share identical `sel_blocks[q_idx]`!
//   - Packs up to 16 GQA Q-heads into `q_tile[16, 256]` FP16 (8 KiB)
//   - Gathers `32 / compress_ratio` (= 8) selected 4-token blocks (= 32 KV tokens) via vectorized `packed_char4`
//     into `kv_tile[32, 256]` FP16 (16 KiB) — cuts KV reads 8x!
//   - Runs NAX `matmul2d(16, 32, 256)` Q@K^T + strictly FP32 online softmax + in-register `cT_o` rescale +
//     NAX `matmul2d(16, 256, 32)` P@V, writing normalized output directly (ZERO `splitk_merge`!).
struct QsaGqaNaxShared {
    half q_tile[16][256];
    half kv_tile[32][256];
    union {
        float s_nax[16][32];
        half p_nax[16][32];
    } sp;
    float rs_tg[16];
    float inv_l_tg[16];
    uint tok_pos[32];
    uint tile_has_valid;
};

template <int KV_FMT, int USE_MFLASH>
static inline void qwen4_qsa_sdpa_prefill_gqa_nax_impl(
    device const float* q,
    device const float* k_f32,
    device const float* v_f32,
    device const char* k_i8,
    device const char* v_i8,
    device const half* k_scales,
    device const half* v_scales,
    device const uint* sel_blocks,
    device const uint* num_selected,
    device float* out,
    device const uint* blk_to_slot,
    device float* resume_ml,
    constant QsaSdpaParams& p,
    threadgroup QsaGqaNaxShared& sh,
    uint2 tg_id,
    uint simd_lane,
    uint simd_id)
{
    const uint kv_head = tg_id.x;
    const uint q_idx = tg_id.y + ((USE_MFLASH != 0) ? p.split_start : 0u);
    if (kv_head >= p.n_kv_heads || q_idx >= p.q_len) return;

    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint head_base = kv_head * gqa;
    const uint valid_kv = min(p.kv_len, p.q_pos_offset + q_idx + 1u);
    const uint n_sel = num_selected[q_idx];
    device const uint* sel_ptr = sel_blocks + (ulong)q_idx * (ulong)p.max_selected;
    const ulong head_tok_base = (ulong)kv_head * (ulong)p.max_seq;
    const uint r_comp = p.compress_ratio;
    const uint blocks_per_tile = 32u / r_comp;
    const uint n_grp = (p.head_dim + 63u) >> 6;

    // 1. Pack all `gqa` (<= 16) Q-heads for (kv_head, q_idx) into `sh.q_tile[16][256]` FP16
    for (uint r = simd_id; r < 16u; r += 4u) {
        threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.q_tile[r]);
        if (r < gqa) {
            const ulong q_base = ((ulong)q_idx * (ulong)p.n_heads + (ulong)(head_base + r)) * (ulong)p.head_dim;
            if (p.head_dim == 256u) {
                device const float4* q4 = reinterpret_cast<device const float4*>(q + q_base);
                dst4[simd_lane] = half4(q4[simd_lane] * p.scale);
                dst4[32u + simd_lane] = half4(q4[32u + simd_lane] * p.scale);
            } else {
                for (uint d = simd_lane; d < 256u; d += 32u) {
                    sh.q_tile[r][d] = (d < p.head_dim) ? half(q[q_base + d] * p.scale) : half(0.0h);
                }
            }
        } else {
            dst4[simd_lane] = half4(0.0h);
            dst4[32u + simd_lane] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 256, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<4>> op_qk;

    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        16, 256, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto tQ  = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.q_tile[0][0], dextents<int32_t, 2>(256, 16));
    auto tKV = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.kv_tile[0][0], dextents<int32_t, 2>(256, 32));
    auto tS  = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(&sh.sp.s_nax[0][0], dextents<int32_t, 2>(32, 16));
    auto tP  = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.sp.p_nax[0][0], dextents<int32_t, 2>(32, 16));

    auto cT_o = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    float m_i[4];
    float l_i[4];
    if (USE_MFLASH != 0 && (p.resume_mode == 2u || p.resume_mode == 3u)) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
            if (cT_o.is_valid_element(i)) {
                auto idx = cT_o.get_multidimensional_index(i);
                const uint r = (uint)idx[1];
                const uint d = (uint)idx[0];
                if (r < gqa && d < p.head_dim) {
                    const ulong out_base = ((ulong)q_idx * (ulong)p.n_heads + (ulong)(head_base + r)) * (ulong)p.head_dim;
                    cT_o[i] = out[out_base + d];
                } else {
                    cT_o[i] = 0.0f;
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint r = simd_id + k * 4u;
            if (r < gqa) {
                const ulong ml_slot = ((ulong)q_idx * (ulong)p.n_heads + (ulong)(head_base + r)) * 2ul;
                m_i[k] = resume_ml[ml_slot + 0ul];
                l_i[k] = resume_ml[ml_slot + 1ul];
            } else {
                m_i[k] = -FLT_MAX;
                l_i[k] = 0.0f;
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
            if (cT_o.is_valid_element(i)) cT_o[i] = 0.0f;
        }
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            m_i[k] = -FLT_MAX;
            l_i[k] = 0.0f;
        }
    }

    const uint sb_beg = (USE_MFLASH != 0 && p.resume_mode != 0u) ? p.step_start : 0u;
    const uint sb_stop = (USE_MFLASH != 0 && p.resume_mode != 0u) ? min(n_sel, p.step_end) : n_sel;

    for (uint sb_base = sb_beg; sb_base < sb_stop; sb_base += blocks_per_tile) {
        if (simd_id == 0u) {
            const uint b_local = simd_lane / r_comp;
            const uint t_local = simd_lane - b_local * r_comp;
            const uint sb = sb_base + b_local;
            uint tp = 0xFFFFFFFFu;
            if (sb < sb_stop) {
                const uint blk = sel_ptr[sb];
                const uint cand = blk * r_comp + t_local;
                if (cand < valid_kv) tp = cand;
            }
            sh.tok_pos[simd_lane] = tp;
            const bool any_v = simd_any(tp != 0xFFFFFFFFu);
            if (simd_lane == 0u) sh.tile_has_valid = any_v ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sh.tile_has_valid == 0u) continue;

        for (uint tk = simd_id; tk < 32u; tk += 4u) {
            const uint tp = sh.tok_pos[tk];
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.kv_tile[tk]);
            if (tp != 0xFFFFFFFFu) {
                const ulong tok_idx = (USE_MFLASH != 0)
                    ? q4_mflash_tok_idx(head_tok_base, tp, blk_to_slot)
                    : (head_tok_base + (ulong)tp);
                const ulong kv_base = tok_idx * (ulong)p.head_dim;
                if (KV_FMT == 0) {
                    if (p.head_dim == 256u) {
                        device const float4* k4 = reinterpret_cast<device const float4*>(k_f32 + kv_base);
                        dst4[simd_lane] = half4(k4[simd_lane]);
                        dst4[32u + simd_lane] = half4(k4[32u + simd_lane]);
                    } else {
                        for (uint d = simd_lane; d < 256u; d += 32u) {
                            sh.kv_tile[tk][d] = (d < p.head_dim) ? half(k_f32[kv_base + d]) : half(0.0h);
                        }
                    }
                } else {
                    if (p.head_dim == 256u) {
                        const half4 ks4 = *reinterpret_cast<device const half4*>(k_scales + tok_idx * 4ul);
                        const float s_lo = float((simd_lane < 16u) ? ks4.x : ks4.y);
                        const float s_hi = float((simd_lane < 16u) ? ks4.z : ks4.w);
                        device const packed_char4* k4 = reinterpret_cast<device const packed_char4*>(k_i8 + kv_base);
                        dst4[simd_lane] = half4(float4(char4(k4[simd_lane])) * s_lo);
                        dst4[32u + simd_lane] = half4(float4(char4(k4[32u + simd_lane])) * s_hi);
                    } else {
                        for (uint d = simd_lane; d < 256u; d += 32u) {
                            if (d < p.head_dim) {
                                const float ks = float(k_scales[tok_idx * (ulong)n_grp + (ulong)(d >> 6)]);
                                sh.kv_tile[tk][d] = half((float)k_i8[kv_base + d] * ks);
                            } else {
                                sh.kv_tile[tk][d] = half(0.0h);
                            }
                        }
                    }
                }
            } else {
                dst4[simd_lane] = half4(0.0h);
                dst4[32u + simd_lane] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_qk.run(tQ, tKV, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s_row[4];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            s_row[k] = sh.sp.s_nax[simd_id + k * 4u][simd_lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool lane_valid = (sh.tok_pos[simd_lane] != 0xFFFFFFFFu);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint r = simd_id + k * 4u;
            if (r < gqa) {
                const float s = lane_valid ? s_row[k] : -FLT_MAX;
                const float tile_max = simd_max(s);
                const float new_max = (l_i[k] > 0.0f) ? max(m_i[k], tile_max) : tile_max;
                const float rs = (l_i[k] > 0.0f) ? exp(m_i[k] - new_max) : 0.0f;
                const float w = lane_valid ? exp(s - new_max) : 0.0f;
                const float tile_sum = simd_sum(w);
                sh.sp.p_nax[r][simd_lane] = half(w);
                if (simd_lane == 0u) sh.rs_tg[r] = (l_i[k] > 0.0f) ? rs : 1.0f;
                l_i[k] = l_i[k] * rs + tile_sum;
                m_i[k] = new_max;
            } else {
                sh.sp.p_nax[r][simd_lane] = half(0.0h);
                if (simd_lane == 0u) sh.rs_tg[r] = 1.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
            if (cT_o.is_valid_element(i)) {
                auto idx = cT_o.get_multidimensional_index(i);
                cT_o[i] *= sh.rs_tg[(uint)idx[1]];
            }
        }

        for (uint tk = simd_id; tk < 32u; tk += 4u) {
            const uint tp = sh.tok_pos[tk];
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.kv_tile[tk]);
            if (tp != 0xFFFFFFFFu) {
                const ulong tok_idx = (USE_MFLASH != 0)
                    ? q4_mflash_tok_idx(head_tok_base, tp, blk_to_slot)
                    : (head_tok_base + (ulong)tp);
                const ulong kv_base = tok_idx * (ulong)p.head_dim;
                if (KV_FMT == 0) {
                    if (p.head_dim == 256u) {
                        device const float4* v4 = reinterpret_cast<device const float4*>(v_f32 + kv_base);
                        dst4[simd_lane] = half4(v4[simd_lane]);
                        dst4[32u + simd_lane] = half4(v4[32u + simd_lane]);
                    } else {
                        for (uint d = simd_lane; d < 256u; d += 32u) {
                            sh.kv_tile[tk][d] = (d < p.head_dim) ? half(v_f32[kv_base + d]) : half(0.0h);
                        }
                    }
                } else {
                    if (p.head_dim == 256u) {
                        const half4 vs4 = *reinterpret_cast<device const half4*>(v_scales + tok_idx * 4ul);
                        const float s_lo = float((simd_lane < 16u) ? vs4.x : vs4.y);
                        const float s_hi = float((simd_lane < 16u) ? vs4.z : vs4.w);
                        device const packed_char4* v4 = reinterpret_cast<device const packed_char4*>(v_i8 + kv_base);
                        dst4[simd_lane] = half4(float4(char4(v4[simd_lane])) * s_lo);
                        dst4[32u + simd_lane] = half4(float4(char4(v4[32u + simd_lane])) * s_hi);
                    } else {
                        for (uint d = simd_lane; d < 256u; d += 32u) {
                            if (d < p.head_dim) {
                                const float vs = float(v_scales[tok_idx * (ulong)n_grp + (ulong)(d >> 6)]);
                                sh.kv_tile[tk][d] = half((float)v_i8[kv_base + d] * vs);
                            } else {
                                sh.kv_tile[tk][d] = half(0.0h);
                            }
                        }
                    }
                }
            } else {
                dst4[simd_lane] = half4(0.0h);
                dst4[32u + simd_lane] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_pv.run(tP, tKV, cT_o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (USE_MFLASH != 0 && (p.resume_mode == 1u || p.resume_mode == 2u)) {
        if (simd_lane == 0u) {
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 4u; ++k) {
                const uint r = simd_id + k * 4u;
                if (r < gqa) {
                    const ulong ml_slot = ((ulong)q_idx * (ulong)p.n_heads + (ulong)(head_base + r)) * 2ul;
                    resume_ml[ml_slot + 0ul] = m_i[k];
                    resume_ml[ml_slot + 1ul] = l_i[k];
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
            if (cT_o.is_valid_element(i)) {
                auto idx = cT_o.get_multidimensional_index(i);
                const uint r = (uint)idx[1];
                const uint d = (uint)idx[0];
                if (r < gqa && d < p.head_dim) {
                    const ulong out_base = ((ulong)q_idx * (ulong)p.n_heads + (ulong)(head_base + r)) * (ulong)p.head_dim;
                    out[out_base + d] = cT_o[i];
                }
            }
        }
        return;
    }

    if (simd_lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint r = simd_id + k * 4u;
            sh.inv_l_tg[r] = (l_i[k] > 0.0f) ? (1.0f / l_i[k]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
        if (cT_o.is_valid_element(i)) {
            auto idx = cT_o.get_multidimensional_index(i);
            const uint r = (uint)idx[1];
            const uint d = (uint)idx[0];
            if (r < gqa && d < p.head_dim) {
                const ulong out_base = ((ulong)q_idx * (ulong)p.n_heads + (ulong)(head_base + r)) * (ulong)p.head_dim;
                out[out_base + d] = cT_o[i] * sh.inv_l_tg[r];
            }
        }
    }
}

kernel void qwen4_qsa_sdpa_prefill_gqa_nax_f32(
    device const float* q          [[buffer(0)]],
    device const float* k_cache    [[buffer(1)]],
    device const float* v_cache    [[buffer(2)]],
    device const uint* sel_blocks  [[buffer(3)]],
    device const uint* num_sel     [[buffer(4)]],
    device float* out              [[buffer(5)]],
    constant QsaSdpaParams& p      [[buffer(6)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    threadgroup QsaGqaNaxShared sh;
    qwen4_qsa_sdpa_prefill_gqa_nax_impl<0, 0>(
        q, k_cache, v_cache, nullptr, nullptr, nullptr, nullptr,
        sel_blocks, num_sel, out, nullptr, nullptr, p, sh, tg_id, simd_lane, simd_id);
}

kernel void qwen4_qsa_sdpa_prefill_gqa_nax_i8(
    device const float* q          [[buffer(0)]],
    device const char* k_cache     [[buffer(1)]],
    device const char* v_cache     [[buffer(2)]],
    device const half* k_scales    [[buffer(3)]],
    device const half* v_scales    [[buffer(4)]],
    device const uint* sel_blocks  [[buffer(5)]],
    device const uint* num_sel     [[buffer(6)]],
    device float* out              [[buffer(7)]],
    constant QsaSdpaParams& p      [[buffer(8)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    threadgroup QsaGqaNaxShared sh;
    qwen4_qsa_sdpa_prefill_gqa_nax_impl<1, 0>(
        q, nullptr, nullptr, k_cache, v_cache, k_scales, v_scales,
        sel_blocks, num_sel, out, nullptr, nullptr, p, sh, tg_id, simd_lane, simd_id);
}

kernel void qwen4_qsa_sdpa_prefill_gqa_nax_f32_mflash(
    device const float* q          [[buffer(0)]],
    device const float* k_cache    [[buffer(1)]],
    device const float* v_cache    [[buffer(2)]],
    device const uint* sel_blocks  [[buffer(3)]],
    device const uint* num_sel     [[buffer(4)]],
    device float* out              [[buffer(5)]],
    device const uint* blk_to_slot [[buffer(6)]],
    device float* resume_ml        [[buffer(7)]],
    constant QsaSdpaParams& p      [[buffer(8)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    threadgroup QsaGqaNaxShared sh;
    qwen4_qsa_sdpa_prefill_gqa_nax_impl<0, 1>(
        q, k_cache, v_cache, nullptr, nullptr, nullptr, nullptr,
        sel_blocks, num_sel, out, blk_to_slot, resume_ml, p, sh, tg_id, simd_lane, simd_id);
}

kernel void qwen4_qsa_sdpa_prefill_gqa_nax_i8_mflash(
    device const float* q          [[buffer(0)]],
    device const char* k_cache     [[buffer(1)]],
    device const char* v_cache     [[buffer(2)]],
    device const half* k_scales    [[buffer(3)]],
    device const half* v_scales    [[buffer(4)]],
    device const uint* sel_blocks  [[buffer(5)]],
    device const uint* num_sel     [[buffer(6)]],
    device float* out              [[buffer(7)]],
    device const uint* blk_to_slot [[buffer(8)]],
    device float* resume_ml        [[buffer(9)]],
    constant QsaSdpaParams& p      [[buffer(10)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    threadgroup QsaGqaNaxShared sh;
    qwen4_qsa_sdpa_prefill_gqa_nax_impl<1, 1>(
        q, nullptr, nullptr, k_cache, v_cache, k_scales, v_scales,
        sel_blocks, num_sel, out, blk_to_slot, resume_ml, p, sh, tg_id, simd_lane, simd_id);
}

// Apple M5+ Batched-Q (`BQ = 2..4`, 32 Q-rows = 100% NAX M=32 tile!) Block-Union & Dense GQA NAX SDPA!
// - `IS_SPARSE == 1`: iterates deduplicated `(qmask << 28) | blk` union across `bq` adjacent queries
//   with per-query block mask + exact causal boundary -> 3-4x less KV DRAM bandwidth + 100% NAX utilization!
// - `IS_SPARSE == 0`: dense causal FlashAttention for Chunk 0 (`kv_len <= indexer_budget`) -> 32x KV reuse!
// TG SRAM: 27,012 B (<= 32 KiB). Grid: (n_kv_heads, ceil(q_len / bq), 1), TG: (128, 1, 1).
struct QsaGqaNaxBq4Shared {
    half q_tile[32][256];
    half kv_tile[16][256];
    float s_nax[32][16];
    half p_nax[32][16];
    float rs_tg[32];
    float inv_l_tg[32];
    uint tok_pos[16];
    uint tok_qmask[16];
    uint tile_has_valid;
    atomic_uint tile_needs_rescale;
};

template <int KV_FMT, int IS_SPARSE, int USE_MFLASH>
static inline void qwen4_qsa_sdpa_prefill_gqa_nax_bq4_impl(
    device const float* q,
    device const float* k_f32,
    device const float* v_f32,
    device const char* k_i8,
    device const char* v_i8,
    device const half* k_scales,
    device const half* v_scales,
    device const uint* union_blks,
    device const uint* union_counts,
    device float* out,
    device const uint* blk_to_slot,
    device float* resume_ml,
    constant QsaSdpaParams& p,
    threadgroup QsaGqaNaxBq4Shared& sh,
    uint2 tg_id,
    uint simd_lane,
    uint simd_id)
{
    const uint kv_head = tg_id.x;
    const uint grp = tg_id.y + ((USE_MFLASH != 0) ? p.split_start : 0u);
    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint bq = p._pad; // 2 or 4 (bq * gqa <= 32)
    const uint q_base = grp * bq;
    if (kv_head >= p.n_kv_heads || q_base >= p.q_len) return;

    const uint q_cnt = min(bq, p.q_len - q_base);
    const uint active_rows = q_cnt * gqa;
    const uint head_base = kv_head * gqa;
    const ulong head_tok_base = (ulong)kv_head * (ulong)p.max_seq;
    const uint n_grp = (p.head_dim + 63u) >> 6;

    uint valid_kv_arr[4];
    uint max_valid_kv = 0u;
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < 4u; ++qi) {
        if (qi < q_cnt) {
            const uint vk = min(p.kv_len, p.q_pos_offset + q_base + qi + 1u);
            valid_kv_arr[qi] = vk;
            max_valid_kv = max(max_valid_kv, vk);
        } else {
            valid_kv_arr[qi] = 0u;
        }
    }

    // 1. Pack `q_cnt * gqa` (<= 32) Q-heads into `sh.q_tile[32][256]` FP16
    for (uint r = simd_id; r < 32u; r += 4u) {
        threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.q_tile[r]);
        if (r < active_rows) {
            const uint ql = r / gqa;
            const uint hr = r - ql * gqa;
            const ulong q_off = ((ulong)(q_base + ql) * (ulong)p.n_heads + (ulong)(head_base + hr)) * (ulong)p.head_dim;
            if (p.head_dim == 256u) {
                device const float4* q4 = reinterpret_cast<device const float4*>(q + q_off);
                dst4[simd_lane] = half4(q4[simd_lane] * p.scale);
                dst4[32u + simd_lane] = half4(q4[32u + simd_lane] * p.scale);
            } else {
                for (uint d = simd_lane; d < 256u; d += 32u) {
                    sh.q_tile[r][d] = (d < p.head_dim) ? half(q[q_off + d] * p.scale) : half(0.0h);
                }
            }
        } else {
            dst4[simd_lane] = half4(0.0h);
            dst4[32u + simd_lane] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        32, 16, 256, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<4>> op_qk;

    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        32, 256, 16, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto tQ  = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.q_tile[0][0], dextents<int32_t, 2>(256, 32));
    auto tKV = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.kv_tile[0][0], dextents<int32_t, 2>(256, 16));
    auto tS  = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(&sh.s_nax[0][0], dextents<int32_t, 2>(16, 32));
    auto tP  = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.p_nax[0][0], dextents<int32_t, 2>(16, 32));

    auto cT_o = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    // 8 half-warps (simd_id*2 + hw) each own 4 rows: r = hw_id + k * 8 (k = 0..3)
    const uint hw = simd_lane >> 4;
    const uint col = simd_lane & 15u;
    const uint hw_id = simd_id * 2u + hw;

    float m_i[4];
    float l_i[4];
    if (USE_MFLASH != 0 && (p.resume_mode == 2u || p.resume_mode == 3u)) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
            if (cT_o.is_valid_element(i)) {
                auto idx = cT_o.get_multidimensional_index(i);
                const uint r = (uint)idx[1];
                const uint d = (uint)idx[0];
                if (r < active_rows && d < p.head_dim) {
                    const uint ql = r / gqa;
                    const uint hr = r - ql * gqa;
                    const ulong out_base = ((ulong)(q_base + ql) * (ulong)p.n_heads + (ulong)(head_base + hr)) * (ulong)p.head_dim;
                    cT_o[i] = out[out_base + d];
                } else {
                    cT_o[i] = 0.0f;
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint r = hw_id + k * 8u;
            if (r < active_rows) {
                const uint ql = r / gqa;
                const uint hr = r - ql * gqa;
                const ulong ml_slot = ((ulong)(q_base + ql) * (ulong)p.n_heads + (ulong)(head_base + hr)) * 2ul;
                m_i[k] = resume_ml[ml_slot + 0ul];
                l_i[k] = resume_ml[ml_slot + 1ul];
            } else {
                m_i[k] = -FLT_MAX;
                l_i[k] = 0.0f;
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
            if (cT_o.is_valid_element(i)) cT_o[i] = 0.0f;
        }
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            m_i[k] = -FLT_MAX;
            l_i[k] = 0.0f;
        }
    }

    const uint r_comp = p.compress_ratio;
    const uint blocks_per_tile = (IS_SPARSE != 0) ? (16u / r_comp) : 16u;
    const uint loop_end = (IS_SPARSE != 0) ? union_counts[grp] : max_valid_kv;
    device const uint* u_ptr = (IS_SPARSE != 0) ? (union_blks + (ulong)grp * (ulong)p.max_selected) : nullptr;
    const uint step_beg = (USE_MFLASH != 0 && p.resume_mode != 0u) ? p.step_start : 0u;
    const uint step_stop = (USE_MFLASH != 0 && p.resume_mode != 0u) ? min(loop_end, p.step_end) : loop_end;

    for (uint step = step_beg; step < step_stop; step += blocks_per_tile) {
        if (simd_id == 0u && simd_lane < 16u) {
            uint tp = 0xFFFFFFFFu;
            uint qm = 0u;
            if (IS_SPARSE != 0) {
                const uint b_local = simd_lane / r_comp;
                const uint t_local = simd_lane - b_local * r_comp;
                const uint ub = step + b_local;
                if (ub < step_stop) {
                    const uint entry = u_ptr[ub];
                    const uint blk = entry & 0x0FFFFFFFu;
                    const uint cand = blk * r_comp + t_local;
                    if (cand < max_valid_kv) {
                        tp = cand;
                        qm = entry >> 28;
                    }
                }
            } else {
                const uint cand = step + simd_lane;
                if (cand < step_stop) {
                    tp = cand;
                    qm = 0xFu;
                }
            }
            sh.tok_pos[simd_lane] = tp;
            sh.tok_qmask[simd_lane] = qm;
        }
        if (simd_id == 0u) {
            const bool v = (simd_lane < 16u) && (sh.tok_pos[simd_lane] != 0xFFFFFFFFu);
            const bool any_v = simd_any(v);
            if (simd_lane == 0u) {
                sh.tile_has_valid = any_v ? 1u : 0u;
                atomic_store_explicit(&sh.tile_needs_rescale, 0u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sh.tile_has_valid == 0u) continue;

        // 2. Collaboratively gather K tile [16, 256] -> FP16 `sh.kv_tile`
        for (uint tk = simd_id; tk < 16u; tk += 4u) {
            const uint tp = sh.tok_pos[tk];
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.kv_tile[tk]);
            if (tp != 0xFFFFFFFFu) {
                const ulong tok_idx = (USE_MFLASH != 0)
                    ? q4_mflash_tok_idx(head_tok_base, tp, blk_to_slot)
                    : (head_tok_base + (ulong)tp);
                const ulong kv_base = tok_idx * (ulong)p.head_dim;
                if (KV_FMT == 0) {
                    if (p.head_dim == 256u) {
                        device const float4* k4 = reinterpret_cast<device const float4*>(k_f32 + kv_base);
                        dst4[simd_lane] = half4(k4[simd_lane]);
                        dst4[32u + simd_lane] = half4(k4[32u + simd_lane]);
                    } else {
                        for (uint d = simd_lane; d < 256u; d += 32u) {
                            sh.kv_tile[tk][d] = (d < p.head_dim) ? half(k_f32[kv_base + d]) : half(0.0h);
                        }
                    }
                } else {
                    if (p.head_dim == 256u) {
                        const half4 ks4 = *reinterpret_cast<device const half4*>(k_scales + tok_idx * 4ul);
                        const float s_lo = float((simd_lane < 16u) ? ks4.x : ks4.y);
                        const float s_hi = float((simd_lane < 16u) ? ks4.z : ks4.w);
                        device const packed_char4* k4 = reinterpret_cast<device const packed_char4*>(k_i8 + kv_base);
                        dst4[simd_lane] = half4(float4(char4(k4[simd_lane])) * s_lo);
                        dst4[32u + simd_lane] = half4(float4(char4(k4[32u + simd_lane])) * s_hi);
                    } else {
                        for (uint d = simd_lane; d < 256u; d += 32u) {
                            if (d < p.head_dim) {
                                const float ks = float(k_scales[tok_idx * (ulong)n_grp + (ulong)(d >> 6)]);
                                sh.kv_tile[tk][d] = half((float)k_i8[kv_base + d] * ks);
                            } else {
                                sh.kv_tile[tk][d] = half(0.0h);
                            }
                        }
                    }
                }
            } else {
                dst4[simd_lane] = half4(0.0h);
                dst4[32u + simd_lane] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. NAX Q[32, 256] @ K[16, 256]^T -> S[32, 16]
        op_qk.run(tQ, tKV, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Strictly FP32 online softmax (s_nax -> separate p_nax) OVERLAPPED with V gather into kv_tile!
        // Kills 2 TG barriers per 16-token tile (7 -> 5 barriers/tile)!
        const uint tp_col = sh.tok_pos[col];
        const uint qm_col = sh.tok_qmask[col];
        bool local_rescale = false;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint r = hw_id + k * 8u;
            const float s_val = sh.s_nax[r][col];
            if (r < active_rows) {
                const uint ql = r / gqa;
                const bool valid_tok = (tp_col != 0xFFFFFFFFu) &&
                                       (tp_col < valid_kv_arr[ql]) &&
                                       ((qm_col & (1u << ql)) != 0u);
                const float s = valid_tok ? s_val : -FLT_MAX;
                float tile_max = s;
                tile_max = max(tile_max, simd_shuffle_xor(tile_max, 8u));
                tile_max = max(tile_max, simd_shuffle_xor(tile_max, 4u));
                tile_max = max(tile_max, simd_shuffle_xor(tile_max, 2u));
                tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1u));
                if (tile_max > -FLT_MAX * 0.5f) {
                    const float new_max = (l_i[k] > 0.0f) ? max(m_i[k], tile_max) : tile_max;
                    const float rs = (l_i[k] > 0.0f) ? exp(m_i[k] - new_max) : 0.0f;
                    const float w = valid_tok ? exp(s - new_max) : 0.0f;
                    float tile_sum = w;
                    tile_sum += simd_shuffle_xor(tile_sum, 8u);
                    tile_sum += simd_shuffle_xor(tile_sum, 4u);
                    tile_sum += simd_shuffle_xor(tile_sum, 2u);
                    tile_sum += simd_shuffle_xor(tile_sum, 1u);
                    sh.p_nax[r][col] = half(w);
                    if (col == 0u) {
                        const float rs_store = (l_i[k] > 0.0f) ? rs : 1.0f;
                        sh.rs_tg[r] = rs_store;
                        if (rs_store != 1.0f) local_rescale = true;
                    }
                    l_i[k] = l_i[k] * rs + tile_sum;
                    m_i[k] = new_max;
                } else {
                    sh.p_nax[r][col] = half(0.0h);
                    if (col == 0u) sh.rs_tg[r] = 1.0f;
                }
            } else {
                sh.p_nax[r][col] = half(0.0h);
                if (col == 0u) sh.rs_tg[r] = 1.0f;
            }
        }
        if (local_rescale) {
            atomic_store_explicit(&sh.tile_needs_rescale, 1u, memory_order_relaxed);
        }

        // 5. Collaboratively gather V tile [16, 256] -> FP16 `sh.kv_tile` (K is dead since Barrier #3!)
        for (uint tk = simd_id; tk < 16u; tk += 4u) {
            const uint tp = sh.tok_pos[tk];
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.kv_tile[tk]);
            if (tp != 0xFFFFFFFFu) {
                const ulong tok_idx = (USE_MFLASH != 0)
                    ? q4_mflash_tok_idx(head_tok_base, tp, blk_to_slot)
                    : (head_tok_base + (ulong)tp);
                const ulong kv_base = tok_idx * (ulong)p.head_dim;
                if (KV_FMT == 0) {
                    if (p.head_dim == 256u) {
                        device const float4* v4 = reinterpret_cast<device const float4*>(v_f32 + kv_base);
                        dst4[simd_lane] = half4(v4[simd_lane]);
                        dst4[32u + simd_lane] = half4(v4[32u + simd_lane]);
                    } else {
                        for (uint d = simd_lane; d < 256u; d += 32u) {
                            sh.kv_tile[tk][d] = (d < p.head_dim) ? half(v_f32[kv_base + d]) : half(0.0h);
                        }
                    }
                } else {
                    if (p.head_dim == 256u) {
                        const half4 vs4 = *reinterpret_cast<device const half4*>(v_scales + tok_idx * 4ul);
                        const float s_lo = float((simd_lane < 16u) ? vs4.x : vs4.y);
                        const float s_hi = float((simd_lane < 16u) ? vs4.z : vs4.w);
                        device const packed_char4* v4 = reinterpret_cast<device const packed_char4*>(v_i8 + kv_base);
                        dst4[simd_lane] = half4(float4(char4(v4[simd_lane])) * s_lo);
                        dst4[32u + simd_lane] = half4(float4(char4(v4[32u + simd_lane])) * s_hi);
                    } else {
                        for (uint d = simd_lane; d < 256u; d += 32u) {
                            if (d < p.head_dim) {
                                const float vs = float(v_scales[tok_idx * (ulong)n_grp + (ulong)(d >> 6)]);
                                sh.kv_tile[tk][d] = half((float)v_i8[kv_base + d] * vs);
                            } else {
                                sh.kv_tile[tk][d] = half(0.0h);
                            }
                        }
                    }
                }
            } else {
                dst4[simd_lane] = half4(0.0h);
                dst4[32u + simd_lane] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // In-register FP32 rescale of cT_o (skipped when all rows kept their previous max!)
        if (atomic_load_explicit(&sh.tile_needs_rescale, memory_order_relaxed) != 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
                if (cT_o.is_valid_element(i)) {
                    auto idx = cT_o.get_multidimensional_index(i);
                    cT_o[i] *= sh.rs_tg[(uint)idx[1]];
                }
            }
        }

        // 6. NAX O[32, 256] += P[32, 16] @ V[16, 256]
        op_pv.run(tP, tKV, cT_o);
        if (step + blocks_per_tile < step_stop) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (USE_MFLASH != 0 && (p.resume_mode == 1u || p.resume_mode == 2u)) {
        if (col == 0u) {
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 4u; ++k) {
                const uint r = hw_id + k * 8u;
                if (r < active_rows) {
                    const uint ql = r / gqa;
                    const uint hr = r - ql * gqa;
                    const ulong ml_slot = ((ulong)(q_base + ql) * (ulong)p.n_heads + (ulong)(head_base + hr)) * 2ul;
                    resume_ml[ml_slot + 0ul] = m_i[k];
                    resume_ml[ml_slot + 1ul] = l_i[k];
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
            if (cT_o.is_valid_element(i)) {
                auto idx = cT_o.get_multidimensional_index(i);
                const uint r = (uint)idx[1];
                const uint d = (uint)idx[0];
                if (r < active_rows && d < p.head_dim) {
                    const uint ql = r / gqa;
                    const uint hr = r - ql * gqa;
                    const ulong out_base = ((ulong)(q_base + ql) * (ulong)p.n_heads + (ulong)(head_base + hr)) * (ulong)p.head_dim;
                    out[out_base + d] = cT_o[i];
                }
            }
        }
        return;
    }

    if (col == 0u) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint r = hw_id + k * 8u;
            sh.inv_l_tg[r] = (l_i[k] > 0.0f) ? (1.0f / l_i[k]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
        if (cT_o.is_valid_element(i)) {
            auto idx = cT_o.get_multidimensional_index(i);
            const uint r = (uint)idx[1];
            const uint d = (uint)idx[0];
            if (r < active_rows && d < p.head_dim) {
                const uint ql = r / gqa;
                const uint hr = r - ql * gqa;
                const ulong out_base = ((ulong)(q_base + ql) * (ulong)p.n_heads + (ulong)(head_base + hr)) * (ulong)p.head_dim;
                out[out_base + d] = cT_o[i] * sh.inv_l_tg[r];
            }
        }
    }
}

kernel void qwen4_qsa_sdpa_prefill_gqa_nax_bq4_f32(
    device const float* q          [[buffer(0)]],
    device const float* k_cache    [[buffer(1)]],
    device const float* v_cache    [[buffer(2)]],
    device const uint* union_blks  [[buffer(3)]],
    device const uint* union_cnt   [[buffer(4)]],
    device float* out              [[buffer(5)]],
    constant QsaSdpaParams& p      [[buffer(6)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    threadgroup QsaGqaNaxBq4Shared sh;
    qwen4_qsa_sdpa_prefill_gqa_nax_bq4_impl<0, 1, 0>(
        q, k_cache, v_cache, nullptr, nullptr, nullptr, nullptr,
        union_blks, union_cnt, out, nullptr, nullptr, p, sh, tg_id, simd_lane, simd_id);
}

kernel void qwen4_qsa_sdpa_prefill_gqa_nax_bq4_i8(
    device const float* q          [[buffer(0)]],
    device const char* k_cache     [[buffer(1)]],
    device const char* v_cache     [[buffer(2)]],
    device const half* k_scales    [[buffer(3)]],
    device const half* v_scales    [[buffer(4)]],
    device const uint* union_blks  [[buffer(5)]],
    device const uint* union_cnt   [[buffer(6)]],
    device float* out              [[buffer(7)]],
    constant QsaSdpaParams& p      [[buffer(8)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    threadgroup QsaGqaNaxBq4Shared sh;
    qwen4_qsa_sdpa_prefill_gqa_nax_bq4_impl<1, 1, 0>(
        q, nullptr, nullptr, k_cache, v_cache, k_scales, v_scales,
        union_blks, union_cnt, out, nullptr, nullptr, p, sh, tg_id, simd_lane, simd_id);
}

kernel void qwen4_qsa_sdpa_dense_prefill_gqa_nax_i8(
    device const float* q          [[buffer(0)]],
    device const char* k_cache     [[buffer(1)]],
    device const char* v_cache     [[buffer(2)]],
    device const half* k_scales    [[buffer(3)]],
    device const half* v_scales    [[buffer(4)]],
    device float* out              [[buffer(5)]],
    constant QsaSdpaParams& p      [[buffer(6)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    threadgroup QsaGqaNaxBq4Shared sh;
    qwen4_qsa_sdpa_prefill_gqa_nax_bq4_impl<1, 0, 0>(
        q, nullptr, nullptr, k_cache, v_cache, k_scales, v_scales,
        nullptr, nullptr, out, nullptr, nullptr, p, sh, tg_id, simd_lane, simd_id);
}

kernel void qwen4_qsa_sdpa_dense_prefill_gqa_nax_f32(
    device const float* q          [[buffer(0)]],
    device const float* k_cache    [[buffer(1)]],
    device const float* v_cache    [[buffer(2)]],
    device float* out              [[buffer(3)]],
    constant QsaSdpaParams& p      [[buffer(4)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    threadgroup QsaGqaNaxBq4Shared sh;
    qwen4_qsa_sdpa_prefill_gqa_nax_bq4_impl<0, 0, 0>(
        q, k_cache, v_cache, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, out, nullptr, nullptr, p, sh, tg_id, simd_lane, simd_id);
}

kernel void qwen4_qsa_sdpa_prefill_gqa_nax_bq4_f32_mflash(
    device const float* q          [[buffer(0)]],
    device const float* k_cache    [[buffer(1)]],
    device const float* v_cache    [[buffer(2)]],
    device const uint* union_blks  [[buffer(3)]],
    device const uint* union_cnt   [[buffer(4)]],
    device float* out              [[buffer(5)]],
    device const uint* blk_to_slot [[buffer(6)]],
    device float* resume_ml        [[buffer(7)]],
    constant QsaSdpaParams& p      [[buffer(8)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    threadgroup QsaGqaNaxBq4Shared sh;
    qwen4_qsa_sdpa_prefill_gqa_nax_bq4_impl<0, 1, 1>(
        q, k_cache, v_cache, nullptr, nullptr, nullptr, nullptr,
        union_blks, union_cnt, out, blk_to_slot, resume_ml, p, sh, tg_id, simd_lane, simd_id);
}

kernel void qwen4_qsa_sdpa_prefill_gqa_nax_bq4_i8_mflash(
    device const float* q          [[buffer(0)]],
    device const char* k_cache     [[buffer(1)]],
    device const char* v_cache     [[buffer(2)]],
    device const half* k_scales    [[buffer(3)]],
    device const half* v_scales    [[buffer(4)]],
    device const uint* union_blks  [[buffer(5)]],
    device const uint* union_cnt   [[buffer(6)]],
    device float* out              [[buffer(7)]],
    device const uint* blk_to_slot [[buffer(8)]],
    device float* resume_ml        [[buffer(9)]],
    constant QsaSdpaParams& p      [[buffer(10)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    threadgroup QsaGqaNaxBq4Shared sh;
    qwen4_qsa_sdpa_prefill_gqa_nax_bq4_impl<1, 1, 1>(
        q, nullptr, nullptr, k_cache, v_cache, k_scales, v_scales,
        union_blks, union_cnt, out, blk_to_slot, resume_ml, p, sh, tg_id, simd_lane, simd_id);
}

kernel void qwen4_qsa_sdpa_dense_prefill_gqa_nax_i8_mflash(
    device const float* q          [[buffer(0)]],
    device const char* k_cache     [[buffer(1)]],
    device const char* v_cache     [[buffer(2)]],
    device const half* k_scales    [[buffer(3)]],
    device const half* v_scales    [[buffer(4)]],
    device float* out              [[buffer(5)]],
    device const uint* blk_to_slot [[buffer(6)]],
    device float* resume_ml        [[buffer(7)]],
    constant QsaSdpaParams& p      [[buffer(8)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    threadgroup QsaGqaNaxBq4Shared sh;
    qwen4_qsa_sdpa_prefill_gqa_nax_bq4_impl<1, 0, 1>(
        q, nullptr, nullptr, k_cache, v_cache, k_scales, v_scales,
        nullptr, nullptr, out, blk_to_slot, resume_ml, p, sh, tg_id, simd_lane, simd_id);
}

kernel void qwen4_qsa_sdpa_dense_prefill_gqa_nax_f32_mflash(
    device const float* q          [[buffer(0)]],
    device const float* k_cache    [[buffer(1)]],
    device const float* v_cache    [[buffer(2)]],
    device float* out              [[buffer(3)]],
    device const uint* blk_to_slot [[buffer(4)]],
    device float* resume_ml        [[buffer(5)]],
    constant QsaSdpaParams& p      [[buffer(6)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    threadgroup QsaGqaNaxBq4Shared sh;
    qwen4_qsa_sdpa_prefill_gqa_nax_bq4_impl<0, 0, 1>(
        q, k_cache, v_cache, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, out, blk_to_slot, resume_ml, p, sh, tg_id, simd_lane, simd_id);
}
#endif

static inline void q4_splitk_load_sg_hd256(
    device const float* sg_scratch,
    uint head,
    uint simd_id,
    uint head_dim,
    uint d0,
    thread float4& acc_a,
    thread float4& acc_b,
    thread float& sg_max,
    thread float& sg_sum,
    thread bool& sg_active)
{
    const ulong base = ((ulong)head * 4ul + (ulong)simd_id) * (ulong)(head_dim + 4u);
    acc_a = *reinterpret_cast<device const float4*>(sg_scratch + base + (ulong)d0);
    acc_b = *reinterpret_cast<device const float4*>(sg_scratch + base + (ulong)d0 + 4ul);
    sg_max = sg_scratch[base + (ulong)head_dim + 0ul];
    sg_sum = sg_scratch[base + (ulong)head_dim + 1ul];
    sg_active = (sg_scratch[base + (ulong)head_dim + 2ul] > 0.5f);
}

static inline void q4_splitk_save_sg_hd256(
    device float* sg_scratch,
    uint head,
    uint simd_id,
    uint simd_lane,
    uint head_dim,
    uint d0,
    float4 acc_a,
    float4 acc_b,
    float sg_max,
    float sg_sum,
    bool sg_active)
{
    const ulong base = ((ulong)head * 4ul + (ulong)simd_id) * (ulong)(head_dim + 4u);
    *reinterpret_cast<device float4*>(sg_scratch + base + (ulong)d0) = acc_a;
    *reinterpret_cast<device float4*>(sg_scratch + base + (ulong)d0 + 4ul) = acc_b;
    if (simd_lane == 0u) {
        sg_scratch[base + (ulong)head_dim + 0ul] = sg_max;
        sg_scratch[base + (ulong)head_dim + 1ul] = sg_sum;
        sg_scratch[base + (ulong)head_dim + 2ul] = sg_active ? 1.0f : 0.0f;
    }
}

template <int KV_FMT, int IS_SPARSE, int USE_MFLASH>
static inline void qwen4_qsa_sdpa_splitk_impl(
    device const float* q,
    device const float* k_f32,
    device const float* v_f32,
    device const char* k_i8,
    device const char* v_i8,
    device const half* k_scales,
    device const half* v_scales,
    device const uint* sel_blocks,
    device const uint* num_selected,
    device float* partial_out,
    device float* partial_ml,
    device const uint* blk_to_slot,
    device float* sg_scratch,
    constant QsaSdpaParams& p,
    threadgroup QsaSplitkShared& sh,
    uint3 tg_id,
    uint simd_lane,
    uint simd_id,
    uint simd_groups)
{
    const uint head = tg_id.x;
    const uint split_id = tg_id.y + ((USE_MFLASH != 0) ? p.split_start : 0u);
    const uint q_idx = tg_id.z;
    if (head >= p.n_heads || split_id >= p.num_splits || q_idx >= p.q_len) return;

    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint kv_head = head / gqa;
    const uint valid_kv = min(p.kv_len, p.q_pos_offset + q_idx + 1u);
    const uint n_grp = (p.head_dim + 63u) >> 6;

    const uint n_items = (IS_SPARSE != 0) ? num_selected[q_idx] : valid_kv;
    device const uint* sel_ptr = (IS_SPARSE != 0) ? (sel_blocks + (ulong)q_idx * (ulong)p.max_selected) : nullptr;

    const uint items_per_split = (n_items + p.num_splits - 1u) / p.num_splits;
    const uint sb_begin = split_id * items_per_split;
    const uint sb_end = min(n_items, sb_begin + items_per_split);

    const ulong slot_idx = (ulong)q_idx * (ulong)p.n_heads + (ulong)head;
    const ulong part_slot = slot_idx * (ulong)p.num_splits + (ulong)split_id;
    const ulong part_out_base = part_slot * (ulong)p.head_dim;

    if (sb_begin >= sb_end) {
        if (simd_id == 0u && simd_lane == 0u && p.num_splits > 1u) {
            partial_ml[part_slot * 2ul + 0ul] = -FLT_MAX;
            partial_ml[part_slot * 2ul + 1ul] = 0.0f;
        }
        const uint lid = simd_id * 32u + simd_lane;
        for (uint d = lid; d < p.head_dim; d += simd_groups * 32u) {
            partial_out[part_out_base + d] = 0.0f;
        }
        return;
    }

    const uint iter_beg = (USE_MFLASH != 0 && p.resume_mode != 0u) ? max(sb_begin, p.step_start) : sb_begin;
    const uint iter_end = (USE_MFLASH != 0 && p.resume_mode != 0u) ? min(sb_end, p.step_end) : sb_end;
    const ulong q_base = slot_idx * (ulong)p.head_dim;
    const ulong head_tok_base = (ulong)kv_head * (ulong)p.max_seq;

    if (p.head_dim == 256u) {
        const uint d0 = simd_lane * 8u;
        const uint g64 = simd_lane >> 3; // 0..3: exact Group-64 index for d0..d0+7!
        const float4 qa = *reinterpret_cast<device const float4*>(q + q_base + d0) * p.scale;
        const float4 qb = *reinterpret_cast<device const float4*>(q + q_base + d0 + 4u) * p.scale;
        float4 acc_a = float4(0.0f);
        float4 acc_b = float4(0.0f);

        float sg_max = -FLT_MAX;
        float sg_sum = 0.0f;
        bool sg_active = false;
        if (USE_MFLASH != 0 && (p.resume_mode == 2u || p.resume_mode == 3u)) {
            q4_splitk_load_sg_hd256(sg_scratch, head, simd_id, p.head_dim, d0, acc_a, acc_b, sg_max, sg_sum, sg_active);
        }

        if (IS_SPARSE != 0) {
            const uint r = p.compress_ratio;
            for (uint sb = iter_beg; sb < iter_end; ++sb) {
                const uint blk = sel_ptr[sb];
                const uint blk_start = blk * r;
                if (blk_start >= valid_kv) continue;
                const uint blk_end = min(blk_start + r, valid_kv);

                for (uint tp = blk_start + simd_id; tp < blk_end; tp += simd_groups) {
                    const ulong tok_idx = (USE_MFLASH != 0)
                        ? q4_mflash_tok_idx(head_tok_base, tp, blk_to_slot)
                        : (head_tok_base + (ulong)tp);
                    const ulong kv_base = tok_idx * 256ul + (ulong)d0;
                    float partial;
                    float4 va, vb;
                    if (KV_FMT == 0) {
                        const float4 ka = *reinterpret_cast<device const float4*>(k_f32 + kv_base);
                        const float4 kb = *reinterpret_cast<device const float4*>(k_f32 + kv_base + 4u);
                        partial = dot(qa, ka) + dot(qb, kb);
                        va = *reinterpret_cast<device const float4*>(v_f32 + kv_base);
                        vb = *reinterpret_cast<device const float4*>(v_f32 + kv_base + 4u);
                    } else {
                        const float ks = float(k_scales[tok_idx * 4ul + (ulong)g64]);
                        const float vs = float(v_scales[tok_idx * 4ul + (ulong)g64]);
                        const char4 ka = char4(*reinterpret_cast<device const packed_char4*>(k_i8 + kv_base));
                        const char4 kb = char4(*reinterpret_cast<device const packed_char4*>(k_i8 + kv_base + 4u));
                        partial = (dot(qa, float4(ka)) + dot(qb, float4(kb))) * ks;
                        const char4 vca = char4(*reinterpret_cast<device const packed_char4*>(v_i8 + kv_base));
                        const char4 vcb = char4(*reinterpret_cast<device const packed_char4*>(v_i8 + kv_base + 4u));
                        va = float4(vca) * vs;
                        vb = float4(vcb) * vs;
                    }
                    const float score = simd_sum(partial);
                    if (!sg_active) {
                        sg_max = score; sg_sum = 1.0f; acc_a = va; acc_b = vb; sg_active = true;
                    } else if (score > sg_max) {
                        const float factor = exp(sg_max - score);
                        sg_sum = sg_sum * factor + 1.0f;
                        acc_a = fma(acc_a, factor, va);
                        acc_b = fma(acc_b, factor, vb);
                        sg_max = score;
                    } else {
                        const float w = exp(score - sg_max);
                        sg_sum += w;
                        acc_a = fma(w, va, acc_a);
                        acc_b = fma(w, vb, acc_b);
                    }
                }
            }
        } else {
            uint tp0 = sb_begin + simd_id;
            if (tp0 < iter_beg) {
                tp0 += ((iter_beg - tp0 + simd_groups - 1u) / simd_groups) * simd_groups;
            }
            for (uint tp = tp0; tp < iter_end; tp += simd_groups) {
                const ulong tok_idx = (USE_MFLASH != 0)
                    ? q4_mflash_tok_idx(head_tok_base, tp, blk_to_slot)
                    : (head_tok_base + (ulong)tp);
                const ulong kv_base = tok_idx * 256ul + (ulong)d0;
                float partial;
                float4 va, vb;
                if (KV_FMT == 0) {
                    const float4 ka = *reinterpret_cast<device const float4*>(k_f32 + kv_base);
                    const float4 kb = *reinterpret_cast<device const float4*>(k_f32 + kv_base + 4u);
                    partial = dot(qa, ka) + dot(qb, kb);
                    va = *reinterpret_cast<device const float4*>(v_f32 + kv_base);
                    vb = *reinterpret_cast<device const float4*>(v_f32 + kv_base + 4u);
                } else {
                    const float ks = float(k_scales[tok_idx * 4ul + (ulong)g64]);
                    const float vs = float(v_scales[tok_idx * 4ul + (ulong)g64]);
                    const char4 ka = char4(*reinterpret_cast<device const packed_char4*>(k_i8 + kv_base));
                    const char4 kb = char4(*reinterpret_cast<device const packed_char4*>(k_i8 + kv_base + 4u));
                    partial = (dot(qa, float4(ka)) + dot(qb, float4(kb))) * ks;
                    const char4 vca = char4(*reinterpret_cast<device const packed_char4*>(v_i8 + kv_base));
                    const char4 vcb = char4(*reinterpret_cast<device const packed_char4*>(v_i8 + kv_base + 4u));
                    va = float4(vca) * vs;
                    vb = float4(vcb) * vs;
                }
                const float score = simd_sum(partial);
                if (!sg_active) {
                    sg_max = score; sg_sum = 1.0f; acc_a = va; acc_b = vb; sg_active = true;
                } else if (score > sg_max) {
                    const float factor = exp(sg_max - score);
                    sg_sum = sg_sum * factor + 1.0f;
                    acc_a = fma(acc_a, factor, va);
                    acc_b = fma(acc_b, factor, vb);
                    sg_max = score;
                } else {
                    const float w = exp(score - sg_max);
                    sg_sum += w;
                    acc_a = fma(w, va, acc_a);
                    acc_b = fma(w, vb, acc_b);
                }
            }
        }

        if (USE_MFLASH != 0 && (p.resume_mode == 1u || p.resume_mode == 2u)) {
            q4_splitk_save_sg_hd256(sg_scratch, head, simd_id, simd_lane, p.head_dim, d0, acc_a, acc_b, sg_max, sg_sum, sg_active);
            return;
        }

        if (simd_lane == 0u) {
            sh.tg_max[simd_id] = sg_active ? sg_max : -FLT_MAX;
            sh.tg_sum[simd_id] = sg_active ? sg_sum : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float global_max = -FLT_MAX;
        for (uint s = 0u; s < simd_groups; ++s) global_max = max(global_max, sh.tg_max[s]);
        if (simd_lane == 0u) {
            const float sm = sh.tg_max[simd_id];
            const float factor = (sh.tg_sum[simd_id] > 0.0f) ? exp(sm - global_max) : 0.0f;
            sh.tg_factor[simd_id] = factor;
            sh.tg_sum[simd_id] *= factor;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u && simd_lane == 0u) {
            float total_sum = 0.0f;
            for (uint s = 0u; s < simd_groups; ++s) total_sum += sh.tg_sum[s];
            sh.inv_total_sum = (p.num_splits == 1u)
                ? ((total_sum > 0.0f) ? (1.0f / total_sum) : 0.0f)
                : 1.0f;
            if (p.num_splits > 1u) {
                partial_ml[part_slot * 2ul + 0ul] = (total_sum > 0.0f) ? global_max : -FLT_MAX;
                partial_ml[part_slot * 2ul + 1ul] = total_sum;
            }
        }

        const float f_sg = sh.tg_factor[simd_id];
        *reinterpret_cast<threadgroup float4*>(&sh.tg_acc[simd_id][d0]) = acc_a * f_sg;
        *reinterpret_cast<threadgroup float4*>(&sh.tg_acc[simd_id][d0 + 4u]) = acc_b * f_sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float norm_s = sh.inv_total_sum;
        const uint lid = simd_id * 32u + simd_lane;
        for (uint d = lid; d < 256u; d += 128u) {
            float merged = sh.tg_acc[0][d] + sh.tg_acc[1][d] + sh.tg_acc[2][d] + sh.tg_acc[3][d];
            partial_out[part_out_base + d] = merged * norm_s;
        }
        return;
    }

    const uint num_chunks = (p.head_dim + 31u) >> 5;
    float q_reg[8];
    float acc[8];
    for (uint c = 0u; c < num_chunks; ++c) {
        const uint d = c * 32u + simd_lane;
        q_reg[c] = (d < p.head_dim) ? (q[q_base + d] * p.scale) : 0.0f;
        acc[c] = 0.0f;
    }

    float sg_max = -FLT_MAX;
    float sg_sum = 0.0f;
    bool sg_active = false;
    if (USE_MFLASH != 0 && (p.resume_mode == 2u || p.resume_mode == 3u)) {
        const ulong base = ((ulong)head * 4ul + (ulong)simd_id) * (ulong)(p.head_dim + 4u);
        for (uint c = 0u; c < num_chunks; ++c) {
            const uint d = c * 32u + simd_lane;
            if (d < p.head_dim) acc[c] = sg_scratch[base + (ulong)d];
        }
        sg_max = sg_scratch[base + (ulong)p.head_dim + 0ul];
        sg_sum = sg_scratch[base + (ulong)p.head_dim + 1ul];
        sg_active = (sg_scratch[base + (ulong)p.head_dim + 2ul] > 0.5f);
    }

    if (IS_SPARSE != 0) {
        const uint r = p.compress_ratio;
        for (uint sb = iter_beg; sb < iter_end; ++sb) {
            const uint blk = sel_ptr[sb];
            const uint blk_start = blk * r;
            if (blk_start >= valid_kv) continue;
            const uint blk_end = min(blk_start + r, valid_kv);

            for (uint tp = blk_start + simd_id; tp < blk_end; tp += simd_groups) {
                const ulong tok_idx = (USE_MFLASH != 0)
                    ? q4_mflash_tok_idx(head_tok_base, tp, blk_to_slot)
                    : (head_tok_base + (ulong)tp);
                const ulong kv_base = tok_idx * (ulong)p.head_dim;
                float partial = 0.0f;
                float v_val[8];

                if (KV_FMT == 0) {
                    for (uint c = 0u; c < num_chunks; ++c) {
                        const uint d = c * 32u + simd_lane;
                        if (d < p.head_dim) {
                            partial += q_reg[c] * k_f32[kv_base + d];
                            v_val[c] = v_f32[kv_base + d];
                        } else {
                            v_val[c] = 0.0f;
                        }
                    }
                } else {
                    for (uint c = 0u; c < num_chunks; ++c) {
                        const uint d = c * 32u + simd_lane;
                        if (d < p.head_dim) {
                            const ulong sc_i = tok_idx * (ulong)n_grp + (ulong)(d >> 6);
                            partial += q_reg[c] * ((float)k_i8[kv_base + d] * float(k_scales[sc_i]));
                            v_val[c] = (float)v_i8[kv_base + d] * float(v_scales[sc_i]);
                        } else {
                            v_val[c] = 0.0f;
                        }
                    }
                }
                const float score = simd_sum(partial);
                if (!sg_active) {
                    sg_max = score; sg_sum = 1.0f;
                    for (uint c = 0u; c < num_chunks; ++c) acc[c] = v_val[c];
                    sg_active = true;
                } else if (score > sg_max) {
                    const float factor = exp(sg_max - score);
                    sg_sum = sg_sum * factor + 1.0f;
                    for (uint c = 0u; c < num_chunks; ++c) acc[c] = acc[c] * factor + v_val[c];
                    sg_max = score;
                } else {
                    const float w = exp(score - sg_max);
                    sg_sum += w;
                    for (uint c = 0u; c < num_chunks; ++c) acc[c] += w * v_val[c];
                }
            }
        }
    } else {
        uint tp0 = sb_begin + simd_id;
        if (tp0 < iter_beg) {
            tp0 += ((iter_beg - tp0 + simd_groups - 1u) / simd_groups) * simd_groups;
        }
        for (uint tp = tp0; tp < iter_end; tp += simd_groups) {
            const ulong tok_idx = (USE_MFLASH != 0)
                ? q4_mflash_tok_idx(head_tok_base, tp, blk_to_slot)
                : (head_tok_base + (ulong)tp);
            const ulong kv_base = tok_idx * (ulong)p.head_dim;
            float partial = 0.0f;
            float v_val[8];

            if (KV_FMT == 0) {
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < p.head_dim) {
                        partial += q_reg[c] * k_f32[kv_base + d];
                        v_val[c] = v_f32[kv_base + d];
                    } else {
                        v_val[c] = 0.0f;
                    }
                }
            } else {
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < p.head_dim) {
                        const ulong sc_i = tok_idx * (ulong)n_grp + (ulong)(d >> 6);
                        partial += q_reg[c] * ((float)k_i8[kv_base + d] * float(k_scales[sc_i]));
                        v_val[c] = (float)v_i8[kv_base + d] * float(v_scales[sc_i]);
                    } else {
                        v_val[c] = 0.0f;
                    }
                }
            }
            const float score = simd_sum(partial);
            if (!sg_active) {
                sg_max = score; sg_sum = 1.0f;
                for (uint c = 0u; c < num_chunks; ++c) acc[c] = v_val[c];
                sg_active = true;
            } else if (score > sg_max) {
                const float factor = exp(sg_max - score);
                sg_sum = sg_sum * factor + 1.0f;
                for (uint c = 0u; c < num_chunks; ++c) acc[c] = acc[c] * factor + v_val[c];
                sg_max = score;
            } else {
                const float w = exp(score - sg_max);
                sg_sum += w;
                for (uint c = 0u; c < num_chunks; ++c) acc[c] += w * v_val[c];
            }
        }
    }

    if (USE_MFLASH != 0 && (p.resume_mode == 1u || p.resume_mode == 2u)) {
        const ulong base = ((ulong)head * 4ul + (ulong)simd_id) * (ulong)(p.head_dim + 4u);
        for (uint c = 0u; c < num_chunks; ++c) {
            const uint d = c * 32u + simd_lane;
            if (d < p.head_dim) sg_scratch[base + (ulong)d] = acc[c];
        }
        if (simd_lane == 0u) {
            sg_scratch[base + (ulong)p.head_dim + 0ul] = sg_max;
            sg_scratch[base + (ulong)p.head_dim + 1ul] = sg_sum;
            sg_scratch[base + (ulong)p.head_dim + 2ul] = sg_active ? 1.0f : 0.0f;
        }
        return;
    }

    if (simd_lane == 0u) {
        sh.tg_max[simd_id] = sg_active ? sg_max : -FLT_MAX;
        sh.tg_sum[simd_id] = sg_active ? sg_sum : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float global_max = -FLT_MAX;
    for (uint s = 0u; s < simd_groups; ++s) global_max = max(global_max, sh.tg_max[s]);

    if (simd_lane == 0u) {
        const float sm = sh.tg_max[simd_id];
        const float factor = (sh.tg_sum[simd_id] > 0.0f) ? exp(sm - global_max) : 0.0f;
        sh.tg_factor[simd_id] = factor;
        sh.tg_sum[simd_id] *= factor;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && simd_lane == 0u) {
        float total_sum = 0.0f;
        for (uint s = 0u; s < simd_groups; ++s) total_sum += sh.tg_sum[s];
        sh.inv_total_sum = (p.num_splits == 1u)
            ? ((total_sum > 0.0f) ? (1.0f / total_sum) : 0.0f)
            : 1.0f;
        if (p.num_splits > 1u) {
            partial_ml[part_slot * 2ul + 0ul] = (total_sum > 0.0f) ? global_max : -FLT_MAX;
            partial_ml[part_slot * 2ul + 1ul] = total_sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float norm_s = sh.inv_total_sum;

    for (uint c = 0u; c < num_chunks; ++c) {
        sh.tg_acc[simd_id][simd_lane] = acc[c] * sh.tg_factor[simd_id];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            const uint d = c * 32u + simd_lane;
            if (d < p.head_dim) {
                float merged = 0.0f;
                for (uint s = 0u; s < simd_groups; ++s) merged += sh.tg_acc[s][simd_lane];
                partial_out[part_out_base + d] = merged * norm_s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void qwen4_qsa_sdpa_splitk_f32(
    device const float* q          [[buffer(0)]],
    device const float* k_cache    [[buffer(1)]],
    device const float* v_cache    [[buffer(2)]],
    device const uint* sel_blocks  [[buffer(3)]],
    device const uint* num_sel     [[buffer(4)]],
    device float* partial_out      [[buffer(5)]],
    device float* partial_ml       [[buffer(6)]],
    constant QsaSdpaParams& p      [[buffer(7)]],
    uint3 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint simd_groups               [[simdgroups_per_threadgroup]])
{
    threadgroup QsaSplitkShared sh;
    qwen4_qsa_sdpa_splitk_impl<0, 1, 0>(
        q, k_cache, v_cache, nullptr, nullptr, nullptr, nullptr,
        sel_blocks, num_sel, partial_out, partial_ml, nullptr, nullptr, p, sh, tg_id, simd_lane, simd_id, simd_groups);
}

kernel void qwen4_qsa_sdpa_splitk_i8(
    device const float* q          [[buffer(0)]],
    device const char* k_cache     [[buffer(1)]],
    device const char* v_cache     [[buffer(2)]],
    device const half* k_scales    [[buffer(3)]],
    device const half* v_scales    [[buffer(4)]],
    device const uint* sel_blocks  [[buffer(5)]],
    device const uint* num_sel     [[buffer(6)]],
    device float* partial_out      [[buffer(7)]],
    device float* partial_ml       [[buffer(8)]],
    constant QsaSdpaParams& p      [[buffer(9)]],
    uint3 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint simd_groups               [[simdgroups_per_threadgroup]])
{
    threadgroup QsaSplitkShared sh;
    qwen4_qsa_sdpa_splitk_impl<1, 1, 0>(
        q, nullptr, nullptr, k_cache, v_cache, k_scales, v_scales,
        sel_blocks, num_sel, partial_out, partial_ml, nullptr, nullptr, p, sh, tg_id, simd_lane, simd_id, simd_groups);
}

kernel void qwen4_qsa_sdpa_dense_splitk_f32(
    device const float* q          [[buffer(0)]],
    device const float* k_cache    [[buffer(1)]],
    device const float* v_cache    [[buffer(2)]],
    device float* partial_out      [[buffer(3)]],
    device float* partial_ml       [[buffer(4)]],
    constant QsaSdpaParams& p      [[buffer(5)]],
    uint3 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint simd_groups               [[simdgroups_per_threadgroup]])
{
    threadgroup QsaSplitkShared sh;
    qwen4_qsa_sdpa_splitk_impl<0, 0, 0>(
        q, k_cache, v_cache, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, partial_out, partial_ml, nullptr, nullptr, p, sh, tg_id, simd_lane, simd_id, simd_groups);
}

kernel void qwen4_qsa_sdpa_dense_splitk_i8(
    device const float* q          [[buffer(0)]],
    device const char* k_cache     [[buffer(1)]],
    device const char* v_cache     [[buffer(2)]],
    device const half* k_scales    [[buffer(3)]],
    device const half* v_scales    [[buffer(4)]],
    device float* partial_out      [[buffer(5)]],
    device float* partial_ml       [[buffer(6)]],
    constant QsaSdpaParams& p      [[buffer(7)]],
    uint3 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint simd_groups               [[simdgroups_per_threadgroup]])
{
    threadgroup QsaSplitkShared sh;
    qwen4_qsa_sdpa_splitk_impl<1, 0, 0>(
        q, nullptr, nullptr, k_cache, v_cache, k_scales, v_scales,
        nullptr, nullptr, partial_out, partial_ml, nullptr, nullptr, p, sh, tg_id, simd_lane, simd_id, simd_groups);
}

kernel void qwen4_qsa_sdpa_splitk_f32_mflash(
    device const float* q          [[buffer(0)]],
    device const float* k_cache    [[buffer(1)]],
    device const float* v_cache    [[buffer(2)]],
    device const uint* sel_blocks  [[buffer(3)]],
    device const uint* num_sel     [[buffer(4)]],
    device float* partial_out      [[buffer(5)]],
    device float* partial_ml       [[buffer(6)]],
    device const uint* blk_to_slot [[buffer(7)]],
    device float* sg_scratch       [[buffer(8)]],
    constant QsaSdpaParams& p      [[buffer(9)]],
    uint3 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint simd_groups               [[simdgroups_per_threadgroup]])
{
    threadgroup QsaSplitkShared sh;
    qwen4_qsa_sdpa_splitk_impl<0, 1, 1>(
        q, k_cache, v_cache, nullptr, nullptr, nullptr, nullptr,
        sel_blocks, num_sel, partial_out, partial_ml, blk_to_slot, sg_scratch, p, sh, tg_id, simd_lane, simd_id, simd_groups);
}

kernel void qwen4_qsa_sdpa_dense_splitk_f32_mflash(
    device const float* q          [[buffer(0)]],
    device const float* k_cache    [[buffer(1)]],
    device const float* v_cache    [[buffer(2)]],
    device float* partial_out      [[buffer(3)]],
    device float* partial_ml       [[buffer(4)]],
    device const uint* blk_to_slot [[buffer(5)]],
    device float* sg_scratch       [[buffer(6)]],
    constant QsaSdpaParams& p      [[buffer(7)]],
    uint3 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint simd_groups               [[simdgroups_per_threadgroup]])
{
    threadgroup QsaSplitkShared sh;
    qwen4_qsa_sdpa_splitk_impl<0, 0, 1>(
        q, k_cache, v_cache, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, partial_out, partial_ml, blk_to_slot, sg_scratch, p, sh, tg_id, simd_lane, simd_id, simd_groups);
}

kernel void qwen4_qsa_sdpa_splitk_i8_mflash(
    device const float* q          [[buffer(0)]],
    device const char* k_cache     [[buffer(1)]],
    device const char* v_cache     [[buffer(2)]],
    device const half* k_scales    [[buffer(3)]],
    device const half* v_scales    [[buffer(4)]],
    device const uint* sel_blocks  [[buffer(5)]],
    device const uint* num_sel     [[buffer(6)]],
    device float* partial_out      [[buffer(7)]],
    device float* partial_ml       [[buffer(8)]],
    device const uint* blk_to_slot [[buffer(9)]],
    device float* sg_scratch       [[buffer(10)]],
    constant QsaSdpaParams& p      [[buffer(11)]],
    uint3 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint simd_groups               [[simdgroups_per_threadgroup]])
{
    threadgroup QsaSplitkShared sh;
    qwen4_qsa_sdpa_splitk_impl<1, 1, 1>(
        q, nullptr, nullptr, k_cache, v_cache, k_scales, v_scales,
        sel_blocks, num_sel, partial_out, partial_ml, blk_to_slot, sg_scratch, p, sh, tg_id, simd_lane, simd_id, simd_groups);
}

kernel void qwen4_qsa_sdpa_dense_splitk_i8_mflash(
    device const float* q          [[buffer(0)]],
    device const char* k_cache     [[buffer(1)]],
    device const char* v_cache     [[buffer(2)]],
    device const half* k_scales    [[buffer(3)]],
    device const half* v_scales    [[buffer(4)]],
    device float* partial_out      [[buffer(5)]],
    device float* partial_ml       [[buffer(6)]],
    device const uint* blk_to_slot [[buffer(7)]],
    device float* sg_scratch       [[buffer(8)]],
    constant QsaSdpaParams& p      [[buffer(9)]],
    uint3 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint simd_groups               [[simdgroups_per_threadgroup]])
{
    threadgroup QsaSplitkShared sh;
    qwen4_qsa_sdpa_splitk_impl<1, 0, 1>(
        q, nullptr, nullptr, k_cache, v_cache, k_scales, v_scales,
        nullptr, nullptr, partial_out, partial_ml, blk_to_slot, sg_scratch, p, sh, tg_id, simd_lane, simd_id, simd_groups);
}

// ============================================================================
// 6b. Zero-Barrier 2-Head GQA Split-K Decode/Verify (head_dim == 256, kv=i8)
// Pairs 2 adjacent GQA Q-heads sharing the same KV head per TG (128 threads = 4 SGs):
// - ZERO inner-loop TG barriers, ZERO union pass, ~36 regs/thread (0 spills!)
// - Halves all k_i8/v_i8/k_scales/v_scales loads & Group-64 dequant ALU
// - Preserves exact 4-SG x 8-split FP32 reduction tree (bit-exact parity!)
// Grid: (n_heads / 2, num_splits, q_len), TG: (128, 1, 1).
// ============================================================================

struct QsaSplitkGqa2Shared {
    float tg_max[2][4];
    float tg_sum[2][4];
    float tg_factor[2][4];
    float inv_total_sum[2];
    float tg_acc[2][4][256];
};

template <int IS_SPARSE, int USE_MFLASH>
static inline void qwen4_qsa_sdpa_splitk_gqa2_i8_impl(
    device const float* q,
    device const char* k_i8,
    device const char* v_i8,
    device const half* k_scales,
    device const half* v_scales,
    device const uint* sel_blocks,
    device const uint* num_selected,
    device float* partial_out,
    device float* partial_ml,
    device const uint* blk_to_slot,
    device float* sg_scratch,
    constant QsaSdpaParams& p,
    threadgroup QsaSplitkGqa2Shared& sh,
    uint3 tg_id,
    uint simd_lane,
    uint simd_id)
{
    const uint head0 = tg_id.x * 2u;
    const uint split_id = tg_id.y + ((USE_MFLASH != 0) ? p.split_start : 0u);
    const uint q_idx = tg_id.z;
    if (head0 + 1u >= p.n_heads || split_id >= p.num_splits || q_idx >= p.q_len) return;

    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint kv_head = head0 / gqa;
    const uint valid_kv = min(p.kv_len, p.q_pos_offset + q_idx + 1u);

    const uint n_items = (IS_SPARSE != 0) ? num_selected[q_idx] : valid_kv;
    device const uint* sel_ptr = (IS_SPARSE != 0) ? (sel_blocks + (ulong)q_idx * (ulong)p.max_selected) : nullptr;

    const uint items_per_split = (n_items + p.num_splits - 1u) / p.num_splits;
    const uint sb_begin = split_id * items_per_split;
    const uint sb_end = min(n_items, sb_begin + items_per_split);

    const ulong slot0 = (ulong)q_idx * (ulong)p.n_heads + (ulong)head0;
    const ulong slot1 = slot0 + 1ul;
    const ulong part_slot0 = slot0 * (ulong)p.num_splits + (ulong)split_id;
    const ulong part_slot1 = slot1 * (ulong)p.num_splits + (ulong)split_id;
    const ulong part_out0 = part_slot0 * 256ul;
    const ulong part_out1 = part_slot1 * 256ul;

    if (sb_begin >= sb_end) {
        if (simd_id == 0u && simd_lane == 0u && p.num_splits > 1u) {
            partial_ml[part_slot0 * 2ul + 0ul] = -FLT_MAX;
            partial_ml[part_slot0 * 2ul + 1ul] = 0.0f;
            partial_ml[part_slot1 * 2ul + 0ul] = -FLT_MAX;
            partial_ml[part_slot1 * 2ul + 1ul] = 0.0f;
        }
        const uint lid = simd_id * 32u + simd_lane;
        for (uint d = lid; d < 256u; d += 128u) {
            partial_out[part_out0 + d] = 0.0f;
            partial_out[part_out1 + d] = 0.0f;
        }
        return;
    }

    const uint iter_beg = (USE_MFLASH != 0 && p.resume_mode != 0u) ? max(sb_begin, p.step_start) : sb_begin;
    const uint iter_end = (USE_MFLASH != 0 && p.resume_mode != 0u) ? min(sb_end, p.step_end) : sb_end;

    const uint d0 = simd_lane * 8u;
    const uint g64 = simd_lane >> 3;
    const ulong head_tok_base = (ulong)kv_head * (ulong)p.max_seq;

    const float4 qa0 = *reinterpret_cast<device const float4*>(q + slot0 * 256ul + (ulong)d0) * p.scale;
    const float4 qb0 = *reinterpret_cast<device const float4*>(q + slot0 * 256ul + (ulong)d0 + 4ul) * p.scale;
    const float4 qa1 = *reinterpret_cast<device const float4*>(q + slot1 * 256ul + (ulong)d0) * p.scale;
    const float4 qb1 = *reinterpret_cast<device const float4*>(q + slot1 * 256ul + (ulong)d0 + 4ul) * p.scale;

    float4 acc_a0 = float4(0.0f), acc_b0 = float4(0.0f);
    float4 acc_a1 = float4(0.0f), acc_b1 = float4(0.0f);
    float sg_max0 = -FLT_MAX, sg_sum0 = 0.0f;
    float sg_max1 = -FLT_MAX, sg_sum1 = 0.0f;
    bool sg_active = false;
    if (USE_MFLASH != 0 && (p.resume_mode == 2u || p.resume_mode == 3u)) {
        bool a0 = false, a1 = false;
        q4_splitk_load_sg_hd256(sg_scratch, head0 + 0u, simd_id, 256u, d0, acc_a0, acc_b0, sg_max0, sg_sum0, a0);
        q4_splitk_load_sg_hd256(sg_scratch, head0 + 1u, simd_id, 256u, d0, acc_a1, acc_b1, sg_max1, sg_sum1, a1);
        sg_active = a0;
    }

    if (IS_SPARSE != 0) {
        const uint r = p.compress_ratio;
        for (uint sb = iter_beg; sb < iter_end; ++sb) {
            const uint blk = sel_ptr[sb];
            const uint blk_start = blk * r;
            if (blk_start >= valid_kv) continue;
            const uint blk_end = min(blk_start + r, valid_kv);

            for (uint tp = blk_start + simd_id; tp < blk_end; tp += 4u) {
                const ulong tok_idx = (USE_MFLASH != 0)
                    ? q4_mflash_tok_idx(head_tok_base, tp, blk_to_slot)
                    : (head_tok_base + (ulong)tp);
                const ulong kv_base = tok_idx * 256ul + (ulong)d0;
                const float ks = float(k_scales[tok_idx * 4ul + (ulong)g64]);
                const float vs = float(v_scales[tok_idx * 4ul + (ulong)g64]);
                const uint2 kw = *reinterpret_cast<device const uint2*>(k_i8 + kv_base);
                const uint2 vw = *reinterpret_cast<device const uint2*>(v_i8 + kv_base);
                const float4 ka = float4(as_type<char4>(kw.x));
                const float4 kb = float4(as_type<char4>(kw.y));
                const float4 va = float4(as_type<char4>(vw.x)) * vs;
                const float4 vb = float4(as_type<char4>(vw.y)) * vs;

                const float score0 = simd_sum((dot(qa0, ka) + dot(qb0, kb)) * ks);
                const float score1 = simd_sum((dot(qa1, ka) + dot(qb1, kb)) * ks);

                if (!sg_active) {
                    sg_max0 = score0; sg_sum0 = 1.0f; acc_a0 = va; acc_b0 = vb;
                    sg_max1 = score1; sg_sum1 = 1.0f; acc_a1 = va; acc_b1 = vb;
                    sg_active = true;
                } else {
                    if (score0 > sg_max0) {
                        const float f0 = exp(sg_max0 - score0);
                        sg_sum0 = sg_sum0 * f0 + 1.0f;
                        acc_a0 = fma(acc_a0, f0, va);
                        acc_b0 = fma(acc_b0, f0, vb);
                        sg_max0 = score0;
                    } else {
                        const float w0 = exp(score0 - sg_max0);
                        sg_sum0 += w0;
                        acc_a0 = fma(w0, va, acc_a0);
                        acc_b0 = fma(w0, vb, acc_b0);
                    }
                    if (score1 > sg_max1) {
                        const float f1 = exp(sg_max1 - score1);
                        sg_sum1 = sg_sum1 * f1 + 1.0f;
                        acc_a1 = fma(acc_a1, f1, va);
                        acc_b1 = fma(acc_b1, f1, vb);
                        sg_max1 = score1;
                    } else {
                        const float w1 = exp(score1 - sg_max1);
                        sg_sum1 += w1;
                        acc_a1 = fma(w1, va, acc_a1);
                        acc_b1 = fma(w1, vb, acc_b1);
                    }
                }
            }
        }
    } else {
        uint tp0 = sb_begin + simd_id;
        if (tp0 < iter_beg) {
            tp0 += ((iter_beg - tp0 + 3u) >> 2) * 4u;
        }
        for (uint tp = tp0; tp < iter_end; tp += 4u) {
            const ulong tok_idx = (USE_MFLASH != 0)
                ? q4_mflash_tok_idx(head_tok_base, tp, blk_to_slot)
                : (head_tok_base + (ulong)tp);
            const ulong kv_base = tok_idx * 256ul + (ulong)d0;
            const float ks = float(k_scales[tok_idx * 4ul + (ulong)g64]);
            const float vs = float(v_scales[tok_idx * 4ul + (ulong)g64]);
            const uint2 kw = *reinterpret_cast<device const uint2*>(k_i8 + kv_base);
            const uint2 vw = *reinterpret_cast<device const uint2*>(v_i8 + kv_base);
            const float4 ka = float4(as_type<char4>(kw.x));
            const float4 kb = float4(as_type<char4>(kw.y));
            const float4 va = float4(as_type<char4>(vw.x)) * vs;
            const float4 vb = float4(as_type<char4>(vw.y)) * vs;

            const float score0 = simd_sum((dot(qa0, ka) + dot(qb0, kb)) * ks);
            const float score1 = simd_sum((dot(qa1, ka) + dot(qb1, kb)) * ks);

            if (!sg_active) {
                sg_max0 = score0; sg_sum0 = 1.0f; acc_a0 = va; acc_b0 = vb;
                sg_max1 = score1; sg_sum1 = 1.0f; acc_a1 = va; acc_b1 = vb;
                sg_active = true;
            } else {
                if (score0 > sg_max0) {
                    const float f0 = exp(sg_max0 - score0);
                    sg_sum0 = sg_sum0 * f0 + 1.0f;
                    acc_a0 = fma(acc_a0, f0, va);
                    acc_b0 = fma(acc_b0, f0, vb);
                    sg_max0 = score0;
                } else {
                    const float w0 = exp(score0 - sg_max0);
                    sg_sum0 += w0;
                    acc_a0 = fma(w0, va, acc_a0);
                    acc_b0 = fma(w0, vb, acc_b0);
                }
                if (score1 > sg_max1) {
                    const float f1 = exp(sg_max1 - score1);
                    sg_sum1 = sg_sum1 * f1 + 1.0f;
                    acc_a1 = fma(acc_a1, f1, va);
                    acc_b1 = fma(acc_b1, f1, vb);
                    sg_max1 = score1;
                } else {
                    const float w1 = exp(score1 - sg_max1);
                    sg_sum1 += w1;
                    acc_a1 = fma(w1, va, acc_a1);
                    acc_b1 = fma(w1, vb, acc_b1);
                }
            }
        }
    }

    if (USE_MFLASH != 0 && (p.resume_mode == 1u || p.resume_mode == 2u)) {
        q4_splitk_save_sg_hd256(sg_scratch, head0 + 0u, simd_id, simd_lane, 256u, d0, acc_a0, acc_b0, sg_max0, sg_sum0, sg_active);
        q4_splitk_save_sg_hd256(sg_scratch, head0 + 1u, simd_id, simd_lane, 256u, d0, acc_a1, acc_b1, sg_max1, sg_sum1, sg_active);
        return;
    }

    if (simd_lane == 0u) {
        sh.tg_max[0][simd_id] = sg_active ? sg_max0 : -FLT_MAX;
        sh.tg_sum[0][simd_id] = sg_active ? sg_sum0 : 0.0f;
        sh.tg_max[1][simd_id] = sg_active ? sg_max1 : -FLT_MAX;
        sh.tg_sum[1][simd_id] = sg_active ? sg_sum1 : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float gmax0 = max(max(sh.tg_max[0][0], sh.tg_max[0][1]), max(sh.tg_max[0][2], sh.tg_max[0][3]));
    const float gmax1 = max(max(sh.tg_max[1][0], sh.tg_max[1][1]), max(sh.tg_max[1][2], sh.tg_max[1][3]));
    if (simd_lane == 0u) {
        const float f0 = (sh.tg_sum[0][simd_id] > 0.0f) ? exp(sh.tg_max[0][simd_id] - gmax0) : 0.0f;
        const float f1 = (sh.tg_sum[1][simd_id] > 0.0f) ? exp(sh.tg_max[1][simd_id] - gmax1) : 0.0f;
        sh.tg_factor[0][simd_id] = f0;
        sh.tg_sum[0][simd_id] *= f0;
        sh.tg_factor[1][simd_id] = f1;
        sh.tg_sum[1][simd_id] *= f1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && simd_lane == 0u) {
        const float ts0 = sh.tg_sum[0][0] + sh.tg_sum[0][1] + sh.tg_sum[0][2] + sh.tg_sum[0][3];
        const float ts1 = sh.tg_sum[1][0] + sh.tg_sum[1][1] + sh.tg_sum[1][2] + sh.tg_sum[1][3];
        sh.inv_total_sum[0] = (p.num_splits == 1u) ? ((ts0 > 0.0f) ? (1.0f / ts0) : 0.0f) : 1.0f;
        sh.inv_total_sum[1] = (p.num_splits == 1u) ? ((ts1 > 0.0f) ? (1.0f / ts1) : 0.0f) : 1.0f;
        if (p.num_splits > 1u) {
            partial_ml[part_slot0 * 2ul + 0ul] = (ts0 > 0.0f) ? gmax0 : -FLT_MAX;
            partial_ml[part_slot0 * 2ul + 1ul] = ts0;
            partial_ml[part_slot1 * 2ul + 0ul] = (ts1 > 0.0f) ? gmax1 : -FLT_MAX;
            partial_ml[part_slot1 * 2ul + 1ul] = ts1;
        }
    }

    const float fs0 = sh.tg_factor[0][simd_id];
    const float fs1 = sh.tg_factor[1][simd_id];
    *reinterpret_cast<threadgroup float4*>(&sh.tg_acc[0][simd_id][d0]) = acc_a0 * fs0;
    *reinterpret_cast<threadgroup float4*>(&sh.tg_acc[0][simd_id][d0 + 4u]) = acc_b0 * fs0;
    *reinterpret_cast<threadgroup float4*>(&sh.tg_acc[1][simd_id][d0]) = acc_a1 * fs1;
    *reinterpret_cast<threadgroup float4*>(&sh.tg_acc[1][simd_id][d0 + 4u]) = acc_b1 * fs1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float ns0 = sh.inv_total_sum[0];
    const float ns1 = sh.inv_total_sum[1];
    const uint lid = simd_id * 32u + simd_lane;
    for (uint d = lid; d < 256u; d += 128u) {
        partial_out[part_out0 + d] = (sh.tg_acc[0][0][d] + sh.tg_acc[0][1][d] + sh.tg_acc[0][2][d] + sh.tg_acc[0][3][d]) * ns0;
        partial_out[part_out1 + d] = (sh.tg_acc[1][0][d] + sh.tg_acc[1][1][d] + sh.tg_acc[1][2][d] + sh.tg_acc[1][3][d]) * ns1;
    }
}

kernel void qwen4_qsa_sdpa_splitk_gqa2_i8(
    device const float* q          [[buffer(0)]],
    device const char* k_cache     [[buffer(1)]],
    device const char* v_cache     [[buffer(2)]],
    device const half* k_scales    [[buffer(3)]],
    device const half* v_scales    [[buffer(4)]],
    device const uint* sel_blocks  [[buffer(5)]],
    device const uint* num_sel     [[buffer(6)]],
    device float* partial_out      [[buffer(7)]],
    device float* partial_ml       [[buffer(8)]],
    constant QsaSdpaParams& p      [[buffer(9)]],
    uint3 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    threadgroup QsaSplitkGqa2Shared sh;
    qwen4_qsa_sdpa_splitk_gqa2_i8_impl<1, 0>(
        q, k_cache, v_cache, k_scales, v_scales, sel_blocks, num_sel,
        partial_out, partial_ml, nullptr, nullptr, p, sh, tg_id, simd_lane, simd_id);
}

kernel void qwen4_qsa_sdpa_dense_splitk_gqa2_i8(
    device const float* q          [[buffer(0)]],
    device const char* k_cache     [[buffer(1)]],
    device const char* v_cache     [[buffer(2)]],
    device const half* k_scales    [[buffer(3)]],
    device const half* v_scales    [[buffer(4)]],
    device float* partial_out      [[buffer(5)]],
    device float* partial_ml       [[buffer(6)]],
    constant QsaSdpaParams& p      [[buffer(7)]],
    uint3 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    threadgroup QsaSplitkGqa2Shared sh;
    qwen4_qsa_sdpa_splitk_gqa2_i8_impl<0, 0>(
        q, k_cache, v_cache, k_scales, v_scales, nullptr, nullptr,
        partial_out, partial_ml, nullptr, nullptr, p, sh, tg_id, simd_lane, simd_id);
}

kernel void qwen4_qsa_sdpa_splitk_gqa2_i8_mflash(
    device const float* q          [[buffer(0)]],
    device const char* k_cache     [[buffer(1)]],
    device const char* v_cache     [[buffer(2)]],
    device const half* k_scales    [[buffer(3)]],
    device const half* v_scales    [[buffer(4)]],
    device const uint* sel_blocks  [[buffer(5)]],
    device const uint* num_sel     [[buffer(6)]],
    device float* partial_out      [[buffer(7)]],
    device float* partial_ml       [[buffer(8)]],
    device const uint* blk_to_slot [[buffer(9)]],
    device float* sg_scratch       [[buffer(10)]],
    constant QsaSdpaParams& p      [[buffer(11)]],
    uint3 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    threadgroup QsaSplitkGqa2Shared sh;
    qwen4_qsa_sdpa_splitk_gqa2_i8_impl<1, 1>(
        q, k_cache, v_cache, k_scales, v_scales, sel_blocks, num_sel,
        partial_out, partial_ml, blk_to_slot, sg_scratch, p, sh, tg_id, simd_lane, simd_id);
}

kernel void qwen4_qsa_sdpa_dense_splitk_gqa2_i8_mflash(
    device const float* q          [[buffer(0)]],
    device const char* k_cache     [[buffer(1)]],
    device const char* v_cache     [[buffer(2)]],
    device const half* k_scales    [[buffer(3)]],
    device const half* v_scales    [[buffer(4)]],
    device float* partial_out      [[buffer(5)]],
    device float* partial_ml       [[buffer(6)]],
    device const uint* blk_to_slot [[buffer(7)]],
    device float* sg_scratch       [[buffer(8)]],
    constant QsaSdpaParams& p      [[buffer(9)]],
    uint3 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    threadgroup QsaSplitkGqa2Shared sh;
    qwen4_qsa_sdpa_splitk_gqa2_i8_impl<0, 1>(
        q, k_cache, v_cache, k_scales, v_scales, nullptr, nullptr,
        partial_out, partial_ml, blk_to_slot, sg_scratch, p, sh, tg_id, simd_lane, simd_id);
}

// Zero-Barrier 4-Head GQA Split-K Decode/Verify (M >= 3, head_dim == 256, kv=i8):
// Quarters all k_i8/v_i8/scale loads & dequants across 4 adjacent GQA heads with 0 inner-loop barriers
// and only 4.2 KiB TG SRAM (reused sequentially across the 4 heads in the epilogue)!
// Grid: (n_heads / 4, num_splits, q_len), TG: (128, 1, 1).
struct QsaSplitkGqa4Shared {
    float tg_max[4];
    float tg_sum[4];
    float tg_factor[4];
    float inv_total_sum;
    float tg_acc[4][256];
};

template <int IS_SPARSE, int USE_MFLASH>
static inline void qwen4_qsa_sdpa_splitk_gqa4_i8_impl(
    device const float* q,
    device const char* k_i8,
    device const char* v_i8,
    device const half* k_scales,
    device const half* v_scales,
    device const uint* sel_blocks,
    device const uint* num_selected,
    device float* partial_out,
    device float* partial_ml,
    device const uint* blk_to_slot,
    device float* sg_scratch,
    constant QsaSdpaParams& p,
    threadgroup QsaSplitkGqa4Shared& sh,
    uint3 tg_id,
    uint simd_lane,
    uint simd_id)
{
    const uint head0 = tg_id.x * 4u;
    const uint split_id = tg_id.y + ((USE_MFLASH != 0) ? p.split_start : 0u);
    const uint q_idx = tg_id.z;
    if (head0 + 3u >= p.n_heads || split_id >= p.num_splits || q_idx >= p.q_len) return;

    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint kv_head = head0 / gqa;
    const uint valid_kv = min(p.kv_len, p.q_pos_offset + q_idx + 1u);

    const uint n_items = (IS_SPARSE != 0) ? num_selected[q_idx] : valid_kv;
    device const uint* sel_ptr = (IS_SPARSE != 0) ? (sel_blocks + (ulong)q_idx * (ulong)p.max_selected) : nullptr;

    const uint items_per_split = (n_items + p.num_splits - 1u) / p.num_splits;
    const uint sb_begin = split_id * items_per_split;
    const uint sb_end = min(n_items, sb_begin + items_per_split);

    const ulong slot0 = (ulong)q_idx * (ulong)p.n_heads + (ulong)head0;
    const uint lid = simd_id * 32u + simd_lane;

    if (sb_begin >= sb_end) {
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 4u; ++h) {
            const ulong part_slot = (slot0 + (ulong)h) * (ulong)p.num_splits + (ulong)split_id;
            if (simd_id == 0u && simd_lane == 0u && p.num_splits > 1u) {
                partial_ml[part_slot * 2ul + 0ul] = -FLT_MAX;
                partial_ml[part_slot * 2ul + 1ul] = 0.0f;
            }
            for (uint d = lid; d < 256u; d += 128u) {
                partial_out[part_slot * 256ul + (ulong)d] = 0.0f;
            }
        }
        return;
    }

    const uint iter_beg = (USE_MFLASH != 0 && p.resume_mode != 0u) ? max(sb_begin, p.step_start) : sb_begin;
    const uint iter_end = (USE_MFLASH != 0 && p.resume_mode != 0u) ? min(sb_end, p.step_end) : sb_end;

    const uint d0 = simd_lane * 8u;
    const uint g64 = simd_lane >> 3;
    const ulong head_tok_base = (ulong)kv_head * (ulong)p.max_seq;

    float4 qa[4], qb[4];
    float4 acc_a[4], acc_b[4];
    float sg_max[4], sg_sum[4];
    #pragma clang loop unroll(full)
    for (uint h = 0u; h < 4u; ++h) {
        const ulong q_off = (slot0 + (ulong)h) * 256ul + (ulong)d0;
        qa[h] = *reinterpret_cast<device const float4*>(q + q_off) * p.scale;
        qb[h] = *reinterpret_cast<device const float4*>(q + q_off + 4ul) * p.scale;
        acc_a[h] = float4(0.0f);
        acc_b[h] = float4(0.0f);
        sg_max[h] = -FLT_MAX;
        sg_sum[h] = 0.0f;
    }
    bool sg_active = false;
    if (USE_MFLASH != 0 && (p.resume_mode == 2u || p.resume_mode == 3u)) {
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 4u; ++h) {
            bool ah = false;
            q4_splitk_load_sg_hd256(sg_scratch, head0 + h, simd_id, 256u, d0, acc_a[h], acc_b[h], sg_max[h], sg_sum[h], ah);
            if (h == 0u) sg_active = ah;
        }
    }

    if (IS_SPARSE != 0) {
        const uint r = p.compress_ratio;
        for (uint sb = iter_beg; sb < iter_end; ++sb) {
            const uint blk = sel_ptr[sb];
            const uint blk_start = blk * r;
            if (blk_start >= valid_kv) continue;
            const uint blk_end = min(blk_start + r, valid_kv);

            for (uint tp = blk_start + simd_id; tp < blk_end; tp += 4u) {
                const ulong tok_idx = (USE_MFLASH != 0)
                    ? q4_mflash_tok_idx(head_tok_base, tp, blk_to_slot)
                    : (head_tok_base + (ulong)tp);
                const ulong kv_base = tok_idx * 256ul + (ulong)d0;
                const float ks = float(k_scales[tok_idx * 4ul + (ulong)g64]);
                const float vs = float(v_scales[tok_idx * 4ul + (ulong)g64]);
                const uint2 kw = *reinterpret_cast<device const uint2*>(k_i8 + kv_base);
                const uint2 vw = *reinterpret_cast<device const uint2*>(v_i8 + kv_base);
                const float4 ka = float4(as_type<char4>(kw.x));
                const float4 kb = float4(as_type<char4>(kw.y));
                const float4 va = float4(as_type<char4>(vw.x)) * vs;
                const float4 vb = float4(as_type<char4>(vw.y)) * vs;

                #pragma clang loop unroll(full)
                for (uint h = 0u; h < 4u; ++h) {
                    const float sc = simd_sum((dot(qa[h], ka) + dot(qb[h], kb)) * ks);
                    if (!sg_active) {
                        sg_max[h] = sc; sg_sum[h] = 1.0f; acc_a[h] = va; acc_b[h] = vb;
                    } else if (sc > sg_max[h]) {
                        const float f = exp(sg_max[h] - sc);
                        sg_sum[h] = sg_sum[h] * f + 1.0f;
                        acc_a[h] = fma(acc_a[h], f, va);
                        acc_b[h] = fma(acc_b[h], f, vb);
                        sg_max[h] = sc;
                    } else {
                        const float w = exp(sc - sg_max[h]);
                        sg_sum[h] += w;
                        acc_a[h] = fma(w, va, acc_a[h]);
                        acc_b[h] = fma(w, vb, acc_b[h]);
                    }
                }
                sg_active = true;
            }
        }
    } else {
        uint tp0 = sb_begin + simd_id;
        if (tp0 < iter_beg) {
            tp0 += ((iter_beg - tp0 + 3u) >> 2) * 4u;
        }
        for (uint tp = tp0; tp < iter_end; tp += 4u) {
            const ulong tok_idx = (USE_MFLASH != 0)
                ? q4_mflash_tok_idx(head_tok_base, tp, blk_to_slot)
                : (head_tok_base + (ulong)tp);
            const ulong kv_base = tok_idx * 256ul + (ulong)d0;
            const float ks = float(k_scales[tok_idx * 4ul + (ulong)g64]);
            const float vs = float(v_scales[tok_idx * 4ul + (ulong)g64]);
            const uint2 kw = *reinterpret_cast<device const uint2*>(k_i8 + kv_base);
            const uint2 vw = *reinterpret_cast<device const uint2*>(v_i8 + kv_base);
            const float4 ka = float4(as_type<char4>(kw.x));
            const float4 kb = float4(as_type<char4>(kw.y));
            const float4 va = float4(as_type<char4>(vw.x)) * vs;
            const float4 vb = float4(as_type<char4>(vw.y)) * vs;

            #pragma clang loop unroll(full)
            for (uint h = 0u; h < 4u; ++h) {
                const float sc = simd_sum((dot(qa[h], ka) + dot(qb[h], kb)) * ks);
                if (!sg_active) {
                    sg_max[h] = sc; sg_sum[h] = 1.0f; acc_a[h] = va; acc_b[h] = vb;
                } else if (sc > sg_max[h]) {
                    const float f = exp(sg_max[h] - sc);
                    sg_sum[h] = sg_sum[h] * f + 1.0f;
                    acc_a[h] = fma(acc_a[h], f, va);
                    acc_b[h] = fma(acc_b[h], f, vb);
                    sg_max[h] = sc;
                } else {
                    const float w = exp(sc - sg_max[h]);
                    sg_sum[h] += w;
                    acc_a[h] = fma(w, va, acc_a[h]);
                    acc_b[h] = fma(w, vb, acc_b[h]);
                }
            }
            sg_active = true;
        }
    }

    if (USE_MFLASH != 0 && (p.resume_mode == 1u || p.resume_mode == 2u)) {
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 4u; ++h) {
            q4_splitk_save_sg_hd256(sg_scratch, head0 + h, simd_id, simd_lane, 256u, d0, acc_a[h], acc_b[h], sg_max[h], sg_sum[h], sg_active);
        }
        return;
    }

    // Epilogue: reuse single 4 KiB `sh.tg_acc` sequentially across the 4 heads
    #pragma clang loop unroll(full)
    for (uint h = 0u; h < 4u; ++h) {
        if (simd_lane == 0u) {
            sh.tg_max[simd_id] = sg_active ? sg_max[h] : -FLT_MAX;
            sh.tg_sum[simd_id] = sg_active ? sg_sum[h] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float gmax = max(max(sh.tg_max[0], sh.tg_max[1]), max(sh.tg_max[2], sh.tg_max[3]));
        if (simd_lane == 0u) {
            const float f = (sh.tg_sum[simd_id] > 0.0f) ? exp(sh.tg_max[simd_id] - gmax) : 0.0f;
            sh.tg_factor[simd_id] = f;
            sh.tg_sum[simd_id] *= f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const ulong part_slot = (slot0 + (ulong)h) * (ulong)p.num_splits + (ulong)split_id;
        if (simd_id == 0u && simd_lane == 0u) {
            const float ts = sh.tg_sum[0] + sh.tg_sum[1] + sh.tg_sum[2] + sh.tg_sum[3];
            sh.inv_total_sum = (p.num_splits == 1u) ? ((ts > 0.0f) ? (1.0f / ts) : 0.0f) : 1.0f;
            if (p.num_splits > 1u) {
                partial_ml[part_slot * 2ul + 0ul] = (ts > 0.0f) ? gmax : -FLT_MAX;
                partial_ml[part_slot * 2ul + 1ul] = ts;
            }
        }
        const float fs = sh.tg_factor[simd_id];
        *reinterpret_cast<threadgroup float4*>(&sh.tg_acc[simd_id][d0]) = acc_a[h] * fs;
        *reinterpret_cast<threadgroup float4*>(&sh.tg_acc[simd_id][d0 + 4u]) = acc_b[h] * fs;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float ns = sh.inv_total_sum;
        const ulong part_out = part_slot * 256ul;
        for (uint d = lid; d < 256u; d += 128u) {
            partial_out[part_out + (ulong)d] = (sh.tg_acc[0][d] + sh.tg_acc[1][d] + sh.tg_acc[2][d] + sh.tg_acc[3][d]) * ns;
        }
        if (h < 3u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void qwen4_qsa_sdpa_splitk_gqa4_i8(
    device const float* q          [[buffer(0)]],
    device const char* k_cache     [[buffer(1)]],
    device const char* v_cache     [[buffer(2)]],
    device const half* k_scales    [[buffer(3)]],
    device const half* v_scales    [[buffer(4)]],
    device const uint* sel_blocks  [[buffer(5)]],
    device const uint* num_sel     [[buffer(6)]],
    device float* partial_out      [[buffer(7)]],
    device float* partial_ml       [[buffer(8)]],
    constant QsaSdpaParams& p      [[buffer(9)]],
    uint3 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    threadgroup QsaSplitkGqa4Shared sh;
    qwen4_qsa_sdpa_splitk_gqa4_i8_impl<1, 0>(
        q, k_cache, v_cache, k_scales, v_scales, sel_blocks, num_sel,
        partial_out, partial_ml, nullptr, nullptr, p, sh, tg_id, simd_lane, simd_id);
}

kernel void qwen4_qsa_sdpa_dense_splitk_gqa4_i8(
    device const float* q          [[buffer(0)]],
    device const char* k_cache     [[buffer(1)]],
    device const char* v_cache     [[buffer(2)]],
    device const half* k_scales    [[buffer(3)]],
    device const half* v_scales    [[buffer(4)]],
    device float* partial_out      [[buffer(5)]],
    device float* partial_ml       [[buffer(6)]],
    constant QsaSdpaParams& p      [[buffer(7)]],
    uint3 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    threadgroup QsaSplitkGqa4Shared sh;
    qwen4_qsa_sdpa_splitk_gqa4_i8_impl<0, 0>(
        q, k_cache, v_cache, k_scales, v_scales, nullptr, nullptr,
        partial_out, partial_ml, nullptr, nullptr, p, sh, tg_id, simd_lane, simd_id);
}

kernel void qwen4_qsa_sdpa_splitk_gqa4_i8_mflash(
    device const float* q          [[buffer(0)]],
    device const char* k_cache     [[buffer(1)]],
    device const char* v_cache     [[buffer(2)]],
    device const half* k_scales    [[buffer(3)]],
    device const half* v_scales    [[buffer(4)]],
    device const uint* sel_blocks  [[buffer(5)]],
    device const uint* num_sel     [[buffer(6)]],
    device float* partial_out      [[buffer(7)]],
    device float* partial_ml       [[buffer(8)]],
    device const uint* blk_to_slot [[buffer(9)]],
    device float* sg_scratch       [[buffer(10)]],
    constant QsaSdpaParams& p      [[buffer(11)]],
    uint3 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    threadgroup QsaSplitkGqa4Shared sh;
    qwen4_qsa_sdpa_splitk_gqa4_i8_impl<1, 1>(
        q, k_cache, v_cache, k_scales, v_scales, sel_blocks, num_sel,
        partial_out, partial_ml, blk_to_slot, sg_scratch, p, sh, tg_id, simd_lane, simd_id);
}

kernel void qwen4_qsa_sdpa_dense_splitk_gqa4_i8_mflash(
    device const float* q          [[buffer(0)]],
    device const char* k_cache     [[buffer(1)]],
    device const char* v_cache     [[buffer(2)]],
    device const half* k_scales    [[buffer(3)]],
    device const half* v_scales    [[buffer(4)]],
    device float* partial_out      [[buffer(5)]],
    device float* partial_ml       [[buffer(6)]],
    device const uint* blk_to_slot [[buffer(7)]],
    device float* sg_scratch       [[buffer(8)]],
    constant QsaSdpaParams& p      [[buffer(9)]],
    uint3 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    threadgroup QsaSplitkGqa4Shared sh;
    qwen4_qsa_sdpa_splitk_gqa4_i8_impl<0, 1>(
        q, k_cache, v_cache, k_scales, v_scales, nullptr, nullptr,
        partial_out, partial_ml, blk_to_slot, sg_scratch, p, sh, tg_id, simd_lane, simd_id);
}

// GQA-8 Split-K INT8 SDPA (hd == 256, GQA >= 8): 8 Q-heads share ONE KV head load (`uint2` 8B loads)!
// Cuts selected KV DRAM traffic 8x (`172.8 MiB -> 21.6 MiB` at 16K ctx!), caches Q[8][256] in 8 KiB TG SRAM
// so all 8 online softmax accumulators stay spill-free in registers!
// Grid: (n_heads / 8, num_splits, q_len), TG: (128, 1, 1).
struct QsaSplitkGqa8Shared {
    float q_tg[8][256];
    float tg_max[4];
    float tg_sum[4];
    float tg_factor[4];
    float inv_total_sum;
    float tg_acc[4][256];
};

template <int IS_SPARSE>
static inline void qwen4_qsa_sdpa_splitk_gqa8_i8_impl(
    device const float* q,
    device const char* k_i8,
    device const char* v_i8,
    device const half* k_scales,
    device const half* v_scales,
    device const uint* sel_blocks,
    device const uint* num_selected,
    device float* partial_out,
    device float* partial_ml,
    constant QsaSdpaParams& p,
    threadgroup QsaSplitkGqa8Shared& sh,
    uint3 tg_id,
    uint simd_lane,
    uint simd_id)
{
    const uint head0 = tg_id.x * 8u;
    const uint split_id = tg_id.y;
    const uint q_idx = tg_id.z;
    if (head0 + 7u >= p.n_heads || split_id >= p.num_splits || q_idx >= p.q_len) return;

    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint kv_head = head0 / gqa;
    const uint valid_kv = min(p.kv_len, p.q_pos_offset + q_idx + 1u);

    const uint n_items = (IS_SPARSE != 0) ? num_selected[q_idx] : valid_kv;
    device const uint* sel_ptr = (IS_SPARSE != 0) ? (sel_blocks + (ulong)q_idx * (ulong)p.max_selected) : nullptr;

    const uint items_per_split = (n_items + p.num_splits - 1u) / p.num_splits;
    const uint sb_begin = split_id * items_per_split;
    const uint sb_end = min(n_items, sb_begin + items_per_split);

    const ulong slot0 = (ulong)q_idx * (ulong)p.n_heads + (ulong)head0;
    const uint lid = simd_id * 32u + simd_lane;

    if (sb_begin >= sb_end) {
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 8u; ++h) {
            const ulong part_slot = (slot0 + (ulong)h) * (ulong)p.num_splits + (ulong)split_id;
            if (simd_id == 0u && simd_lane == 0u && p.num_splits > 1u) {
                partial_ml[part_slot * 2ul + 0ul] = -FLT_MAX;
                partial_ml[part_slot * 2ul + 1ul] = 0.0f;
            }
            for (uint d = lid; d < 256u; d += 128u) {
                partial_out[part_slot * 256ul + (ulong)d] = 0.0f;
            }
        }
        return;
    }

    // Cooperatively load all 8 scaled Q heads into 8 KiB TG SRAM
    #pragma clang loop unroll(full)
    for (uint h = 0u; h < 8u; ++h) {
        const ulong q_base = (slot0 + (ulong)h) * 256ul;
        sh.q_tg[h][lid] = q[q_base + (ulong)lid] * p.scale;
        sh.q_tg[h][lid + 128u] = q[q_base + (ulong)(lid + 128u)] * p.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint d0 = simd_lane * 8u;
    const uint g64 = simd_lane >> 3;
    const ulong head_tok_base = (ulong)kv_head * (ulong)p.max_seq;

    float4 acc_a[8], acc_b[8];
    float sg_max[8], sg_sum[8];
    #pragma clang loop unroll(full)
    for (uint h = 0u; h < 8u; ++h) {
        acc_a[h] = float4(0.0f);
        acc_b[h] = float4(0.0f);
        sg_max[h] = -FLT_MAX;
        sg_sum[h] = 0.0f;
    }
    bool sg_active = false;

    if (IS_SPARSE != 0) {
        const uint r = p.compress_ratio;
        for (uint sb = sb_begin; sb < sb_end; ++sb) {
            const uint blk = sel_ptr[sb];
            const uint blk_start = blk * r;
            if (blk_start >= valid_kv) continue;
            const uint blk_end = min(blk_start + r, valid_kv);

            for (uint tp = blk_start + simd_id; tp < blk_end; tp += 4u) {
                const ulong tok_idx = head_tok_base + (ulong)tp;
                const ulong kv_base = tok_idx * 256ul + (ulong)d0;
                const float ks = float(k_scales[tok_idx * 4ul + (ulong)g64]);
                const float vs = float(v_scales[tok_idx * 4ul + (ulong)g64]);
                const uint2 kw = *reinterpret_cast<device const uint2*>(k_i8 + kv_base);
                const uint2 vw = *reinterpret_cast<device const uint2*>(v_i8 + kv_base);
                const float4 ka = float4(as_type<char4>(kw.x));
                const float4 kb = float4(as_type<char4>(kw.y));
                const float4 va = float4(as_type<char4>(vw.x)) * vs;
                const float4 vb = float4(as_type<char4>(vw.y)) * vs;

                #pragma clang loop unroll(full)
                for (uint h = 0u; h < 8u; ++h) {
                    const float4 qa = *reinterpret_cast<threadgroup const float4*>(&sh.q_tg[h][d0]);
                    const float4 qb = *reinterpret_cast<threadgroup const float4*>(&sh.q_tg[h][d0 + 4u]);
                    const float sc = simd_sum((dot(qa, ka) + dot(qb, kb)) * ks);
                    if (!sg_active) {
                        sg_max[h] = sc; sg_sum[h] = 1.0f; acc_a[h] = va; acc_b[h] = vb;
                    } else if (sc > sg_max[h]) {
                        const float f = exp(sg_max[h] - sc);
                        sg_sum[h] = sg_sum[h] * f + 1.0f;
                        acc_a[h] = fma(acc_a[h], f, va);
                        acc_b[h] = fma(acc_b[h], f, vb);
                        sg_max[h] = sc;
                    } else {
                        const float w = exp(sc - sg_max[h]);
                        sg_sum[h] += w;
                        acc_a[h] = fma(w, va, acc_a[h]);
                        acc_b[h] = fma(w, vb, acc_b[h]);
                    }
                }
                sg_active = true;
            }
        }
    } else {
        for (uint tp = sb_begin + simd_id; tp < sb_end; tp += 4u) {
            const ulong tok_idx = head_tok_base + (ulong)tp;
            const ulong kv_base = tok_idx * 256ul + (ulong)d0;
            const float ks = float(k_scales[tok_idx * 4ul + (ulong)g64]);
            const float vs = float(v_scales[tok_idx * 4ul + (ulong)g64]);
            const uint2 kw = *reinterpret_cast<device const uint2*>(k_i8 + kv_base);
            const uint2 vw = *reinterpret_cast<device const uint2*>(v_i8 + kv_base);
            const float4 ka = float4(as_type<char4>(kw.x));
            const float4 kb = float4(as_type<char4>(kw.y));
            const float4 va = float4(as_type<char4>(vw.x)) * vs;
            const float4 vb = float4(as_type<char4>(vw.y)) * vs;

            #pragma clang loop unroll(full)
            for (uint h = 0u; h < 8u; ++h) {
                const float4 qa = *reinterpret_cast<threadgroup const float4*>(&sh.q_tg[h][d0]);
                const float4 qb = *reinterpret_cast<threadgroup const float4*>(&sh.q_tg[h][d0 + 4u]);
                const float sc = simd_sum((dot(qa, ka) + dot(qb, kb)) * ks);
                if (!sg_active) {
                    sg_max[h] = sc; sg_sum[h] = 1.0f; acc_a[h] = va; acc_b[h] = vb;
                } else if (sc > sg_max[h]) {
                    const float f = exp(sg_max[h] - sc);
                    sg_sum[h] = sg_sum[h] * f + 1.0f;
                    acc_a[h] = fma(acc_a[h], f, va);
                    acc_b[h] = fma(acc_b[h], f, vb);
                    sg_max[h] = sc;
                } else {
                    const float w = exp(sc - sg_max[h]);
                    sg_sum[h] += w;
                    acc_a[h] = fma(w, va, acc_a[h]);
                    acc_b[h] = fma(w, vb, acc_b[h]);
                }
            }
            sg_active = true;
        }
    }

    #pragma clang loop unroll(full)
    for (uint h = 0u; h < 8u; ++h) {
        if (simd_lane == 0u) {
            sh.tg_max[simd_id] = sg_active ? sg_max[h] : -FLT_MAX;
            sh.tg_sum[simd_id] = sg_active ? sg_sum[h] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float gmax = max(max(sh.tg_max[0], sh.tg_max[1]), max(sh.tg_max[2], sh.tg_max[3]));
        if (simd_lane == 0u) {
            const float f = (sh.tg_sum[simd_id] > 0.0f) ? exp(sh.tg_max[simd_id] - gmax) : 0.0f;
            sh.tg_factor[simd_id] = f;
            sh.tg_sum[simd_id] *= f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const ulong part_slot = (slot0 + (ulong)h) * (ulong)p.num_splits + (ulong)split_id;
        if (simd_id == 0u && simd_lane == 0u) {
            const float ts = sh.tg_sum[0] + sh.tg_sum[1] + sh.tg_sum[2] + sh.tg_sum[3];
            sh.inv_total_sum = (p.num_splits == 1u) ? ((ts > 0.0f) ? (1.0f / ts) : 0.0f) : 1.0f;
            if (p.num_splits > 1u) {
                partial_ml[part_slot * 2ul + 0ul] = (ts > 0.0f) ? gmax : -FLT_MAX;
                partial_ml[part_slot * 2ul + 1ul] = ts;
            }
        }
        const float fs = sh.tg_factor[simd_id];
        *reinterpret_cast<threadgroup float4*>(&sh.tg_acc[simd_id][d0]) = acc_a[h] * fs;
        *reinterpret_cast<threadgroup float4*>(&sh.tg_acc[simd_id][d0 + 4u]) = acc_b[h] * fs;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float ns = sh.inv_total_sum;
        const ulong part_out = part_slot * 256ul;
        for (uint d = lid; d < 256u; d += 128u) {
            partial_out[part_out + (ulong)d] = (sh.tg_acc[0][d] + sh.tg_acc[1][d] + sh.tg_acc[2][d] + sh.tg_acc[3][d]) * ns;
        }
        if (h < 7u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void qwen4_qsa_sdpa_splitk_gqa8_i8(
    device const float* q          [[buffer(0)]],
    device const char* k_cache     [[buffer(1)]],
    device const char* v_cache     [[buffer(2)]],
    device const half* k_scales    [[buffer(3)]],
    device const half* v_scales    [[buffer(4)]],
    device const uint* sel_blocks  [[buffer(5)]],
    device const uint* num_sel     [[buffer(6)]],
    device float* partial_out      [[buffer(7)]],
    device float* partial_ml       [[buffer(8)]],
    constant QsaSdpaParams& p      [[buffer(9)]],
    uint3 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    threadgroup QsaSplitkGqa8Shared sh;
    qwen4_qsa_sdpa_splitk_gqa8_i8_impl<1>(
        q, k_cache, v_cache, k_scales, v_scales, sel_blocks, num_sel,
        partial_out, partial_ml, p, sh, tg_id, simd_lane, simd_id);
}

kernel void qwen4_qsa_sdpa_dense_splitk_gqa8_i8(
    device const float* q          [[buffer(0)]],
    device const char* k_cache     [[buffer(1)]],
    device const char* v_cache     [[buffer(2)]],
    device const half* k_scales    [[buffer(3)]],
    device const half* v_scales    [[buffer(4)]],
    device float* partial_out      [[buffer(5)]],
    device float* partial_ml       [[buffer(6)]],
    constant QsaSdpaParams& p      [[buffer(7)]],
    uint3 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    threadgroup QsaSplitkGqa8Shared sh;
    qwen4_qsa_sdpa_splitk_gqa8_i8_impl<0>(
        q, k_cache, v_cache, k_scales, v_scales, nullptr, nullptr,
        partial_out, partial_ml, p, sh, tg_id, simd_lane, simd_id);
}

kernel void qwen4_qsa_sdpa_splitk_merge(
    device const float* partial_out [[buffer(0)]],
    device const float* partial_ml  [[buffer(1)]],
    device float* out               [[buffer(2)]],
    constant QsaSdpaParams& p       [[buffer(3)]],
    uint2 tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]])
{
    const uint head = tg_id.x;
    const uint q_idx = tg_id.y;
    if (head >= p.n_heads || q_idx >= p.q_len) return;

    const ulong slot_idx = (ulong)q_idx * (ulong)p.n_heads + (ulong)head;
    const ulong ml_base = slot_idx * (ulong)p.num_splits;
    const ulong out_base = slot_idx * (ulong)p.head_dim;

    float gmax = -FLT_MAX;
    for (uint s = 0u; s < p.num_splits; ++s) {
        gmax = max(gmax, partial_ml[(ml_base + s) * 2ul + 0ul]);
    }
    float gsum = 0.0f;
    float scales[32];
    for (uint s = 0u; s < p.num_splits; ++s) {
        const float sm = partial_ml[(ml_base + s) * 2ul + 0ul];
        const float sl = partial_ml[(ml_base + s) * 2ul + 1ul];
        const float sc = (sl > 0.0f) ? exp(sm - gmax) : 0.0f;
        scales[s] = sc;
        gsum += sl * sc;
    }
    const float inv_gsum = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;

    for (uint d = simd_lane; d < p.head_dim; d += 32u) {
        float acc = 0.0f;
        for (uint s = 0u; s < p.num_splits; ++s) {
            if (scales[s] > 0.0f) {
                acc += partial_out[(ml_base + s) * (ulong)p.head_dim + (ulong)d] * scales[s];
            }
        }
        out[out_base + d] = acc * inv_gsum;
    }
}

// Fused Split-K Merge + `sigmoid(gate)` + Signed FWHT-256 -> `x_rot_out` (`head_dim == 256`, `num_splits <= 32`)!
// Eliminates 10 `attn_sigmoid_gate_rotate_h8` dispatches + 10 global barriers + 10 `attn_out` round-trips/tok!
// Grid: (n_heads, q_len, 1), TG: (32, 1, 1).
kernel void qwen4_qsa_sdpa_splitk_merge_gate_fwht(
    device const float* partial_out [[buffer(0)]],
    device const float* partial_ml  [[buffer(1)]],
    device const float* gate        [[buffer(2)]],
    device float* x_rot_out         [[buffer(3)]],
    constant QsaSdpaParams& p       [[buffer(4)]],
    uint2 tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]])
{
    const uint head = tg_id.x;
    const uint q_idx = tg_id.y;
    if (head >= p.n_heads || q_idx >= p.q_len) return;

    const ulong slot_idx = (ulong)q_idx * (ulong)p.n_heads + (ulong)head;
    const ulong ml_base = slot_idx * (ulong)p.num_splits;
    const ulong out_base = slot_idx * 256ul;

    float gmax = -FLT_MAX;
    for (uint s = 0u; s < p.num_splits; ++s) {
        gmax = max(gmax, partial_ml[(ml_base + s) * 2ul + 0ul]);
    }
    float gsum = 0.0f;
    float scales[32];
    for (uint s = 0u; s < p.num_splits; ++s) {
        const float sm = partial_ml[(ml_base + s) * 2ul + 0ul];
        const float sl = partial_ml[(ml_base + s) * 2ul + 1ul];
        const float sc = (sl > 0.0f) ? exp(sm - gmax) : 0.0f;
        scales[s] = sc;
        gsum += sl * sc;
    }
    const float inv_gsum = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;

    const uint d_off = simd_lane * 8u;
    float4 a0 = float4(0.0f);
    float4 a1 = float4(0.0f);
    for (uint s = 0u; s < p.num_splits; ++s) {
        const float sc = scales[s];
        if (sc > 0.0f) {
            const ulong p_off = (ml_base + s) * 256ul + (ulong)d_off;
            a0 = fma(*reinterpret_cast<device const float4*>(partial_out + p_off), float4(sc), a0);
            a1 = fma(*reinterpret_cast<device const float4*>(partial_out + p_off + 4ul), float4(sc), a1);
        }
    }
    a0 *= inv_gsum;
    a1 *= inv_gsum;

    const float4 g0 = *reinterpret_cast<device const float4*>(gate + out_base + (ulong)d_off);
    const float4 g1 = *reinterpret_cast<device const float4*>(gate + out_base + (ulong)d_off + 4ul);
    const float4 s0 = a0 * (1.0f / (1.0f + exp(-g0)));
    const float4 s1 = a1 * (1.0f / (1.0f + exp(-g1)));

    const uint col_base = head * 256u + d_off;
    const uint seed = p.compress_ratio; // carries HINT8 seed for merge_gate_fwht
    float v[8] = {
        s0.x * hadamard_sign_f32(col_base + 0u, seed),
        s0.y * hadamard_sign_f32(col_base + 1u, seed),
        s0.z * hadamard_sign_f32(col_base + 2u, seed),
        s0.w * hadamard_sign_f32(col_base + 3u, seed),
        s1.x * hadamard_sign_f32(col_base + 4u, seed),
        s1.y * hadamard_sign_f32(col_base + 5u, seed),
        s1.z * hadamard_sign_f32(col_base + 6u, seed),
        s1.w * hadamard_sign_f32(col_base + 7u, seed),
    };
    fwht256_in_register(v, simd_lane);
    *reinterpret_cast<device float4*>(x_rot_out + out_base + (ulong)d_off) = float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<device float4*>(x_rot_out + out_base + (ulong)d_off + 4ul) = float4(v[4], v[5], v[6], v[7]);
}

// Fused Split-K Merge + `sigmoid(gate)` + Signed FWHT-256 + per-row INT8 quant -> `x_i8_out`, `x_scales_out`!
// Eliminates 10 `attn_sigmoid_gate_fwht_i8_pc` dispatches + 10 global barriers + 10 `attn_out` round-trips
// on batched decode (B=3..8) & speculative verify (M=3..8)!
// Grid: (q_len, 1, 1), TG: (n_heads * 32, 1, 1). Requires head_dim == 256, n_heads <= 32, num_splits <= 32.
kernel void qwen4_qsa_sdpa_splitk_merge_gate_fwht_i8(
    device const float* partial_out [[buffer(0)]],
    device const float* partial_ml  [[buffer(1)]],
    device const float* gate        [[buffer(2)]],
    device int8_t* x_i8_out         [[buffer(3)]],
    device float* x_scales_out      [[buffer(4)]],
    constant QsaSdpaParams& p       [[buffer(5)]],
    uint q_idx                      [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    if (q_idx >= p.q_len) return;
    const uint head = simd_id;

    threadgroup float sg_amax[32];
    float v[8];
    float local_amax = 0.0f;

    if (head < p.n_heads) {
        const ulong slot_idx = (ulong)q_idx * (ulong)p.n_heads + (ulong)head;
        const ulong ml_base = slot_idx * (ulong)p.num_splits;
        const ulong out_base = slot_idx * 256ul;

        float gmax = -FLT_MAX;
        for (uint s = 0u; s < p.num_splits; ++s) {
            gmax = max(gmax, partial_ml[(ml_base + s) * 2ul + 0ul]);
        }
        float gsum = 0.0f;
        float scales[32];
        for (uint s = 0u; s < p.num_splits; ++s) {
            const float sm = partial_ml[(ml_base + s) * 2ul + 0ul];
            const float sl = partial_ml[(ml_base + s) * 2ul + 1ul];
            const float sc = (sl > 0.0f) ? exp(sm - gmax) : 0.0f;
            scales[s] = sc;
            gsum += sl * sc;
        }
        const float inv_gsum = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;

        const uint d_off = simd_lane * 8u;
        float4 a0 = float4(0.0f);
        float4 a1 = float4(0.0f);
        for (uint s = 0u; s < p.num_splits; ++s) {
            const float sc = scales[s];
            if (sc > 0.0f) {
                const ulong p_off = (ml_base + s) * 256ul + (ulong)d_off;
                a0 = fma(*reinterpret_cast<device const float4*>(partial_out + p_off), float4(sc), a0);
                a1 = fma(*reinterpret_cast<device const float4*>(partial_out + p_off + 4ul), float4(sc), a1);
            }
        }
        a0 *= inv_gsum;
        a1 *= inv_gsum;

        const float4 g0 = *reinterpret_cast<device const float4*>(gate + out_base + (ulong)d_off);
        const float4 g1 = *reinterpret_cast<device const float4*>(gate + out_base + (ulong)d_off + 4ul);
        const float4 s0 = a0 * (1.0f / (1.0f + exp(-g0)));
        const float4 s1 = a1 * (1.0f / (1.0f + exp(-g1)));

        const uint col_base = head * 256u + d_off;
        const uint seed = p.compress_ratio; // carries HINT8 seed
        v[0] = s0.x * hadamard_sign_f32(col_base + 0u, seed);
        v[1] = s0.y * hadamard_sign_f32(col_base + 1u, seed);
        v[2] = s0.z * hadamard_sign_f32(col_base + 2u, seed);
        v[3] = s0.w * hadamard_sign_f32(col_base + 3u, seed);
        v[4] = s1.x * hadamard_sign_f32(col_base + 4u, seed);
        v[5] = s1.y * hadamard_sign_f32(col_base + 5u, seed);
        v[6] = s1.z * hadamard_sign_f32(col_base + 6u, seed);
        v[7] = s1.w * hadamard_sign_f32(col_base + 7u, seed);
        fwht256_in_register(v, simd_lane);
        const float m0 = max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3])));
        const float m1 = max(max(fabs(v[4]), fabs(v[5])), max(fabs(v[6]), fabs(v[7])));
        local_amax = max(m0, m1);
    }
    local_amax = simd_max(local_amax);
    if (simd_lane == 0u && head < 32u) sg_amax[head] = local_amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float row_amax = 0.0f;
    for (uint s = 0u; s < p.n_heads; ++s) row_amax = max(row_amax, sg_amax[s]);
    const float scale = row_amax / 127.0f;
    const float inv_scale = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    if (head < p.n_heads) {
        const ulong out_base = ((ulong)q_idx * (ulong)p.n_heads + (ulong)head) * 256ul + (ulong)(simd_lane * 8u);
        *reinterpret_cast<device char4*>(x_i8_out + out_base) = char4(
            (char)clamp(rint(v[0] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[1] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[2] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[3] * inv_scale), -127.0f, 127.0f));
        *reinterpret_cast<device char4*>(x_i8_out + out_base + 4ul) = char4(
            (char)clamp(rint(v[4] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[5] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[6] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[7] * inv_scale), -127.0f, 127.0f));
    }
    if (simd_id == 0u && simd_lane == 0u) {
        x_scales_out[q_idx] = scale;
    }
}

// ============================================================================
// 6b. MTP Combine & Packed-Prefill Last-Row Gather Helpers
// ============================================================================

kernel void qwen4_mtp_combine(
    device const float* fc_hid [[buffer(0)]],
    device const float* fc_emb [[buffer(1)]],
    device float* hyper_out    [[buffer(2)]],
    constant HcMixParams& p    [[buffer(3)]],
    uint2 gid                  [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint m = gid.y;
    if (col >= p.d || m >= p.seq_len) return;

    const float ev = fc_emb[(ulong)m * (ulong)p.d + (ulong)col];
    const ulong base = (ulong)m * (ulong)(p.hc_count * p.d);
    for (uint c = 0u; c < p.hc_count; ++c) {
        const ulong idx = base + (ulong)c * (ulong)p.d + (ulong)col;
        hyper_out[idx] = fc_hid[idx] + ev;
    }
}

struct GatherLastRowsParams {
    uint n_rows;
    uint row_elems;
    uint is_f16;
    uint _pad0;
    uint src_rows[16];
};

// Gathers `n_rows` (<= 16) last-token rows from `hyper_buf` (FP32 or FP16 -> FP32) into contiguous `dst_f32`
// inside the SAME compute encoder, eliminating mid-stream BlitEncoder breaks in `prefillBatchSlots`!
// Grid: (ceil(row_elems / 256), n_rows, 1), TG: (256, 1, 1).
kernel void qwen4_gather_last_rows_f32(
    device const uchar* src_raw      [[buffer(0)]],
    device float* dst_f32            [[buffer(1)]],
    constant GatherLastRowsParams& p [[buffer(2)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint out_r = gid.y;
    if (col >= p.row_elems || out_r >= p.n_rows) return;
    const uint src_r = p.src_rows[out_r];
    if (p.is_f16 != 0u) {
        device const half* sh = reinterpret_cast<device const half*>(src_raw);
        dst_f32[(ulong)out_r * (ulong)p.row_elems + (ulong)col] = float(sh[(ulong)src_r * (ulong)p.row_elems + (ulong)col]);
    } else {
        device const float* sf = reinterpret_cast<device const float*>(src_raw);
        dst_f32[(ulong)out_r * (ulong)p.row_elems + (ulong)col] = sf[(ulong)src_r * (ulong)p.row_elems + (ulong)col];
    }
}

// ============================================================================
// 7. GPU Argmax, Penalties & Split-V Top-K
// ============================================================================

struct ArgmaxParams {
    uint vocab_size;
    uint m;
    uint _pad0;
    uint _pad1;
};

// Vectorized GPU Argmax (`m` rows, 1 TG of 256 threads per row).
// Eliminates 1-8 MB scalar CPU logit scans during greedy decode and verify!
kernel void qwen4_argmax_f32(
    device const float* logits [[buffer(0)]],
    device uint* out_tokens    [[buffer(1)]],
    constant ArgmaxParams& p   [[buffer(2)]],
    uint row                   [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint simd_lane             [[thread_index_in_simdgroup]],
    uint simd_id               [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.m) return;
    device const float* src = logits + (ulong)row * (ulong)p.vocab_size;

    float best_v = -FLT_MAX;
    uint best_i = 0u;
    const uint n4 = p.vocab_size >> 2;
    device const float4* src4 = reinterpret_cast<device const float4*>(src);
    for (uint i = tid; i < n4; i += 256u) {
        const float4 v = src4[i];
        const uint base = i << 2;
        if (v.x > best_v) { best_v = v.x; best_i = base + 0u; }
        if (v.y > best_v) { best_v = v.y; best_i = base + 1u; }
        if (v.z > best_v) { best_v = v.z; best_i = base + 2u; }
        if (v.w > best_v) { best_v = v.w; best_i = base + 3u; }
    }
    for (uint i = (n4 << 2) + tid; i < p.vocab_size; i += 256u) {
        const float v = src[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }

    // SIMDgroup reduction (deterministic tie-break: smallest index wins)
    const float sg_max = simd_max(best_v);
    const uint sg_idx = simd_min((best_v == sg_max) ? best_i : 0xffffffffu);

    threadgroup float tg_v[8];
    threadgroup uint tg_i[8];
    if (simd_lane == 0u) {
        tg_v[simd_id] = sg_max;
        tg_i[simd_id] = sg_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float lv = (simd_lane < 8u) ? tg_v[simd_lane] : -FLT_MAX;
        const uint li = (simd_lane < 8u) ? tg_i[simd_lane] : 0xffffffffu;
        const float gm = simd_max(lv);
        const uint gi = simd_min((lv == gm) ? li : 0xffffffffu);
        if (simd_lane == 0u) {
            out_tokens[row] = (gi == 0xffffffffu) ? 0u : gi;
        }
    }
}

struct PenEntry {
    uint token_id;
    uint count_and_prompt; // bits 0..30 = generated count, bit 31 = in_prompt
};

struct DraftPenEntry {
    uint row;
    uint token_id;
    uint count_and_prompt;
    uint _pad;
};

struct ApplyPenaltiesParams {
    uint m;
    uint vocab_size;
    uint num_base;
    uint num_draft;
    float rep_penalty;
    float pres_penalty;
    float freq_penalty;
    uint _pad;
};

static inline void q4_apply_penalty_scalar(
    device float* ptr,
    uint count_and_prompt,
    float rp,
    float pp,
    float fp)
{
    float v = *ptr;
    if (!isfinite(v)) return;
    const uint cnt = count_and_prompt & 0x7fffffffu;
    const bool in_prompt = (count_and_prompt & 0x80000000u) != 0u;
    if (rp != 1.0f && (in_prompt || cnt > 0u)) {
        v = (v > 0.0f) ? (v / rp) : (v * rp);
    }
    if (cnt > 0u) {
        if (pp != 0.0f) v -= pp;
        if (fp != 0.0f) v -= fp * (float)cnt;
    }
    *ptr = v;
}

// Applies exact HF repetition_penalty + OpenAI presence/frequency penalties in-place on [M, V] verify logits.
// Base entries exclude draft tokens (so each base token is identical across all M rows); draft entries
// carry exact per-row `(cnt, in_prompt)` so there are ZERO write conflicts!
kernel void qwen4_apply_penalties_verify_f32(
    device float* logits                    [[buffer(0)]],
    device const PenEntry* base_entries     [[buffer(1)]],
    device const DraftPenEntry* draft_ents  [[buffer(2)]],
    constant ApplyPenaltiesParams& p        [[buffer(3)]],
    uint gid                                [[thread_position_in_grid]])
{
    const uint total_base = p.num_base * p.m;
    if (gid < total_base) {
        const uint row = gid / p.num_base;
        const uint bi = gid - row * p.num_base;
        const PenEntry e = base_entries[bi];
        if (e.token_id < p.vocab_size) {
            q4_apply_penalty_scalar(
                logits + (ulong)row * (ulong)p.vocab_size + (ulong)e.token_id,
                e.count_and_prompt,
                p.rep_penalty,
                p.pres_penalty,
                p.freq_penalty);
        }
    }
    if (gid < p.num_draft) {
        const DraftPenEntry de = draft_ents[gid];
        if (de.row < p.m && de.token_id < p.vocab_size) {
            q4_apply_penalty_scalar(
                logits + (ulong)de.row * (ulong)p.vocab_size + (ulong)de.token_id,
                de.count_and_prompt,
                p.rep_penalty,
                p.pres_penalty,
                p.freq_penalty);
        }
    }
}

struct TopKSplitVParams {
    uint m;
    uint vocab_size;
    uint top_k;      // 1..64
    uint num_splits; // 8
};

// Stage 1 of spill-free Split-V GPU Top-K (64 TGs for M=8!):
// 1) Vectorized register pass checks finiteness + computes per-thread maxima (256 threads).
// 2) Exact K-th largest of 256 per-thread maxima yields a mathematically guaranteed lower bound `cutoff`.
// 3) Collects all slice elements >= cutoff into TG SRAM (<= 512) and extracts exact top-K (val desc, id asc).
// Sets part_flags bit 0 on non-finite logit, bit 1 on pathological tie overflow (> 512 cands) for CPU fallback.
// Grid: (num_splits, m, 1), TG: (256, 1, 1).
kernel void qwen4_topk_splitv_stage1_f32(
    device const float* logits   [[buffer(0)]],
    device uint* part_ids        [[buffer(1)]], // [m, num_splits, top_k]
    device float* part_vals      [[buffer(2)]], // [m, num_splits, top_k]
    device uint* part_flags      [[buffer(3)]], // [m, num_splits]
    constant TopKSplitVParams& p [[buffer(4)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    const uint split = tg_id.x;
    const uint row = tg_id.y;
    const uint K = p.top_k;
    if (row >= p.m || split >= p.num_splits || K == 0u || K > 64u) return;

    const uint chunk = (p.vocab_size + p.num_splits - 1u) / p.num_splits;
    const uint v_beg = split * chunk;
    const uint v_end = min(v_beg + chunk, p.vocab_size);
    const ulong out_base = ((ulong)row * (ulong)p.num_splits + (ulong)split) * (ulong)K;

    if (v_beg >= v_end) {
        if (tid == 0u) part_flags[row * p.num_splits + split] = 0u;
        for (uint r = tid; r < K; r += 256u) {
            part_ids[out_base + r] = 0xffffffffu;
            part_vals[out_base + r] = -INFINITY;
        }
        return;
    }

    device const float* src = logits + (ulong)row * (ulong)p.vocab_size;

    // Pass 1: finiteness check + per-thread maximum
    float t_max_v = -INFINITY;
    uint t_max_id = 0xffffffffu;
    uint local_nf = 0u;
    for (uint v = v_beg + tid; v < v_end; v += 256u) {
        const float lv = src[v];
        if (!isfinite(lv)) {
            local_nf = 1u;
        } else if (lv > t_max_v || (lv == t_max_v && v < t_max_id)) {
            t_max_v = lv;
            t_max_id = v;
        }
    }

    threadgroup uint tg_nf[8];
    threadgroup float red_v[8];
    threadgroup uint red_id[8];
    threadgroup float win_v_sh;
    threadgroup uint win_id_sh;
    threadgroup atomic_uint cand_cnt;
    threadgroup float cand_v[512];
    threadgroup uint cand_id[512];

    const uint sg_nf = simd_max(local_nf);
    if (simd_lane == 0u) tg_nf[simd_id] = sg_nf;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint any_nf = tg_nf[0] | tg_nf[1] | tg_nf[2] | tg_nf[3] | tg_nf[4] | tg_nf[5] | tg_nf[6] | tg_nf[7];
    if (any_nf != 0u) {
        if (tid == 0u) part_flags[row * p.num_splits + split] = 1u;
        return;
    }

    // Find exact K-th largest among the 256 per-thread maxima -> guaranteed lower bound `cutoff`
    float my_v = t_max_v;
    uint my_id = t_max_id;
    float cutoff_v = -INFINITY;
    uint cutoff_id = 0xffffffffu;
    const uint k_bound = min(K, min(256u, v_end - v_beg));

    for (uint r = 0u; r < k_bound; ++r) {
        const float sm = simd_max(my_v);
        const uint si = simd_min((my_v == sm) ? my_id : 0xffffffffu);
        if (simd_lane == 0u) {
            red_v[simd_id] = sm;
            red_id[simd_id] = si;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            const float lv = (simd_lane < 8u) ? red_v[simd_lane] : -INFINITY;
            const uint li = (simd_lane < 8u) ? red_id[simd_lane] : 0xffffffffu;
            const float gm = simd_max(lv);
            const uint gi = simd_min((lv == gm) ? li : 0xffffffffu);
            if (simd_lane == 0u) {
                win_v_sh = gm;
                win_id_sh = gi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cutoff_v = win_v_sh;
        cutoff_id = win_id_sh;
        if (my_id == cutoff_id) {
            my_v = -INFINITY;
            my_id = 0xffffffffu;
        }
    }

    // Pass 2: collect all elements >= (cutoff_v, cutoff_id) into TG SRAM (<= 512)
    if (tid == 0u) atomic_store_explicit(&cand_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint v = v_beg + tid; v < v_end; v += 256u) {
        const float lv = src[v];
        if (lv > cutoff_v || (lv == cutoff_v && v <= cutoff_id)) {
            const uint idx = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);
            if (idx < 512u) {
                cand_v[idx] = lv;
                cand_id[idx] = v;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_cands = atomic_load_explicit(&cand_cnt, memory_order_relaxed);
    if (total_cands > 512u) {
        if (tid == 0u) part_flags[row * p.num_splits + split] = 2u;
        return;
    }
    if (tid == 0u) part_flags[row * p.num_splits + split] = 0u;

    // Extract exact top-K from <= 512 TG candidates (2 regs per thread, ZERO stack spills!)
    float cv0 = (tid < total_cands) ? cand_v[tid] : -INFINITY;
    uint ci0 = (tid < total_cands) ? cand_id[tid] : 0xffffffffu;
    float cv1 = (tid + 256u < total_cands) ? cand_v[tid + 256u] : -INFINITY;
    uint ci1 = (tid + 256u < total_cands) ? cand_id[tid + 256u] : 0xffffffffu;

    for (uint r = 0u; r < K; ++r) {
        const bool pick1 = (cv1 > cv0) || (cv1 == cv0 && ci1 < ci0);
        const float bv = pick1 ? cv1 : cv0;
        const uint bi = pick1 ? ci1 : ci0;

        const float sm = simd_max(bv);
        const uint si = simd_min((bv == sm) ? bi : 0xffffffffu);
        if (simd_lane == 0u) {
            red_v[simd_id] = sm;
            red_id[simd_id] = si;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            const float lv = (simd_lane < 8u) ? red_v[simd_lane] : -INFINITY;
            const uint li = (simd_lane < 8u) ? red_id[simd_lane] : 0xffffffffu;
            const float gm = simd_max(lv);
            const uint gi = simd_min((lv == gm) ? li : 0xffffffffu);
            if (simd_lane == 0u) {
                win_v_sh = gm;
                win_id_sh = gi;
                part_ids[out_base + r] = gi;
                part_vals[out_base + r] = gm;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint w = win_id_sh;
        if (ci0 == w) { cv0 = -INFINITY; ci0 = 0xffffffffu; }
        if (ci1 == w) { cv1 = -INFINITY; ci1 = 0xffffffffu; }
    }
}

// Stage 2 of Split-V GPU Top-K: merges `num_splits * K <= 512` candidates into exact `[m, top_k]`!
// Grid: (1, m, 1), TG: (256, 1, 1).
kernel void qwen4_topk_splitv_stage2_f32(
    device const uint* part_ids  [[buffer(0)]], // [m, num_splits, top_k]
    device const float* part_vals[[buffer(1)]], // [m, num_splits, top_k]
    device const uint* part_flags[[buffer(2)]], // [m, num_splits]
    device uint* out_ids         [[buffer(3)]], // [m, top_k]
    device float* out_vals       [[buffer(4)]], // [m, top_k]
    device uint* out_flags       [[buffer(5)]], // [m]
    constant TopKSplitVParams& p [[buffer(6)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg_id.y;
    const uint K = p.top_k;
    if (row >= p.m || K == 0u || K > 64u) return;

    uint flags = 0u;
    for (uint s = 0u; s < p.num_splits; ++s) {
        flags |= part_flags[row * p.num_splits + s];
    }
    if (tid == 0u) out_flags[row] = flags;
    if (flags != 0u) return;

    const uint total = p.num_splits * K;
    const ulong in_base = (ulong)row * (ulong)total;
    const ulong out_base = (ulong)row * (ulong)K;

    float cv0 = (tid < total) ? part_vals[in_base + tid] : -INFINITY;
    uint ci0 = (tid < total) ? part_ids[in_base + tid] : 0xffffffffu;
    float cv1 = (tid + 256u < total) ? part_vals[in_base + tid + 256u] : -INFINITY;
    uint ci1 = (tid + 256u < total) ? part_ids[in_base + tid + 256u] : 0xffffffffu;

    threadgroup float red_v[8];
    threadgroup uint red_id[8];
    threadgroup uint win_id_sh;

    for (uint r = 0u; r < K; ++r) {
        const bool pick1 = (cv1 > cv0) || (cv1 == cv0 && ci1 < ci0);
        const float bv = pick1 ? cv1 : cv0;
        const uint bi = pick1 ? ci1 : ci0;

        const float sm = simd_max(bv);
        const uint si = simd_min((bv == sm) ? bi : 0xffffffffu);
        if (simd_lane == 0u) {
            red_v[simd_id] = sm;
            red_id[simd_id] = si;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            const float lv = (simd_lane < 8u) ? red_v[simd_lane] : -INFINITY;
            const uint li = (simd_lane < 8u) ? red_id[simd_lane] : 0xffffffffu;
            const float gm = simd_max(lv);
            const uint gi = simd_min((lv == gm) ? li : 0xffffffffu);
            if (simd_lane == 0u) {
                win_id_sh = gi;
                out_ids[out_base + r] = gi;
                out_vals[out_base + r] = gm;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint w = win_id_sh;
        if (ci0 == w) { cv0 = -INFINITY; ci0 = 0xffffffffu; }
        if (ci1 == w) { cv1 = -INFINITY; ci1 = 0xffffffffu; }
    }
}

// ============================================================================
// 7b. 64-TG Split-V Argmax (+ Exact Softmax Prob) & Split-V Top-K + SumExp
// ============================================================================

struct ArgmaxSplitVParams {
    uint vocab_size;
    uint m;
    uint num_splits; // 64
    uint _pad0;
};

// Stage 1 of 64-TG Split-V Argmax: scans V / 64 per TG across all 40 cores (kills 1-TG argmax bottleneck!).
// Grid: (num_splits, m, 1), TG: (256, 1, 1).
kernel void qwen4_argmax_splitv_stage1_f32(
    device const float* logits      [[buffer(0)]],
    device float* part_vals         [[buffer(1)]], // [m, num_splits]
    device uint* part_ids           [[buffer(2)]], // [m, num_splits]
    constant ArgmaxSplitVParams& p  [[buffer(3)]],
    uint2 tg_id                     [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    const uint split = tg_id.x;
    const uint row = tg_id.y;
    if (split >= p.num_splits || row >= p.m) return;

    const uint chunk = ((p.vocab_size + p.num_splits - 1u) / p.num_splits + 3u) & ~3u;
    const uint v_beg = split * chunk;
    const uint v_end = min(v_beg + chunk, p.vocab_size);
    if (v_beg >= v_end) {
        if (tid == 0u) {
            part_vals[row * p.num_splits + split] = -FLT_MAX;
            part_ids[row * p.num_splits + split] = 0xffffffffu;
        }
        return;
    }

    device const float* src = logits + (ulong)row * (ulong)p.vocab_size;
    float best_v = -FLT_MAX;
    uint best_i = 0xffffffffu;

    const uint v_end4 = v_beg + (((v_end - v_beg) >> 2) << 2);
    device const float4* src4 = reinterpret_cast<device const float4*>(src + v_beg);
    const uint n4 = (v_end4 - v_beg) >> 2;
    for (uint i = tid; i < n4; i += 256u) {
        const float4 v = src4[i];
        const uint base = v_beg + (i << 2);
        if (v.x > best_v) { best_v = v.x; best_i = base + 0u; }
        if (v.y > best_v) { best_v = v.y; best_i = base + 1u; }
        if (v.z > best_v) { best_v = v.z; best_i = base + 2u; }
        if (v.w > best_v) { best_v = v.w; best_i = base + 3u; }
    }
    for (uint v = v_end4 + tid; v < v_end; v += 256u) {
        const float lv = src[v];
        if (lv > best_v) { best_v = lv; best_i = v; }
    }

    const float sg_max = simd_max(best_v);
    const uint sg_idx = simd_min((best_v == sg_max) ? best_i : 0xffffffffu);
    threadgroup float tg_v[8];
    threadgroup uint tg_i[8];
    if (simd_lane == 0u) {
        tg_v[simd_id] = sg_max;
        tg_i[simd_id] = sg_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float lv = (simd_lane < 8u) ? tg_v[simd_lane] : -FLT_MAX;
        const uint li = (simd_lane < 8u) ? tg_i[simd_lane] : 0xffffffffu;
        const float gm = simd_max(lv);
        const uint gi = simd_min((lv == gm) ? li : 0xffffffffu);
        if (simd_lane == 0u) {
            part_vals[row * p.num_splits + split] = gm;
            part_ids[row * p.num_splits + split] = gi;
        }
    }
}

// Stage 2 of 64-TG Split-V Argmax: merges 64 splits in 2 SGs (64 threads) with exact smallest-index tiebreak!
// Grid: (m, 1, 1), TG: (64, 1, 1).
kernel void qwen4_argmax_splitv_stage2_f32(
    device const float* part_vals   [[buffer(0)]],
    device const uint* part_ids     [[buffer(1)]],
    device uint* out_tokens         [[buffer(2)]],
    constant ArgmaxSplitVParams& p  [[buffer(3)]],
    uint row                        [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.m) return;
    const float v = (tid < p.num_splits) ? part_vals[row * p.num_splits + tid] : -FLT_MAX;
    const uint id = (tid < p.num_splits) ? part_ids[row * p.num_splits + tid] : 0xffffffffu;

    const float sg_max = simd_max(v);
    const uint sg_idx = simd_min((v == sg_max) ? id : 0xffffffffu);
    threadgroup float tg_v[2];
    threadgroup uint tg_i[2];
    if (simd_lane == 0u) {
        tg_v[simd_id] = sg_max;
        tg_i[simd_id] = sg_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const float v0 = tg_v[0], v1 = tg_v[1];
        const uint i0 = tg_i[0], i1 = tg_i[1];
        const uint gi = (v0 > v1) ? i0 : ((v1 > v0) ? i1 : min(i0, i1));
        out_tokens[row] = (gi == 0xffffffffu) ? 0u : gi;
    }
}

// Stage 1 of 64-TG Split-V Argmax + Exact Softmax Max-Prob (for MTP confidence gating!).
// Grid: (num_splits, m, 1), TG: (256, 1, 1).
kernel void qwen4_argmax_prob_splitv_stage1_f32(
    device const float* logits      [[buffer(0)]],
    device float* part_vals         [[buffer(1)]], // [m, num_splits]
    device uint* part_ids           [[buffer(2)]], // [m, num_splits]
    device float* part_sums         [[buffer(3)]], // [m, num_splits]
    constant ArgmaxSplitVParams& p  [[buffer(4)]],
    uint2 tg_id                     [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    const uint split = tg_id.x;
    const uint row = tg_id.y;
    if (split >= p.num_splits || row >= p.m) return;

    const uint chunk = ((p.vocab_size + p.num_splits - 1u) / p.num_splits + 3u) & ~3u;
    const uint v_beg = split * chunk;
    const uint v_end = min(v_beg + chunk, p.vocab_size);
    if (v_beg >= v_end) {
        if (tid == 0u) {
            part_vals[row * p.num_splits + split] = -FLT_MAX;
            part_ids[row * p.num_splits + split] = 0xffffffffu;
            part_sums[row * p.num_splits + split] = 0.0f;
        }
        return;
    }

    device const float* src = logits + (ulong)row * (ulong)p.vocab_size;
    float best_v = -FLT_MAX;
    uint best_i = 0xffffffffu;

    const uint v_end4 = v_beg + (((v_end - v_beg) >> 2) << 2);
    device const float4* src4 = reinterpret_cast<device const float4*>(src + v_beg);
    const uint n4 = (v_end4 - v_beg) >> 2;
    for (uint i = tid; i < n4; i += 256u) {
        const float4 v = src4[i];
        const uint base = v_beg + (i << 2);
        if (v.x > best_v) { best_v = v.x; best_i = base + 0u; }
        if (v.y > best_v) { best_v = v.y; best_i = base + 1u; }
        if (v.z > best_v) { best_v = v.z; best_i = base + 2u; }
        if (v.w > best_v) { best_v = v.w; best_i = base + 3u; }
    }
    for (uint v = v_end4 + tid; v < v_end; v += 256u) {
        const float lv = src[v];
        if (lv > best_v) { best_v = lv; best_i = v; }
    }

    const float sg_max = simd_max(best_v);
    const uint sg_idx = simd_min((best_v == sg_max) ? best_i : 0xffffffffu);
    threadgroup float tg_v[8];
    threadgroup uint tg_i[8];
    threadgroup float smax_sh[1];
    if (simd_lane == 0u) {
        tg_v[simd_id] = sg_max;
        tg_i[simd_id] = sg_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float lv = (simd_lane < 8u) ? tg_v[simd_lane] : -FLT_MAX;
        const uint li = (simd_lane < 8u) ? tg_i[simd_lane] : 0xffffffffu;
        const float gm = simd_max(lv);
        const uint gi = simd_min((lv == gm) ? li : 0xffffffffu);
        if (simd_lane == 0u) {
            part_vals[row * p.num_splits + split] = gm;
            part_ids[row * p.num_splits + split] = gi;
            smax_sh[0] = gm;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float smax = smax_sh[0];
    float local_sum = 0.0f;
    for (uint i = tid; i < n4; i += 256u) {
        const float4 v = src4[i] - float4(smax);
        local_sum += exp(v.x) + exp(v.y) + exp(v.z) + exp(v.w);
    }
    for (uint v = v_end4 + tid; v < v_end; v += 256u) {
        local_sum += exp(src[v] - smax);
    }
    const float sg_sum = simd_sum(local_sum);
    if (simd_lane == 0u) tg_v[simd_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        part_sums[row * p.num_splits + split] = (tg_v[0] + tg_v[1]) + (tg_v[2] + tg_v[3]) + (tg_v[4] + tg_v[5]) + (tg_v[6] + tg_v[7]);
    }
}

kernel void qwen4_argmax_prob_splitv_stage2_f32(
    device const float* part_vals   [[buffer(0)]],
    device const uint* part_ids     [[buffer(1)]],
    device const float* part_sums   [[buffer(2)]],
    device uint* out_tokens         [[buffer(3)]],
    device float* out_probs         [[buffer(4)]],
    constant ArgmaxSplitVParams& p  [[buffer(5)]],
    uint row                        [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.m) return;
    const float v = (tid < p.num_splits) ? part_vals[row * p.num_splits + tid] : -FLT_MAX;
    const uint id = (tid < p.num_splits) ? part_ids[row * p.num_splits + tid] : 0xffffffffu;
    const float se = (tid < p.num_splits) ? part_sums[row * p.num_splits + tid] : 0.0f;

    const float sg_max = simd_max(v);
    const uint sg_idx = simd_min((v == sg_max) ? id : 0xffffffffu);
    threadgroup float tg_v[2];
    threadgroup uint tg_i[2];
    if (simd_lane == 0u) {
        tg_v[simd_id] = sg_max;
        tg_i[simd_id] = sg_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float gmax = max(tg_v[0], tg_v[1]);
    const float scaled_se = (se > 0.0f) ? (se * exp(v - gmax)) : 0.0f;
    const float sg_se = simd_sum(scaled_se);
    threadgroup float tg_se[2];
    if (simd_lane == 0u) tg_se[simd_id] = sg_se;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const float v0 = tg_v[0], v1 = tg_v[1];
        const uint i0 = tg_i[0], i1 = tg_i[1];
        const uint gi = (v0 > v1) ? i0 : ((v1 > v0) ? i1 : min(i0, i1));
        const float total_se = tg_se[0] + tg_se[1];
        out_tokens[row] = (gi == 0xffffffffu) ? 0u : gi;
        out_probs[row] = (total_se > 0.0f) ? (1.0f / total_se) : 0.0f;
    }
}

struct TopKSplitVStatsParams {
    uint m;
    uint vocab_size;
    uint top_k;      // 1..64
    uint num_splits; // 8
    float inv_temp;  // 1.0 / temperature
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// Stage 1 of Split-V GPU Top-K + exact full-vocab `sum_exp` (for `top_k == null` top_p/min_p GPU verification!).
// Computes `part_max[m, splits]` and `part_sum_exp[m, splits]` during Pass 2 with ZERO extra DRAM reads!
// Grid: (num_splits, m, 1), TG: (256, 1, 1).
kernel void qwen4_topk_splitv_stats_stage1_f32(
    device const float* logits        [[buffer(0)]],
    device uint* part_ids             [[buffer(1)]],
    device float* part_vals           [[buffer(2)]],
    device uint* part_flags           [[buffer(3)]],
    device float* part_max            [[buffer(4)]],
    device float* part_sum_exp        [[buffer(5)]],
    constant TopKSplitVStatsParams& p [[buffer(6)]],
    uint2 tg_id                       [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]])
{
    const uint split = tg_id.x;
    const uint row = tg_id.y;
    const uint K = p.top_k;
    if (row >= p.m || split >= p.num_splits || K == 0u || K > 64u) return;

    const uint chunk = (p.vocab_size + p.num_splits - 1u) / p.num_splits;
    const uint v_beg = split * chunk;
    const uint v_end = min(v_beg + chunk, p.vocab_size);
    const ulong out_base = ((ulong)row * (ulong)p.num_splits + (ulong)split) * (ulong)K;

    if (v_beg >= v_end) {
        if (tid == 0u) {
            part_flags[row * p.num_splits + split] = 0u;
            part_max[row * p.num_splits + split] = -INFINITY;
            part_sum_exp[row * p.num_splits + split] = 0.0f;
        }
        for (uint r = tid; r < K; r += 256u) {
            part_ids[out_base + r] = 0xffffffffu;
            part_vals[out_base + r] = -INFINITY;
        }
        return;
    }

    device const float* src = logits + (ulong)row * (ulong)p.vocab_size;

    float t_max_v = -INFINITY;
    uint t_max_id = 0xffffffffu;
    uint local_nf = 0u;
    for (uint v = v_beg + tid; v < v_end; v += 256u) {
        const float lv = src[v];
        if (!isfinite(lv)) {
            local_nf = 1u;
        } else if (lv > t_max_v || (lv == t_max_v && v < t_max_id)) {
            t_max_v = lv;
            t_max_id = v;
        }
    }

    threadgroup uint tg_nf[8];
    threadgroup float red_v[8];
    threadgroup uint red_id[8];
    threadgroup float red_se[8];
    threadgroup float win_v_sh;
    threadgroup uint win_id_sh;
    threadgroup atomic_uint cand_cnt;
    threadgroup float cand_v[512];
    threadgroup uint cand_id[512];

    const uint sg_nf = simd_max(local_nf);
    if (simd_lane == 0u) tg_nf[simd_id] = sg_nf;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint any_nf = tg_nf[0] | tg_nf[1] | tg_nf[2] | tg_nf[3] | tg_nf[4] | tg_nf[5] | tg_nf[6] | tg_nf[7];
    if (any_nf != 0u) {
        if (tid == 0u) {
            part_flags[row * p.num_splits + split] = 1u;
            part_max[row * p.num_splits + split] = -INFINITY;
            part_sum_exp[row * p.num_splits + split] = 0.0f;
        }
        return;
    }

    float my_v = t_max_v;
    uint my_id = t_max_id;
    float cutoff_v = -INFINITY;
    uint cutoff_id = 0xffffffffu;
    float split_max = -INFINITY;
    const uint k_bound = min(K, min(256u, v_end - v_beg));

    for (uint r = 0u; r < k_bound; ++r) {
        const float sm = simd_max(my_v);
        const uint si = simd_min((my_v == sm) ? my_id : 0xffffffffu);
        if (simd_lane == 0u) {
            red_v[simd_id] = sm;
            red_id[simd_id] = si;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            const float lv = (simd_lane < 8u) ? red_v[simd_lane] : -INFINITY;
            const uint li = (simd_lane < 8u) ? red_id[simd_lane] : 0xffffffffu;
            const float gm = simd_max(lv);
            const uint gi = simd_min((lv == gm) ? li : 0xffffffffu);
            if (simd_lane == 0u) {
                win_v_sh = gm;
                win_id_sh = gi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cutoff_v = win_v_sh;
        cutoff_id = win_id_sh;
        if (r == 0u) split_max = cutoff_v;
        if (my_id == cutoff_id) {
            my_v = -INFINITY;
            my_id = 0xffffffffu;
        }
    }

    if (tid == 0u) atomic_store_explicit(&cand_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_se = 0.0f;
    for (uint v = v_beg + tid; v < v_end; v += 256u) {
        const float lv = src[v];
        local_se += exp((lv - split_max) * p.inv_temp);
        if (lv > cutoff_v || (lv == cutoff_v && v <= cutoff_id)) {
            const uint idx = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);
            if (idx < 512u) {
                cand_v[idx] = lv;
                cand_id[idx] = v;
            }
        }
    }
    const float sg_se = simd_sum(local_se);
    if (simd_lane == 0u) red_se[simd_id] = sg_se;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        part_max[row * p.num_splits + split] = split_max;
        part_sum_exp[row * p.num_splits + split] =
            (red_se[0] + red_se[1]) + (red_se[2] + red_se[3]) + (red_se[4] + red_se[5]) + (red_se[6] + red_se[7]);
    }

    const uint total_cands = atomic_load_explicit(&cand_cnt, memory_order_relaxed);
    if (total_cands > 512u) {
        if (tid == 0u) part_flags[row * p.num_splits + split] = 2u;
        return;
    }
    if (tid == 0u) part_flags[row * p.num_splits + split] = 0u;

    float cv0 = (tid < total_cands) ? cand_v[tid] : -INFINITY;
    uint ci0 = (tid < total_cands) ? cand_id[tid] : 0xffffffffu;
    float cv1 = (tid + 256u < total_cands) ? cand_v[tid + 256u] : -INFINITY;
    uint ci1 = (tid + 256u < total_cands) ? cand_id[tid + 256u] : 0xffffffffu;

    for (uint r = 0u; r < K; ++r) {
        const bool pick1 = (cv1 > cv0) || (cv1 == cv0 && ci1 < ci0);
        const float bv = pick1 ? cv1 : cv0;
        const uint bi = pick1 ? ci1 : ci0;

        const float sm = simd_max(bv);
        const uint si = simd_min((bv == sm) ? bi : 0xffffffffu);
        if (simd_lane == 0u) {
            red_v[simd_id] = sm;
            red_id[simd_id] = si;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            const float lv = (simd_lane < 8u) ? red_v[simd_lane] : -INFINITY;
            const uint li = (simd_lane < 8u) ? red_id[simd_lane] : 0xffffffffu;
            const float gm = simd_max(lv);
            const uint gi = simd_min((lv == gm) ? li : 0xffffffffu);
            if (simd_lane == 0u) {
                win_v_sh = gm;
                win_id_sh = gi;
                part_ids[out_base + r] = gi;
                part_vals[out_base + r] = gm;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint w = win_id_sh;
        if (ci0 == w) { cv0 = -INFINITY; ci0 = 0xffffffffu; }
        if (ci1 == w) { cv1 = -INFINITY; ci1 = 0xffffffffu; }
    }
}

kernel void qwen4_topk_splitv_stats_stage2_f32(
    device const uint* part_ids       [[buffer(0)]],
    device const float* part_vals     [[buffer(1)]],
    device const uint* part_flags     [[buffer(2)]],
    device const float* part_max      [[buffer(3)]],
    device const float* part_sum_exp  [[buffer(4)]],
    device uint* out_ids              [[buffer(5)]],
    device float* out_vals            [[buffer(6)]],
    device uint* out_flags            [[buffer(7)]],
    device float* out_sum_exp         [[buffer(8)]],
    constant TopKSplitVStatsParams& p [[buffer(9)]],
    uint2 tg_id                       [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg_id.y;
    const uint K = p.top_k;
    if (row >= p.m || K == 0u || K > 64u) return;

    uint flags = 0u;
    for (uint s = 0u; s < p.num_splits; ++s) {
        flags |= part_flags[row * p.num_splits + s];
    }
    if (tid == 0u) {
        out_flags[row] = flags;
        if (flags != 0u) out_sum_exp[row] = 0.0f;
    }
    if (flags != 0u) return;

    const uint total = p.num_splits * K;
    const ulong in_base = (ulong)row * (ulong)total;
    const ulong out_base = (ulong)row * (ulong)K;

    float cv0 = (tid < total) ? part_vals[in_base + tid] : -INFINITY;
    uint ci0 = (tid < total) ? part_ids[in_base + tid] : 0xffffffffu;
    float cv1 = (tid + 256u < total) ? part_vals[in_base + tid + 256u] : -INFINITY;
    uint ci1 = (tid + 256u < total) ? part_ids[in_base + tid + 256u] : 0xffffffffu;

    threadgroup float red_v[8];
    threadgroup uint red_id[8];
    threadgroup uint win_id_sh;
    threadgroup float global_max_sh;

    for (uint r = 0u; r < K; ++r) {
        const bool pick1 = (cv1 > cv0) || (cv1 == cv0 && ci1 < ci0);
        const float bv = pick1 ? cv1 : cv0;
        const uint bi = pick1 ? ci1 : ci0;

        const float sm = simd_max(bv);
        const uint si = simd_min((bv == sm) ? bi : 0xffffffffu);
        if (simd_lane == 0u) {
            red_v[simd_id] = sm;
            red_id[simd_id] = si;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            const float lv = (simd_lane < 8u) ? red_v[simd_lane] : -INFINITY;
            const uint li = (simd_lane < 8u) ? red_id[simd_lane] : 0xffffffffu;
            const float gm = simd_max(lv);
            const uint gi = simd_min((lv == gm) ? li : 0xffffffffu);
            if (simd_lane == 0u) {
                win_id_sh = gi;
                if (r == 0u) global_max_sh = gm;
                out_ids[out_base + r] = gi;
                out_vals[out_base + r] = gm;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint w = win_id_sh;
        if (ci0 == w) { cv0 = -INFINITY; ci0 = 0xffffffffu; }
        if (ci1 == w) { cv1 = -INFINITY; ci1 = 0xffffffffu; }
    }

    if (tid == 0u) {
        const float gmax = global_max_sh;
        float total_se = 0.0f;
        for (uint s = 0u; s < p.num_splits; ++s) {
            const float sm = part_max[row * p.num_splits + s];
            const float se = part_sum_exp[row * p.num_splits + s];
            if (se > 0.0f) {
                total_se += se * exp((sm - gmax) * p.inv_temp);
            }
        }
        out_sum_exp[row] = total_se;
    }
}

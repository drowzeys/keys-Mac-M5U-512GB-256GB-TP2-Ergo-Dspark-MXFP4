// Amazon Ergo TFQ5 (PWV5 v5 + TFP5 v5, 1.5..5.0 bpw Weyl-Golden-Angle Trellis)
// Native Apple Silicon Metal TP=2 Slot-Batched Decode/Verify + Tensor-Core Prefill MoE Kernels.
// Adapted from TensorFold engines/mlx_tf/kernels/tfq5.metal & tfq5_gemm_moe.metal for Ergo's
// route_plan (slots / nslots / pairs) deduplicated EP=2 layout.
#include <metal_stdlib>
using namespace metal;
#include "../nax.h"
using namespace tfp;

#define TFQ5_UNROLL _Pragma("clang loop unroll(full)")

constant constexpr uint TFQ5_FLAG_HAS_SU = 1u << 0;
constant constexpr uint TFQ5_FLAG_HAS_SV = 1u << 1;
constant constexpr uint TFQ5_NO_VEC      = 0xFFFFFFFFu;

struct Tfq5ExpertDesc {
    ulong word_off;     // offset in uint32 words within local rank's weights buffer
    uint  sc_off;       // offset in fp16 halfs within local rank's scales buffer
    uint  su_off;       // offset in fp16 halfs within local rank's su_sv buffer (TFQ5_NO_VEC if none)
    uint  sv_off;       // offset in fp16 halfs within local rank's su_sv buffer (TFQ5_NO_VEC if none)
    uint  rate_x2;      // 3..10 (6 = 3.0 bpw for Ergo-TFQ-Balanced)
    uint  flags;        // bit0=has_su, bit1=has_sv
    uint  rb_rates_off;
    uint  rb_woffs_off;
    uint  pad0;
};

struct ErgoTfq5Args {
    uint K;       // input dim (8192 for up, 4096 for down)
    uint N;       // output dim (4096 for up, 8192 for down)
    uint topk;    // 8
    uint first;   // tp.e0
};

union Tfq5PrefillSmBuf {
    half  a[64 * 128];
    float out[32 * 128];
};

union Tfq5PrefillSmB {
    half  h[16 * 16];
    float f[8 * 16];
};

inline void tfq5_fwht128_simd4(thread float4& v, ushort lane) {
    TFQ5_UNROLL
    for (ushort d = 1; d <= 16; d <<= 1) {
        float4 o = simd_shuffle_xor(v, d);
        v = ((lane & d) == 0u) ? (v + o) : (o - v);
    }
    float a0 = v.x + v.y, b0 = v.x - v.y;
    float a1 = v.z + v.w, b1 = v.z - v.w;
    v = float4(a0 + a1, b0 + b1, a0 - a1, b0 - b1) * 0.08838834764831845f;
}

template <uint RATE_X2>
inline void tfq5_decode_lane8(
    const device uint* w, constant half* lut_fp16, ushort lane, thread half (&wv)[8]
) {
    constexpr uint KE = RATE_X2 >> 1;
    constexpr uint KO = (RATE_X2 + 1u) >> 1;
    constexpr uint NW = 4u * RATE_X2;
    uint b0 = 16u + 4u * uint(lane) * RATE_X2 + KE;
    uint widx = b0 >> 5;
    uint off = b0 & 31u;
    uint t0 = (widx == 0u) ? 0x00005A5Au : ((widx <= NW) ? w[widx - 1u] : 0u);
    uint t1 = ((widx + 1u) <= NW) ? w[widx] : 0u;
    uint t2 = ((widx + 2u) <= NW) ? w[widx + 1u] : 0u;
    ulong hi = (ulong(t0) << 32) | ulong(t1);
    ulong bits = (hi << off) | ((ulong(t2) << off) >> 32);
    TFQ5_UNROLL for (uint pair = 0u; pair < 4u; ++pair) {
        uint se = uint((bits >> (48u - pair * RATE_X2)) & 0xFFFFul);
        uint so = uint((bits >> (48u - pair * RATE_X2 - KO)) & 0xFFFFul);
        wv[2u * pair + 0u] = lut_fp16[(se * 0x61C88647u) >> 21];
        wv[2u * pair + 1u] = lut_fp16[(so * 0x61C88647u) >> 21];
    }
}

inline float4 tfq5_load4_bf16(const device bfloat* row_ptr, uint c0, ushort lane) {
    uint i0 = c0 + uint(lane);
    return float4(float(row_ptr[i0]), float(row_ptr[i0 + 32u]), float(row_ptr[i0 + 64u]), float(row_ptr[i0 + 96u]));
}

inline void tfq5_store4_bf16(device bfloat* row_ptr, uint r0, ushort lane, float4 v, bool do_relu2) {
    uint i0 = r0 + uint(lane);
    if (do_relu2) {
        float4 r = max(float4(float(bfloat(v.x)), float(bfloat(v.y)), float(bfloat(v.z)), float(bfloat(v.w))), float4(0.0f));
        v = r * r;
    }
    row_ptr[i0 +  0u] = bfloat(v.x);
    row_ptr[i0 + 32u] = bfloat(v.y);
    row_ptr[i0 + 64u] = bfloat(v.z);
    row_ptr[i0 + 96u] = bfloat(v.w);
}

// ============================================================================
// 1. Deduplicated Slot-Batched Decode/Verify Kernels (n = 1..16)
//    Grid: (N / 128, max_slots, 1) of 256 threads (8 simdgroups).
//    Handles up to 4 tokens per pass sharing the SAME decoded trellis tiles!
// ============================================================================
template <uint RATE_X2, bool IS_UP>
inline void ergo_tfq5_slot_body(
    const device bfloat* X,
    const device uint* W_rb,
    const device half* sc_row,
    const device half* su_ptr,
    const device half* sv_ptr,
    constant half* lut_fp16,
    const device uint* pairs,
    device bfloat* Y,
    bool has_su,
    bool has_sv,
    uint base,
    uint cnt,
    uint r0,
    constant ErgoTfq5Args& a,
    threadgroup half* sm_x,
    threadgroup float* sm_out,
    ushort sg,
    ushort lane
) {
    constexpr uint TW = 4u * RATE_X2;
    const uint n_bc = a.K >> 7;
    const uint g = uint(lane) >> 2;
    const uint t = (uint(lane) & 3u) << 1;

    for (uint b0 = 0u; b0 < cnt; b0 += 4u) {
        const uint bn = min(4u, cnt - b0);
        uint rows_idx[4];
        for (uint m = 0u; m < bn; ++m) {
            rows_idx[m] = IS_UP ? (pairs[base + b0 + m] / a.topk) : (base + b0 + m);
        }

        if (bn == 1u) {
            float acc_lo = 0.0f, acc_hi = 0.0f;
            const device bfloat* x_row = X + ulong(rows_idx[0]) * a.K;
            for (uint bc0 = 0u; bc0 < n_bc; bc0 += 8u) {
                const uint my_bc = bc0 + uint(sg);
                if (my_bc < n_bc) {
                    const uint c0 = my_bc * 128u;
                    float4 vx = tfq5_load4_bf16(x_row, c0, lane);
                    if (has_su) {
                        vx.x *= float(su_ptr[c0 + lane +  0u]);
                        vx.y *= float(su_ptr[c0 + lane + 32u]);
                        vx.z *= float(su_ptr[c0 + lane + 64u]);
                        vx.w *= float(su_ptr[c0 + lane + 96u]);
                    }
                    tfq5_fwht128_simd4(vx, lane);
                    threadgroup half* sx = sm_x + uint(sg) * 128u;
                    sx[lane +  0u] = half(clamp(vx.x, -65504.0f, 65504.0f));
                    sx[lane + 32u] = half(clamp(vx.y, -65504.0f, 65504.0f));
                    sx[lane + 64u] = half(clamp(vx.z, -65504.0f, 65504.0f));
                    sx[lane + 96u] = half(clamp(vx.w, -65504.0f, 65504.0f));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint db_end = min(8u, n_bc - bc0);
                for (uint db = 0u; db < db_end; ++db) {
                    const uint bc = bc0 + db;
                    const threadgroup half* sx = sm_x + db * 128u;
                    ulong blk_w = ulong(bc) * (64ul * TW);
                    float blk_lo = 0.0f, blk_hi = 0.0f;
                    TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                        const device uint* tw_ptr = W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * TW;
                        half wv[8];
                        tfq5_decode_lane8<RATE_X2>(tw_ptr, lut_fp16, lane, wv);
                        const threadgroup half* xp = sx + tc8 * 16u + t;
                        float x0 = float(xp[0]), x1 = float(xp[1]);
                        float x2 = float(xp[8]), x3 = float(xp[9]);
                        blk_lo = fma(float(wv[0]), x0, fma(float(wv[1]), x1, fma(float(wv[2]), x2, fma(float(wv[3]), x3, blk_lo))));
                        blk_hi = fma(float(wv[4]), x0, fma(float(wv[5]), x1, fma(float(wv[6]), x2, fma(float(wv[7]), x3, blk_hi))));
                    }
                    float fsc = float(sc_row[bc]);
                    acc_lo = fma(blk_lo, fsc, acc_lo);
                    acc_hi = fma(blk_hi, fsc, acc_hi);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            acc_lo += simd_shuffle_xor(acc_lo, 1); acc_lo += simd_shuffle_xor(acc_lo, 2);
            acc_hi += simd_shuffle_xor(acc_hi, 1); acc_hi += simd_shuffle_xor(acc_hi, 2);
            if ((lane & 3u) == 0u) {
                sm_out[uint(sg) * 16u + g]      = acc_lo;
                sm_out[uint(sg) * 16u + g + 8u] = acc_hi;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float4 v = float4(sm_out[lane], sm_out[lane + 32u], sm_out[lane + 64u], sm_out[lane + 96u]);
                tfq5_fwht128_simd4(v, lane);
                if (has_sv) {
                    v.x *= float(sv_ptr[r0 + lane +  0u]);
                    v.y *= float(sv_ptr[r0 + lane + 32u]);
                    v.z *= float(sv_ptr[r0 + lane + 64u]);
                    v.w *= float(sv_ptr[r0 + lane + 96u]);
                }
                tfq5_store4_bf16(Y + ulong(base + b0) * a.N, r0, lane, v, IS_UP);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            float acc_lo[4] = {0, 0, 0, 0};
            float acc_hi[4] = {0, 0, 0, 0};
            const uint db_sg = uint(sg) >> 2;
            const uint m_sg = uint(sg) & 3u;
            for (uint bc0 = 0u; bc0 < n_bc; bc0 += 2u) {
                if (m_sg < bn && (bc0 + db_sg) < n_bc) {
                    const uint c0 = (bc0 + db_sg) * 128u;
                    float4 vx = tfq5_load4_bf16(X + ulong(rows_idx[m_sg]) * a.K, c0, lane);
                    if (has_su) {
                        vx.x *= float(su_ptr[c0 + lane +  0u]);
                        vx.y *= float(su_ptr[c0 + lane + 32u]);
                        vx.z *= float(su_ptr[c0 + lane + 64u]);
                        vx.w *= float(su_ptr[c0 + lane + 96u]);
                    }
                    tfq5_fwht128_simd4(vx, lane);
                    threadgroup half* sx = sm_x + (db_sg * 4u + m_sg) * 128u;
                    sx[lane +  0u] = half(clamp(vx.x, -65504.0f, 65504.0f));
                    sx[lane + 32u] = half(clamp(vx.y, -65504.0f, 65504.0f));
                    sx[lane + 64u] = half(clamp(vx.z, -65504.0f, 65504.0f));
                    sx[lane + 96u] = half(clamp(vx.w, -65504.0f, 65504.0f));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint db_end = min(2u, n_bc - bc0);
                for (uint db = 0u; db < db_end; ++db) {
                    const uint bc = bc0 + db;
                    ulong blk_w = ulong(bc) * (64ul * TW);
                    float blk_lo[4] = {0, 0, 0, 0};
                    float blk_hi[4] = {0, 0, 0, 0};
                    TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                        const device uint* tw_ptr = W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * TW;
                        half wv[8];
                        tfq5_decode_lane8<RATE_X2>(tw_ptr, lut_fp16, lane, wv);
                        const float w0 = float(wv[0]), w1 = float(wv[1]), w2 = float(wv[2]), w3 = float(wv[3]);
                        const float w4 = float(wv[4]), w5 = float(wv[5]), w6 = float(wv[6]), w7 = float(wv[7]);
                        for (uint m = 0u; m < bn; ++m) {
                            const threadgroup half* xp = sm_x + (db * 4u + m) * 128u + tc8 * 16u + t;
                            float x0 = float(xp[0]), x1 = float(xp[1]), x2 = float(xp[8]), x3 = float(xp[9]);
                            blk_lo[m] = fma(w0, x0, fma(w1, x1, fma(w2, x2, fma(w3, x3, blk_lo[m]))));
                            blk_hi[m] = fma(w4, x0, fma(w5, x1, fma(w6, x2, fma(w7, x3, blk_hi[m]))));
                        }
                    }
                    float fsc = float(sc_row[bc]);
                    for (uint m = 0u; m < bn; ++m) {
                        acc_lo[m] = fma(blk_lo[m], fsc, acc_lo[m]);
                        acc_hi[m] = fma(blk_hi[m], fsc, acc_hi[m]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint m = 0u; m < bn; ++m) {
                float lo = acc_lo[m], hi = acc_hi[m];
                lo += simd_shuffle_xor(lo, 1); lo += simd_shuffle_xor(lo, 2);
                hi += simd_shuffle_xor(hi, 1); hi += simd_shuffle_xor(hi, 2);
                if ((lane & 3u) == 0u) {
                    sm_out[m * 128u + uint(sg) * 16u + g]      = lo;
                    sm_out[m * 128u + uint(sg) * 16u + g + 8u] = hi;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (uint(sg) < bn) {
                const threadgroup float* so = sm_out + uint(sg) * 128u;
                float4 v = float4(so[lane], so[lane + 32u], so[lane + 64u], so[lane + 96u]);
                tfq5_fwht128_simd4(v, lane);
                if (has_sv) {
                    v.x *= float(sv_ptr[r0 + lane +  0u]);
                    v.y *= float(sv_ptr[r0 + lane + 32u]);
                    v.z *= float(sv_ptr[r0 + lane + 64u]);
                    v.w *= float(sv_ptr[r0 + lane + 96u]);
                }
                tfq5_store4_bf16(Y + ulong(base + b0 + uint(sg)) * a.N, r0, lane, v, IS_UP);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template <bool IS_UP>
inline void ergo_tfq5_slot_dispatch(
    const device bfloat* X,
    const device uint* W,
    const device half* scales,
    const device half* su_sv,
    constant half* lut_fp16,
    const device Tfq5ExpertDesc* descs,
    const device uint* slots,
    const device uint* nslots,
    const device uint* pairs,
    device bfloat* Y,
    constant ErgoTfq5Args& a,
    uint2 gid,
    ushort sg,
    ushort lane,
    threadgroup half* sm_x,
    threadgroup float* sm_out
) {
    const uint slot = gid.y;
    if (slot >= nslots[0]) return;
    const uint rb = gid.x;
    const uint r0 = rb * 128u;
    if (r0 >= a.N) return;

    const uint e = slots[3u * slot] - a.first;
    const uint base = slots[3u * slot + 1u];
    const uint cnt = slots[3u * slot + 2u];
    const Tfq5ExpertDesc desc = descs[e];
    const uint n_bc = a.K >> 7;
    const uint r2 = desc.rate_x2;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * 4ul * r2);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    const bool has_su = ((desc.flags & TFQ5_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ5_NO_VEC);
    const bool has_sv = ((desc.flags & TFQ5_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ5_NO_VEC);
    const device half* su_ptr = has_su ? (su_sv + desc.su_off) : su_sv;
    const device half* sv_ptr = has_sv ? (su_sv + desc.sv_off) : su_sv;

    switch (r2) {
        case 3u:  ergo_tfq5_slot_body<3u,  IS_UP>(X, W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, pairs, Y, has_su, has_sv, base, cnt, r0, a, sm_x, sm_out, sg, lane); break;
        case 4u:  ergo_tfq5_slot_body<4u,  IS_UP>(X, W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, pairs, Y, has_su, has_sv, base, cnt, r0, a, sm_x, sm_out, sg, lane); break;
        case 5u:  ergo_tfq5_slot_body<5u,  IS_UP>(X, W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, pairs, Y, has_su, has_sv, base, cnt, r0, a, sm_x, sm_out, sg, lane); break;
        case 6u:  ergo_tfq5_slot_body<6u,  IS_UP>(X, W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, pairs, Y, has_su, has_sv, base, cnt, r0, a, sm_x, sm_out, sg, lane); break;
        case 7u:  ergo_tfq5_slot_body<7u,  IS_UP>(X, W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, pairs, Y, has_su, has_sv, base, cnt, r0, a, sm_x, sm_out, sg, lane); break;
        case 8u:  ergo_tfq5_slot_body<8u,  IS_UP>(X, W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, pairs, Y, has_su, has_sv, base, cnt, r0, a, sm_x, sm_out, sg, lane); break;
        case 9u:  ergo_tfq5_slot_body<9u,  IS_UP>(X, W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, pairs, Y, has_su, has_sv, base, cnt, r0, a, sm_x, sm_out, sg, lane); break;
        default:  ergo_tfq5_slot_body<10u, IS_UP>(X, W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, pairs, Y, has_su, has_sv, base, cnt, r0, a, sm_x, sm_out, sg, lane); break;
    }
}

kernel void ergo_tfq5_up_slot(
    const device bfloat* X             [[buffer(0)]],
    const device uint* W               [[buffer(1)]],
    const device half* scales          [[buffer(2)]],
    const device half* su_sv           [[buffer(3)]],
    constant half* lut_fp16            [[buffer(4)]],
    const device Tfq5ExpertDesc* descs [[buffer(5)]],
    const device uint* slots           [[buffer(6)]],
    const device uint* nslots          [[buffer(7)]],
    const device uint* pairs           [[buffer(8)]],
    device bfloat* Y                   [[buffer(9)]],
    constant ErgoTfq5Args& a           [[buffer(10)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    threadgroup half  sm_x[8u * 128u];
    threadgroup float sm_out[4u * 128u];
    ergo_tfq5_slot_dispatch<true>(X, W, scales, su_sv, lut_fp16, descs, slots, nslots, pairs, Y, a, gid, sg, lane, sm_x, sm_out);
}

kernel void ergo_tfq5_down_slot(
    const device bfloat* X             [[buffer(0)]],
    const device uint* W               [[buffer(1)]],
    const device half* scales          [[buffer(2)]],
    const device half* su_sv           [[buffer(3)]],
    constant half* lut_fp16            [[buffer(4)]],
    const device Tfq5ExpertDesc* descs [[buffer(5)]],
    const device uint* slots           [[buffer(6)]],
    const device uint* nslots          [[buffer(7)]],
    const device uint* pairs           [[buffer(8)]],
    device bfloat* Y                   [[buffer(9)]],
    constant ErgoTfq5Args& a           [[buffer(10)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    threadgroup half  sm_x[8u * 128u];
    threadgroup float sm_out[4u * 128u];
    ergo_tfq5_slot_dispatch<false>(X, W, scales, su_sv, lut_fp16, descs, slots, nslots, pairs, Y, a, gid, sg, lane, sm_x, sm_out);
}

// Specialized rate_x2=6 (3.0 bpw Ergo-TFQ-Balanced):
//   - Zero-switch-bloat dedicated kernel + hardware constant-cache LUT + 8-block parallel FWHT prefetch
template <typename LutPtr>
inline void tfq5_decode_r6_fast(
    const device uint* tw_ptr, LutPtr lut_fp16,
    ushort lane, ushort widx, ushort widx_m1, uint off,
    thread half (&wv)[8]
) {
    const uint t0 = (lane == 0u) ? 0x00005A5Au : tw_ptr[widx_m1];
    const uint t1 = tw_ptr[widx];
    // Pure 32-bit bit-window extraction with zero t2 load!
    // off is always in {3, 11, 19, 27}; all 37 bits [63..27] reside strictly inside (t0, t1) since 64 - 27 == 37.
    const uint b_top = (t0 << off) | (t1 >> (32u - off));
    const uint b_mid = (b_top << 5) | ((t1 << off) >> 27);
    wv[0] = lut_fp16[(extract_bits(b_top, 16u, 16u) * 0x61C88647u) >> 21];
    wv[1] = lut_fp16[(extract_bits(b_top, 13u, 16u) * 0x61C88647u) >> 21];
    wv[2] = lut_fp16[(extract_bits(b_top, 10u, 16u) * 0x61C88647u) >> 21];
    wv[3] = lut_fp16[(extract_bits(b_top,  7u, 16u) * 0x61C88647u) >> 21];
    wv[4] = lut_fp16[(extract_bits(b_top,  4u, 16u) * 0x61C88647u) >> 21];
    wv[5] = lut_fp16[(extract_bits(b_top,  1u, 16u) * 0x61C88647u) >> 21];
    wv[6] = lut_fp16[(extract_bits(b_mid,  3u, 16u) * 0x61C88647u) >> 21];
    wv[7] = lut_fp16[(extract_bits(b_mid,  0u, 16u) * 0x61C88647u) >> 21];
}

template <bool IS_UP>
inline void ergo_tfq5_slot_dispatch_r6(
    const device bfloat* X,
    const device uint* W,
    const device half* scales,
    const device half* su_sv,
    constant half* lut_fp16,
    const device Tfq5ExpertDesc* descs,
    const device uint* slots,
    const device uint* nslots,
    const device uint* pairs,
    device bfloat* Y,
    constant ErgoTfq5Args& a,
    uint2 gid,
    ushort sg,
    ushort lane,
    threadgroup half* sm_x,
    threadgroup float* sm_out
) {
    const uint slot = gid.y;
    if (slot >= nslots[0]) return;
    const uint rb = gid.x;
    const uint r0 = rb * 128u;
    if (r0 >= a.N) return;

    const uint e = slots[3u * slot] - a.first;
    const uint base = slots[3u * slot + 1u];
    const uint cnt = slots[3u * slot + 2u];
    const Tfq5ExpertDesc desc = descs[e];
    const uint n_bc = a.K >> 7;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * 24ul);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    const bool has_su = ((desc.flags & TFQ5_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ5_NO_VEC);
    const bool has_sv = ((desc.flags & TFQ5_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ5_NO_VEC);
    const device half* su_ptr = has_su ? (su_sv + desc.su_off) : su_sv;
    const device half* sv_ptr = has_sv ? (su_sv + desc.sv_off) : su_sv;

    const uint b0_l = 19u + 24u * uint(lane);
    const ushort widx = ushort(b0_l >> 5);
    const ushort widx_m1 = (widx > 0u) ? (widx - 1u) : 0u;
    const uint off = b0_l & 31u;
    const uint g = uint(lane) >> 2;
    const uint t = (uint(lane) & 3u) << 1;

    for (uint b0 = 0u; b0 < cnt; b0 += 4u) {
        const uint bn = min(4u, cnt - b0);
        uint rows_idx[4];
        for (uint m = 0u; m < bn; ++m) {
            rows_idx[m] = IS_UP ? (pairs[base + b0 + m] / a.topk) : (base + b0 + m);
        }

        if (bn == 1u) {
            float acc_lo = 0.0f, acc_hi = 0.0f;
            const device bfloat* x_row = X + ulong(rows_idx[0]) * a.K;
            for (uint bc0 = 0u; bc0 < n_bc; bc0 += 8u) {
                const uint my_bc = bc0 + uint(sg);
                if (my_bc < n_bc) {
                    const uint c0 = my_bc * 128u;
                    float4 vx = tfq5_load4_bf16(x_row, c0, lane);
                    if (has_su) {
                        vx.x *= float(su_ptr[c0 + lane +  0u]);
                        vx.y *= float(su_ptr[c0 + lane + 32u]);
                        vx.z *= float(su_ptr[c0 + lane + 64u]);
                        vx.w *= float(su_ptr[c0 + lane + 96u]);
                    }
                    tfq5_fwht128_simd4(vx, lane);
                    threadgroup half* sx = sm_x + uint(sg) * 128u;
                    sx[lane +  0u] = half(clamp(vx.x, -65504.0f, 65504.0f));
                    sx[lane + 32u] = half(clamp(vx.y, -65504.0f, 65504.0f));
                    sx[lane + 64u] = half(clamp(vx.z, -65504.0f, 65504.0f));
                    sx[lane + 96u] = half(clamp(vx.w, -65504.0f, 65504.0f));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint db_end = min(8u, n_bc - bc0);
                for (uint db = 0u; db < db_end; ++db) {
                    const uint bc = bc0 + db;
                    const threadgroup half* sx = sm_x + db * 128u;
                    const ulong blk_w = ulong(bc) * (64ul * 24ul);
                    float blk_lo = 0.0f, blk_hi = 0.0f;
                    TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                        const device uint* tw_ptr = W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * 24ul;
                        half wv[8];
                        tfq5_decode_r6_fast(tw_ptr, lut_fp16, lane, widx, widx_m1, off, wv);
                        const threadgroup half* xp = sx + tc8 * 16u + t;
                        const float x0 = float(xp[0]), x1 = float(xp[1]), x2 = float(xp[8]), x3 = float(xp[9]);
                        blk_lo = fma(float(wv[0]), x0, fma(float(wv[1]), x1, fma(float(wv[2]), x2, fma(float(wv[3]), x3, blk_lo))));
                        blk_hi = fma(float(wv[4]), x0, fma(float(wv[5]), x1, fma(float(wv[6]), x2, fma(float(wv[7]), x3, blk_hi))));
                    }
                    const float fsc = float(sc_row[bc]);
                    acc_lo = fma(blk_lo, fsc, acc_lo);
                    acc_hi = fma(blk_hi, fsc, acc_hi);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            acc_lo += simd_shuffle_xor(acc_lo, 1); acc_lo += simd_shuffle_xor(acc_lo, 2);
            acc_hi += simd_shuffle_xor(acc_hi, 1); acc_hi += simd_shuffle_xor(acc_hi, 2);
            if ((lane & 3u) == 0u) {
                sm_out[uint(sg) * 16u + g]      = acc_lo;
                sm_out[uint(sg) * 16u + g + 8u] = acc_hi;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float4 v = float4(sm_out[lane], sm_out[lane + 32u], sm_out[lane + 64u], sm_out[lane + 96u]);
                tfq5_fwht128_simd4(v, lane);
                if (has_sv) {
                    v.x *= float(sv_ptr[r0 + lane +  0u]);
                    v.y *= float(sv_ptr[r0 + lane + 32u]);
                    v.z *= float(sv_ptr[r0 + lane + 64u]);
                    v.w *= float(sv_ptr[r0 + lane + 96u]);
                }
                tfq5_store4_bf16(Y + ulong(base + b0) * a.N, r0, lane, v, IS_UP);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            float acc_lo[4] = {0, 0, 0, 0};
            float acc_hi[4] = {0, 0, 0, 0};
            const uint db_sg = uint(sg) >> 2;
            const uint m_sg = uint(sg) & 3u;
            for (uint bc0 = 0u; bc0 < n_bc; bc0 += 2u) {
                if (m_sg < bn && (bc0 + db_sg) < n_bc) {
                    const uint c0 = (bc0 + db_sg) * 128u;
                    float4 vx = tfq5_load4_bf16(X + ulong(rows_idx[m_sg]) * a.K, c0, lane);
                    if (has_su) {
                        vx.x *= float(su_ptr[c0 + lane +  0u]);
                        vx.y *= float(su_ptr[c0 + lane + 32u]);
                        vx.z *= float(su_ptr[c0 + lane + 64u]);
                        vx.w *= float(su_ptr[c0 + lane + 96u]);
                    }
                    tfq5_fwht128_simd4(vx, lane);
                    threadgroup half* sx = sm_x + (db_sg * 4u + m_sg) * 128u;
                    sx[lane +  0u] = half(clamp(vx.x, -65504.0f, 65504.0f));
                    sx[lane + 32u] = half(clamp(vx.y, -65504.0f, 65504.0f));
                    sx[lane + 64u] = half(clamp(vx.z, -65504.0f, 65504.0f));
                    sx[lane + 96u] = half(clamp(vx.w, -65504.0f, 65504.0f));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint db_end = min(2u, n_bc - bc0);
                for (uint db = 0u; db < db_end; ++db) {
                    const uint bc = bc0 + db;
                    const ulong blk_w = ulong(bc) * (64ul * 24ul);
                    float blk_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float blk_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                        const device uint* tw_ptr = W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * 24ul;
                        half wv[8];
                        tfq5_decode_r6_fast(tw_ptr, lut_fp16, lane, widx, widx_m1, off, wv);
                        const float w0 = float(wv[0]), w1 = float(wv[1]), w2 = float(wv[2]), w3 = float(wv[3]);
                        const float w4 = float(wv[4]), w5 = float(wv[5]), w6 = float(wv[6]), w7 = float(wv[7]);
                        for (uint m = 0u; m < bn; ++m) {
                            const threadgroup half* xp = sm_x + (db * 4u + m) * 128u + tc8 * 16u + t;
                            const float x0 = float(xp[0]), x1 = float(xp[1]), x2 = float(xp[8]), x3 = float(xp[9]);
                            blk_lo[m] = fma(w0, x0, fma(w1, x1, fma(w2, x2, fma(w3, x3, blk_lo[m]))));
                            blk_hi[m] = fma(w4, x0, fma(w5, x1, fma(w6, x2, fma(w7, x3, blk_hi[m]))));
                        }
                    }
                    const float fsc = float(sc_row[bc]);
                    for (uint m = 0u; m < bn; ++m) {
                        acc_lo[m] = fma(blk_lo[m], fsc, acc_lo[m]);
                        acc_hi[m] = fma(blk_hi[m], fsc, acc_hi[m]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint m = 0u; m < bn; ++m) {
                float lo = acc_lo[m], hi = acc_hi[m];
                lo += simd_shuffle_xor(lo, 1); lo += simd_shuffle_xor(lo, 2);
                hi += simd_shuffle_xor(hi, 1); hi += simd_shuffle_xor(hi, 2);
                if ((lane & 3u) == 0u) {
                    sm_out[m * 128u + uint(sg) * 16u + g]      = lo;
                    sm_out[m * 128u + uint(sg) * 16u + g + 8u] = hi;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (uint(sg) < bn) {
                const threadgroup float* so = sm_out + uint(sg) * 128u;
                float4 v = float4(so[lane], so[lane + 32u], so[lane + 64u], so[lane + 96u]);
                tfq5_fwht128_simd4(v, lane);
                if (has_sv) {
                    v.x *= float(sv_ptr[r0 + lane +  0u]);
                    v.y *= float(sv_ptr[r0 + lane + 32u]);
                    v.z *= float(sv_ptr[r0 + lane + 64u]);
                    v.w *= float(sv_ptr[r0 + lane + 96u]);
                }
                tfq5_store4_bf16(Y + ulong(base + b0 + uint(sg)) * a.N, r0, lane, v, IS_UP);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void ergo_tfq5_up_slot_r6(
    const device bfloat* X             [[buffer(0)]],
    const device uint* W               [[buffer(1)]],
    const device half* scales          [[buffer(2)]],
    const device half* su_sv           [[buffer(3)]],
    constant half* lut_fp16            [[buffer(4)]],
    const device Tfq5ExpertDesc* descs [[buffer(5)]],
    const device uint* slots           [[buffer(6)]],
    const device uint* nslots          [[buffer(7)]],
    const device uint* pairs           [[buffer(8)]],
    device bfloat* Y                   [[buffer(9)]],
    constant ErgoTfq5Args& a           [[buffer(10)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    threadgroup half  sm_x[8u * 128u];
    threadgroup float sm_out[4u * 128u];
    ergo_tfq5_slot_dispatch_r6<true>(X, W, scales, su_sv, lut_fp16, descs, slots, nslots, pairs, Y, a, gid, sg, lane, sm_x, sm_out);
}

kernel void ergo_tfq5_down_slot_r6(
    const device bfloat* X             [[buffer(0)]],
    const device uint* W               [[buffer(1)]],
    const device half* scales          [[buffer(2)]],
    const device half* su_sv           [[buffer(3)]],
    constant half* lut_fp16            [[buffer(4)]],
    const device Tfq5ExpertDesc* descs [[buffer(5)]],
    const device uint* slots           [[buffer(6)]],
    const device uint* nslots          [[buffer(7)]],
    const device uint* pairs           [[buffer(8)]],
    device bfloat* Y                   [[buffer(9)]],
    constant ErgoTfq5Args& a           [[buffer(10)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    threadgroup half  sm_x[8u * 128u];
    threadgroup float sm_out[4u * 128u];
    ergo_tfq5_slot_dispatch_r6<false>(X, W, scales, su_sv, lut_fp16, descs, slots, nslots, pairs, Y, a, gid, sg, lane, sm_x, sm_out);
}

// ============================================================================
// 2. Hardware simdgroup_half8x8 Prefill MoE GEMM (BM=64, BN=128 per TG)
//    Maps global tile index gid.y -> (slot, row_off, nb<=64) in parallel across all experts!
//    Grid: (N / 128, (total_pairs + 63)/64 + max_slots, 1) of 256 threads.
// ============================================================================
inline bool tfq5_slot_tile(
    const device uint* slots, const device uint* nslots, uint tile_y,
    thread uint& out_slot, thread uint& out_off, thread uint& out_nb
) {
    const uint ns = nslots[0];
    uint acc = 0u;
    for (uint s = 0u; s < ns; ++s) {
        const uint cnt = slots[3u * s + 2u];
        const uint nt = (cnt + 63u) >> 6;
        if (tile_y < acc + nt) {
            out_slot = s;
            out_off = (tile_y - acc) << 6;
            out_nb = min(64u, cnt - out_off);
            return true;
        }
        acc += nt;
    }
    return false;
}

template <uint RATE_X2, bool IS_UP>
inline void ergo_tfq5_gemm_body(
    const device bfloat* X,
    const device uint* W_rb,
    const device half* sc_row,
    const device half* su_ptr,
    const device half* sv_ptr,
    constant half* lut_fp16,
    const device uint* pairs,
    device bfloat* Y,
    bool has_su,
    bool has_sv,
    uint base,
    uint m0,
    uint nb,
    uint r0,
    constant ErgoTfq5Args& a,
    threadgroup Tfq5PrefillSmBuf& sm_buf,
    threadgroup Tfq5PrefillSmB* sm_b,
    ushort sg,
    ushort lane
) {
    constexpr uint TW = 4u * RATE_X2;
    const uint n_bc = a.K >> 7;

    float4 acc[8];
    TFQ5_UNROLL for (int m = 0; m < 8; ++m) acc[m] = float4(0.0f);

    uint out_r0 = uint(lane) >> 2;
    uint out_r1 = out_r0 + 8u;
    uint k0 = (uint(lane) & 3u) << 1;
    uint r_l = uint(lane) >> 2;
    uint c4  = (uint(lane) & 3u) << 2;

    for (uint bc = 0u; bc < n_bc; ++bc) {
        uint c0 = bc * 128u;
        for (uint rl = uint(sg); rl < 64u; rl += 8u) {
            threadgroup half* dst_a = sm_buf.a + rl * 128u;
            if (rl < nb) {
                uint pos = base + m0 + rl;
                uint xr = IS_UP ? (pairs[pos] / a.topk) : pos;
                float4 vx = tfq5_load4_bf16(X + ulong(xr) * a.K, c0, lane);
                if (has_su) {
                    vx.x *= float(su_ptr[c0 + lane +  0u]);
                    vx.y *= float(su_ptr[c0 + lane + 32u]);
                    vx.z *= float(su_ptr[c0 + lane + 64u]);
                    vx.w *= float(su_ptr[c0 + lane + 96u]);
                }
                tfq5_fwht128_simd4(vx, lane);
                dst_a[lane +  0u] = half(clamp(vx.x, -65504.0f, 65504.0f));
                dst_a[lane + 32u] = half(clamp(vx.y, -65504.0f, 65504.0f));
                dst_a[lane + 64u] = half(clamp(vx.z, -65504.0f, 65504.0f));
                dst_a[lane + 96u] = half(clamp(vx.w, -65504.0f, 65504.0f));
            } else {
                dst_a[lane +  0u] = half(0.0h);
                dst_a[lane + 32u] = half(0.0h);
                dst_a[lane + 64u] = half(0.0h);
                dst_a[lane + 96u] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 blk_acc[8][2];
        TFQ5_UNROLL for (int m = 0; m < 8; ++m) {
            blk_acc[m][0] = simdgroup_float8x8(0.0f);
            blk_acc[m][1] = simdgroup_float8x8(0.0f);
        }

        ulong blk_w = ulong(bc) * (64ul * TW);
        threadgroup half* sb = sm_b[sg].h;

        TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            const device uint* tw_ptr = W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * TW;
            half wv[8];
            tfq5_decode_lane8<RATE_X2>(tw_ptr, lut_fp16, lane, wv);

            sb[(k0 + 0u) * 16u + out_r0] = wv[0];
            sb[(k0 + 1u) * 16u + out_r0] = wv[1];
            sb[(k0 + 8u) * 16u + out_r0] = wv[2];
            sb[(k0 + 9u) * 16u + out_r0] = wv[3];
            sb[(k0 + 0u) * 16u + out_r1] = wv[4];
            sb[(k0 + 1u) * 16u + out_r1] = wv[5];
            sb[(k0 + 8u) * 16u + out_r1] = wv[6];
            sb[(k0 + 9u) * 16u + out_r1] = wv[7];
            simdgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_half8x8 B00, B01, B10, B11;
            simdgroup_load(B00, sb,                 16u);
            simdgroup_load(B01, sb + 8u,            16u);
            simdgroup_load(B10, sb + 8u * 16u,      16u);
            simdgroup_load(B11, sb + 8u * 16u + 8u, 16u);

            uint kc = tc8 * 16u;
            TFQ5_UNROLL for (uint m = 0u; m < 8u; ++m) {
                if (m * 8u < nb) {
                    simdgroup_half8x8 A0, A1;
                    simdgroup_load(A0, sm_buf.a + (m * 8u) * 128u + kc,      128u);
                    simdgroup_load(A1, sm_buf.a + (m * 8u) * 128u + kc + 8u, 128u);
                    simdgroup_multiply_accumulate(blk_acc[m][0], A0, B00, blk_acc[m][0]);
                    simdgroup_multiply_accumulate(blk_acc[m][1], A0, B01, blk_acc[m][1]);
                    simdgroup_multiply_accumulate(blk_acc[m][0], A1, B10, blk_acc[m][0]);
                    simdgroup_multiply_accumulate(blk_acc[m][1], A1, B11, blk_acc[m][1]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        float fsc = float(sc_row[bc]);
        threadgroup float* sf = sm_b[sg].f;
        TFQ5_UNROLL for (uint m = 0u; m < 8u; ++m) {
            if (m * 8u < nb) {
                simdgroup_store(blk_acc[m][0], sf,      16u);
                simdgroup_store(blk_acc[m][1], sf + 8u, 16u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                float4 add = *reinterpret_cast<const threadgroup float4*>(sf + r_l * 16u + c4);
                acc[m] = fma(add, fsc, acc[m]);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint pass = 0u; pass < 2u; ++pass) {
        uint m_base = pass * 32u;
        if (m_base >= nb) break;
        uint pass_rows = min(32u, nb - m_base);
        TFQ5_UNROLL for (uint k = 0u; k < 4u; ++k) {
            uint row_in_pass = k * 8u + r_l;
            if (row_in_pass < pass_rows) {
                *reinterpret_cast<threadgroup float4*>(sm_buf.out + row_in_pass * 128u + uint(sg) * 16u + c4) = acc[pass * 4u + k];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r_p = uint(sg); r_p < pass_rows; r_p += 8u) {
            const threadgroup float* ys = sm_buf.out + r_p * 128u;
            float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            tfq5_fwht128_simd4(v, lane);
            if (has_sv) {
                v.x *= float(sv_ptr[r0 + lane +  0u]);
                v.y *= float(sv_ptr[r0 + lane + 32u]);
                v.z *= float(sv_ptr[r0 + lane + 64u]);
                v.w *= float(sv_ptr[r0 + lane + 96u]);
            }
            tfq5_store4_bf16(Y + ulong(base + m0 + m_base + r_p) * a.N, r0, lane, v, IS_UP);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <bool IS_UP>
inline void ergo_tfq5_gemm_dispatch(
    const device bfloat* X,
    const device uint* W,
    const device half* scales,
    const device half* su_sv,
    constant half* lut_fp16,
    const device Tfq5ExpertDesc* descs,
    const device uint* slots,
    const device uint* nslots,
    const device uint* pairs,
    device bfloat* Y,
    constant ErgoTfq5Args& a,
    uint2 gid,
    ushort sg,
    ushort lane,
    threadgroup Tfq5PrefillSmBuf& sm_buf,
    threadgroup Tfq5PrefillSmB* sm_b
) {
    uint slot = 0u, m0 = 0u, nb = 0u;
    if (!tfq5_slot_tile(slots, nslots, gid.y, slot, m0, nb)) return;
    const uint rb = gid.x;
    const uint r0 = rb * 128u;
    if (r0 >= a.N) return;

    const uint e = slots[3u * slot] - a.first;
    const uint base = slots[3u * slot + 1u];
    const Tfq5ExpertDesc desc = descs[e];
    const uint n_bc = a.K >> 7;
    const uint r2 = desc.rate_x2;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * 4ul * r2);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    const bool has_su = ((desc.flags & TFQ5_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ5_NO_VEC);
    const bool has_sv = ((desc.flags & TFQ5_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ5_NO_VEC);
    const device half* su_ptr = has_su ? (su_sv + desc.su_off) : su_sv;
    const device half* sv_ptr = has_sv ? (su_sv + desc.sv_off) : su_sv;

    switch (r2) {
        case 3u:  ergo_tfq5_gemm_body<3u,  IS_UP>(X, W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, pairs, Y, has_su, has_sv, base, m0, nb, r0, a, sm_buf, sm_b, sg, lane); break;
        case 4u:  ergo_tfq5_gemm_body<4u,  IS_UP>(X, W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, pairs, Y, has_su, has_sv, base, m0, nb, r0, a, sm_buf, sm_b, sg, lane); break;
        case 5u:  ergo_tfq5_gemm_body<5u,  IS_UP>(X, W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, pairs, Y, has_su, has_sv, base, m0, nb, r0, a, sm_buf, sm_b, sg, lane); break;
        case 6u:  ergo_tfq5_gemm_body<6u,  IS_UP>(X, W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, pairs, Y, has_su, has_sv, base, m0, nb, r0, a, sm_buf, sm_b, sg, lane); break;
        case 7u:  ergo_tfq5_gemm_body<7u,  IS_UP>(X, W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, pairs, Y, has_su, has_sv, base, m0, nb, r0, a, sm_buf, sm_b, sg, lane); break;
        case 8u:  ergo_tfq5_gemm_body<8u,  IS_UP>(X, W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, pairs, Y, has_su, has_sv, base, m0, nb, r0, a, sm_buf, sm_b, sg, lane); break;
        case 9u:  ergo_tfq5_gemm_body<9u,  IS_UP>(X, W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, pairs, Y, has_su, has_sv, base, m0, nb, r0, a, sm_buf, sm_b, sg, lane); break;
        default:  ergo_tfq5_gemm_body<10u, IS_UP>(X, W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, pairs, Y, has_su, has_sv, base, m0, nb, r0, a, sm_buf, sm_b, sg, lane); break;
    }
}

kernel void ergo_tfq5_up_gemm(
    const device bfloat* X             [[buffer(0)]],
    const device uint* W               [[buffer(1)]],
    const device half* scales          [[buffer(2)]],
    const device half* su_sv           [[buffer(3)]],
    constant half* lut_fp16            [[buffer(4)]],
    const device Tfq5ExpertDesc* descs [[buffer(5)]],
    const device uint* slots           [[buffer(6)]],
    const device uint* nslots          [[buffer(7)]],
    const device uint* pairs           [[buffer(8)]],
    device bfloat* Y                   [[buffer(9)]],
    constant ErgoTfq5Args& a           [[buffer(10)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    threadgroup Tfq5PrefillSmBuf sm_buf;
    threadgroup Tfq5PrefillSmB   sm_b[8];
    ergo_tfq5_gemm_dispatch<true>(X, W, scales, su_sv, lut_fp16, descs, slots, nslots, pairs, Y, a, gid, sg, lane, sm_buf, sm_b);
}

kernel void ergo_tfq5_down_gemm(
    const device bfloat* X             [[buffer(0)]],
    const device uint* W               [[buffer(1)]],
    const device half* scales          [[buffer(2)]],
    const device half* su_sv           [[buffer(3)]],
    constant half* lut_fp16            [[buffer(4)]],
    const device Tfq5ExpertDesc* descs [[buffer(5)]],
    const device uint* slots           [[buffer(6)]],
    const device uint* nslots          [[buffer(7)]],
    const device uint* pairs           [[buffer(8)]],
    device bfloat* Y                   [[buffer(9)]],
    constant ErgoTfq5Args& a           [[buffer(10)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    threadgroup Tfq5PrefillSmBuf sm_buf;
    threadgroup Tfq5PrefillSmB   sm_b[8];
    ergo_tfq5_gemm_dispatch<false>(X, W, scales, su_sv, lut_fp16, descs, slots, nslots, pairs, Y, a, gid, sg, lane, sm_buf, sm_b);
}

// M5 Ultra NAX hardware tensor-core prefill GEMM for rate_x2=6 (BM=64, BN=128, 8 sgs = 2x4 grid of 32x32).
// Uses sm_lut[2048] + coalesced simd_shuffle decode + mma_16x32<false, false> + in-register block scaling (ZERO TG stores in bc loop!).
inline void tfq5_frag_get_tg_h(thread frag<half>& f, const threadgroup half* p, int ld, int r, int c, short2 home) {
#ifndef TF_SIMD_FRAGS
    const threadgroup half* q = p + (r + home.y) * ld + (c + home.x);
    f = frag<half>(*(const threadgroup half4*)q, *(const threadgroup half4*)(q + 8 * ld));
#else
    frag_get(f, p, ld, r, c, home);
#endif
}

template <bool IS_UP>
inline void ergo_tfq5_gemm_dispatch_r6(
    const device bfloat* X,
    const device uint* W,
    const device half* scales,
    const device half* su_sv,
    constant half* lut_fp16,
    const device Tfq5ExpertDesc* descs,
    const device uint* slots,
    const device uint* nslots,
    const device uint* pairs,
    device bfloat* Y,
    constant ErgoTfq5Args& a,
    uint2 gid,
    ushort sg,
    ushort lane,
    threadgroup Tfq5PrefillSmBuf& sm_buf,
    threadgroup half* sm_w
) {
    uint slot = 0u, m0 = 0u, nb = 0u;
    if (!tfq5_slot_tile(slots, nslots, gid.y, slot, m0, nb)) return;
    const uint rb = gid.x;
    const uint r0 = rb * 128u;
    if (r0 >= a.N) return;

    const uint e = slots[3u * slot] - a.first;
    const uint base = slots[3u * slot + 1u];
    const Tfq5ExpertDesc desc = descs[e];
    const uint n_bc = a.K >> 7;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * 24ul);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    const bool has_su = ((desc.flags & TFQ5_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ5_NO_VEC);
    const bool has_sv = ((desc.flags & TFQ5_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ5_NO_VEC);
    const device half* su_ptr = has_su ? (su_sv + desc.su_off) : su_sv;
    const device half* sv_ptr = has_sv ? (su_sv + desc.sv_off) : su_sv;

    const uint b0_l = 19u + 24u * uint(lane);
    const ushort widx = ushort(b0_l >> 5);
    const ushort widx_m1 = (widx > 0u) ? (widx - 1u) : 0u;
    const uint off = b0_l & 31u;

    const uint out_r0 = uint(sg) * 16u + (uint(lane) >> 2);
    const uint out_r1 = out_r0 + 8u;
    const uint k0_w = (uint(lane) & 3u) << 1;

    const uint sr = uint(sg) >> 2;
    const uint sn = uint(sg) & 3u;
    const short2 home = frag_home(lane);
    constexpr int LD_W = 136;

    frag<float> acc[2][2];
    TFQ5_UNROLL for (short m = 0; m < 2; ++m) {
        acc[m][0] = frag<float>(0.0f);
        acc[m][1] = frag<float>(0.0f);
    }

    for (uint bc = 0u; bc < n_bc; ++bc) {
        const uint c0 = bc * 128u;
        for (uint rl = uint(sg); rl < 64u; rl += 8u) {
            threadgroup half* dst_a = sm_buf.a + rl * 128u;
            if (rl < nb) {
                const uint pos = base + m0 + rl;
                const uint xr = IS_UP ? (pairs[pos] / a.topk) : pos;
                float4 vx = tfq5_load4_bf16(X + ulong(xr) * a.K, c0, lane);
                if (has_su) {
                    vx.x *= float(su_ptr[c0 + lane +  0u]);
                    vx.y *= float(su_ptr[c0 + lane + 32u]);
                    vx.z *= float(su_ptr[c0 + lane + 64u]);
                    vx.w *= float(su_ptr[c0 + lane + 96u]);
                }
                tfq5_fwht128_simd4(vx, lane);
                dst_a[lane +  0u] = half(clamp(vx.x, -65504.0f, 65504.0f));
                dst_a[lane + 32u] = half(clamp(vx.y, -65504.0f, 65504.0f));
                dst_a[lane + 64u] = half(clamp(vx.z, -65504.0f, 65504.0f));
                dst_a[lane + 96u] = half(clamp(vx.w, -65504.0f, 65504.0f));
            } else {
                dst_a[lane +  0u] = half(0.0h);
                dst_a[lane + 32u] = half(0.0h);
                dst_a[lane + 64u] = half(0.0h);
                dst_a[lane + 96u] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        frag<float> blk[2][2];
        TFQ5_UNROLL for (short m = 0; m < 2; ++m) {
            blk[m][0] = frag<float>(0.0f);
            blk[m][1] = frag<float>(0.0f);
        }

        // Decode 2 tc8 strips (32 K-cols x 128 N-cols) per barrier -> halves TG barriers & doubles NAX overlap!
        const ulong blk_w = ulong(bc) * (64ul * 24ul);
        TFQ5_UNROLL for (uint tc_p = 0u; tc_p < 4u; ++tc_p) {
            TFQ5_UNROLL for (uint s = 0u; s < 2u; ++s) {
                const uint tc8 = tc_p * 2u + s;
                const device uint* tw_ptr = W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * 24ul;
                half wv[8];
                tfq5_decode_r6_fast(tw_ptr, lut_fp16, lane, widx, widx_m1, off, wv);
                threadgroup half* sw = sm_w + s * (16u * LD_W);
                sw[(k0_w + 0u) * LD_W + out_r0] = wv[0];
                sw[(k0_w + 1u) * LD_W + out_r0] = wv[1];
                sw[(k0_w + 8u) * LD_W + out_r0] = wv[2];
                sw[(k0_w + 9u) * LD_W + out_r0] = wv[3];
                sw[(k0_w + 0u) * LD_W + out_r1] = wv[4];
                sw[(k0_w + 1u) * LD_W + out_r1] = wv[5];
                sw[(k0_w + 8u) * LD_W + out_r1] = wv[6];
                sw[(k0_w + 9u) * LD_W + out_r1] = wv[7];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            TFQ5_UNROLL for (uint s = 0u; s < 2u; ++s) {
                const threadgroup half* sw = sm_w + s * (16u * LD_W);
                frag<half> b0, b1;
                tfq5_frag_get_tg_h(b0, sw, LD_W, 0, int(sn * 32u), home);
                tfq5_frag_get_tg_h(b1, sw, LD_W, 0, int(sn * 32u + 16u), home);
                const int kc = int((tc_p * 2u + s) * 16u);
                TFQ5_UNROLL for (short m = 0; m < 2; ++m) {
                    if (sr * 32u + uint(m) * 16u < nb) {
                        frag<half> af;
                        tfq5_frag_get_tg_h(af, sm_buf.a, 128, int(sr * 32u + uint(m) * 16u), kc, home);
                        mma_16x32<false, false>(blk[m][0], blk[m][1], af, b0, b1);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float fsc = float(sc_row[bc]);
        TFQ5_UNROLL for (short m = 0; m < 2; ++m) {
            acc[m][0] += blk[m][0] * fsc;
            acc[m][1] += blk[m][1] * fsc;
        }
    }

    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint m_base = pass * 32u;
        if (m_base >= nb) break;
        const uint pass_rows = min(32u, nb - m_base);
        if (sr == pass) {
            TFQ5_UNROLL for (short m = 0; m < 2; ++m) {
                TFQ5_UNROLL for (short j = 0; j < 2; ++j) {
                    TFQ5_UNROLL for (short e = 0; e < 8; ++e) {
                        const uint r_in = uint(m) * 16u + uint(home.y + ((e >> 2) * 8));
                        const uint c_in = sn * 32u + uint(j) * 16u + uint(home.x + TF_COL(e));
                        if (r_in < pass_rows) sm_buf.out[r_in * 128u + c_in] = acc[m][j][e];
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r_p = uint(sg); r_p < pass_rows; r_p += 8u) {
            const threadgroup float* ys = sm_buf.out + r_p * 128u;
            float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            tfq5_fwht128_simd4(v, lane);
            if (has_sv) {
                v.x *= float(sv_ptr[r0 + lane +  0u]);
                v.y *= float(sv_ptr[r0 + lane + 32u]);
                v.z *= float(sv_ptr[r0 + lane + 64u]);
                v.w *= float(sv_ptr[r0 + lane + 96u]);
            }
            tfq5_store4_bf16(Y + ulong(base + m0 + m_base + r_p) * a.N, r0, lane, v, IS_UP);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void ergo_tfq5_up_gemm_r6(
    const device bfloat* X             [[buffer(0)]],
    const device uint* W               [[buffer(1)]],
    const device half* scales          [[buffer(2)]],
    const device half* su_sv           [[buffer(3)]],
    constant half* lut_fp16            [[buffer(4)]],
    const device Tfq5ExpertDesc* descs [[buffer(5)]],
    const device uint* slots           [[buffer(6)]],
    const device uint* nslots          [[buffer(7)]],
    const device uint* pairs           [[buffer(8)]],
    device bfloat* Y                   [[buffer(9)]],
    constant ErgoTfq5Args& a           [[buffer(10)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    threadgroup Tfq5PrefillSmBuf sm_buf;
    threadgroup half             sm_w[32u * 136u];
    ergo_tfq5_gemm_dispatch_r6<true>(X, W, scales, su_sv, lut_fp16, descs, slots, nslots, pairs, Y, a, gid, sg, lane, sm_buf, sm_w);
}

kernel void ergo_tfq5_down_gemm_r6(
    const device bfloat* X             [[buffer(0)]],
    const device uint* W               [[buffer(1)]],
    const device half* scales          [[buffer(2)]],
    const device half* su_sv           [[buffer(3)]],
    constant half* lut_fp16            [[buffer(4)]],
    const device Tfq5ExpertDesc* descs [[buffer(5)]],
    const device uint* slots           [[buffer(6)]],
    const device uint* nslots          [[buffer(7)]],
    const device uint* pairs           [[buffer(8)]],
    device bfloat* Y                   [[buffer(9)]],
    constant ErgoTfq5Args& a           [[buffer(10)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    threadgroup Tfq5PrefillSmBuf sm_buf;
    threadgroup half             sm_w[32u * 136u];
    ergo_tfq5_gemm_dispatch_r6<false>(X, W, scales, su_sv, lut_fp16, descs, slots, nslots, pairs, Y, a, gid, sg, lane, sm_buf, sm_w);
}

// ============================================================================
// 3. Zero-TG-Memory, Zero-Barrier, Split-K + FP32-LUT TFQ5 Decode/Verify (r6)
//    - Pre-computes X_rot = FWHT-128(su * X) ONCE per active pair (eliminates 32x/64x redundant FWHT)
//    - Main kernel uses 0 bytes TG mem, 0 barriers, constant float* LUT + device float2 X_rot (zero f16<->f32 casts!)
//    - Split-K saturates all 80 M5 Ultra cores even when only 3-5 experts are active (n=1 plain decode!)
// ============================================================================
struct ErgoTfq5SplitArgs {
    uint K;
    uint N;
    uint topk;
    uint first;
    uint ksplit;
    uint total_pairs;
    uint pad0;
    uint pad1;
};

template <bool IS_UP>
inline void ergo_tfq5_fwht_x_impl(
    const device bfloat* X,
    const device half* su_sv,
    const device Tfq5ExpertDesc* descs,
    const device uint* slots,
    const device uint* nslots,
    const device uint* pairs,
    const device uint* tids,
    device float* X_rot,
    constant ErgoTfq5SplitArgs& a,
    uint2 gid,
    ushort lane
) {
    const uint ns = nslots[0];
    if (ns == 0u) return;
    const uint active = slots[3u * (ns - 1u) + 1u] + slots[3u * (ns - 1u) + 2u];
    const uint pos = gid.y;
    if (pos >= active) return;
    const uint c0 = gid.x * 128u;
    if (c0 >= a.K) return;

    const uint e = tids[pairs[pos]] - a.first;
    const Tfq5ExpertDesc desc = descs[e];
    const uint xr = IS_UP ? (pairs[pos] / a.topk) : pos;
    float4 vx = tfq5_load4_bf16(X + ulong(xr) * a.K, c0, lane);
    if (((desc.flags & TFQ5_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ5_NO_VEC)) {
        const device half* su_ptr = su_sv + desc.su_off;
        vx.x *= float(su_ptr[c0 + lane +  0u]);
        vx.y *= float(su_ptr[c0 + lane + 32u]);
        vx.z *= float(su_ptr[c0 + lane + 64u]);
        vx.w *= float(su_ptr[c0 + lane + 96u]);
    }
    tfq5_fwht128_simd4(vx, lane);
    device float* dst = X_rot + ulong(pos) * a.K + c0;
    dst[lane +  0u] = vx.x;
    dst[lane + 32u] = vx.y;
    dst[lane + 64u] = vx.z;
    dst[lane + 96u] = vx.w;
}

kernel void ergo_tfq5_fwht_x_up(
    const device bfloat* X             [[buffer(0)]],
    const device half* su_sv           [[buffer(1)]],
    const device Tfq5ExpertDesc* descs [[buffer(2)]],
    const device uint* slots           [[buffer(3)]],
    const device uint* nslots          [[buffer(4)]],
    const device uint* pairs           [[buffer(5)]],
    const device uint* tids            [[buffer(6)]],
    device float* X_rot                [[buffer(7)]],
    constant ErgoTfq5SplitArgs& a      [[buffer(8)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    ergo_tfq5_fwht_x_impl<true>(X, su_sv, descs, slots, nslots, pairs, tids, X_rot, a, gid, lane);
}

kernel void ergo_tfq5_fwht_x_down(
    const device bfloat* X             [[buffer(0)]],
    const device half* su_sv           [[buffer(1)]],
    const device Tfq5ExpertDesc* descs [[buffer(2)]],
    const device uint* slots           [[buffer(3)]],
    const device uint* nslots          [[buffer(4)]],
    const device uint* pairs           [[buffer(5)]],
    const device uint* tids            [[buffer(6)]],
    device float* X_rot                [[buffer(7)]],
    constant ErgoTfq5SplitArgs& a      [[buffer(8)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    ergo_tfq5_fwht_x_impl<false>(X, su_sv, descs, slots, nslots, pairs, tids, X_rot, a, gid, lane);
}

inline void tfq5_decode_r6_f32(
    const device uint* tw_ptr, constant float* lut_f32,
    ushort lane, ushort widx, ushort widx_m1, uint off,
    thread float (&wv)[8]
) {
    const uint t0 = (lane == 0u) ? 0x00005A5Au : tw_ptr[widx_m1];
    const uint t1 = tw_ptr[widx];
    const uint t2 = (lane < 31u) ? tw_ptr[widx + 1u] : 0u;
    const ulong hi = (ulong(t0) << 32) | ulong(t1);
    const ulong bits = (hi << off) | ((ulong(t2) << off) >> 32);
    TFQ5_UNROLL for (uint pair = 0u; pair < 4u; ++pair) {
        const uint se = uint((bits >> (48u - pair * 6u)) & 0xFFFFul);
        const uint so = uint((bits >> (45u - pair * 6u)) & 0xFFFFul);
        wv[2u * pair + 0u] = lut_f32[(se * 0x61C88647u) >> 21];
        wv[2u * pair + 1u] = lut_f32[(so * 0x61C88647u) >> 21];
    }
}

// Grid: (N / 64, max_slots, ksplit) of 128 threads (4 independent simdgroups, 0 TG mem, 0 barriers!)
kernel void ergo_tfq5_splitk_r6(
    const device float* X_rot          [[buffer(0)]],
    const device uint* W               [[buffer(1)]],
    const device half* scales          [[buffer(2)]],
    constant float* lut_f32            [[buffer(3)]],
    const device Tfq5ExpertDesc* descs [[buffer(4)]],
    const device uint* slots           [[buffer(5)]],
    const device uint* nslots          [[buffer(6)]],
    device float* part                 [[buffer(7)]],
    constant ErgoTfq5SplitArgs& a      [[buffer(8)]],
    uint3 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    const uint slot = gid.y;
    if (slot >= nslots[0]) return;
    const uint global_tr = gid.x * 4u + uint(sg);
    const uint rb = global_tr >> 3;
    const uint tr = global_tr & 7u;
    if (rb * 128u >= a.N) return;

    const uint kp = gid.z;
    const uint n_bc = a.K >> 7;
    const uint bc_start = (kp * n_bc) / a.ksplit;
    const uint bc_end   = ((kp + 1u) * n_bc) / a.ksplit;

    const uint e = slots[3u * slot] - a.first;
    const uint base = slots[3u * slot + 1u];
    const uint cnt = slots[3u * slot + 2u];
    const Tfq5ExpertDesc desc = descs[e];
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * 24ul);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;

    const uint b0_l = 19u + 24u * uint(lane);
    const ushort widx = ushort(b0_l >> 5);
    const ushort widx_m1 = (widx > 0u) ? (widx - 1u) : 0u;
    const uint off = b0_l & 31u;
    const uint g = uint(lane) >> 2;
    const uint t = (uint(lane) & 3u) << 1;

    for (uint b0 = 0u; b0 < cnt; b0 += 4u) {
        const uint bn = min(4u, cnt - b0);
        if (bn == 1u) {
            float acc_lo = 0.0f, acc_hi = 0.0f;
            const device float* x_row = X_rot + ulong(base + b0) * a.K;
            for (uint bc = bc_start; bc < bc_end; ++bc) {
                const ulong blk_w = ulong(bc) * (64ul * 24ul);
                const device float* x_bc = x_row + bc * 128u + t;
                float blk_lo = 0.0f, blk_hi = 0.0f;
                TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                    const device uint* tw_ptr = W_rb + blk_w + ulong(8u * tc8 + tr) * 24ul;
                    float wv[8];
                    tfq5_decode_r6_f32(tw_ptr, lut_f32, lane, widx, widx_m1, off, wv);
                    const device float* xp = x_bc + tc8 * 16u;
                    const float2 x01 = *(const device float2*)(xp);
                    const float2 x23 = *(const device float2*)(xp + 8u);
                    blk_lo = fma(wv[0], x01.x, fma(wv[1], x01.y, fma(wv[2], x23.x, fma(wv[3], x23.y, blk_lo))));
                    blk_hi = fma(wv[4], x01.x, fma(wv[5], x01.y, fma(wv[6], x23.x, fma(wv[7], x23.y, blk_hi))));
                }
                const float fsc = float(sc_row[bc]);
                acc_lo = fma(blk_lo, fsc, acc_lo);
                acc_hi = fma(blk_hi, fsc, acc_hi);
            }
            acc_lo += simd_shuffle_xor(acc_lo, 1); acc_lo += simd_shuffle_xor(acc_lo, 2);
            acc_hi += simd_shuffle_xor(acc_hi, 1); acc_hi += simd_shuffle_xor(acc_hi, 2);
            if ((lane & 3u) == 0u) {
                device float* dst = part + (ulong(kp) * a.total_pairs + (base + b0)) * a.N + rb * 128u + tr * 16u;
                dst[g]      = acc_lo;
                dst[g + 8u] = acc_hi;
            }
        } else {
            float acc_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const device float* xr[4];
            for (uint m = 0u; m < bn; ++m) xr[m] = X_rot + ulong(base + b0 + m) * a.K;
            for (uint bc = bc_start; bc < bc_end; ++bc) {
                const ulong blk_w = ulong(bc) * (64ul * 24ul);
                float blk_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float blk_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                    const device uint* tw_ptr = W_rb + blk_w + ulong(8u * tc8 + tr) * 24ul;
                    float wv[8];
                    tfq5_decode_r6_f32(tw_ptr, lut_f32, lane, widx, widx_m1, off, wv);
                    const uint xoff = bc * 128u + tc8 * 16u + t;
                    for (uint m = 0u; m < bn; ++m) {
                        const device float* xp = xr[m] + xoff;
                        const float2 x01 = *(const device float2*)(xp);
                        const float2 x23 = *(const device float2*)(xp + 8u);
                        blk_lo[m] = fma(wv[0], x01.x, fma(wv[1], x01.y, fma(wv[2], x23.x, fma(wv[3], x23.y, blk_lo[m]))));
                        blk_hi[m] = fma(wv[4], x01.x, fma(wv[5], x01.y, fma(wv[6], x23.x, fma(wv[7], x23.y, blk_hi[m]))));
                    }
                }
                const float fsc = float(sc_row[bc]);
                for (uint m = 0u; m < bn; ++m) {
                    acc_lo[m] = fma(blk_lo[m], fsc, acc_lo[m]);
                    acc_hi[m] = fma(blk_hi[m], fsc, acc_hi[m]);
                }
            }
            for (uint m = 0u; m < bn; ++m) {
                float lo = acc_lo[m], hi = acc_hi[m];
                lo += simd_shuffle_xor(lo, 1); lo += simd_shuffle_xor(lo, 2);
                hi += simd_shuffle_xor(hi, 1); hi += simd_shuffle_xor(hi, 2);
                if ((lane & 3u) == 0u) {
                    device float* dst = part + (ulong(kp) * a.total_pairs + (base + b0 + m)) * a.N + rb * 128u + tr * 16u;
                    dst[g]      = lo;
                    dst[g + 8u] = hi;
                }
            }
        }
    }
}

template <bool IS_UP>
inline void ergo_tfq5_reduce_y_impl(
    const device float* part,
    const device half* su_sv,
    const device Tfq5ExpertDesc* descs,
    const device uint* slots,
    const device uint* nslots,
    const device uint* pairs,
    const device uint* tids,
    device bfloat* Y,
    constant ErgoTfq5SplitArgs& a,
    uint2 gid,
    ushort lane
) {
    const uint ns = nslots[0];
    if (ns == 0u) return;
    const uint active = slots[3u * (ns - 1u) + 1u] + slots[3u * (ns - 1u) + 2u];
    const uint pos = gid.y;
    if (pos >= active) return;
    const uint r0 = gid.x * 128u;
    if (r0 >= a.N) return;

    float4 v = float4(0.0f);
    const ulong plane = ulong(a.total_pairs) * a.N;
    const ulong base_off = ulong(pos) * a.N + r0;
    for (uint kp = 0u; kp < a.ksplit; ++kp) {
        const device float* p = part + ulong(kp) * plane + base_off;
        v += float4(p[lane], p[lane + 32u], p[lane + 64u], p[lane + 96u]);
    }
    tfq5_fwht128_simd4(v, lane);
    const uint e = tids[pairs[pos]] - a.first;
    const Tfq5ExpertDesc desc = descs[e];
    if (((desc.flags & TFQ5_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ5_NO_VEC)) {
        const device half* sv_ptr = su_sv + desc.sv_off;
        v.x *= float(sv_ptr[r0 + lane +  0u]);
        v.y *= float(sv_ptr[r0 + lane + 32u]);
        v.z *= float(sv_ptr[r0 + lane + 64u]);
        v.w *= float(sv_ptr[r0 + lane + 96u]);
    }
    tfq5_store4_bf16(Y + ulong(pos) * a.N, r0, lane, v, IS_UP);
}

kernel void ergo_tfq5_reduce_y_up(
    const device float* part           [[buffer(0)]],
    const device half* su_sv           [[buffer(1)]],
    const device Tfq5ExpertDesc* descs [[buffer(2)]],
    const device uint* slots           [[buffer(3)]],
    const device uint* nslots          [[buffer(4)]],
    const device uint* pairs           [[buffer(5)]],
    const device uint* tids            [[buffer(6)]],
    device bfloat* Y                   [[buffer(7)]],
    constant ErgoTfq5SplitArgs& a      [[buffer(8)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    ergo_tfq5_reduce_y_impl<true>(part, su_sv, descs, slots, nslots, pairs, tids, Y, a, gid, lane);
}

// Minimal-register bn==1 specialized kernel for n==1 (identical math to h32 bn==1!)
kernel void ergo_tfq5_splitk_r6_h32_b1(
    const device float* X_rot          [[buffer(0)]],
    const device uint* W               [[buffer(1)]],
    const device half* scales          [[buffer(2)]],
    constant half* lut_fp16            [[buffer(3)]],
    const device Tfq5ExpertDesc* descs [[buffer(4)]],
    const device uint* slots           [[buffer(5)]],
    const device uint* nslots          [[buffer(6)]],
    device float* part                 [[buffer(7)]],
    constant ErgoTfq5SplitArgs& a      [[buffer(8)]],
    uint3 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort nsg                         [[simdgroups_per_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    const uint slot = gid.y;
    if (slot >= nslots[0]) return;
    const uint global_tr = gid.x * uint(nsg) + uint(sg);
    const uint rb = global_tr >> 3;
    const uint tr = global_tr & 7u;
    if (rb * 128u >= a.N) return;

    const uint kp = gid.z;
    const uint n_bc = a.K >> 7;
    const uint bc_start = (kp * n_bc) / a.ksplit;
    const uint bc_end   = ((kp + 1u) * n_bc) / a.ksplit;

    const uint e = slots[3u * slot] - a.first;
    const uint base = slots[3u * slot + 1u];
    const Tfq5ExpertDesc desc = descs[e];
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * 24ul);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;

    const uint b0_l = 19u + 24u * uint(lane);
    const ushort widx = ushort(b0_l >> 5);
    const ushort widx_m1 = (widx > 0u) ? (widx - 1u) : 0u;
    const uint off = b0_l & 31u;
    const uint g = uint(lane) >> 2;
    const uint t = (uint(lane) & 3u) << 1;

    float acc_lo = 0.0f, acc_hi = 0.0f;
    const device float* x_row = X_rot + ulong(base) * a.K;
    for (uint bc = bc_start; bc < bc_end; ++bc) {
        const ulong blk_w = ulong(bc) * (64ul * 24ul);
        const device float* x_bc = x_row + bc * 128u + t;
        float blk_lo = 0.0f, blk_hi = 0.0f;
        TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            const device uint* tw_ptr = W_rb + blk_w + ulong(8u * tc8 + tr) * 24ul;
            half wv[8];
            tfq5_decode_r6_fast(tw_ptr, lut_fp16, lane, widx, widx_m1, off, wv);
            const device float* xp = x_bc + tc8 * 16u;
            const float2 x01 = *(const device float2*)(xp);
            const float2 x23 = *(const device float2*)(xp + 8u);
            blk_lo = fma(float(wv[0]), x01.x, fma(float(wv[1]), x01.y, fma(float(wv[2]), x23.x, fma(float(wv[3]), x23.y, blk_lo))));
            blk_hi = fma(float(wv[4]), x01.x, fma(float(wv[5]), x01.y, fma(float(wv[6]), x23.x, fma(float(wv[7]), x23.y, blk_hi))));
        }
        const float fsc = float(sc_row[bc]);
        acc_lo = fma(blk_lo, fsc, acc_lo);
        acc_hi = fma(blk_hi, fsc, acc_hi);
    }
    acc_lo += simd_shuffle_xor(acc_lo, 1); acc_lo += simd_shuffle_xor(acc_lo, 2);
    acc_hi += simd_shuffle_xor(acc_hi, 1); acc_hi += simd_shuffle_xor(acc_hi, 2);
    if ((lane & 3u) == 0u) {
        device float* dst = part + (ulong(kp) * a.total_pairs + base) * a.N + rb * 128u + tr * 16u;
        dst[g]      = acc_lo;
        dst[g + 8u] = acc_hi;
    }
}

// Grid: (N / (16*nsg), max_slots, ksplit) of 32*nsg threads (co-located tr=0..nsg-1 on 1 GPU core, 4 KiB fp16 constant LUT, 0 TG mem, 0 barriers!)
kernel void ergo_tfq5_splitk_r6_h32(
    const device float* X_rot          [[buffer(0)]],
    const device uint* W               [[buffer(1)]],
    const device half* scales          [[buffer(2)]],
    constant half* lut_fp16            [[buffer(3)]],
    const device Tfq5ExpertDesc* descs [[buffer(4)]],
    const device uint* slots           [[buffer(5)]],
    const device uint* nslots          [[buffer(6)]],
    device float* part                 [[buffer(7)]],
    constant ErgoTfq5SplitArgs& a      [[buffer(8)]],
    uint3 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort nsg                         [[simdgroups_per_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    const uint slot = gid.y;
    if (slot >= nslots[0]) return;
    const uint global_tr = gid.x * uint(nsg) + uint(sg);
    const uint rb = global_tr >> 3;
    const uint tr = global_tr & 7u;
    if (rb * 128u >= a.N) return;

    const uint kp = gid.z;
    const uint n_bc = a.K >> 7;
    const uint bc_start = (kp * n_bc) / a.ksplit;
    const uint bc_end   = ((kp + 1u) * n_bc) / a.ksplit;

    const uint e = slots[3u * slot] - a.first;
    const uint base = slots[3u * slot + 1u];
    const uint cnt = slots[3u * slot + 2u];
    const Tfq5ExpertDesc desc = descs[e];
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * 24ul);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;

    const uint b0_l = 19u + 24u * uint(lane);
    const ushort widx = ushort(b0_l >> 5);
    const ushort widx_m1 = (widx > 0u) ? (widx - 1u) : 0u;
    const uint off = b0_l & 31u;
    const uint g = uint(lane) >> 2;
    const uint t = (uint(lane) & 3u) << 1;

    for (uint b0 = 0u; b0 < cnt; b0 += 4u) {
        const uint bn = min(4u, cnt - b0);
        if (bn == 1u) {
            float acc_lo = 0.0f, acc_hi = 0.0f;
            const device float* x_row = X_rot + ulong(base + b0) * a.K;
            for (uint bc = bc_start; bc < bc_end; ++bc) {
                const ulong blk_w = ulong(bc) * (64ul * 24ul);
                const device float* x_bc = x_row + bc * 128u + t;
                float blk_lo = 0.0f, blk_hi = 0.0f;
                TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                    const device uint* tw_ptr = W_rb + blk_w + ulong(8u * tc8 + tr) * 24ul;
                    half wv[8];
                    tfq5_decode_r6_fast(tw_ptr, lut_fp16, lane, widx, widx_m1, off, wv);
                    const device float* xp = x_bc + tc8 * 16u;
                    const float2 x01 = *(const device float2*)(xp);
                    const float2 x23 = *(const device float2*)(xp + 8u);
                    blk_lo = fma(float(wv[0]), x01.x, fma(float(wv[1]), x01.y, fma(float(wv[2]), x23.x, fma(float(wv[3]), x23.y, blk_lo))));
                    blk_hi = fma(float(wv[4]), x01.x, fma(float(wv[5]), x01.y, fma(float(wv[6]), x23.x, fma(float(wv[7]), x23.y, blk_hi))));
                }
                const float fsc = float(sc_row[bc]);
                acc_lo = fma(blk_lo, fsc, acc_lo);
                acc_hi = fma(blk_hi, fsc, acc_hi);
            }
            acc_lo += simd_shuffle_xor(acc_lo, 1); acc_lo += simd_shuffle_xor(acc_lo, 2);
            acc_hi += simd_shuffle_xor(acc_hi, 1); acc_hi += simd_shuffle_xor(acc_hi, 2);
            if ((lane & 3u) == 0u) {
                device float* dst = part + (ulong(kp) * a.total_pairs + (base + b0)) * a.N + rb * 128u + tr * 16u;
                dst[g]      = acc_lo;
                dst[g + 8u] = acc_hi;
            }
        } else if (bn == 2u) {
            float a0_lo = 0.0f, a0_hi = 0.0f, a1_lo = 0.0f, a1_hi = 0.0f;
            const device float* xr0 = X_rot + ulong(base + b0) * a.K;
            const device float* xr1 = X_rot + ulong(base + b0 + 1u) * a.K;
            for (uint bc = bc_start; bc < bc_end; ++bc) {
                const ulong blk_w = ulong(bc) * (64ul * 24ul);
                float b0_lo = 0.0f, b0_hi = 0.0f, b1_lo = 0.0f, b1_hi = 0.0f;
                TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                    const device uint* tw_ptr = W_rb + blk_w + ulong(8u * tc8 + tr) * 24ul;
                    half wv[8];
                    tfq5_decode_r6_fast(tw_ptr, lut_fp16, lane, widx, widx_m1, off, wv);
                    const float w0 = float(wv[0]), w1 = float(wv[1]), w2 = float(wv[2]), w3 = float(wv[3]);
                    const float w4 = float(wv[4]), w5 = float(wv[5]), w6 = float(wv[6]), w7 = float(wv[7]);
                    const uint xoff = bc * 128u + tc8 * 16u + t;
                    const float2 p01 = *(const device float2*)(xr0 + xoff);
                    const float2 p23 = *(const device float2*)(xr0 + xoff + 8u);
                    b0_lo = fma(w0, p01.x, fma(w1, p01.y, fma(w2, p23.x, fma(w3, p23.y, b0_lo))));
                    b0_hi = fma(w4, p01.x, fma(w5, p01.y, fma(w6, p23.x, fma(w7, p23.y, b0_hi))));
                    const float2 q01 = *(const device float2*)(xr1 + xoff);
                    const float2 q23 = *(const device float2*)(xr1 + xoff + 8u);
                    b1_lo = fma(w0, q01.x, fma(w1, q01.y, fma(w2, q23.x, fma(w3, q23.y, b1_lo))));
                    b1_hi = fma(w4, q01.x, fma(w5, q01.y, fma(w6, q23.x, fma(w7, q23.y, b1_hi))));
                }
                const float fsc = float(sc_row[bc]);
                a0_lo = fma(b0_lo, fsc, a0_lo); a0_hi = fma(b0_hi, fsc, a0_hi);
                a1_lo = fma(b1_lo, fsc, a1_lo); a1_hi = fma(b1_hi, fsc, a1_hi);
            }
            a0_lo += simd_shuffle_xor(a0_lo, 1); a0_lo += simd_shuffle_xor(a0_lo, 2);
            a0_hi += simd_shuffle_xor(a0_hi, 1); a0_hi += simd_shuffle_xor(a0_hi, 2);
            a1_lo += simd_shuffle_xor(a1_lo, 1); a1_lo += simd_shuffle_xor(a1_lo, 2);
            a1_hi += simd_shuffle_xor(a1_hi, 1); a1_hi += simd_shuffle_xor(a1_hi, 2);
            if ((lane & 3u) == 0u) {
                device float* d0 = part + (ulong(kp) * a.total_pairs + (base + b0)) * a.N + rb * 128u + tr * 16u;
                d0[g] = a0_lo; d0[g + 8u] = a0_hi;
                device float* d1 = part + (ulong(kp) * a.total_pairs + (base + b0 + 1u)) * a.N + rb * 128u + tr * 16u;
                d1[g] = a1_lo; d1[g + 8u] = a1_hi;
            }
        } else if (bn == 3u) {
            float a0_lo = 0.0f, a0_hi = 0.0f, a1_lo = 0.0f, a1_hi = 0.0f, a2_lo = 0.0f, a2_hi = 0.0f;
            const device float* xr0 = X_rot + ulong(base + b0) * a.K;
            const device float* xr1 = X_rot + ulong(base + b0 + 1u) * a.K;
            const device float* xr2 = X_rot + ulong(base + b0 + 2u) * a.K;
            for (uint bc = bc_start; bc < bc_end; ++bc) {
                const ulong blk_w = ulong(bc) * (64ul * 24ul);
                float b0_lo = 0.0f, b0_hi = 0.0f, b1_lo = 0.0f, b1_hi = 0.0f, b2_lo = 0.0f, b2_hi = 0.0f;
                TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                    const device uint* tw_ptr = W_rb + blk_w + ulong(8u * tc8 + tr) * 24ul;
                    half wv[8];
                    tfq5_decode_r6_fast(tw_ptr, lut_fp16, lane, widx, widx_m1, off, wv);
                    const float w0 = float(wv[0]), w1 = float(wv[1]), w2 = float(wv[2]), w3 = float(wv[3]);
                    const float w4 = float(wv[4]), w5 = float(wv[5]), w6 = float(wv[6]), w7 = float(wv[7]);
                    const uint xoff = bc * 128u + tc8 * 16u + t;
                    const float2 p01 = *(const device float2*)(xr0 + xoff), p23 = *(const device float2*)(xr0 + xoff + 8u);
                    b0_lo = fma(w0, p01.x, fma(w1, p01.y, fma(w2, p23.x, fma(w3, p23.y, b0_lo))));
                    b0_hi = fma(w4, p01.x, fma(w5, p01.y, fma(w6, p23.x, fma(w7, p23.y, b0_hi))));
                    const float2 q01 = *(const device float2*)(xr1 + xoff), q23 = *(const device float2*)(xr1 + xoff + 8u);
                    b1_lo = fma(w0, q01.x, fma(w1, q01.y, fma(w2, q23.x, fma(w3, q23.y, b1_lo))));
                    b1_hi = fma(w4, q01.x, fma(w5, q01.y, fma(w6, q23.x, fma(w7, q23.y, b1_hi))));
                    const float2 r01 = *(const device float2*)(xr2 + xoff), r23 = *(const device float2*)(xr2 + xoff + 8u);
                    b2_lo = fma(w0, r01.x, fma(w1, r01.y, fma(w2, r23.x, fma(w3, r23.y, b2_lo))));
                    b2_hi = fma(w4, r01.x, fma(w5, r01.y, fma(w6, r23.x, fma(w7, r23.y, b2_hi))));
                }
                const float fsc = float(sc_row[bc]);
                a0_lo = fma(b0_lo, fsc, a0_lo); a0_hi = fma(b0_hi, fsc, a0_hi);
                a1_lo = fma(b1_lo, fsc, a1_lo); a1_hi = fma(b1_hi, fsc, a1_hi);
                a2_lo = fma(b2_lo, fsc, a2_lo); a2_hi = fma(b2_hi, fsc, a2_hi);
            }
            a0_lo += simd_shuffle_xor(a0_lo, 1); a0_lo += simd_shuffle_xor(a0_lo, 2);
            a0_hi += simd_shuffle_xor(a0_hi, 1); a0_hi += simd_shuffle_xor(a0_hi, 2);
            a1_lo += simd_shuffle_xor(a1_lo, 1); a1_lo += simd_shuffle_xor(a1_lo, 2);
            a1_hi += simd_shuffle_xor(a1_hi, 1); a1_hi += simd_shuffle_xor(a1_hi, 2);
            a2_lo += simd_shuffle_xor(a2_lo, 1); a2_lo += simd_shuffle_xor(a2_lo, 2);
            a2_hi += simd_shuffle_xor(a2_hi, 1); a2_hi += simd_shuffle_xor(a2_hi, 2);
            if ((lane & 3u) == 0u) {
                device float* d0 = part + (ulong(kp) * a.total_pairs + (base + b0)) * a.N + rb * 128u + tr * 16u;
                d0[g] = a0_lo; d0[g + 8u] = a0_hi;
                device float* d1 = part + (ulong(kp) * a.total_pairs + (base + b0 + 1u)) * a.N + rb * 128u + tr * 16u;
                d1[g] = a1_lo; d1[g + 8u] = a1_hi;
                device float* d2 = part + (ulong(kp) * a.total_pairs + (base + b0 + 2u)) * a.N + rb * 128u + tr * 16u;
                d2[g] = a2_lo; d2[g + 8u] = a2_hi;
            }
        } else {
            // bn == 4u (comptime unrolled: zero thread-local stack spills!)
            float a0_lo = 0.0f, a0_hi = 0.0f, a1_lo = 0.0f, a1_hi = 0.0f;
            float a2_lo = 0.0f, a2_hi = 0.0f, a3_lo = 0.0f, a3_hi = 0.0f;
            const device float* xr0 = X_rot + ulong(base + b0) * a.K;
            const device float* xr1 = X_rot + ulong(base + b0 + 1u) * a.K;
            const device float* xr2 = X_rot + ulong(base + b0 + 2u) * a.K;
            const device float* xr3 = X_rot + ulong(base + b0 + 3u) * a.K;
            for (uint bc = bc_start; bc < bc_end; ++bc) {
                const ulong blk_w = ulong(bc) * (64ul * 24ul);
                float b0_lo = 0.0f, b0_hi = 0.0f, b1_lo = 0.0f, b1_hi = 0.0f;
                float b2_lo = 0.0f, b2_hi = 0.0f, b3_lo = 0.0f, b3_hi = 0.0f;
                TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                    const device uint* tw_ptr = W_rb + blk_w + ulong(8u * tc8 + tr) * 24ul;
                    half wv[8];
                    tfq5_decode_r6_fast(tw_ptr, lut_fp16, lane, widx, widx_m1, off, wv);
                    const float w0 = float(wv[0]), w1 = float(wv[1]), w2 = float(wv[2]), w3 = float(wv[3]);
                    const float w4 = float(wv[4]), w5 = float(wv[5]), w6 = float(wv[6]), w7 = float(wv[7]);
                    const uint xoff = bc * 128u + tc8 * 16u + t;
                    const float2 p01 = *(const device float2*)(xr0 + xoff), p23 = *(const device float2*)(xr0 + xoff + 8u);
                    b0_lo = fma(w0, p01.x, fma(w1, p01.y, fma(w2, p23.x, fma(w3, p23.y, b0_lo))));
                    b0_hi = fma(w4, p01.x, fma(w5, p01.y, fma(w6, p23.x, fma(w7, p23.y, b0_hi))));
                    const float2 q01 = *(const device float2*)(xr1 + xoff), q23 = *(const device float2*)(xr1 + xoff + 8u);
                    b1_lo = fma(w0, q01.x, fma(w1, q01.y, fma(w2, q23.x, fma(w3, q23.y, b1_lo))));
                    b1_hi = fma(w4, q01.x, fma(w5, q01.y, fma(w6, q23.x, fma(w7, q23.y, b1_hi))));
                    const float2 r01 = *(const device float2*)(xr2 + xoff), r23 = *(const device float2*)(xr2 + xoff + 8u);
                    b2_lo = fma(w0, r01.x, fma(w1, r01.y, fma(w2, r23.x, fma(w3, r23.y, b2_lo))));
                    b2_hi = fma(w4, r01.x, fma(w5, r01.y, fma(w6, r23.x, fma(w7, r23.y, b2_hi))));
                    const float2 s01 = *(const device float2*)(xr3 + xoff), s23 = *(const device float2*)(xr3 + xoff + 8u);
                    b3_lo = fma(w0, s01.x, fma(w1, s01.y, fma(w2, s23.x, fma(w3, s23.y, b3_lo))));
                    b3_hi = fma(w4, s01.x, fma(w5, s01.y, fma(w6, s23.x, fma(w7, s23.y, b3_hi))));
                }
                const float fsc = float(sc_row[bc]);
                a0_lo = fma(b0_lo, fsc, a0_lo); a0_hi = fma(b0_hi, fsc, a0_hi);
                a1_lo = fma(b1_lo, fsc, a1_lo); a1_hi = fma(b1_hi, fsc, a1_hi);
                a2_lo = fma(b2_lo, fsc, a2_lo); a2_hi = fma(b2_hi, fsc, a2_hi);
                a3_lo = fma(b3_lo, fsc, a3_lo); a3_hi = fma(b3_hi, fsc, a3_hi);
            }
            a0_lo += simd_shuffle_xor(a0_lo, 1); a0_lo += simd_shuffle_xor(a0_lo, 2);
            a0_hi += simd_shuffle_xor(a0_hi, 1); a0_hi += simd_shuffle_xor(a0_hi, 2);
            a1_lo += simd_shuffle_xor(a1_lo, 1); a1_lo += simd_shuffle_xor(a1_lo, 2);
            a1_hi += simd_shuffle_xor(a1_hi, 1); a1_hi += simd_shuffle_xor(a1_hi, 2);
            a2_lo += simd_shuffle_xor(a2_lo, 1); a2_lo += simd_shuffle_xor(a2_lo, 2);
            a2_hi += simd_shuffle_xor(a2_hi, 1); a2_hi += simd_shuffle_xor(a2_hi, 2);
            a3_lo += simd_shuffle_xor(a3_lo, 1); a3_lo += simd_shuffle_xor(a3_lo, 2);
            a3_hi += simd_shuffle_xor(a3_hi, 1); a3_hi += simd_shuffle_xor(a3_hi, 2);
            if ((lane & 3u) == 0u) {
                device float* d0 = part + (ulong(kp) * a.total_pairs + (base + b0)) * a.N + rb * 128u + tr * 16u;
                d0[g] = a0_lo; d0[g + 8u] = a0_hi;
                device float* d1 = part + (ulong(kp) * a.total_pairs + (base + b0 + 1u)) * a.N + rb * 128u + tr * 16u;
                d1[g] = a1_lo; d1[g + 8u] = a1_hi;
                device float* d2 = part + (ulong(kp) * a.total_pairs + (base + b0 + 2u)) * a.N + rb * 128u + tr * 16u;
                d2[g] = a2_lo; d2[g + 8u] = a2_hi;
                device float* d3 = part + (ulong(kp) * a.total_pairs + (base + b0 + 3u)) * a.N + rb * 128u + tr * 16u;
                d3[g] = a3_lo; d3[g + 8u] = a3_hi;
            }
        }
    }
}

// Fused UP reduce + inv-FWHT + sv_up + bf16 ReLU^2 + su_down + FWHT -> X_rot for DOWN!
// Eliminates 1 dispatch, 1 barrier, and the full xp_act DRAM write/read per layer.
kernel void ergo_tfq5_up_to_down_xrot(
    const device float* part              [[buffer(0)]],
    const device half* su_sv              [[buffer(1)]],
    const device Tfq5ExpertDesc* up_descs [[buffer(2)]],
    const device Tfq5ExpertDesc* dn_descs [[buffer(3)]],
    const device uint* slots              [[buffer(4)]],
    const device uint* nslots             [[buffer(5)]],
    const device uint* pairs              [[buffer(6)]],
    const device uint* tids               [[buffer(7)]],
    device float* X_rot                   [[buffer(8)]],
    constant ErgoTfq5SplitArgs& a         [[buffer(9)]],
    uint2 gid                             [[threadgroup_position_in_grid]],
    ushort lane                           [[thread_index_in_simdgroup]]
) {
    const uint ns = nslots[0];
    if (ns == 0u) return;
    const uint active = slots[3u * (ns - 1u) + 1u] + slots[3u * (ns - 1u) + 2u];
    const uint pos = gid.y;
    if (pos >= active) return;
    const uint r0 = gid.x * 128u;
    if (r0 >= a.N) return;

    float4 v = float4(0.0f);
    const ulong plane = ulong(a.total_pairs) * a.N;
    const ulong base_off = ulong(pos) * a.N + r0;
    for (uint kp = 0u; kp < a.ksplit; ++kp) {
        const device float* p = part + ulong(kp) * plane + base_off;
        v += float4(p[lane], p[lane + 32u], p[lane + 64u], p[lane + 96u]);
    }
    tfq5_fwht128_simd4(v, lane);
    const uint e = tids[pairs[pos]] - a.first;
    const Tfq5ExpertDesc ud = up_descs[e];
    if (((ud.flags & TFQ5_FLAG_HAS_SV) != 0u) && (ud.sv_off != TFQ5_NO_VEC)) {
        const device half* sv_ptr = su_sv + ud.sv_off;
        v.x *= float(sv_ptr[r0 + lane +  0u]);
        v.y *= float(sv_ptr[r0 + lane + 32u]);
        v.z *= float(sv_ptr[r0 + lane + 64u]);
        v.w *= float(sv_ptr[r0 + lane + 96u]);
    }
    // Exact bf16 ReLU^2 + bf16 rounding to match unfused xp_act path bit-for-bit
    float4 r = max(float4(float(bfloat(v.x)), float(bfloat(v.y)), float(bfloat(v.z)), float(bfloat(v.w))), float4(0.0f));
    v = r * r;
    v = float4(float(bfloat(v.x)), float(bfloat(v.y)), float(bfloat(v.z)), float(bfloat(v.w)));

    const Tfq5ExpertDesc dd = dn_descs[e];
    if (((dd.flags & TFQ5_FLAG_HAS_SU) != 0u) && (dd.su_off != TFQ5_NO_VEC)) {
        const device half* su_ptr = su_sv + dd.su_off;
        v.x *= float(su_ptr[r0 + lane +  0u]);
        v.y *= float(su_ptr[r0 + lane + 32u]);
        v.z *= float(su_ptr[r0 + lane + 64u]);
        v.w *= float(su_ptr[r0 + lane + 96u]);
    }
    tfq5_fwht128_simd4(v, lane);
    device float* dst = X_rot + ulong(pos) * a.N + r0;
    dst[lane +  0u] = v.x;
    dst[lane + 32u] = v.y;
    dst[lane + 64u] = v.z;
    dst[lane + 96u] = v.w;
}

struct ErgoTfq5ReduceRmsArgs {
    uint K;
    uint N;
    uint topk;
    uint first;
    uint ksplit;
    uint total_pairs;
    float eps;
    uint pad0;
};

// Fused DOWN reduce + inv-FWHT + sv_down + bf16 rounding + per-expert RMSNorm -> xp_out!
// Eliminates 64 dispatches, 64 barriers, and 2x xp_out DRAM round-trips per step.
// Grid: (total_pairs, 1, 1) of 512 threads (16 simdgroups; 64 blocks of 128 -> 4 blocks/sg for N=8192).
kernel void ergo_tfq5_reduce_y_down_rms(
    const device float* part           [[buffer(0)]],
    const device half* su_sv           [[buffer(1)]],
    const device Tfq5ExpertDesc* descs [[buffer(2)]],
    const device uint* slots           [[buffer(3)]],
    const device uint* nslots          [[buffer(4)]],
    const device uint* pairs           [[buffer(5)]],
    const device uint* tids            [[buffer(6)]],
    const device float* exp_norm       [[buffer(7)]],
    device bfloat* Y                   [[buffer(8)]],
    constant ErgoTfq5ReduceRmsArgs& a  [[buffer(9)]],
    uint pos                           [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    const uint ns = nslots[0];
    if (ns == 0u) return;
    const uint active = slots[3u * (ns - 1u) + 1u] + slots[3u * (ns - 1u) + 2u];
    if (pos >= active) return;

    const uint e = tids[pairs[pos]] - a.first;
    const Tfq5ExpertDesc desc = descs[e];
    const bool has_sv = ((desc.flags & TFQ5_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ5_NO_VEC);
    const device half* sv_ptr = has_sv ? (su_sv + desc.sv_off) : nullptr;
    const ulong plane = ulong(a.total_pairs) * a.N;

    float4 vals[4];
    float sq = 0.0f;
    TFQ5_UNROLL for (uint b = 0u; b < 4u; ++b) {
        const uint r0 = (uint(sg) + b * 16u) * 128u;
        float4 v = float4(0.0f);
        if (r0 < a.N) {
            const ulong base_off = ulong(pos) * a.N + r0;
            for (uint kp = 0u; kp < a.ksplit; ++kp) {
                const device float* p = part + ulong(kp) * plane + base_off;
                v += float4(p[lane], p[lane + 32u], p[lane + 64u], p[lane + 96u]);
            }
            tfq5_fwht128_simd4(v, lane);
            if (has_sv) {
                v.x *= float(sv_ptr[r0 + lane +  0u]);
                v.y *= float(sv_ptr[r0 + lane + 32u]);
                v.z *= float(sv_ptr[r0 + lane + 64u]);
                v.w *= float(sv_ptr[r0 + lane + 96u]);
            }
            // Exact bf16 rounding to match unfused reduce_y_down + expert_rms bit-for-bit
            v = float4(float(bfloat(v.x)), float(bfloat(v.y)), float(bfloat(v.z)), float(bfloat(v.w)));
            sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
        }
        vals[b] = v;
    }

    threadgroup float tg_sq[16];
    float s = simd_sum(sq);
    if (lane == 0u) tg_sq[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float x = (lane < 16u) ? tg_sq[lane] : 0.0f;
        x = simd_sum(x);
        if (lane == 0u) tg_sq[0] = precise::rsqrt(x / float(a.N) + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rs = tg_sq[0];

    const device float* nw = exp_norm + ulong(e) * a.N;
    device bfloat* yrow = Y + ulong(pos) * a.N;
    TFQ5_UNROLL for (uint b = 0u; b < 4u; ++b) {
        const uint r0 = (uint(sg) + b * 16u) * 128u;
        if (r0 < a.N) {
            const float4 v = vals[b] * rs;
            const uint i0 = r0 + uint(lane);
            yrow[i0 +  0u] = bfloat(v.x * nw[i0 +  0u]);
            yrow[i0 + 32u] = bfloat(v.y * nw[i0 + 32u]);
            yrow[i0 + 64u] = bfloat(v.z * nw[i0 + 64u]);
            yrow[i0 + 96u] = bfloat(v.w * nw[i0 + 96u]);
        }
    }
}

kernel void ergo_tfq5_reduce_y_down(
    const device float* part           [[buffer(0)]],
    const device half* su_sv           [[buffer(1)]],
    const device Tfq5ExpertDesc* descs [[buffer(2)]],
    const device uint* slots           [[buffer(3)]],
    const device uint* nslots          [[buffer(4)]],
    const device uint* pairs           [[buffer(5)]],
    const device uint* tids            [[buffer(6)]],
    device bfloat* Y                   [[buffer(7)]],
    constant ErgoTfq5SplitArgs& a      [[buffer(8)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    ergo_tfq5_reduce_y_impl<false>(part, su_sv, descs, slots, nslots, pairs, tids, Y, a, gid, lane);
}

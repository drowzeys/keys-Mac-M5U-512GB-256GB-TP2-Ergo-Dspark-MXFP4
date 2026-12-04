// Amazon Ergo (1.1T / 55B active MXFP4 MoE, ReLU^2, 3:1 SWA-512 + Global NoPE, FP32 sandwich-norm gated residuals).
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#ifndef ERGO_TP_RANK
#define ERGO_TP_RANK 0u
#endif

constant constexpr uint ERGO_POSTED = 0u, ERGO_GAVE_UP = 16u;
constant constexpr uint ERGO_NOWHERE = 0xFFFFFFFFu;

// --- OCP MXFP4 (E2M1 nibbles + E8M0 block-32 scales), exact full-range E8M0 ---
inline float2 ergo_fp4_pair(uint b) {
  const uint mags = ((b & 0x77u) * 0x00200200u) & 0x0E000E00u;
  const uint signs = ((b & 0x88u) * 0x01001000u) & 0x80008000u;
  return float2(as_type<half2>(mags | signs));
}

inline float ergo_e8m0(uchar e) {
  return as_type<float>((uint(e) + 14u) << 23);
}

inline float ergo_scaled_fma(float p, uchar e, float acc) {
  if (e - 1u < 240u) return fma(p, ergo_e8m0(e), acc);
  if (e == 255u) return NAN;
  const int d = int(e) - 127, d1 = d / 2;
  return fma(p * 16384.0f * as_type<float>(uint(d1 + 127) << 23), as_type<float>(uint(d - d1 + 127) << 23), acc);
}

inline float ergo_bf16_bits(uint b16) { return as_type<float>(b16 << 16); }

inline float ergo_xtree8(float v) {
  v += simd_shuffle_xor(v, 1);
  v += simd_shuffle_xor(v, 2);
  v += simd_shuffle_xor(v, 4);
  return v;
}

inline float ergo_tg_sum256(float v, threadgroup float* scratch, uint sg, uint lane) {
  v = simd_sum(v);
  if (lane == 0u) scratch[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float s = 0.0f;
  for (uint g = 0u; g < 8u; ++g) s += scratch[g];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return s;
}

inline float ergo_tg_sum1024(float v, threadgroup float* scratch, uint sg, uint lane) {
  v = simd_sum(v);
  if (lane == 0u) scratch[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float s = 0.0f;
  for (uint g = 0u; g < 32u; ++g) s += scratch[g];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return s;
}

// --- 1. Embedding lookup (F32 table -> F32 residual) ---
struct EmbedArgs { uint rows, width; };

kernel void ergo_embed_f32(const device uint* ids [[buffer(0)]], const device float* table [[buffer(1)]],
                           device float* resid [[buffer(2)]], constant EmbedArgs& a [[buffer(3)]],
                           uint2 p [[thread_position_in_grid]]) {
  if (p.x >= a.width || p.y >= a.rows) return;
  resid[ulong(p.y) * a.width + p.x] = table[ulong(ids[p.y]) * a.width + p.x];
}

// --- 2. F32 RMSNorm -> BF16 (pre-norm & final norm before lm_head) ---
struct NormArgs { uint rows, width; float eps, pad0; };

kernel void ergo_rms_norm_bf16(const device float* x [[buffer(0)]], const device float* w [[buffer(1)]],
                               device bfloat* y [[buffer(2)]], constant NormArgs& a [[buffer(3)]],
                               uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[32];
  const device float* xr = x + ulong(r) * a.width;
  float sq = 0.0f;
  for (uint i = t; i < a.width; i += 1024u) {
    const float v = xr[i];
    sq = fma(v, v, sq);
  }
  const float rs = precise::rsqrt(ergo_tg_sum1024(sq, part, sg, lane) / float(a.width) + a.eps);
  device bfloat* yr = y + ulong(r) * a.width;
  for (uint i = t; i < a.width; i += 1024u) yr[i] = bfloat(xr[i] * rs * w[i]);
}

// --- 3. BF16 Matrix-Vector (decode n <= 16) & Matrix-Matrix (prefill n > 16, simdgroup MMA) ---
struct MvArgs { uint rows, n, k, ldy; };

template <uint ROWS, uint MODE> // MODE: 0=bf16, 1=bf16+relu2, 2=f32
inline void ergo_bf16_mv_impl(const device bfloat* X, const device bfloat* W, constant MvArgs& a,
                              device void* Yraw, uint3 tg, uint sg, uint lane) {
  const uint j = tg.x * 8u + sg;
  if (j >= a.n) return;
  const device bfloat* w = W + ulong(j) * a.k;
  float acc[ROWS];
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < ROWS; ++r) acc[r] = 0.0f;
  for (uint i = 8u * lane; i < a.k; i += 256u) {
    const float4 w0 = float4(*(const device bfloat4*)(w + i));
    const float4 w1 = float4(*(const device bfloat4*)(w + i + 4u));
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < ROWS; ++r) {
      if (r < a.rows) {
        const device bfloat* x = X + ulong(r) * a.k + i;
        acc[r] += dot(w0, float4(*(const device bfloat4*)x)) + dot(w1, float4(*(const device bfloat4*)(x + 4u)));
      }
    }
  }
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < ROWS; ++r) {
    const float s = simd_sum(acc[r]);
    if (lane == 0u && r < a.rows) {
      const ulong at = ulong(r) * a.ldy + j;
      if (MODE == 0u) ((device bfloat*)Yraw)[at] = bfloat(s);
      else if (MODE == 1u) { const float v = max(float(bfloat(s)), 0.0f); ((device bfloat*)Yraw)[at] = bfloat(v * v); }
      else ((device float*)Yraw)[at] = s;
    }
  }
}

#define ERGO_MV_INST(NAME, ROWS, MODE) \
  kernel void NAME(const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]], \
                   constant MvArgs& a [[buffer(2)]], device void* Y [[buffer(3)]], \
                   uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
                   uint lane [[thread_index_in_simdgroup]]) { ergo_bf16_mv_impl<ROWS, MODE>(X, W, a, Y, tg, sg, lane); }

ERGO_MV_INST(ergo_bf16_mv_r1, 1, 0)
ERGO_MV_INST(ergo_bf16_mv_r4, 4, 0)
ERGO_MV_INST(ergo_bf16_mv_r8, 8, 0)
ERGO_MV_INST(ergo_bf16_mv_r9, 9, 0)
ERGO_MV_INST(ergo_bf16_mv_r16, 16, 0)
ERGO_MV_INST(ergo_bf16_mv_relu2_r1, 1, 1)
ERGO_MV_INST(ergo_bf16_mv_relu2_r4, 4, 1)
ERGO_MV_INST(ergo_bf16_mv_relu2_r8, 8, 1)
ERGO_MV_INST(ergo_bf16_mv_relu2_r9, 9, 1)
ERGO_MV_INST(ergo_bf16_mv_relu2_r16, 16, 1)
ERGO_MV_INST(ergo_bf16_mv_f32_r1, 1, 2)
ERGO_MV_INST(ergo_bf16_mv_f32_r4, 4, 2)
ERGO_MV_INST(ergo_bf16_mv_f32_r8, 8, 2)
ERGO_MV_INST(ergo_bf16_mv_f32_r9, 9, 2)
ERGO_MV_INST(ergo_bf16_mv_f32_r16, 16, 2)

// Prefill BF16 GEMM (32 rows x 64 cols per TG, 4 simdgroups = 128 threads, simdgroup 8x8 MMA)
// Y[r, j] = sum_k X[r, k] * W[j, k]
constant constexpr uint ERGO_MMA_BK = 32u, ERGO_MMA_LD = 40u;
template <uint MODE>
inline void ergo_bf16_mma_impl(const device bfloat* X, const device bfloat* W, constant MvArgs& a,
                               device void* Yraw, threadgroup bfloat* xs, threadgroup bfloat* ws,
                               threadgroup float* ys, uint2 tg, uint tid, uint sg) {
  constexpr uint BK = ERGO_MMA_BK, LD = ERGO_MMA_LD;
  const uint r0 = tg.y * 32u, n0 = tg.x * 64u;
  const uint sn = sg >> 1, sr = sg & 1u; // 2x2 simdgroup layout: each sg covers 16 rows x 32 cols
  simdgroup_float8x8 acc[2][4];
  for (uint i = 0; i < 2; ++i)
    for (uint j = 0; j < 4; ++j) acc[i][j] = simdgroup_float8x8(0.0f);

  for (uint k0 = 0; k0 < a.k; k0 += BK) {
    // Load X[r0..r0+32, k0..k0+32] (1024 bfloats = 128 uint4 = 1 per thread)
    {
      const uint lr = tid >> 2, lc = (tid & 3u) * 8u;
      const uint gr = r0 + lr;
      if (gr < a.rows && k0 + lc < a.k) {
        *(threadgroup uint4*)(xs + lr * LD + lc) = *(const device uint4*)(X + ulong(gr) * a.k + k0 + lc);
      } else {
        *(threadgroup uint4*)(xs + lr * LD + lc) = uint4(0u);
      }
    }
    // Load W[n0..n0+64, k0..k0+32] (2048 bfloats = 256 uint4 = 2 per thread)
    for (uint pass = 0; pass < 2u; ++pass) {
      const uint idx = pass * 128u + tid;
      const uint ln = idx >> 2, lc = (idx & 3u) * 8u;
      const uint gn = n0 + ln;
      if (gn < a.n && k0 + lc < a.k) {
        *(threadgroup uint4*)(ws + ln * LD + lc) = *(const device uint4*)(W + ulong(gn) * a.k + k0 + lc);
      } else {
        *(threadgroup uint4*)(ws + ln * LD + lc) = uint4(0u);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < BK; kk += 8u) {
      simdgroup_bfloat8x8 xa[2], wb[4];
      for (uint i = 0; i < 2; ++i) simdgroup_load(xa[i], xs + (sr * 16u + i * 8u) * LD + kk, LD);
      for (uint j = 0; j < 4; ++j) simdgroup_load(wb[j], ws + (sn * 32u + j * 8u) * LD + kk, LD, ulong2(0, 0), true);
      for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], xa[i], wb[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint i = 0; i < 2; ++i)
    for (uint j = 0; j < 4; ++j)
      simdgroup_store(acc[i][j], ys + (sr * 16u + i * 8u) * 64u + (sn * 32u + j * 8u), 64u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
    const uint lr = idx >> 6, ln = idx & 63u;
    const uint gr = r0 + lr, gn = n0 + ln;
    if (gr < a.rows && gn < a.n) {
      const float s = ys[idx];
      const ulong at = ulong(gr) * a.ldy + gn;
      if (MODE == 0u) ((device bfloat*)Yraw)[at] = bfloat(s);
      else if (MODE == 1u) { const float v = max(float(bfloat(s)), 0.0f); ((device bfloat*)Yraw)[at] = bfloat(v * v); }
      else ((device float*)Yraw)[at] = s;
    }
  }
}

kernel void ergo_bf16_mma(const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
                          constant MvArgs& a [[buffer(2)]], device void* Y [[buffer(3)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) { threadgroup bfloat xs[32 * ERGO_MMA_LD], ws[64 * ERGO_MMA_LD]; threadgroup float ys[32 * 64]; ergo_bf16_mma_impl<0>(X, W, a, Y, xs, ws, ys, tg, tid, sg); }

kernel void ergo_bf16_mma_relu2(const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
                                constant MvArgs& a [[buffer(2)]], device void* Y [[buffer(3)]],
                                uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) { threadgroup bfloat xs[32 * ERGO_MMA_LD], ws[64 * ERGO_MMA_LD]; threadgroup float ys[32 * 64]; ergo_bf16_mma_impl<1>(X, W, a, Y, xs, ws, ys, tg, tid, sg); }

kernel void ergo_bf16_mma_f32(const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
                              constant MvArgs& a [[buffer(2)]], device void* Y [[buffer(3)]],
                              uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) { threadgroup bfloat xs[32 * ERGO_MMA_LD], ws[64 * ERGO_MMA_LD]; threadgroup float ys[32 * 64]; ergo_bf16_mma_impl<2>(X, W, a, Y, xs, ws, ys, tg, tid, sg); }

// Medium-batch BF16 GEMM (16 rows x 64 cols per TG, 4 simdgroups = 128 threads, each sg covers 16 rows x 16 cols)
// Ideal for DSpark B=8 drafting and DSpark n=9 verification!
template <uint MODE>
inline void ergo_bf16_mma_r16_impl(const device bfloat* X, const device bfloat* W, constant MvArgs& a,
                                   device void* Yraw, threadgroup bfloat* xs, threadgroup bfloat* ws,
                                   threadgroup float* ys, uint2 tg, uint tid, uint sg) {
  constexpr uint BK = ERGO_MMA_BK, LD = ERGO_MMA_LD;
  const uint n0 = tg.x * 64u;
  simdgroup_float8x8 acc[2][2];
  for (uint i = 0; i < 2; ++i)
    for (uint j = 0; j < 2; ++j) acc[i][j] = simdgroup_float8x8(0.0f);

  for (uint k0 = 0; k0 < a.k; k0 += BK) {
    // Load X[0..16, k0..k0+32] (512 bfloats = 64 uint4 -> threads 0..63)
    if (tid < 64u) {
      const uint lr = tid >> 2, lc = (tid & 3u) * 8u;
      if (lr < a.rows && k0 + lc < a.k) {
        *(threadgroup uint4*)(xs + lr * LD + lc) = *(const device uint4*)(X + ulong(lr) * a.k + k0 + lc);
      } else {
        *(threadgroup uint4*)(xs + lr * LD + lc) = uint4(0u);
      }
    }
    // Load W[n0..n0+64, k0..k0+32] (2048 bfloats = 256 uint4 = 2 per thread)
    for (uint pass = 0; pass < 2u; ++pass) {
      const uint idx = pass * 128u + tid;
      const uint ln = idx >> 2, lc = (idx & 3u) * 8u;
      const uint gn = n0 + ln;
      if (gn < a.n && k0 + lc < a.k) {
        *(threadgroup uint4*)(ws + ln * LD + lc) = *(const device uint4*)(W + ulong(gn) * a.k + k0 + lc);
      } else {
        *(threadgroup uint4*)(ws + ln * LD + lc) = uint4(0u);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < BK; kk += 8u) {
      simdgroup_bfloat8x8 xa[2], wb[2];
      for (uint i = 0; i < 2; ++i) simdgroup_load(xa[i], xs + (i * 8u) * LD + kk, LD);
      for (uint j = 0; j < 2; ++j) simdgroup_load(wb[j], ws + (sg * 16u + j * 8u) * LD + kk, LD, ulong2(0, 0), true);
      for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j) simdgroup_multiply_accumulate(acc[i][j], xa[i], wb[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint i = 0; i < 2; ++i)
    for (uint j = 0; j < 2; ++j)
      simdgroup_store(acc[i][j], ys + (i * 8u) * 64u + (sg * 16u + j * 8u), 64u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < 16u * 64u; idx += 128u) {
    const uint lr = idx >> 6, ln = idx & 63u;
    const uint gn = n0 + ln;
    if (lr < a.rows && gn < a.n) {
      const float s = ys[idx];
      const ulong at = ulong(lr) * a.ldy + gn;
      if (MODE == 0u) ((device bfloat*)Yraw)[at] = bfloat(s);
      else if (MODE == 1u) { const float v = max(float(bfloat(s)), 0.0f); ((device bfloat*)Yraw)[at] = bfloat(v * v); }
      else ((device float*)Yraw)[at] = s;
    }
  }
}

kernel void ergo_bf16_mma_r16(const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
                              constant MvArgs& a [[buffer(2)]], device void* Y [[buffer(3)]],
                              uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) { threadgroup bfloat xs[16 * ERGO_MMA_LD], ws[64 * ERGO_MMA_LD]; threadgroup float ys[16 * 64]; ergo_bf16_mma_r16_impl<0>(X, W, a, Y, xs, ws, ys, tg, tid, sg); }

kernel void ergo_bf16_mma_relu2_r16(const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
                                    constant MvArgs& a [[buffer(2)]], device void* Y [[buffer(3)]],
                                    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) { threadgroup bfloat xs[16 * ERGO_MMA_LD], ws[64 * ERGO_MMA_LD]; threadgroup float ys[16 * 64]; ergo_bf16_mma_r16_impl<1>(X, W, a, Y, xs, ws, ys, tg, tid, sg); }

kernel void ergo_bf16_mma_f32_r16(const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
                                  constant MvArgs& a [[buffer(2)]], device void* Y [[buffer(3)]],
                                  uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) { threadgroup bfloat xs[16 * ERGO_MMA_LD], ws[64 * ERGO_MMA_LD]; threadgroup float ys[16 * 64]; ergo_bf16_mma_r16_impl<2>(X, W, a, Y, xs, ws, ys, tg, tid, sg); }


// --- 4. QK-Norm + Interleaved RoPE (fp64-precomputed cos/sin) + KV Cache Write ---
struct QkRopeArgs {
  uint rows, q_heads, kv_heads, head_dim;
  uint start, ring, use_rope, qkv_stride;
  float eps, qk_scale, pad0, pad1;
};

// Grid: (q_heads + 2 * kv_heads, rows) threadgroups of 32 threads (1 simdgroup per head, 4 elems/lane for head_dim=128)
kernel void ergo_qk_rope_cache(const device bfloat* qkv [[buffer(0)]],
                               const device float* q_norm [[buffer(1)]],
                               const device float* k_norm [[buffer(2)]],
                               const device float* cos_tab [[buffer(3)]], // [rows, head_dim/2]
                               const device float* sin_tab [[buffer(4)]], // [rows, head_dim/2]
                               device bfloat* Q_out [[buffer(5)]],        // [rows, q_heads, head_dim]
                               device bfloat* K_cache [[buffer(6)]],      // [ring, kv_heads, head_dim]
                               device bfloat* V_cache [[buffer(7)]],      // [ring, kv_heads, head_dim]
                               constant QkRopeArgs& a [[buffer(8)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x, r = tg.y;
  if (r >= a.rows) return;
  const uint slot = (a.start + r) % a.ring;
  const device bfloat* src = qkv + ulong(r) * a.qkv_stride + ulong(h) * a.head_dim;

  // V head: straight copy to V_cache
  if (h >= a.q_heads + a.kv_heads) {
    const uint vh = h - a.q_heads - a.kv_heads;
    device bfloat* dst = V_cache + (ulong(slot) * a.kv_heads + vh) * a.head_dim;
    for (uint i = lane; i < a.head_dim; i += 32u) dst[i] = src[i];
    return;
  }

  const bool is_q = h < a.q_heads;
  const device float* nw = is_q ? q_norm : k_norm;
  // Load 4 elements per lane (pairs (2*i, 2*i+1) for interleaved RoPE! 2 pairs per lane for head_dim=128)
  const uint p0 = lane * 2u;         // pair 0: dims (2*p0, 2*p0+1) = (4*lane, 4*lane+1) -> wait: 32 lanes * 2 pairs = 64 pairs = 128 dims!
  float v0 = float(src[2u * p0]);
  float v1 = float(src[2u * p0 + 1u]);
  float v2 = float(src[2u * (p0 + 1u)]);
  float v3 = float(src[2u * (p0 + 1u) + 1u]);
  const float sq = simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
  const float rs = precise::rsqrt(sq / float(a.head_dim) + a.eps);

  // ErgoRMSNorm rounds to bf16 before RoPE (modeling_ergo.py:54)
  v0 = float(bfloat(v0 * rs * nw[2u * p0]));
  v1 = float(bfloat(v1 * rs * nw[2u * p0 + 1u]));
  v2 = float(bfloat(v2 * rs * nw[2u * (p0 + 1u)]));
  v3 = float(bfloat(v3 * rs * nw[2u * (p0 + 1u) + 1u]));

  if (a.use_rope != 0u) {
    const device float* cr = cos_tab + ulong(r) * (a.head_dim >> 1);
    const device float* sr = sin_tab + ulong(r) * (a.head_dim >> 1);
    const float c0 = cr[p0], s0 = sr[p0];
    const float c1 = cr[p0 + 1u], s1 = sr[p0 + 1u];
    const float r0 = v0 * c0 - v1 * s0, r1 = v1 * c0 + v0 * s0;
    const float r2 = v2 * c1 - v3 * s1, r3 = v3 * c1 + v2 * s1;
    v0 = float(bfloat(r0)); v1 = float(bfloat(r1));
    v2 = float(bfloat(r2)); v3 = float(bfloat(r3));
  }
  if (a.qk_scale != 1.0f) {
    const float ks = float(bfloat(a.qk_scale));
    v0 *= ks; v1 *= ks; v2 *= ks; v3 *= ks;
  }

  device bfloat* dst = is_q
      ? (Q_out + (ulong(r) * a.q_heads + h) * a.head_dim)
      : (K_cache + (ulong(slot) * a.kv_heads + (h - a.q_heads)) * a.head_dim);
  dst[2u * p0] = bfloat(v0);
  dst[2u * p0 + 1u] = bfloat(v1);
  dst[2u * (p0 + 1u)] = bfloat(v2);
  dst[2u * (p0 + 1u) + 1u] = bfloat(v3);
}

// --- 5. GQA Attention (Split-K FlashAttention, SWA-512 ring or Global linear, head_dim=128) ---
struct AttnArgs {
  uint rows, q_heads, kv_heads, head_dim;
  uint start, ring, swa_window, splits;
  float scale;
  uint non_causal, tree_b, tree_bstart;
};

// Grid: (q_heads, rows, splits) threadgroups of 128 threads (4 simdgroups cooperating across keys)
kernel void ergo_gqa_split(const device bfloat* Q [[buffer(0)]],
                           const device bfloat* K [[buffer(1)]],
                           const device bfloat* V [[buffer(2)]],
                           device float* po [[buffer(3)]],  // [rows, q_heads, splits, 128]
                           device float* pm [[buffer(4)]],  // [rows, q_heads, splits]
                           device float* pl [[buffer(5)]],  // [rows, q_heads, splits]
                           device bfloat* O [[buffer(6)]],  // [rows, q_heads, 128] (written directly if splits==1)
                           constant AttnArgs& a [[buffer(7)]],
                           uint3 tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  const uint qh = tg.x, r = tg.y, sp = tg.z;
  const uint kh = qh / (a.q_heads / a.kv_heads);
  const uint pos = a.start + r;
  const uint log_pos = (a.tree_bstart > 0u && r >= a.tree_bstart) ? (a.start + a.tree_b + 1u + (r - a.tree_bstart)) : pos;
  const uint k_hi = (a.non_causal != 0u) ? (a.start + a.rows) : (pos + 1u);
  const uint k_lo_all = (a.swa_window > 0u && log_pos + 1u > a.swa_window) ? (log_pos + 1u - a.swa_window) : 0u;
  const uint total_k = k_hi - k_lo_all;
  const uint per = (total_k + a.splits - 1u) / a.splits;
  const uint k0 = k_lo_all + sp * per;
  const uint k1 = min(k_hi, k0 + per);

  const device bfloat* qptr = Q + (ulong(r) * a.q_heads + qh) * 128u;
  float q0 = float(qptr[lane]), q1 = float(qptr[lane + 32u]), q2 = float(qptr[lane + 64u]), q3 = float(qptr[lane + 96u]);
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  float m = -INFINITY, l = 0.0f;

  for (uint k = k0 + sg; k < k1; k += 4u) {
    if (a.tree_bstart > 0u && r >= a.tree_bstart && k > a.start + a.tree_b && k < a.start + a.tree_bstart) continue;
    const uint slot = k % a.ring;
    const ulong kv_off = (ulong(slot) * a.kv_heads + kh) * 128u;
    const device bfloat* kp = K + kv_off;
    const device bfloat* vp = V + kv_off;
    float dot = q0 * float(kp[lane]) + q1 * float(kp[lane + 32u]) + q2 * float(kp[lane + 64u]) + q3 * float(kp[lane + 96u]);
    const float sc = simd_sum(dot) * a.scale;
    const float nm = max(m, sc);
    const float a_old = (m == -INFINITY) ? 0.0f : precise::exp(m - nm);
    const float a_new = precise::exp(sc - nm);
    l = l * a_old + a_new;
    o0 = o0 * a_old + a_new * float(vp[lane]);
    o1 = o1 * a_old + a_new * float(vp[lane + 32u]);
    o2 = o2 * a_old + a_new * float(vp[lane + 64u]);
    o3 = o3 * a_old + a_new * float(vp[lane + 96u]);
    m = nm;
  }

  // Merge 4 simdgroups in threadgroup memory
  threadgroup float sm[4], sl[4], so[4][128];
  if (lane == 0u) { sm[sg] = m; sl[sg] = l; }
  so[sg][lane] = o0; so[sg][lane + 32u] = o1; so[sg][lane + 64u] = o2; so[sg][lane + 96u] = o3;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) return;

  float gm = max(max(sm[0], sm[1]), max(sm[2], sm[3]));
  float gl = 0.0f;
  float go0 = 0.0f, go1 = 0.0f, go2 = 0.0f, go3 = 0.0f;
  if (gm != -INFINITY) {
    for (uint g = 0u; g < 4u; ++g) {
      if (sm[g] == -INFINITY) continue;
      const float w = precise::exp(sm[g] - gm);
      gl += sl[g] * w;
      go0 = fma(so[g][lane], w, go0);
      go1 = fma(so[g][lane + 32u], w, go1);
      go2 = fma(so[g][lane + 64u], w, go2);
      go3 = fma(so[g][lane + 96u], w, go3);
    }
  }

  if (a.splits == 1u) {
    const float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    device bfloat* op = O + (ulong(r) * a.q_heads + qh) * 128u;
    op[lane] = bfloat(go0 * inv);
    op[lane + 32u] = bfloat(go1 * inv);
    op[lane + 64u] = bfloat(go2 * inv);
    op[lane + 96u] = bfloat(go3 * inv);
  } else {
    const ulong idx = (ulong(r) * a.q_heads + qh) * a.splits + sp;
    if (lane == 0u) { pm[idx] = gm; pl[idx] = gl; }
    device float* pop = po + idx * 128u;
    pop[lane] = go0; pop[lane + 32u] = go1; pop[lane + 64u] = go2; pop[lane + 96u] = go3;
  }
}

// Grid: (q_heads, rows) threadgroups of 32 threads
kernel void ergo_gqa_merge(const device float* po [[buffer(0)]], const device float* pm [[buffer(1)]],
                           const device float* pl [[buffer(2)]], device bfloat* O [[buffer(3)]],
                           constant AttnArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
  const uint qh = tg.x, r = tg.y;
  const ulong base = (ulong(r) * a.q_heads + qh) * a.splits;
  float gm = -INFINITY;
  for (uint sp = 0u; sp < a.splits; ++sp) gm = max(gm, pm[base + sp]);
  float gl = 0.0f, o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  for (uint sp = 0u; sp < a.splits; ++sp) {
    const float sm = pm[base + sp];
    if (sm == -INFINITY) continue;
    const float w = precise::exp(sm - gm);
    gl += pl[base + sp] * w;
    const device float* p = po + (base + sp) * 128u;
    o0 = fma(p[lane], w, o0);
    o1 = fma(p[lane + 32u], w, o1);
    o2 = fma(p[lane + 64u], w, o2);
    o3 = fma(p[lane + 96u], w, o3);
  }
  const float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
  device bfloat* op = O + (ulong(r) * a.q_heads + qh) * 128u;
  op[lane] = bfloat(o0 * inv);
  op[lane + 32u] = bfloat(o1 * inv);
  op[lane + 64u] = bfloat(o2 * inv);
  op[lane + 96u] = bfloat(o3 * inv);
}


// --- 5b. Tiled GQA-8:1 Hardware MMA FlashAttention for Prefill (n > 16, scales cleanly to 250K+ context!) ---
// Grid: (kv_heads, (rows + 3) / 4, 1) threadgroups of 128 threads (4 simdgroups).
// Each simdgroup sg owns 1 Q-row (r = r0 + sg) x all 8 GQA Q-heads (8x128 Q tile), sharing K/V[32x128] across 32 Q vectors!
constant constexpr uint ERGO_FA_LD = 136u;
kernel void ergo_flash_prefill(const device bfloat* Q [[buffer(0)]],
                               const device bfloat* K [[buffer(1)]],
                               const device bfloat* V [[buffer(2)]],
                               device bfloat* O [[buffer(3)]],
                               constant AttnArgs& a [[buffer(4)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat qs[32 * ERGO_FA_LD]; // 4 rows x 8 GQA heads x 128 dims (8.7 KB)
  threadgroup bfloat kv[32 * ERGO_FA_LD]; // 32 keys/vals x 128 dims (8.7 KB, reused for K then V)
  threadgroup float ss[4 * 8 * 32];       // per-sg 8x32 float tile (4.1 KB, reused for S and PV)
  threadgroup bfloat ps[4 * 8 * 32];      // per-sg 8x32 bf16 P tile (2.0 KB)

  const uint kh = tg.x;
  const uint r0 = tg.y * 4u;
  const uint G = 8u;
  const uint qh0 = kh * G;

  for (uint pass = 0u; pass < 4u; ++pass) {
    const uint idx = pass * 128u + tid;
    const uint qv = idx >> 4;
    const uint d8 = (idx & 15u) * 8u;
    const uint gr = r0 + (qv >> 3);
    const uint gh = qh0 + (qv & 7u);
    if (gr < a.rows) {
      *(threadgroup uint4*)(qs + qv * ERGO_FA_LD + d8) = *(const device uint4*)(Q + (ulong(gr) * a.q_heads + gh) * 128u + d8);
    } else {
      *(threadgroup uint4*)(qs + qv * ERGO_FA_LD + d8) = uint4(0u);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint gr_sg = r0 + sg;
  const uint pos_sg = a.start + gr_sg;
  const uint k_lo_sg = (a.swa_window > 0u && pos_sg + 1u > a.swa_window) ? (pos_sg + 1u - a.swa_window) : 0u;
  const uint k_hi_sg = pos_sg + 1u;

  const uint pos_min = a.start + r0;
  const uint pos_max = a.start + min(r0 + 3u, a.rows - 1u);
  const uint k_lo_tg = (a.swa_window > 0u && pos_min + 1u > a.swa_window) ? (pos_min + 1u - a.swa_window) : 0u;
  const uint k_hi_tg = pos_max + 1u;

  float m[8], l[8];
  float o0[8], o1[8], o2[8], o3[8];
  for (uint h = 0u; h < 8u; ++h) {
    m[h] = -INFINITY; l[h] = 0.0f;
    o0[h] = 0.0f; o1[h] = 0.0f; o2[h] = 0.0f; o3[h] = 0.0f;
  }

  threadgroup bfloat* q_sg = qs + sg * 8u * ERGO_FA_LD;
  threadgroup float* s_sg = ss + sg * 256u;
  threadgroup bfloat* p_sg = ps + sg * 256u;

  for (uint k0 = k_lo_tg; k0 < k_hi_tg; k0 += 32u) {
    const uint kn = min(32u, k_hi_tg - k0);
    for (uint pass = 0u; pass < 4u; ++pass) {
      const uint idx = pass * 128u + tid;
      const uint lk = idx >> 4;
      const uint d8 = (idx & 15u) * 8u;
      if (lk < kn) {
        const uint slot = (k0 + lk) % a.ring;
        *(threadgroup uint4*)(kv + lk * ERGO_FA_LD + d8) = *(const device uint4*)(K + (ulong(slot) * a.kv_heads + kh) * 128u + d8);
      } else {
        *(threadgroup uint4*)(kv + lk * ERGO_FA_LD + d8) = uint4(0u);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gr_sg < a.rows) {
      simdgroup_float8x8 smat[4];
      for (uint j = 0u; j < 4u; ++j) smat[j] = simdgroup_float8x8(0.0f);
      for (uint kk = 0u; kk < 128u; kk += 8u) {
        simdgroup_bfloat8x8 qa, kb[4];
        simdgroup_load(qa, q_sg + kk, ERGO_FA_LD);
        for (uint j = 0u; j < 4u; ++j) simdgroup_load(kb[j], kv + (j * 8u) * ERGO_FA_LD + kk, ERGO_FA_LD, ulong2(0, 0), true);
        for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(smat[j], qa, kb[j], smat[j]);
      }
      for (uint j = 0u; j < 4u; ++j) simdgroup_store(smat[j], s_sg + j * 8u, 32u);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float alpha[8];
    const uint k_abs = k0 + lane;
    const bool k_ok = (gr_sg < a.rows) && (lane < kn) && (k_abs >= k_lo_sg) && (k_abs < k_hi_sg);
    for (uint h = 0u; h < 8u; ++h) {
      const float sc = k_ok ? (s_sg[h * 32u + lane] * a.scale) : -INFINITY;
      const float tm = simd_max(sc);
      const float nm = max(m[h], tm);
      const float al = (m[h] == -INFINITY) ? 0.0f : precise::exp(m[h] - nm);
      const float pv = (k_ok && nm != -INFINITY) ? precise::exp(sc - nm) : 0.0f;
      l[h] = l[h] * al + simd_sum(pv);
      m[h] = nm;
      alpha[h] = al;
      p_sg[h * 32u + lane] = bfloat(pv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 4u; ++pass) {
      const uint idx = pass * 128u + tid;
      const uint lk = idx >> 4;
      const uint d8 = (idx & 15u) * 8u;
      if (lk < kn) {
        const uint slot = (k0 + lk) % a.ring;
        *(threadgroup uint4*)(kv + lk * ERGO_FA_LD + d8) = *(const device uint4*)(V + (ulong(slot) * a.kv_heads + kh) * 128u + d8);
      } else {
        *(threadgroup uint4*)(kv + lk * ERGO_FA_LD + d8) = uint4(0u);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gr_sg < a.rows) {
      for (uint dc = 0u; dc < 4u; ++dc) {
        const uint d0 = dc * 32u;
        simdgroup_float8x8 pv[4];
        for (uint j = 0u; j < 4u; ++j) pv[j] = simdgroup_float8x8(0.0f);
        for (uint kk = 0u; kk < 32u; kk += 8u) {
          simdgroup_bfloat8x8 pa, vb[4];
          simdgroup_load(pa, p_sg + kk, 32u);
          for (uint j = 0u; j < 4u; ++j) simdgroup_load(vb[j], kv + kk * ERGO_FA_LD + d0 + j * 8u, ERGO_FA_LD);
          for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(pv[j], pa, vb[j], pv[j]);
        }
        for (uint j = 0u; j < 4u; ++j) simdgroup_store(pv[j], s_sg + j * 8u, 32u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint h = 0u; h < 8u; ++h) {
          const float v = s_sg[h * 32u + lane];
          if (dc == 0u) o0[h] = fma(o0[h], alpha[h], v);
          else if (dc == 1u) o1[h] = fma(o1[h], alpha[h], v);
          else if (dc == 2u) o2[h] = fma(o2[h], alpha[h], v);
          else o3[h] = fma(o3[h], alpha[h], v);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (gr_sg < a.rows) {
    for (uint h = 0u; h < 8u; ++h) {
      const float inv = (l[h] > 0.0f) ? (1.0f / l[h]) : 0.0f;
      device bfloat* op = O + (ulong(gr_sg) * a.q_heads + qh0 + h) * 128u;
      op[lane] = bfloat(o0[h] * inv);
      op[lane + 32u] = bfloat(o1[h] * inv);
      op[lane + 64u] = bfloat(o2[h] * inv);
      op[lane + 96u] = bfloat(o3[h] * inv);
    }
  }
}

// --- 6. Router: sigmoid_topk + router_bias + routed_scaling_factor (256 experts, top-8) ---
struct RouteArgs { uint rows, experts, topk, min_k; float scale, tau, cum_p; uint max_k; };

// Grid: (rows) threadgroups of 256 threads (1 thread per expert)
kernel void ergo_route_sigmoid(const device float* logits [[buffer(0)]], const device float* bias [[buffer(1)]],
                               device uint* tids [[buffer(2)]], device float* tw [[buffer(3)]],
                               constant RouteArgs& a [[buffer(4)]],
                               uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float bv[8], sv[8];
  threadgroup uint bi[8];
  threadgroup uint chosen_i[8];
  threadgroup float chosen_s[8];

  const float raw = (t < a.experts) ? (1.0f / (1.0f + precise::exp(-logits[ulong(r) * a.experts + t]))) : -INFINITY;
  float score = (t < a.experts) ? (raw + bias[t]) : -INFINITY;
  bool taken = false;

  for (uint k = 0u; k < a.topk; ++k) {
    float cur = taken ? -INFINITY : score;
    uint cid = t;
    float cs = raw;
    for (ushort o = 16; o > 0; o >>= 1) {
      const float ov = simd_shuffle_xor(cur, o);
      const uint oi = simd_shuffle_xor(cid, o);
      const float os = simd_shuffle_xor(cs, o);
      if (ov > cur || (ov == cur && oi < cid)) { cur = ov; cid = oi; cs = os; }
    }
    if (lane == 0u) { bv[sg] = cur; bi[sg] = cid; sv[sg] = cs; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
      float best = -INFINITY, bs = 0.0f;
      uint bid = 0u;
      for (uint g = 0u; g < 8u; ++g) {
        if (bv[g] > best || (bv[g] == best && bi[g] < bid)) { best = bv[g]; bid = bi[g]; bs = sv[g]; }
      }
      chosen_i[k] = bid;
      chosen_s[k] = bs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == chosen_i[k]) taken = true;
  }

  if (t == 0u) {
    float s_tot = 0.0f, s_max = 0.0f;
    for (uint k = 0u; k < a.topk; ++k) {
      s_tot += chosen_s[k];
      if (chosen_s[k] > s_max) s_max = chosen_s[k];
    }
    const bool do_prune = (a.min_k < a.topk) || (a.max_k < a.topk);
    float sum = 0.0f;
    bool keep[8];
    for (uint k = 0u; k < a.topk; ++k) {
      bool kp = true;
      if (do_prune) {
        if (k < a.min_k) kp = true;
        else if (k >= a.max_k) kp = false;
        else kp = (chosen_s[k] >= a.tau * s_max) && (sum < a.cum_p * s_tot);
      }
      keep[k] = kp;
      if (kp) sum += chosen_s[k];
    }
    const float inv = a.scale / (sum + 1e-20f);
    for (uint k = 0u; k < a.topk; ++k) {
      if (keep[k]) {
        tids[ulong(r) * a.topk + k] = chosen_i[k];
        tw[ulong(r) * a.topk + k] = float(bfloat(chosen_s[k] * inv)); // modeling_ergo.py:405
      } else {
        tids[ulong(r) * a.topk + k] = 0xFFFFFFFFu;
        tw[ulong(r) * a.topk + k] = 0.0f;
      }
    }
  }
}

// --- 7. Route Plan (local EP range [first, last)) ---
struct PlanArgs { uint pairs, experts, first, last; };

kernel void ergo_route_plan(const device uint* ids [[buffer(0)]], device uint* slots [[buffer(1)]],
                            device uint* nslots [[buffer(2)]], device uint* pairs [[buffer(3)]],
                            device uint* where [[buffer(4)]], constant PlanArgs& a [[buffer(5)]],
                            uint t [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint count[256], cursor[256];
  threadgroup uint start[256], part_n[8], part_s[8];
  if (t < 256u) {
    atomic_store_explicit(&count[t], 0u, memory_order_relaxed);
    atomic_store_explicit(&cursor[t], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = t; p < a.pairs; p += nt) {
    const uint e = ids[p];
    if (e >= a.first && e < a.last) atomic_fetch_add_explicit(&count[e], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint n = t < a.experts ? atomic_load_explicit(&count[t], memory_order_relaxed) : 0u;
  const uint before_n = simd_prefix_exclusive_sum(n);
  const uint before_s = simd_prefix_exclusive_sum(n > 0u ? 1u : 0u);
  if (lane == 31u) { part_n[sg] = before_n + n; part_s[sg] = before_s + (n > 0u ? 1u : 0u); }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint base_n = 0u, base_s = 0u;
  for (uint g = 0u; g < sg; ++g) { base_n += part_n[g]; base_s += part_s[g]; }
  if (t < a.experts) start[t] = base_n + before_n;
  if (t < a.experts && n > 0u) {
    slots[3u * (base_s + before_s)] = t;
    slots[3u * (base_s + before_s) + 1u] = base_n + before_n;
    slots[3u * (base_s + before_s) + 2u] = n;
  }
  if (t == nt - 1u) {
    uint total = 0u;
    for (uint g = 0u; g < nt / 32u; ++g) total += part_s[g];
    nslots[0] = total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = t; p < a.pairs; p += nt) {
    const uint e = ids[p];
    uint pos = ERGO_NOWHERE;
    if (e >= a.first && e < a.last) {
      pos = start[e] + atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
      pairs[pos] = p;
    }
    where[p] = pos;
  }
}

// --- 8. MXFP4 Non-Gated ReLU^2 Experts (up_proj + down_proj) ---
struct XpArgs { uint K, N, topk, first; };

inline float4 ergo_fp4_quad(uint w16) {
  const float2 a = ergo_fp4_pair(w16 & 0xFFu);
  const float2 b = ergo_fp4_pair((w16 >> 8) & 0xFFu);
  return float4(a.x, a.y, b.x, b.y);
}

// Single-row fast path (n == 1 decode: stages full K in <= 16KB TG mem, 1 barrier, bfloat4 dot)
template <bool RELU2>
inline void ergo_mxfp4_xp_r1_impl(const device bfloat* X, const device uchar* Wp, const device uchar* Ws,
                                  const device uint* slots, const device uint* nslots, const device uint* pairs,
                                  device bfloat* out, constant XpArgs& a, threadgroup bfloat* xs,
                                  uint2 tg, uint t, uint sg, uint nsg, uint lane) {
  if (tg.y >= nslots[0]) return;
  const uint e = slots[3u * tg.y], first = slots[3u * tg.y + 1u];
  const uint local_e = e - a.first;
  const uint n = (tg.x * nsg + sg) * 4u + (lane >> 3);
  const uint c = lane & 7u;
  if (n >= a.N) return;

  const uint src_row = RELU2 ? (pairs[first] / a.topk) : first;
  const device uint4* src = (const device uint4*)(X + ulong(src_row) * a.K);
  threadgroup uint4* dst = (threadgroup uint4*)xs;
  const uint nt = nsg * 32u;
  for (uint i = t; i < a.K / 8u; i += nt) dst[i] = src[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong rowb = a.K >> 1, groups = a.K >> 5;
  const device uchar* wp = Wp + (ulong(local_e) * a.N + n) * rowb;
  const device uchar* ws = Ws + (ulong(local_e) * a.N + n) * groups;
  float acc = 0.0f;
  for (uint g = c; g < groups; g += 8u) {
    float p = 0.0f;
    for (uint h = 0u; h < 2u; ++h) {
      const uint2 q = *(const device uint2*)(wp + 16u * g + 8u * h);
      threadgroup const bfloat* x = xs + 32u * g + 16u * h;
      p += dot(float4(*(threadgroup const bfloat4*)(x + 0u)), ergo_fp4_quad(q.x & 0xFFFFu));
      p += dot(float4(*(threadgroup const bfloat4*)(x + 4u)), ergo_fp4_quad(q.x >> 16));
      p += dot(float4(*(threadgroup const bfloat4*)(x + 8u)), ergo_fp4_quad(q.y & 0xFFFFu));
      p += dot(float4(*(threadgroup const bfloat4*)(x + 12u)), ergo_fp4_quad(q.y >> 16));
    }
    acc = ergo_scaled_fma(p, ws[g], acc);
  }
  const float s = ergo_xtree8(acc);
  if (c == 0u) {
    if (RELU2) {
      const float v = max(float(bfloat(s)), 0.0f);
      out[ulong(first) * a.N + n] = bfloat(v * v);
    } else {
      out[ulong(first) * a.N + n] = bfloat(s);
    }
  }
}

// Multi-row K-tiled RP=8 path (16KB TG mem: 8 rows x 1024 bfloats = 32 MXFP4 blocks per K-tile).
// Includes a zero-overhead scalar fast path when an expert only receives 1 token (common in DSpark verify!).
constant constexpr uint ERGO_XP_KT = 1024u;

template <bool RELU2>
inline void ergo_mxfp4_xp_r8_impl(const device bfloat* X, const device uchar* Wp, const device uchar* Ws,
                                  const device uint* slots, const device uint* nslots, const device uint* pairs,
                                  device bfloat* out, constant XpArgs& a, threadgroup bfloat* xs,
                                  uint2 tg, uint t, uint sg, uint nsg, uint lane) {
  if (tg.y >= nslots[0]) return;
  const uint e = slots[3u * tg.y], first = slots[3u * tg.y + 1u], count = slots[3u * tg.y + 2u];
  const uint local_e = e - a.first;
  const uint n = (tg.x * nsg + sg) * 4u + (lane >> 3);
  const uint c = lane & 7u;
  if (n >= a.N) return;

  const ulong rowb = a.K >> 1, groups = a.K >> 5;
  const device uchar* wp = Wp + (ulong(local_e) * a.N + n) * rowb;
  const device uchar* ws = Ws + (ulong(local_e) * a.N + n) * groups;
  const uint nt = nsg * 32u;

  if (count == 1u) {
    // Fast scalar path for 1-hit experts during DSpark verify (zero RP=8 register/loop overhead!)
    const uint src_row = RELU2 ? (pairs[first] / a.topk) : first;
    const device uint4* src = (const device uint4*)(X + ulong(src_row) * a.K);
    threadgroup uint4* dst = (threadgroup uint4*)xs;
    float acc = 0.0f;
    for (uint k0 = 0u; k0 < a.K; k0 += ERGO_XP_KT) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint off8 = k0 >> 3;
      if (t < ERGO_XP_KT / 8u) dst[t] = src[off8 + t];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint g0 = k0 >> 5;
      for (uint gl = c; gl < ERGO_XP_KT / 32u; gl += 8u) {
        const uint g = g0 + gl;
        float p = 0.0f;
        for (uint h = 0u; h < 2u; ++h) {
          const uint2 q = *(const device uint2*)(wp + 16u * g + 8u * h);
          threadgroup const bfloat* x = xs + 32u * gl + 16u * h;
          p += dot(float4(*(threadgroup const bfloat4*)(x + 0u)), ergo_fp4_quad(q.x & 0xFFFFu));
          p += dot(float4(*(threadgroup const bfloat4*)(x + 4u)), ergo_fp4_quad(q.x >> 16));
          p += dot(float4(*(threadgroup const bfloat4*)(x + 8u)), ergo_fp4_quad(q.y & 0xFFFFu));
          p += dot(float4(*(threadgroup const bfloat4*)(x + 12u)), ergo_fp4_quad(q.y >> 16));
        }
        acc = ergo_scaled_fma(p, ws[g], acc);
      }
    }
    const float s = ergo_xtree8(acc);
    if (c == 0u) {
      if (RELU2) {
        const float v = max(float(bfloat(s)), 0.0f);
        out[ulong(first) * a.N + n] = bfloat(v * v);
      } else {
        out[ulong(first) * a.N + n] = bfloat(s);
      }
    }
    return;
  }

  for (uint r0 = 0u; r0 < count; r0 += 8u) {
    const uint rn = min(8u, count - r0);
    float acc[8];
    for (uint r = 0u; r < rn; ++r) acc[r] = 0.0f;
    for (uint k0 = 0u; k0 < a.K; k0 += ERGO_XP_KT) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint total_v = rn * (ERGO_XP_KT / 8u);
      for (uint idx = t; idx < total_v; idx += nt) {
        const uint r = idx >> 7;
        const uint j8 = idx & 127u;
        const uint src_row = RELU2 ? (pairs[first + r0 + r] / a.topk) : (first + r0 + r);
        ((threadgroup uint4*)xs)[idx] = ((const device uint4*)(X + ulong(src_row) * a.K + k0))[j8];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint g0 = k0 >> 5;
      for (uint gl = c; gl < ERGO_XP_KT / 32u; gl += 8u) {
        const uint g = g0 + gl;
        float p[8];
        for (uint r = 0u; r < rn; ++r) p[r] = 0.0f;
        for (uint h = 0u; h < 2u; ++h) {
          const uint2 q = *(const device uint2*)(wp + 16u * g + 8u * h);
          const float4 w0 = ergo_fp4_quad(q.x & 0xFFFFu);
          const float4 w1 = ergo_fp4_quad(q.x >> 16);
          const float4 w2 = ergo_fp4_quad(q.y & 0xFFFFu);
          const float4 w3 = ergo_fp4_quad(q.y >> 16);
          for (uint r = 0u; r < rn; ++r) {
            threadgroup const bfloat* x = xs + r * ERGO_XP_KT + 32u * gl + 16u * h;
            p[r] += dot(float4(*(threadgroup const bfloat4*)(x + 0u)), w0)
                  + dot(float4(*(threadgroup const bfloat4*)(x + 4u)), w1)
                  + dot(float4(*(threadgroup const bfloat4*)(x + 8u)), w2)
                  + dot(float4(*(threadgroup const bfloat4*)(x + 12u)), w3);
          }
        }
        const uchar sc = ws[g];
        for (uint r = 0u; r < rn; ++r) acc[r] = ergo_scaled_fma(p[r], sc, acc[r]);
      }
    }
    for (uint r = 0u; r < rn; ++r) {
      const float s = ergo_xtree8(acc[r]);
      if (c == 0u) {
        if (RELU2) {
          const float v = max(float(bfloat(s)), 0.0f);
          out[ulong(first + r0 + r) * a.N + n] = bfloat(v * v);
        } else {
          out[ulong(first + r0 + r) * a.N + n] = bfloat(s);
        }
      }
    }
  }
}

kernel void ergo_mxfp4_up_r1(const device bfloat* X [[buffer(0)]], const device uchar* Wp [[buffer(1)]],
                             const device uchar* Ws [[buffer(2)]], const device uint* slots [[buffer(3)]],
                             const device uint* nslots [[buffer(4)]], const device uint* pairs [[buffer(5)]],
                             device bfloat* out [[buffer(6)]], constant XpArgs& a [[buffer(7)]],
                             uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat xs[8192]; ergo_mxfp4_xp_r1_impl<true>(X, Wp, Ws, slots, nslots, pairs, out, a, xs, tg, t, sg, nsg, lane);
}

kernel void ergo_mxfp4_up_r8(const device bfloat* X [[buffer(0)]], const device uchar* Wp [[buffer(1)]],
                             const device uchar* Ws [[buffer(2)]], const device uint* slots [[buffer(3)]],
                             const device uint* nslots [[buffer(4)]], const device uint* pairs [[buffer(5)]],
                             device bfloat* out [[buffer(6)]], constant XpArgs& a [[buffer(7)]],
                             uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat xs[8 * ERGO_XP_KT]; ergo_mxfp4_xp_r8_impl<true>(X, Wp, Ws, slots, nslots, pairs, out, a, xs, tg, t, sg, nsg, lane);
}

kernel void ergo_mxfp4_down_r1(const device bfloat* X [[buffer(0)]], const device uchar* Wp [[buffer(1)]],
                               const device uchar* Ws [[buffer(2)]], const device uint* slots [[buffer(3)]],
                               const device uint* nslots [[buffer(4)]], const device uint* pairs [[buffer(5)]],
                               device bfloat* out [[buffer(6)]], constant XpArgs& a [[buffer(7)]],
                               uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat xs[4096]; ergo_mxfp4_xp_r1_impl<false>(X, Wp, Ws, slots, nslots, pairs, out, a, xs, tg, t, sg, nsg, lane);
}

kernel void ergo_mxfp4_down_r8(const device bfloat* X [[buffer(0)]], const device uchar* Wp [[buffer(1)]],
                               const device uchar* Ws [[buffer(2)]], const device uint* slots [[buffer(3)]],
                               const device uint* nslots [[buffer(4)]], const device uint* pairs [[buffer(5)]],
                               device bfloat* out [[buffer(6)]], constant XpArgs& a [[buffer(7)]],
                               uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat xs[8 * ERGO_XP_KT]; ergo_mxfp4_xp_r8_impl<false>(X, Wp, Ws, slots, nslots, pairs, out, a, xs, tg, t, sg, nsg, lane);
}

// --- 9. Per-Expert Output RMSNorm (ErgoExpertNorm) + Shared Expert RMSNorm + Weighted Combine ---
struct ExpNormArgs { uint width, topk, first, has_shared; float eps, pad0, pad1, pad2; };

// In-place RMSNorm on each active local expert output row p in [0..total_local_pairs)
// Grid: (max_pairs) threadgroups of 1024 threads; skips pairs beyond total active local pairs
kernel void ergo_expert_rms(device bfloat* xout [[buffer(0)]], const device uint* slots [[buffer(1)]],
                            const device uint* nslots [[buffer(2)]], const device uint* pairs [[buffer(3)]],
                            const device uint* tids [[buffer(4)]], const device float* scales [[buffer(5)]],
                            constant ExpNormArgs& a [[buffer(6)]],
                            uint pos [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint ns = nslots[0];
  if (ns == 0u) return;
  const uint total = slots[3u * (ns - 1u) + 1u] + slots[3u * (ns - 1u) + 2u];
  if (pos >= total) return;
  const uint e = tids[pairs[pos]] - a.first;
  device bfloat* row = xout + ulong(pos) * a.width;
  const device float* w = scales + ulong(e) * a.width;
  threadgroup float part[32];
  float sq = 0.0f;
  for (uint i = t; i < a.width; i += 1024u) {
    const float v = float(row[i]);
    sq = fma(v, v, sq);
  }
  const float rs = precise::rsqrt(ergo_tg_sum1024(sq, part, sg, lane) / float(a.width) + a.eps);
  for (uint i = t; i < a.width; i += 1024u) row[i] = bfloat(float(row[i]) * rs * w[i]);
}

// In-place RMSNorm on shared expert output [rows, width]
kernel void ergo_shared_rms(device bfloat* shared [[buffer(0)]], const device float* scale [[buffer(1)]],
                            constant NormArgs& a [[buffer(2)]],
                            uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[32];
  device bfloat* row = shared + ulong(r) * a.width;
  float sq = 0.0f;
  for (uint i = t; i < a.width; i += 1024u) {
    const float v = float(row[i]);
    sq = fma(v, v, sq);
  }
  const float rs = precise::rsqrt(ergo_tg_sum1024(sq, part, sg, lane) / float(a.width) + a.eps);
  for (uint i = t; i < a.width; i += 1024u) row[i] = bfloat(float(row[i]) * rs * scale[i]);
}

// Weighted sum of local routed experts (+ shared expert if owned) -> FP32 partial (or BF16 if prefill)
struct CombineArgs { uint rows, width, topk, has_shared; };

kernel void ergo_moe_partial_f32(device float* dst [[buffer(0)]], const device bfloat* xout [[buffer(1)]],
                                 const device uint* where [[buffer(2)]], const device float* tw [[buffer(3)]],
                                 const device bfloat* shared [[buffer(4)]], constant CombineArgs& a [[buffer(5)]],
                                 uint2 p [[thread_position_in_grid]]) {
  if (p.x >= a.width || p.y >= a.rows) return;
  const ulong r = p.y;
  float acc = 0.0f;
  for (uint k = 0u; k < a.topk; ++k) {
    const uint pos = where[r * a.topk + k];
    if (pos != ERGO_NOWHERE) acc = fma(tw[r * a.topk + k], float(xout[ulong(pos) * a.width + p.x]), acc);
  }
  if (a.has_shared != 0u) acc += float(shared[r * a.width + p.x]);
  dst[r * a.width + p.x] = acc;
}

kernel void ergo_moe_partial_bf16(device bfloat* dst [[buffer(0)]], const device bfloat* xout [[buffer(1)]],
                                  const device uint* where [[buffer(2)]], const device float* tw [[buffer(3)]],
                                  const device bfloat* shared [[buffer(4)]], constant CombineArgs& a [[buffer(5)]],
                                  uint2 p [[thread_position_in_grid]]) {
  if (p.x >= a.width || p.y >= a.rows) return;
  const ulong r = p.y;
  float acc = 0.0f;
  for (uint k = 0u; k < a.topk; ++k) {
    const uint pos = where[r * a.topk + k];
    if (pos != ERGO_NOWHERE) acc = fma(tw[r * a.topk + k], float(xout[ulong(pos) * a.width + p.x]), acc);
  }
  if (a.has_shared != 0u) acc += float(shared[r * a.width + p.x]);
  dst[r * a.width + p.x] = bfloat(acc);
}

// --- 10. Fused All-Reduce (coherent(system) spin) + Sandwich Post-Norm + Residual Gate + Next Pre-Norm ---
struct GateArgs { uint rows, width, x, has_next; float eps, pad0, pad1, pad2; };

#pragma METAL internals : enable
#ifndef __METAL_MEMORY_SCOPE_SYSTEM__
#define __METAL_MEMORY_SCOPE_SYSTEM__ 3
#endif
namespace metal {
constexpr constant metal::thread_scope thread_scope_system = static_cast<thread_scope>(__METAL_MEMORY_SCOPE_SYSTEM__);
}

// Thread 0 posts exchange x and polls until the peer's part has landed. The flag is written by the link (not by
// this GPU) while the kernel runs: it is read as system-coherent memory behind a system-scope fence, or the GPU
// keeps the value it first saw (MLX's fence_wait does the same).
inline void ergo_pair_post_wait(volatile coherent(system) device uint* sync,
                                volatile coherent(system) device uint* flag, uint x, uint t) {
  if (t != 0u) return;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system);
  sync[ERGO_POSTED] = x;
  uint polls = 0u;
  while (true) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system);
    if (int(flag[0] - x) >= 0) break;
    if (++polls > 200000000u) {
      sync[ERGO_GAVE_UP] = sync[ERGO_GAVE_UP] + 1u;
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system);
      return;
    }
  }
}

// Single-Mac version (no RDMA): branch_in (F32) -> post_norm -> residual gate -> resid += -> next pre_norm (BF16)
kernel void ergo_local_gate_norm(const device float* branch [[buffer(0)]],
                                 const device float* post_w [[buffer(1)]],
                                 const device float* gates [[buffer(2)]],     // [2, width]: branch_gate, residual_gate
                                 device float* resid [[buffer(3)]],
                                 const device float* next_w [[buffer(4)]],    // optional next pre-norm weight
                                 device bfloat* next_x [[buffer(5)]],
                                 constant GateArgs& a [[buffer(6)]],
                                 uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[32];
  const device float* br = branch + ulong(r) * a.width;
  device float* hr = resid + ulong(r) * a.width;
  const device float* bg = gates;
  const device float* rg = gates + a.width;

  // 1. RMSNorm(branch)
  float sq1 = 0.0f;
  for (uint i = t; i < a.width; i += 1024u) { const float v = br[i]; sq1 = fma(v, v, sq1); }
  const float rs1 = precise::rsqrt(ergo_tg_sum1024(sq1, part, sg, lane) / float(a.width) + a.eps);

  // 2. Residual gate update + accumulate sq2 for next pre-norm
  float sq2 = 0.0f;
  for (uint i = t; i < a.width; i += 1024u) {
    const float bn = br[i] * rs1 * post_w[i];
    const float hv = fma(bg[i], bn, rg[i] * hr[i]);
    hr[i] = hv;
    sq2 = fma(hv, hv, sq2);
  }
  if (a.has_next != 0u) {
    const float rs2 = precise::rsqrt(ergo_tg_sum1024(sq2, part, sg, lane) / float(a.width) + a.eps);
    device bfloat* yr = next_x + ulong(r) * a.width;
    for (uint i = t; i < a.width; i += 1024u) yr[i] = bfloat(hr[i] * rs2 * next_w[i]);
  }
}

// 2-Mac TP/EP spin-wait version (F32 payload): zero encoder breaks, bit-identical across ranks!
kernel void ergo_pair_gate_norm_spin(volatile coherent(system) device uint* sync [[buffer(0)]],
                                     volatile coherent(system) device uint* flag [[buffer(1)]],
                                     const device float* mine [[buffer(2)]],
                                     volatile coherent(system) device uint* peer [[buffer(3)]],
                                     const device float* post_w [[buffer(4)]],
                                     const device float* gates [[buffer(5)]],
                                     device float* resid [[buffer(6)]],
                                     const device float* next_w [[buffer(7)]],
                                     device bfloat* next_x [[buffer(8)]],
                                     constant GateArgs& a [[buffer(9)]],
                                     uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[32];
  ergo_pair_post_wait(sync, flag, a.x, t);
  threadgroup_barrier(mem_flags::mem_device);
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system);

  device float* hr = resid + ulong(r) * a.width;
  const device float* bg = gates;
  const device float* rg = gates + a.width;

  // Pass 1: sum partials + compute RMS of summed branch
  float sq1 = 0.0f;
  for (uint i = t; i < a.width; i += 1024u) {
    const ulong at = ulong(r) * a.width + i;
    const float o = as_type<float>(peer[at]);
    const float s = (ERGO_TP_RANK == 0u) ? (mine[at] + o) : (o + mine[at]);
    sq1 = fma(s, s, sq1);
  }
  const float rs1 = precise::rsqrt(ergo_tg_sum1024(sq1, part, sg, lane) / float(a.width) + a.eps);

  // Pass 2: post_norm + residual gate + next pre_norm RMS
  float sq2 = 0.0f;
  for (uint i = t; i < a.width; i += 1024u) {
    const ulong at = ulong(r) * a.width + i;
    const float o = as_type<float>(peer[at]);
    const float s = (ERGO_TP_RANK == 0u) ? (mine[at] + o) : (o + mine[at]);
    const float bn = s * rs1 * post_w[i];
    const float hv = fma(bg[i], bn, rg[i] * hr[i]);
    hr[i] = hv;
    sq2 = fma(hv, hv, sq2);
  }
  if (a.has_next != 0u) {
    const float rs2 = precise::rsqrt(ergo_tg_sum1024(sq2, part, sg, lane) / float(a.width) + a.eps);
    device bfloat* yr = next_x + ulong(r) * a.width;
    for (uint i = t; i < a.width; i += 1024u) yr[i] = bfloat(hr[i] * rs2 * next_w[i]);
  }
}

// 2-Mac TP/EP spin-wait version (BF16 payload for fast prefill chunks, halves RDMA bytes)
kernel void ergo_pair_gate_norm_spin_bf16(volatile coherent(system) device uint* sync [[buffer(0)]],
                                          volatile coherent(system) device uint* flag [[buffer(1)]],
                                          const device ushort* mine [[buffer(2)]],
                                          volatile coherent(system) device uint* peer [[buffer(3)]],
                                          const device float* post_w [[buffer(4)]],
                                          const device float* gates [[buffer(5)]],
                                          device float* resid [[buffer(6)]],
                                          const device float* next_w [[buffer(7)]],
                                          device bfloat* next_x [[buffer(8)]],
                                          constant GateArgs& a [[buffer(9)]],
                                          uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[32];
  ergo_pair_post_wait(sync, flag, a.x, t);
  threadgroup_barrier(mem_flags::mem_device);
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system);

  device float* hr = resid + ulong(r) * a.width;
  const device float* bg = gates;
  const device float* rg = gates + a.width;

  float sq1 = 0.0f;
  for (uint i = t; i < a.width; i += 1024u) {
    const ulong at = ulong(r) * a.width + i;
    const uint pw = peer[at >> 1];
    const float m = ergo_bf16_bits(uint(mine[at]));
    const float o = ergo_bf16_bits((pw >> ((at & 1u) * 16u)) & 0xFFFFu);
    const float s = (ERGO_TP_RANK == 0u) ? (m + o) : (o + m);
    sq1 = fma(s, s, sq1);
  }
  const float rs1 = precise::rsqrt(ergo_tg_sum1024(sq1, part, sg, lane) / float(a.width) + a.eps);

  float sq2 = 0.0f;
  for (uint i = t; i < a.width; i += 1024u) {
    const ulong at = ulong(r) * a.width + i;
    const uint pw = peer[at >> 1];
    const float m = ergo_bf16_bits(uint(mine[at]));
    const float o = ergo_bf16_bits((pw >> ((at & 1u) * 16u)) & 0xFFFFu);
    const float s = (ERGO_TP_RANK == 0u) ? (m + o) : (o + m);
    const float bn = s * rs1 * post_w[i];
    const float hv = fma(bg[i], bn, rg[i] * hr[i]);
    hr[i] = hv;
    sq2 = fma(hv, hv, sq2);
  }
  if (a.has_next != 0u) {
    const float rs2 = precise::rsqrt(ergo_tg_sum1024(sq2, part, sg, lane) / float(a.width) + a.eps);
    device bfloat* yr = next_x + ulong(r) * a.width;
    for (uint i = t; i < a.width; i += 1024u) yr[i] = bfloat(hr[i] * rs2 * next_w[i]);
  }
}

// Broadcast F32 embeddings from Rank 0 -> Rank 1 at layer 0 (saves 8 GiB tok_embeddings on Mac B!)
kernel void ergo_pair_bcast_embed(volatile coherent(system) device uint* sync [[buffer(0)]],
                                  volatile coherent(system) device uint* flag [[buffer(1)]],
                                  const device float* mine [[buffer(2)]],
                                  volatile coherent(system) device uint* peer [[buffer(3)]],
                                  device float* resid [[buffer(4)]],
                                  const device float* norm0_w [[buffer(5)]],
                                  device bfloat* x0 [[buffer(6)]],
                                  constant GateArgs& a [[buffer(7)]],
                                  uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[32];
  ergo_pair_post_wait(sync, flag, a.x, t);
  threadgroup_barrier(mem_flags::mem_device);
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system);
  device float* hr = resid + ulong(r) * a.width;
  float sq = 0.0f;
  for (uint i = t; i < a.width; i += 1024u) {
    const ulong at = ulong(r) * a.width + i;
    const float v = (ERGO_TP_RANK == 0u) ? mine[at] : as_type<float>(peer[at]);
    hr[i] = v;
    sq = fma(v, v, sq);
  }
  const float rs = precise::rsqrt(ergo_tg_sum1024(sq, part, sg, lane) / float(a.width) + a.eps);
  device bfloat* yr = x0 + ulong(r) * a.width;
  for (uint i = t; i < a.width; i += 1024u) yr[i] = bfloat(hr[i] * rs * norm0_w[i]);
}


// Non-spinning SharedEvent versions (used for prefill n > 16 after cb.signal/cb.waitFor -> full GPU L2 flush & zero spin!)
kernel void ergo_pair_gate_norm_ev(const device float* mine [[buffer(0)]],
                                   const device float* peer [[buffer(1)]],
                                   const device float* post_w [[buffer(2)]],
                                   const device float* gates [[buffer(3)]],
                                   device float* resid [[buffer(4)]],
                                   const device float* next_w [[buffer(5)]],
                                   device bfloat* next_x [[buffer(6)]],
                                   constant GateArgs& a [[buffer(7)]],
                                   uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[32];
  device float* hr = resid + ulong(r) * a.width;
  const device float* bg = gates;
  const device float* rg = gates + a.width;

  float sq1 = 0.0f;
  for (uint i = t; i < a.width; i += 1024u) {
    const ulong at = ulong(r) * a.width + i;
    const float s = (ERGO_TP_RANK == 0u) ? (mine[at] + peer[at]) : (peer[at] + mine[at]);
    sq1 = fma(s, s, sq1);
  }
  const float rs1 = precise::rsqrt(ergo_tg_sum1024(sq1, part, sg, lane) / float(a.width) + a.eps);

  float sq2 = 0.0f;
  for (uint i = t; i < a.width; i += 1024u) {
    const ulong at = ulong(r) * a.width + i;
    const float s = (ERGO_TP_RANK == 0u) ? (mine[at] + peer[at]) : (peer[at] + mine[at]);
    const float bn = s * rs1 * post_w[i];
    const float hv = fma(bg[i], bn, rg[i] * hr[i]);
    hr[i] = hv;
    sq2 = fma(hv, hv, sq2);
  }
  if (a.has_next != 0u) {
    const float rs2 = precise::rsqrt(ergo_tg_sum1024(sq2, part, sg, lane) / float(a.width) + a.eps);
    device bfloat* yr = next_x + ulong(r) * a.width;
    for (uint i = t; i < a.width; i += 1024u) yr[i] = bfloat(hr[i] * rs2 * next_w[i]);
  }
}

kernel void ergo_pair_gate_norm_ev_bf16(const device ushort* mine [[buffer(0)]],
                                        const device ushort* peer [[buffer(1)]],
                                        const device float* post_w [[buffer(2)]],
                                        const device float* gates [[buffer(3)]],
                                        device float* resid [[buffer(4)]],
                                        const device float* next_w [[buffer(5)]],
                                        device bfloat* next_x [[buffer(6)]],
                                        constant GateArgs& a [[buffer(7)]],
                                        uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[32];
  device float* hr = resid + ulong(r) * a.width;
  const device float* bg = gates;
  const device float* rg = gates + a.width;

  float sq1 = 0.0f;
  for (uint i = t; i < a.width; i += 1024u) {
    const ulong at = ulong(r) * a.width + i;
    const float m = ergo_bf16_bits(uint(mine[at]));
    const float o = ergo_bf16_bits(uint(peer[at]));
    const float s = (ERGO_TP_RANK == 0u) ? (m + o) : (o + m);
    sq1 = fma(s, s, sq1);
  }
  const float rs1 = precise::rsqrt(ergo_tg_sum1024(sq1, part, sg, lane) / float(a.width) + a.eps);

  float sq2 = 0.0f;
  for (uint i = t; i < a.width; i += 1024u) {
    const ulong at = ulong(r) * a.width + i;
    const float m = ergo_bf16_bits(uint(mine[at]));
    const float o = ergo_bf16_bits(uint(peer[at]));
    const float s = (ERGO_TP_RANK == 0u) ? (m + o) : (o + m);
    const float bn = s * rs1 * post_w[i];
    const float hv = fma(bg[i], bn, rg[i] * hr[i]);
    hr[i] = hv;
    sq2 = fma(hv, hv, sq2);
  }
  if (a.has_next != 0u) {
    const float rs2 = precise::rsqrt(ergo_tg_sum1024(sq2, part, sg, lane) / float(a.width) + a.eps);
    device bfloat* yr = next_x + ulong(r) * a.width;
    for (uint i = t; i < a.width; i += 1024u) yr[i] = bfloat(hr[i] * rs2 * next_w[i]);
  }
}

kernel void ergo_pair_bcast_embed_ev(const device float* mine [[buffer(0)]],
                                     const device float* peer [[buffer(1)]],
                                     device float* resid [[buffer(2)]],
                                     const device float* norm0_w [[buffer(3)]],
                                     device bfloat* x0 [[buffer(4)]],
                                     constant GateArgs& a [[buffer(5)]],
                                     uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[32];
  device float* hr = resid + ulong(r) * a.width;
  float sq = 0.0f;
  for (uint i = t; i < a.width; i += 1024u) {
    const ulong at = ulong(r) * a.width + i;
    const float v = (ERGO_TP_RANK == 0u) ? mine[at] : peer[at];
    hr[i] = v;
    sq = fma(v, v, sq);
  }
  const float rs = precise::rsqrt(ergo_tg_sum1024(sq, part, sg, lane) / float(a.width) + a.eps);
  device bfloat* yr = x0 + ulong(r) * a.width;
  for (uint i = t; i < a.width; i += 1024u) yr[i] = bfloat(hr[i] * rs * norm0_w[i]);
}


// Full-range E8M0 scale multiplier matching ergo_fp4_pair 2^-14 pre-scaling
inline float ergo_e8m0_mult(uchar e) {
  if (e - 1u < 240u) return ergo_e8m0(e);
  if (e == 255u) return NAN;
  const int d = int(e) - 127, d1 = d / 2;
  return 16384.0f * as_type<float>(uint(d1 + 127) << 23) * as_type<float>(uint(d - d1 + 127) << 23);
}

// Fast KT=2048 RP=4 kernel for DSpark small verify batches (n = 2..4 -> 2x fewer TG barriers!)
constant constexpr uint ERGO_XP_KT4 = 2048u;
template <bool RELU2>
inline void ergo_mxfp4_xp_r4_impl(const device bfloat* X, const device uchar* Wp, const device uchar* Ws,
                                  const device uint* slots, const device uint* nslots, const device uint* pairs,
                                  device bfloat* out, constant XpArgs& a, threadgroup bfloat* xs,
                                  uint2 tg, uint t, uint sg, uint nsg, uint lane) {
  if (tg.y >= nslots[0]) return;
  const uint e = slots[3u * tg.y], first = slots[3u * tg.y + 1u], count = slots[3u * tg.y + 2u];
  const uint local_e = e - a.first;
  const uint n = (tg.x * nsg + sg) * 4u + (lane >> 3);
  const uint c = lane & 7u;
  if (n >= a.N) return;

  const ulong rowb = a.K >> 1, groups = a.K >> 5;
  const device uchar* wp = Wp + (ulong(local_e) * a.N + n) * rowb;
  const device uchar* ws = Ws + (ulong(local_e) * a.N + n) * groups;
  const uint nt = nsg * 32u;

  if (count == 1u) {
    const uint src_row = RELU2 ? (pairs[first] / a.topk) : first;
    const device uint4* src = (const device uint4*)(X + ulong(src_row) * a.K);
    threadgroup uint4* dst = (threadgroup uint4*)xs;
    for (uint i = t; i < a.K / 8u; i += nt) dst[i] = src[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc = 0.0f;
    for (uint g = c; g < groups; g += 8u) {
      float p = 0.0f;
      for (uint h = 0u; h < 2u; ++h) {
        const uint2 q = *(const device uint2*)(wp + 16u * g + 8u * h);
        threadgroup const bfloat* x = xs + 32u * g + 16u * h;
        p += dot(float4(*(threadgroup const bfloat4*)(x + 0u)), ergo_fp4_quad(q.x & 0xFFFFu));
        p += dot(float4(*(threadgroup const bfloat4*)(x + 4u)), ergo_fp4_quad(q.x >> 16));
        p += dot(float4(*(threadgroup const bfloat4*)(x + 8u)), ergo_fp4_quad(q.y & 0xFFFFu));
        p += dot(float4(*(threadgroup const bfloat4*)(x + 12u)), ergo_fp4_quad(q.y >> 16));
      }
      acc = ergo_scaled_fma(p, ws[g], acc);
    }
    const float s = ergo_xtree8(acc);
    if (c == 0u) {
      if (RELU2) { const float v = max(float(bfloat(s)), 0.0f); out[ulong(first) * a.N + n] = bfloat(v * v); }
      else out[ulong(first) * a.N + n] = bfloat(s);
    }
    return;
  }

  for (uint r0 = 0u; r0 < count; r0 += 4u) {
    const uint rn = min(4u, count - r0);
    float acc[4];
    for (uint r = 0u; r < rn; ++r) acc[r] = 0.0f;
    for (uint k0 = 0u; k0 < a.K; k0 += ERGO_XP_KT4) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint total_v = rn * (ERGO_XP_KT4 / 8u);
      for (uint idx = t; idx < total_v; idx += nt) {
        const uint r = idx >> 8;
        const uint j8 = idx & 255u;
        const uint src_row = RELU2 ? (pairs[first + r0 + r] / a.topk) : (first + r0 + r);
        ((threadgroup uint4*)xs)[idx] = ((const device uint4*)(X + ulong(src_row) * a.K + k0))[j8];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint g0 = k0 >> 5;
      for (uint gl = c; gl < ERGO_XP_KT4 / 32u; gl += 8u) {
        const uint g = g0 + gl;
        float p[4];
        for (uint r = 0u; r < rn; ++r) p[r] = 0.0f;
        for (uint h = 0u; h < 2u; ++h) {
          const uint2 q = *(const device uint2*)(wp + 16u * g + 8u * h);
          const float4 w0 = ergo_fp4_quad(q.x & 0xFFFFu);
          const float4 w1 = ergo_fp4_quad(q.x >> 16);
          const float4 w2 = ergo_fp4_quad(q.y & 0xFFFFu);
          const float4 w3 = ergo_fp4_quad(q.y >> 16);
          for (uint r = 0u; r < rn; ++r) {
            threadgroup const bfloat* x = xs + r * ERGO_XP_KT4 + 32u * gl + 16u * h;
            p[r] += dot(float4(*(threadgroup const bfloat4*)(x + 0u)), w0)
                  + dot(float4(*(threadgroup const bfloat4*)(x + 4u)), w1)
                  + dot(float4(*(threadgroup const bfloat4*)(x + 8u)), w2)
                  + dot(float4(*(threadgroup const bfloat4*)(x + 12u)), w3);
          }
        }
        const uchar sc = ws[g];
        for (uint r = 0u; r < rn; ++r) acc[r] = ergo_scaled_fma(p[r], sc, acc[r]);
      }
    }
    for (uint r = 0u; r < rn; ++r) {
      const float s = ergo_xtree8(acc[r]);
      if (c == 0u) {
        if (RELU2) { const float v = max(float(bfloat(s)), 0.0f); out[ulong(first + r0 + r) * a.N + n] = bfloat(v * v); }
        else out[ulong(first + r0 + r) * a.N + n] = bfloat(s);
      }
    }
  }
}

kernel void ergo_mxfp4_up_r4(const device bfloat* X [[buffer(0)]], const device uchar* Wp [[buffer(1)]],
                             const device uchar* Ws [[buffer(2)]], const device uint* slots [[buffer(3)]],
                             const device uint* nslots [[buffer(4)]], const device uint* pairs [[buffer(5)]],
                             device bfloat* out [[buffer(6)]], constant XpArgs& a [[buffer(7)]],
                             uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat xs[4 * ERGO_XP_KT4]; ergo_mxfp4_xp_r4_impl<true>(X, Wp, Ws, slots, nslots, pairs, out, a, xs, tg, t, sg, nsg, lane);
}

kernel void ergo_mxfp4_down_r4(const device bfloat* X [[buffer(0)]], const device uchar* Wp [[buffer(1)]],
                               const device uchar* Ws [[buffer(2)]], const device uint* slots [[buffer(3)]],
                               const device uint* nslots [[buffer(4)]], const device uint* pairs [[buffer(5)]],
                               device bfloat* out [[buffer(6)]], constant XpArgs& a [[buffer(7)]],
                               uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat xs[4 * ERGO_XP_KT4]; ergo_mxfp4_xp_r4_impl<false>(X, Wp, Ws, slots, nslots, pairs, out, a, xs, tg, t, sg, nsg, lane);
}

// Hardware Tensor-Core MXFP4 MoE GEMM for Prefill (n > 16):
// 32 rows x 64 cols per TG, BK = 32 (exact 1 MXFP4 E8M0 block!), 4 simdgroups (128 threads), 15.9 KB TG mem!
template <bool RELU2>
inline void ergo_mxfp4_mma_impl(const device bfloat* X, const device uchar* Wp, const device uchar* Ws,
                                const device uint* slots, const device uint* nslots, const device uint* pairs,
                                device bfloat* out, constant XpArgs& a,
                                threadgroup bfloat* xs, threadgroup bfloat* ws, threadgroup float* ys,
                                uint2 tg, uint tid, uint sg) {
  if (tg.y >= nslots[0]) return;
  const uint e = slots[3u * tg.y], first = slots[3u * tg.y + 1u], count = slots[3u * tg.y + 2u];
  const uint local_e = e - a.first;
  const uint n0 = tg.x * 64u;
  if (n0 >= a.N) return;

  constexpr uint BK = 32u, LD = 40u;
  const uint sn = sg >> 1, sr = sg & 1u;
  const ulong rowb = a.K >> 1, groups = a.K >> 5;
  const uint ln = tid >> 1, h = tid & 1u;
  const uint gn = n0 + ln;
  const device uchar* wp_row = Wp + (ulong(local_e) * a.N + min(gn, a.N - 1u)) * rowb;
  const device uchar* ws_row = Ws + (ulong(local_e) * a.N + min(gn, a.N - 1u)) * groups;

  for (uint r0 = 0u; r0 < count; r0 += 32u) {
    const uint rn = min(32u, count - r0);
    simdgroup_float8x8 acc[2][4];
    for (uint i = 0u; i < 2u; ++i)
      for (uint j = 0u; j < 4u; ++j) acc[i][j] = simdgroup_float8x8(0.0f);

    for (uint g = 0u; g < groups; ++g) {
      const uint k0 = g << 5;
      {
        const uint lr = tid >> 2, lc = (tid & 3u) * 8u;
        if (lr < rn) {
          const uint src_row = RELU2 ? (pairs[first + r0 + lr] / a.topk) : (first + r0 + lr);
          *(threadgroup uint4*)(xs + lr * LD + lc) = *(const device uint4*)(X + ulong(src_row) * a.K + k0 + lc);
        } else {
          *(threadgroup uint4*)(xs + lr * LD + lc) = uint4(0u);
        }
      }
      if (gn < a.N) {
        const uint2 q = *(const device uint2*)(wp_row + 16u * g + 8u * h);
        const float sc = ergo_e8m0_mult(ws_row[g]);
        threadgroup bfloat* wd = ws + ln * LD + 16u * h;
        *(threadgroup bfloat4*)(wd + 0u)  = bfloat4(ergo_fp4_quad(q.x & 0xFFFFu) * sc);
        *(threadgroup bfloat4*)(wd + 4u)  = bfloat4(ergo_fp4_quad(q.x >> 16) * sc);
        *(threadgroup bfloat4*)(wd + 8u)  = bfloat4(ergo_fp4_quad(q.y & 0xFFFFu) * sc);
        *(threadgroup bfloat4*)(wd + 12u) = bfloat4(ergo_fp4_quad(q.y >> 16) * sc);
      } else {
        threadgroup bfloat* wd = ws + ln * LD + 16u * h;
        *(threadgroup uint4*)(wd + 0u) = uint4(0u);
        *(threadgroup uint4*)(wd + 8u) = uint4(0u);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint kk = 0u; kk < BK; kk += 8u) {
        simdgroup_bfloat8x8 xa[2], wb[4];
        for (uint i = 0u; i < 2u; ++i) simdgroup_load(xa[i], xs + (sr * 16u + i * 8u) * LD + kk, LD);
        for (uint j = 0u; j < 4u; ++j) simdgroup_load(wb[j], ws + (sn * 32u + j * 8u) * LD + kk, LD, ulong2(0, 0), true);
        for (uint i = 0u; i < 2u; ++i)
          for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[i][j], xa[i], wb[j], acc[i][j]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < 2u; ++i)
      for (uint j = 0u; j < 4u; ++j)
        simdgroup_store(acc[i][j], ys + (sr * 16u + i * 8u) * 64u + (sn * 32u + j * 8u), 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
      const uint lr = idx >> 6, cn = idx & 63u;
      const uint on = n0 + cn;
      if (lr < rn && on < a.N) {
        const float s = ys[idx];
        if (RELU2) {
          const float v = max(float(bfloat(s)), 0.0f);
          out[ulong(first + r0 + lr) * a.N + on] = bfloat(v * v);
        } else {
          out[ulong(first + r0 + lr) * a.N + on] = bfloat(s);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void ergo_mxfp4_up_mma(const device bfloat* X [[buffer(0)]], const device uchar* Wp [[buffer(1)]],
                              const device uchar* Ws [[buffer(2)]], const device uint* slots [[buffer(3)]],
                              const device uint* nslots [[buffer(4)]], const device uint* pairs [[buffer(5)]],
                              device bfloat* out [[buffer(6)]], constant XpArgs& a [[buffer(7)]],
                              uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat xs[32 * 40], ws[64 * 40]; threadgroup float ys[32 * 64];
  ergo_mxfp4_mma_impl<true>(X, Wp, Ws, slots, nslots, pairs, out, a, xs, ws, ys, tg, tid, sg);
}

kernel void ergo_mxfp4_down_mma(const device bfloat* X [[buffer(0)]], const device uchar* Wp [[buffer(1)]],
                                const device uchar* Ws [[buffer(2)]], const device uint* slots [[buffer(3)]],
                                const device uint* nslots [[buffer(4)]], const device uint* pairs [[buffer(5)]],
                                device bfloat* out [[buffer(6)]], constant XpArgs& a [[buffer(7)]],
                                uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat xs[32 * 40], ws[64 * 40]; threadgroup float ys[32 * 64];
  ergo_mxfp4_mma_impl<false>(X, Wp, Ws, slots, nslots, pairs, out, a, xs, ws, ys, tg, tid, sg);
}

// --- 11. Fast GPU Argmax over FP32 logits [rows, vocab] -> u32 [rows] ---
struct ArgmaxArgs { uint rows, vocab; };
kernel void ergo_argmax_f32(const device float* logits [[buffer(0)]], device uint* out_ids [[buffer(1)]],
                            constant ArgmaxArgs& a [[buffer(2)]],
                            uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float bv[32];
  threadgroup uint bi[32];
  const device float* row = logits + ulong(r) * a.vocab;
  float best = -INFINITY;
  uint idx = 0u;
  for (uint i = t; i < a.vocab; i += 1024u) {
    const float v = row[i];
    if (v > best) { best = v; idx = i; }
  }
  for (ushort o = 16; o > 0; o >>= 1) {
    const float ov = simd_shuffle_xor(best, o);
    const uint oi = simd_shuffle_xor(idx, o);
    if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
  }
  if (lane == 0u) { bv[sg] = best; bi[sg] = idx; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float gb = bv[lane];
    uint gi = bi[lane];
    for (ushort o = 16; o > 0; o >>= 1) {
      const float ov = simd_shuffle_xor(gb, o);
      const uint oi = simd_shuffle_xor(gi, o);
      if (ov > gb || (ov == gb && oi < gi)) { gb = ov; gi = oi; }
    }
    if (lane == 0u) out_ids[r] = gi;
  }
}

// --- 13. Zero-TG, Zero-Barrier Direct-L1 MXFP4 Decode/Verify Kernels ---
// For n=1..16 (especially DSpark verify where 86% of active experts have count==1!),
// reading X directly from L1 cache eliminates 16 KiB TG memory + 16 barriers -> full GPU occupancy!
template <bool RELU2>
inline void ergo_mxfp4_v1_impl(const device bfloat* X, const device uchar* Wp, const device uchar* Ws,
                               const device uint* slots, const device uint* nslots, const device uint* pairs,
                               device bfloat* out, constant XpArgs& a,
                               uint2 tg, uint sg, uint nsg, uint lane) {
  if (tg.y >= nslots[0]) return;
  const uint count = slots[3u * tg.y + 2u];
  if (count != 1u) return;
  const uint e = slots[3u * tg.y], first = slots[3u * tg.y + 1u];
  const uint local_e = e - a.first;
  const uint n = (tg.x * nsg + sg) * 4u + (lane >> 3);
  const uint c = lane & 7u;
  if (n >= a.N) return;

  const uint src_row = RELU2 ? (pairs[first] / a.topk) : first;
  const device bfloat* xr = X + ulong(src_row) * a.K;
  const ulong rowb = a.K >> 1, groups = a.K >> 5;
  const device uchar* wp = Wp + (ulong(local_e) * a.N + n) * rowb;
  const device uchar* ws = Ws + (ulong(local_e) * a.N + n) * groups;
  float acc = 0.0f;
  for (uint g = c; g < groups; g += 8u) {
    float p = 0.0f;
    const uint4 q = *(const device uint4*)(wp + 16u * g);
    const device bfloat* x = xr + 32u * g;
    p += dot(float4(*(const device bfloat4*)(x + 0u)), ergo_fp4_quad(q.x & 0xFFFFu));
    p += dot(float4(*(const device bfloat4*)(x + 4u)), ergo_fp4_quad(q.x >> 16));
    p += dot(float4(*(const device bfloat4*)(x + 8u)), ergo_fp4_quad(q.y & 0xFFFFu));
    p += dot(float4(*(const device bfloat4*)(x + 12u)), ergo_fp4_quad(q.y >> 16));
    p += dot(float4(*(const device bfloat4*)(x + 16u)), ergo_fp4_quad(q.z & 0xFFFFu));
    p += dot(float4(*(const device bfloat4*)(x + 20u)), ergo_fp4_quad(q.z >> 16));
    p += dot(float4(*(const device bfloat4*)(x + 24u)), ergo_fp4_quad(q.w & 0xFFFFu));
    p += dot(float4(*(const device bfloat4*)(x + 28u)), ergo_fp4_quad(q.w >> 16));
    acc = ergo_scaled_fma(p, ws[g], acc);
  }
  const float s = ergo_xtree8(acc);
  if (c == 0u) {
    if (RELU2) {
      const float v = max(float(bfloat(s)), 0.0f);
      out[ulong(first) * a.N + n] = bfloat(v * v);
    } else {
      out[ulong(first) * a.N + n] = bfloat(s);
    }
  }
}

template <bool RELU2>
inline void ergo_mxfp4_vm_impl(const device bfloat* X, const device uchar* Wp, const device uchar* Ws,
                               const device uint* slots, const device uint* nslots, const device uint* pairs,
                               device bfloat* out, constant XpArgs& a,
                               uint2 tg, uint sg, uint nsg, uint lane) {
  if (tg.y >= nslots[0]) return;
  const uint count = slots[3u * tg.y + 2u];
  if (count < 2u) return;
  const uint e = slots[3u * tg.y], first = slots[3u * tg.y + 1u];
  const uint local_e = e - a.first;
  const uint n = (tg.x * nsg + sg) * 4u + (lane >> 3);
  const uint c = lane & 7u;
  if (n >= a.N) return;

  const ulong rowb = a.K >> 1, groups = a.K >> 5;
  const device uchar* wp = Wp + (ulong(local_e) * a.N + n) * rowb;
  const device uchar* ws = Ws + (ulong(local_e) * a.N + n) * groups;

  for (uint r0 = 0u; r0 < count; r0 += 4u) {
    const uint rn = min(4u, count - r0);
    const device bfloat* xr[4];
    for (uint r = 0u; r < rn; ++r) {
      const uint sr = RELU2 ? (pairs[first + r0 + r] / a.topk) : (first + r0 + r);
      xr[r] = X + ulong(sr) * a.K;
    }
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint g = c; g < groups; g += 8u) {
      const uint4 q = *(const device uint4*)(wp + 16u * g);
      const float4 w0 = ergo_fp4_quad(q.x & 0xFFFFu);
      const float4 w1 = ergo_fp4_quad(q.x >> 16);
      const float4 w2 = ergo_fp4_quad(q.y & 0xFFFFu);
      const float4 w3 = ergo_fp4_quad(q.y >> 16);
      const float4 w4 = ergo_fp4_quad(q.z & 0xFFFFu);
      const float4 w5 = ergo_fp4_quad(q.z >> 16);
      const float4 w6 = ergo_fp4_quad(q.w & 0xFFFFu);
      const float4 w7 = ergo_fp4_quad(q.w >> 16);
      const uchar sc = ws[g];
      for (uint r = 0u; r < rn; ++r) {
        const device bfloat* x = xr[r] + 32u * g;
        float p = dot(float4(*(const device bfloat4*)(x + 0u)), w0)
                + dot(float4(*(const device bfloat4*)(x + 4u)), w1)
                + dot(float4(*(const device bfloat4*)(x + 8u)), w2)
                + dot(float4(*(const device bfloat4*)(x + 12u)), w3)
                + dot(float4(*(const device bfloat4*)(x + 16u)), w4)
                + dot(float4(*(const device bfloat4*)(x + 20u)), w5)
                + dot(float4(*(const device bfloat4*)(x + 24u)), w6)
                + dot(float4(*(const device bfloat4*)(x + 28u)), w7);
        acc[r] = ergo_scaled_fma(p, sc, acc[r]);
      }
    }
    for (uint r = 0u; r < rn; ++r) {
      const float s = ergo_xtree8(acc[r]);
      if (c == 0u) {
        if (RELU2) {
          const float v = max(float(bfloat(s)), 0.0f);
          out[ulong(first + r0 + r) * a.N + n] = bfloat(v * v);
        } else {
          out[ulong(first + r0 + r) * a.N + n] = bfloat(s);
        }
      }
    }
  }
}

kernel void ergo_mxfp4_up_v1(const device bfloat* X [[buffer(0)]], const device uchar* Wp [[buffer(1)]],
                             const device uchar* Ws [[buffer(2)]], const device uint* slots [[buffer(3)]],
                             const device uint* nslots [[buffer(4)]], const device uint* pairs [[buffer(5)]],
                             device bfloat* out [[buffer(6)]], constant XpArgs& a [[buffer(7)]],
                             uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  ergo_mxfp4_v1_impl<true>(X, Wp, Ws, slots, nslots, pairs, out, a, tg, sg, nsg, lane);
}
kernel void ergo_mxfp4_down_v1(const device bfloat* X [[buffer(0)]], const device uchar* Wp [[buffer(1)]],
                               const device uchar* Ws [[buffer(2)]], const device uint* slots [[buffer(3)]],
                               const device uint* nslots [[buffer(4)]], const device uint* pairs [[buffer(5)]],
                               device bfloat* out [[buffer(6)]], constant XpArgs& a [[buffer(7)]],
                               uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                               uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  ergo_mxfp4_v1_impl<false>(X, Wp, Ws, slots, nslots, pairs, out, a, tg, sg, nsg, lane);
}
kernel void ergo_mxfp4_up_vm(const device bfloat* X [[buffer(0)]], const device uchar* Wp [[buffer(1)]],
                             const device uchar* Ws [[buffer(2)]], const device uint* slots [[buffer(3)]],
                             const device uint* nslots [[buffer(4)]], const device uint* pairs [[buffer(5)]],
                             device bfloat* out [[buffer(6)]], constant XpArgs& a [[buffer(7)]],
                             uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  ergo_mxfp4_vm_impl<true>(X, Wp, Ws, slots, nslots, pairs, out, a, tg, sg, nsg, lane);
}
kernel void ergo_mxfp4_down_vm(const device bfloat* X [[buffer(0)]], const device uchar* Wp [[buffer(1)]],
                               const device uchar* Ws [[buffer(2)]], const device uint* slots [[buffer(3)]],
                               const device uint* nslots [[buffer(4)]], const device uint* pairs [[buffer(5)]],
                               device bfloat* out [[buffer(6)]], constant XpArgs& a [[buffer(7)]],
                               uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                               uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  ergo_mxfp4_vm_impl<false>(X, Wp, Ws, slots, nslots, pairs, out, a, tg, sg, nsg, lane);
}

// --- 14. Tree Verification KV Cache & Tap Row Compaction (called only when Branch B wins!) ---
struct KvCopyArgs { uint start, dst_off, src_off, count, ring, stride; };
kernel void ergo_kv_copy_rows(device bfloat* K [[buffer(0)]], device bfloat* V [[buffer(1)]],
                              constant KvCopyArgs& a [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= a.stride || gid.y >= a.count) return;
  const uint dslot = (a.start + a.dst_off + gid.y) % a.ring;
  const uint sslot = (a.start + a.src_off + gid.y) % a.ring;
  K[ulong(dslot) * a.stride + gid.x] = K[ulong(sslot) * a.stride + gid.x];
  V[ulong(dslot) * a.stride + gid.x] = V[ulong(sslot) * a.stride + gid.x];
}
kernel void ergo_tap_copy_rows(device bfloat* taps [[buffer(0)]], constant KvCopyArgs& a [[buffer(1)]],
                               uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= a.stride || gid.y >= a.count) return;
  taps[ulong(a.dst_off + gid.y) * a.stride + gid.x] = taps[ulong(a.src_off + gid.y) * a.stride + gid.x];
}

// --- 15. Ragged Multi-Stream Continuous Batching Kernels (Keys-Concurrency-Patch port) ---
// Per-row stable KV slot_id + per-row logical pos: supports staggered arrivals, mixed lengths, and batch condense!
kernel void ergo_qk_rope_batch(const device bfloat* qkv [[buffer(0)]],
                               const device float* q_norm [[buffer(1)]],
                               const device float* k_norm [[buffer(2)]],
                               const device float* cos_tab [[buffer(3)]],
                               const device float* sin_tab [[buffer(4)]],
                               device bfloat* Q_out [[buffer(5)]],
                               device bfloat* K_cache [[buffer(6)]],
                               device bfloat* V_cache [[buffer(7)]],
                               constant QkRopeArgs& a [[buffer(8)]],
                               const device uint* row_slot [[buffer(9)]],
                               const device uint* row_pos [[buffer(10)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x, r = tg.y;
  const uint slot = row_slot[r] * a.ring + (row_pos[r] % a.ring);
  const device bfloat* src = qkv + ulong(r) * a.qkv_stride + ulong(h) * a.head_dim;

  if (h >= a.q_heads + a.kv_heads) {
    const uint vh = h - a.q_heads - a.kv_heads;
    device bfloat* dst = V_cache + (ulong(slot) * a.kv_heads + vh) * a.head_dim;
    for (uint i = lane; i < a.head_dim; i += 32u) dst[i] = src[i];
    return;
  }

  const bool is_q = h < a.q_heads;
  const device float* nw = is_q ? q_norm : k_norm;
  const uint p0 = lane * 2u;
  float v0 = float(src[2u * p0]);
  float v1 = float(src[2u * p0 + 1u]);
  float v2 = float(src[2u * (p0 + 1u)]);
  float v3 = float(src[2u * (p0 + 1u) + 1u]);
  const float sq = simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
  const float rs = precise::rsqrt(sq / float(a.head_dim) + a.eps);

  v0 = float(bfloat(v0 * rs * nw[2u * p0]));
  v1 = float(bfloat(v1 * rs * nw[2u * p0 + 1u]));
  v2 = float(bfloat(v2 * rs * nw[2u * (p0 + 1u)]));
  v3 = float(bfloat(v3 * rs * nw[2u * (p0 + 1u) + 1u]));

  if (a.use_rope != 0u) {
    const device float* cr = cos_tab + ulong(r) * (a.head_dim >> 1);
    const device float* sr = sin_tab + ulong(r) * (a.head_dim >> 1);
    const float c0 = cr[p0], s0 = sr[p0];
    const float c1 = cr[p0 + 1u], s1 = sr[p0 + 1u];
    const float r0 = v0 * c0 - v1 * s0, r1 = v1 * c0 + v0 * s0;
    const float r2 = v2 * c1 - v3 * s1, r3 = v3 * c1 + v2 * s1;
    v0 = float(bfloat(r0)); v1 = float(bfloat(r1));
    v2 = float(bfloat(r2)); v3 = float(bfloat(r3));
  }
  if (a.qk_scale != 1.0f) {
    const float ks = float(bfloat(a.qk_scale));
    v0 *= ks; v1 *= ks; v2 *= ks; v3 *= ks;
  }

  device bfloat* dst = is_q
      ? (Q_out + (ulong(r) * a.q_heads + h) * a.head_dim)
      : (K_cache + (ulong(slot) * a.kv_heads + (h - a.q_heads)) * a.head_dim);
  dst[2u * p0] = bfloat(v0);
  dst[2u * p0 + 1u] = bfloat(v1);
  dst[2u * (p0 + 1u)] = bfloat(v2);
  dst[2u * (p0 + 1u) + 1u] = bfloat(v3);
}

kernel void ergo_gqa_batch(const device bfloat* Q [[buffer(0)]],
                           const device bfloat* K [[buffer(1)]],
                           const device bfloat* V [[buffer(2)]],
                           device float* po [[buffer(3)]],
                           device float* pm [[buffer(4)]],
                           device float* pl [[buffer(5)]],
                           device bfloat* O [[buffer(6)]],
                           constant AttnArgs& a [[buffer(7)]],
                           const device uint* row_slot [[buffer(8)]],
                           const device uint* row_pos [[buffer(9)]],
                           uint3 tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  const uint qh = tg.x, r = tg.y, sp = tg.z;
  const uint kh = qh / (a.q_heads / a.kv_heads);
  const uint sid = row_slot[r];
  const uint pos = row_pos[r];
  const uint slot_base = sid * a.ring;
  const uint k_hi = pos + 1u;
  const uint k_lo_all = (a.swa_window > 0u && pos + 1u > a.swa_window) ? (pos + 1u - a.swa_window) : 0u;
  const uint total_k = k_hi - k_lo_all;
  const uint per = (total_k + a.splits - 1u) / a.splits;
  const uint k0 = k_lo_all + sp * per;
  const uint k1 = min(k_hi, k0 + per);

  const device bfloat* qptr = Q + (ulong(r) * a.q_heads + qh) * 128u;
  float q0 = float(qptr[lane]), q1 = float(qptr[lane + 32u]), q2 = float(qptr[lane + 64u]), q3 = float(qptr[lane + 96u]);
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  float m = -INFINITY, l = 0.0f;

  for (uint k = k0 + sg; k < k1; k += 4u) {
    const uint slot = slot_base + (k % a.ring);
    const ulong kv_off = (ulong(slot) * a.kv_heads + kh) * 128u;
    const device bfloat* kp = K + kv_off;
    const device bfloat* vp = V + kv_off;
    float dot = q0 * float(kp[lane]) + q1 * float(kp[lane + 32u]) + q2 * float(kp[lane + 64u]) + q3 * float(kp[lane + 96u]);
    const float sc = simd_sum(dot) * a.scale;
    const float nm = max(m, sc);
    const float a_old = (m == -INFINITY) ? 0.0f : precise::exp(m - nm);
    const float a_new = precise::exp(sc - nm);
    l = l * a_old + a_new;
    o0 = o0 * a_old + a_new * float(vp[lane]);
    o1 = o1 * a_old + a_new * float(vp[lane + 32u]);
    o2 = o2 * a_old + a_new * float(vp[lane + 64u]);
    o3 = o3 * a_old + a_new * float(vp[lane + 96u]);
    m = nm;
  }

  threadgroup float sm[4], sl[4], so[4][128];
  if (lane == 0u) { sm[sg] = m; sl[sg] = l; }
  so[sg][lane] = o0; so[sg][lane + 32u] = o1; so[sg][lane + 64u] = o2; so[sg][lane + 96u] = o3;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) return;

  float gm = max(max(sm[0], sm[1]), max(sm[2], sm[3]));
  float gl = 0.0f;
  float go0 = 0.0f, go1 = 0.0f, go2 = 0.0f, go3 = 0.0f;
  if (gm != -INFINITY) {
    for (uint g = 0u; g < 4u; ++g) {
      if (sm[g] == -INFINITY) continue;
      const float w = precise::exp(sm[g] - gm);
      gl += sl[g] * w;
      go0 = fma(so[g][lane], w, go0);
      go1 = fma(so[g][lane + 32u], w, go1);
      go2 = fma(so[g][lane + 64u], w, go2);
      go3 = fma(so[g][lane + 96u], w, go3);
    }
  }

  if (a.splits == 1u) {
    const float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    device bfloat* op = O + (ulong(r) * a.q_heads + qh) * 128u;
    op[lane] = bfloat(go0 * inv);
    op[lane + 32u] = bfloat(go1 * inv);
    op[lane + 64u] = bfloat(go2 * inv);
    op[lane + 96u] = bfloat(go3 * inv);
  } else {
    const ulong idx = (ulong(r) * a.q_heads + qh) * a.splits + sp;
    pm[idx] = gm;
    pl[idx] = gl;
    device float* op = po + idx * 128u;
    op[lane] = go0; op[lane + 32u] = go1; op[lane + 64u] = go2; op[lane + 96u] = go3;
  }
}

// --- 16. Group-32 INT8 Prefill RDMA All-Reduce (cos > 0.99995, zero TG barrier, 8704 B/row vs 16384 B BF16!) ---
// Row layout: [0..width-1] = char (int8), [width .. width + 2*(width/32)-1] = half scales (1 per 32-element group).
struct Q8PackArgs { uint rows, width, row_bytes, pad; };
kernel void ergo_bf16_to_q8_row(const device bfloat* src [[buffer(0)]], device uchar* dst [[buffer(1)]],
                                constant Q8PackArgs& a [[buffer(2)]],
                                uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const device bfloat* sr = src + ulong(r) * a.width;
  device char* dr = (device char*)(dst + ulong(r) * a.row_bytes);
  device half* sc_out = (device half*)(dst + ulong(r) * a.row_bytes + a.width);
  const uint n_groups = a.width >> 5;
  for (uint g = sg; g < n_groups; g += 32u) {
    const uint i = (g << 5) + lane;
    const float v = float(sr[i]);
    const float gmax = simd_max(fabs(v));
    const float sc = (gmax > 0.0f) ? (gmax / 127.0f) : 0.0f;
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    dr[i] = char(clamp(int(rint(v * inv)), -127, 127));
    if (lane == 0u) sc_out[g] = half(sc);
  }
}

kernel void ergo_moe_partial_q8_row(device uchar* dst [[buffer(0)]], const device bfloat* xout [[buffer(1)]],
                                    const device uint* where [[buffer(2)]], const device float* tw [[buffer(3)]],
                                    const device bfloat* shared [[buffer(4)]], constant CombineArgs& a [[buffer(5)]],
                                    uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint n_groups = a.width >> 5;
  const uint row_bytes = a.width + n_groups * 2u;
  device char* dr = (device char*)(dst + ulong(r) * row_bytes);
  device half* sc_out = (device half*)(dst + ulong(r) * row_bytes + a.width);
  for (uint g = sg; g < n_groups; g += 32u) {
    const uint i = (g << 5) + lane;
    float acc = 0.0f;
    for (uint k = 0u; k < a.topk; ++k) {
      const uint pos = where[r * a.topk + k];
      if (pos != ERGO_NOWHERE) acc = fma(tw[r * a.topk + k], float(xout[ulong(pos) * a.width + i]), acc);
    }
    if (a.has_shared != 0u) acc += float(shared[ulong(r) * a.width + i]);
    const float gmax = simd_max(fabs(acc));
    const float sc = (gmax > 0.0f) ? (gmax / 127.0f) : 0.0f;
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    dr[i] = char(clamp(int(rint(acc * inv)), -127, 127));
    if (lane == 0u) sc_out[g] = half(sc);
  }
}

kernel void ergo_pair_gate_norm_ev_q8(const device uchar* mine [[buffer(0)]],
                                      const device uchar* peer [[buffer(1)]],
                                      const device float* post_w [[buffer(2)]],
                                      const device float* gates [[buffer(3)]],
                                      device float* resid [[buffer(4)]],
                                      const device float* next_w [[buffer(5)]],
                                      device bfloat* next_x [[buffer(6)]],
                                      constant GateArgs& a [[buffer(7)]],
                                      uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[32];
  const uint n_groups = a.width >> 5;
  const uint row_bytes = a.width + n_groups * 2u;
  const device char* mr = (const device char*)(mine + ulong(r) * row_bytes);
  const device char* pr = (const device char*)(peer + ulong(r) * row_bytes);
  const device half* msc = (const device half*)(mine + ulong(r) * row_bytes + a.width);
  const device half* psc = (const device half*)(peer + ulong(r) * row_bytes + a.width);
  device float* hr = resid + ulong(r) * a.width;
  const device float* bg = gates;
  const device float* rg = gates + a.width;

  float svals[8];
  float sq1 = 0.0f;
  for (uint j = 0u; j < 8u; ++j) {
    const uint g = j * 32u + sg;
    const uint i = (g << 5) + lane;
    const float m = float(mr[i]) * float(msc[g]);
    const float o = float(pr[i]) * float(psc[g]);
    const float s = (ERGO_TP_RANK == 0u) ? (m + o) : (o + m);
    svals[j] = s;
    sq1 = fma(s, s, sq1);
  }
  const float rs1 = precise::rsqrt(ergo_tg_sum1024(sq1, part, sg, lane) / float(a.width) + a.eps);

  float sq2 = 0.0f;
  for (uint j = 0u; j < 8u; ++j) {
    const uint g = j * 32u + sg;
    const uint i = (g << 5) + lane;
    const float bn = svals[j] * rs1 * post_w[i];
    const float hv = fma(bg[i], bn, rg[i] * hr[i]);
    hr[i] = hv;
    sq2 = fma(hv, hv, sq2);
  }
  if (a.has_next != 0u) {
    const float rs2 = precise::rsqrt(ergo_tg_sum1024(sq2, part, sg, lane) / float(a.width) + a.eps);
    device bfloat* yr = next_x + ulong(r) * a.width;
    for (uint j = 0u; j < 8u; ++j) {
      const uint g = j * 32u + sg;
      const uint i = (g << 5) + lane;
      yr[i] = bfloat(hr[i] * rs2 * next_w[i]);
    }
  }
}

// --- 17. TP-Sharded Q8_0 Target LM Head + Argmax-With-Value (cuts target lm_head 5.5ms -> 1.4ms!) ---
struct Q8HeadArgs { uint rows, n, k, pad; };
kernel void ergo_q8_mv_f32(const device bfloat* X [[buffer(0)]], const device char* Wp [[buffer(1)]],
                           const device half* Ws [[buffer(2)]], device float* Y [[buffer(3)]],
                           constant Q8HeadArgs& a [[buffer(4)]], uint tg_x [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  const uint n = (tg_x * nsg + sg) * 4u + (lane >> 3);
  const uint c = lane & 7u;
  if (n >= a.n) return;
  const uint groups = a.k >> 5;
  const device char* wp = Wp + ulong(n) * a.k;
  const device half* ws = Ws + ulong(n) * groups;
  for (uint r0 = 0u; r0 < a.rows; r0 += 8u) {
    const uint rn = min(8u, a.rows - r0);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint g = c; g < groups; g += 8u) {
      const float sc = float(ws[g]);
      const device char4* w4 = (const device char4*)(wp + 32u * g);
      const float4 w0 = float4(w4[0]), w1 = float4(w4[1]), w2 = float4(w4[2]), w3 = float4(w4[3]);
      const float4 w4v = float4(w4[4]), w5 = float4(w4[5]), w6 = float4(w4[6]), w7 = float4(w4[7]);
      for (uint r = 0u; r < rn; ++r) {
        const device bfloat* x = X + ulong(r0 + r) * a.k + 32u * g;
        float p = dot(float4(*(const device bfloat4*)(x + 0u)), w0)
                + dot(float4(*(const device bfloat4*)(x + 4u)), w1)
                + dot(float4(*(const device bfloat4*)(x + 8u)), w2)
                + dot(float4(*(const device bfloat4*)(x + 12u)), w3)
                + dot(float4(*(const device bfloat4*)(x + 16u)), w4v)
                + dot(float4(*(const device bfloat4*)(x + 20u)), w5)
                + dot(float4(*(const device bfloat4*)(x + 24u)), w6)
                + dot(float4(*(const device bfloat4*)(x + 28u)), w7);
        acc[r] = fma(p, sc, acc[r]);
      }
    }
    for (uint r = 0u; r < rn; ++r) {
      const float s = ergo_xtree8(acc[r]);
      if (c == 0u) Y[ulong(r0 + r) * a.n + n] = s;
    }
  }
}

struct ArgmaxValArgs { uint rows, vocab, v0, pad; };
kernel void ergo_argmax_val_f32(const device float* logits [[buffer(0)]], device uint* out_ids [[buffer(1)]],
                                device float* out_vals [[buffer(2)]], constant ArgmaxValArgs& a [[buffer(3)]],
                                uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float bv[32];
  threadgroup uint bi[32];
  const device float* row = logits + ulong(r) * a.vocab;
  float best = -INFINITY;
  uint idx = 0u;
  for (uint i = t; i < a.vocab; i += 1024u) {
    const float v = row[i];
    if (v > best) { best = v; idx = i; }
  }
  for (ushort o = 16; o > 0; o >>= 1) {
    const float ov = simd_shuffle_xor(best, o);
    const uint oi = simd_shuffle_xor(idx, o);
    if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
  }
  if (lane == 0u) { bv[sg] = best; bi[sg] = idx; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float gb = bv[lane];
    uint gi = bi[lane];
    for (ushort o = 16; o > 0; o >>= 1) {
      const float ov = simd_shuffle_xor(gb, o);
      const uint oi = simd_shuffle_xor(gi, o);
      if (ov > gb || (ov == gb && oi < gi)) { gb = ov; gi = oi; }
    }
    if (lane == 0u) { out_ids[r] = gi + a.v0; out_vals[r] = gb; }
  }
}

// Coalesced 1.2 TB/s 1-pass Q8_0 GEMV: 32 lanes/row (1 row/simdgroup), contiguous 512-byte uint4 loads across 32 lanes!
// MODE: 0=bf16, 1=relu2->bf16, 2=f32; R=1,2,3,4,8,9 in registers, 1 DRAM pass, bit-identical simd_sum across all R!
template <uint MODE, uint R, bool EXACT>
inline void ergo_q8_mv_fixed(const device bfloat* X, const device char* Wp, const device half* Ws,
                             device void* Yraw, constant Q8HeadArgs& a, uint tg_x, uint sg, uint nsg, uint lane) {
  const uint n = tg_x * nsg + sg;
  if (n >= a.n) return;
  const uint halves = a.k >> 4;
  const device uint4* w16 = (const device uint4*)(Wp + ulong(n) * a.k);
  const device half* ws = Ws + ulong(n) * (a.k >> 5);
  float acc[R];
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < R; ++r) acc[r] = 0.0f;
  for (uint h = lane; h < halves; h += 32u) {
    const uint4 wv = w16[h];
    const float sc = float(ws[h >> 1]);
    const float4 w0 = float4(as_type<char4>(wv.x));
    const float4 w1 = float4(as_type<char4>(wv.y));
    const float4 w2 = float4(as_type<char4>(wv.z));
    const float4 w3 = float4(as_type<char4>(wv.w));
    const ulong x_off = ulong(h) << 4;
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < R; ++r) {
      if (EXACT || r < a.rows) {
        const device bfloat4* x4 = (const device bfloat4*)(X + ulong(r) * a.k + x_off);
        float p = dot(float4(x4[0]), w0)
                + dot(float4(x4[1]), w1)
                + dot(float4(x4[2]), w2)
                + dot(float4(x4[3]), w3);
        acc[r] = fma(p, sc, acc[r]);
      }
    }
  }
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < R; ++r) {
    if (EXACT || r < a.rows) {
      const float s = simd_sum(acc[r]);
      if (lane == 0u) {
        const ulong at = ulong(r) * a.n + n;
        if (MODE == 0u) ((device bfloat*)Yraw)[at] = bfloat(s);
        else if (MODE == 1u) { const float v = max(float(bfloat(s)), 0.0f); ((device bfloat*)Yraw)[at] = bfloat(v * v); }
        else ((device float*)Yraw)[at] = s;
      }
    }
  }
}

#define DEF_Q8_MV(NAME, MODE, R, EXACT) \
kernel void NAME(const device bfloat* X [[buffer(0)]], const device char* Wp [[buffer(1)]], \
                 const device half* Ws [[buffer(2)]], device void* Y [[buffer(3)]], \
                 constant Q8HeadArgs& a [[buffer(4)]], uint tg_x [[threadgroup_position_in_grid]], \
                 uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
  ergo_q8_mv_fixed<MODE, R, EXACT>(X, Wp, Ws, Y, a, tg_x, sg, nsg, lane); \
}

DEF_Q8_MV(ergo_q8_mv_bf16_r1, 0u, 1u, true)
DEF_Q8_MV(ergo_q8_mv_bf16_r2, 0u, 2u, true)
DEF_Q8_MV(ergo_q8_mv_bf16_r3, 0u, 3u, true)
DEF_Q8_MV(ergo_q8_mv_bf16_r4, 0u, 4u, true)
DEF_Q8_MV(ergo_q8_mv_bf16_r9, 0u, 9u, false)
DEF_Q8_MV(ergo_q8_mv_relu2_r1, 1u, 1u, true)
DEF_Q8_MV(ergo_q8_mv_relu2_r2, 1u, 2u, true)
DEF_Q8_MV(ergo_q8_mv_relu2_r3, 1u, 3u, true)
DEF_Q8_MV(ergo_q8_mv_relu2_r4, 1u, 4u, true)
DEF_Q8_MV(ergo_q8_mv_relu2_r9, 1u, 9u, false)
DEF_Q8_MV(ergo_q8_mv_f32_r1, 2u, 1u, true)
DEF_Q8_MV(ergo_q8_mv_f32_r2, 2u, 2u, true)
DEF_Q8_MV(ergo_q8_mv_f32_r3, 2u, 3u, true)
DEF_Q8_MV(ergo_q8_mv_f32_r4, 2u, 4u, true)
DEF_Q8_MV(ergo_q8_mv_f32_r9, 2u, 9u, false)

// Specialized 4-rows/simdgroup (8 lanes/row) uint4 Q8 GEMV for DSpark B=8 large-vocab lm_head (4x lower X L1/L2 traffic!)
kernel void ergo_q8_mv_f32_r8(const device bfloat* X [[buffer(0)]], const device char* Wp [[buffer(1)]],
                              const device half* Ws [[buffer(2)]], device float* Y [[buffer(3)]],
                              constant Q8HeadArgs& a [[buffer(4)]], uint tg_x [[threadgroup_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  const uint n = (tg_x * nsg + sg) * 4u + (lane >> 3);
  const uint c = lane & 7u;
  if (n >= a.n) return;
  const uint groups = a.k >> 5;
  const device uint4* w16 = (const device uint4*)(Wp + ulong(n) * a.k);
  const device half* ws = Ws + ulong(n) * groups;
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (uint g = c; g < groups; g += 8u) {
    const float sc = float(ws[g]);
    const uint4 wa = w16[2u * g];
    const uint4 wb = w16[2u * g + 1u];
    const float4 w0 = float4(as_type<char4>(wa.x)), w1 = float4(as_type<char4>(wa.y));
    const float4 w2 = float4(as_type<char4>(wa.z)), w3 = float4(as_type<char4>(wa.w));
    const float4 w4 = float4(as_type<char4>(wb.x)), w5 = float4(as_type<char4>(wb.y));
    const float4 w6 = float4(as_type<char4>(wb.z)), w7 = float4(as_type<char4>(wb.w));
    const ulong x_off = ulong(g) << 5;
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 8u; ++r) {
      const device bfloat4* x4 = (const device bfloat4*)(X + ulong(r) * a.k + x_off);
      float p = dot(float4(x4[0]), w0) + dot(float4(x4[1]), w1)
              + dot(float4(x4[2]), w2) + dot(float4(x4[3]), w3)
              + dot(float4(x4[4]), w4) + dot(float4(x4[5]), w5)
              + dot(float4(x4[6]), w6) + dot(float4(x4[7]), w7);
      acc[r] = fma(p, sc, acc[r]);
    }
  }
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < 8u; ++r) {
    const float s = ergo_xtree8(acc[r]);
    if (c == 0u) Y[ulong(r) * a.n + n] = s;
  }
}

// Templated coalesced Q8_0 GEMV for rows=1..16 (MODE: 0=bf16, 1=relu2->bf16, 2=f32)
template <uint MODE>
inline void ergo_q8_mv_impl(const device bfloat* X, const device char* Wp, const device half* Ws,
                            device void* Yraw, constant Q8HeadArgs& a, uint tg_x, uint sg, uint nsg, uint lane) {
  const uint n = (tg_x * nsg + sg) * 4u + (lane >> 3);
  const uint c = lane & 7u;
  if (n >= a.n) return;
  const uint groups = a.k >> 5;
  const device char* wp = Wp + ulong(n) * a.k;
  const device half* ws = Ws + ulong(n) * groups;
  for (uint r0 = 0u; r0 < a.rows; r0 += 8u) {
    const uint rn = min(8u, a.rows - r0);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint g = c; g < groups; g += 8u) {
      const float sc = float(ws[g]);
      const device char4* w4 = (const device char4*)(wp + 32u * g);
      const float4 w0 = float4(w4[0]), w1 = float4(w4[1]), w2 = float4(w4[2]), w3 = float4(w4[3]);
      const float4 w4v = float4(w4[4]), w5 = float4(w4[5]), w6 = float4(w4[6]), w7 = float4(w4[7]);
      for (uint r = 0u; r < rn; ++r) {
        const device bfloat* x = X + ulong(r0 + r) * a.k + 32u * g;
        float p = dot(float4(*(const device bfloat4*)(x + 0u)), w0)
                + dot(float4(*(const device bfloat4*)(x + 4u)), w1)
                + dot(float4(*(const device bfloat4*)(x + 8u)), w2)
                + dot(float4(*(const device bfloat4*)(x + 12u)), w3)
                + dot(float4(*(const device bfloat4*)(x + 16u)), w4v)
                + dot(float4(*(const device bfloat4*)(x + 20u)), w5)
                + dot(float4(*(const device bfloat4*)(x + 24u)), w6)
                + dot(float4(*(const device bfloat4*)(x + 28u)), w7);
        acc[r] = fma(p, sc, acc[r]);
      }
    }
    for (uint r = 0u; r < rn; ++r) {
      const float s = ergo_xtree8(acc[r]);
      if (c == 0u) {
        const ulong at = ulong(r0 + r) * a.n + n;
        if (MODE == 0u) ((device bfloat*)Yraw)[at] = bfloat(s);
        else if (MODE == 1u) { const float v = max(float(bfloat(s)), 0.0f); ((device bfloat*)Yraw)[at] = bfloat(v * v); }
        else ((device float*)Yraw)[at] = s;
      }
    }
  }
}

kernel void ergo_q8_mv_bf16(const device bfloat* X [[buffer(0)]], const device char* Wp [[buffer(1)]],
                            const device half* Ws [[buffer(2)]], device void* Y [[buffer(3)]],
                            constant Q8HeadArgs& a [[buffer(4)]], uint tg_x [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  ergo_q8_mv_impl<0u>(X, Wp, Ws, Y, a, tg_x, sg, nsg, lane);
}
kernel void ergo_q8_mv_relu2(const device bfloat* X [[buffer(0)]], const device char* Wp [[buffer(1)]],
                             const device half* Ws [[buffer(2)]], device void* Y [[buffer(3)]],
                             constant Q8HeadArgs& a [[buffer(4)]], uint tg_x [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  ergo_q8_mv_impl<1u>(X, Wp, Ws, Y, a, tg_x, sg, nsg, lane);
}

// Prefill Q8_0 GEMM (32 rows x 64 cols per TG, BK=32 = 1 Q8 group, 4 simdgroups = 128 threads, simdgroup 8x8 MMA)
template <uint MODE>
inline void ergo_q8_mma_impl(const device bfloat* X, const device char* Wp, const device half* Ws,
                             device void* Yraw, constant Q8HeadArgs& a,
                             threadgroup bfloat* xs, threadgroup bfloat* ws, threadgroup float* ys,
                             uint2 tg, uint tid, uint sg) {
  constexpr uint BK = 32u, LD = 40u;
  const uint r0 = tg.y * 32u, n0 = tg.x * 64u;
  const uint sn = sg >> 1, sr = sg & 1u;
  const uint groups = a.k >> 5;
  const uint ln = tid >> 1;
  const uint hc = (tid & 1u) * 16u;
  const uint gn_w = n0 + ln;
  simdgroup_float8x8 acc[2][4];
  for (uint i = 0u; i < 2u; ++i)
    for (uint j = 0u; j < 4u; ++j) acc[i][j] = simdgroup_float8x8(0.0f);

  for (uint k0 = 0u; k0 < a.k; k0 += BK) {
    {
      const uint lr = tid >> 2, lc = (tid & 3u) * 8u;
      const uint gr = r0 + lr;
      if (gr < a.rows && k0 + lc < a.k) {
        *(threadgroup uint4*)(xs + lr * LD + lc) = *(const device uint4*)(X + ulong(gr) * a.k + k0 + lc);
      } else {
        *(threadgroup uint4*)(xs + lr * LD + lc) = uint4(0u);
      }
    }
    threadgroup bfloat4* dst = (threadgroup bfloat4*)(ws + ln * LD + hc);
    if (gn_w < a.n && k0 + hc < a.k) {
      const float sc = float(Ws[ulong(gn_w) * groups + (k0 >> 5)]);
      const device char4* w4 = (const device char4*)(Wp + ulong(gn_w) * a.k + k0 + hc);
      dst[0] = bfloat4(float4(w4[0]) * sc); dst[1] = bfloat4(float4(w4[1]) * sc);
      dst[2] = bfloat4(float4(w4[2]) * sc); dst[3] = bfloat4(float4(w4[3]) * sc);
    } else {
      const bfloat4 z = bfloat4(bfloat(0.0f));
      dst[0] = z; dst[1] = z; dst[2] = z; dst[3] = z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0u; kk < BK; kk += 8u) {
      simdgroup_bfloat8x8 xa[2], wb[4];
      for (uint i = 0u; i < 2u; ++i) simdgroup_load(xa[i], xs + (sr * 16u + i * 8u) * LD + kk, LD);
      for (uint j = 0u; j < 4u; ++j) simdgroup_load(wb[j], ws + (sn * 32u + j * 8u) * LD + kk, LD, ulong2(0, 0), true);
      for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[i][j], xa[i], wb[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint i = 0u; i < 2u; ++i)
    for (uint j = 0u; j < 4u; ++j)
      simdgroup_store(acc[i][j], ys + (sr * 16u + i * 8u) * 64u + (sn * 32u + j * 8u), 64u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
    const uint lr = idx >> 6, ln_o = idx & 63u;
    const uint gr = r0 + lr, gn = n0 + ln_o;
    if (gr < a.rows && gn < a.n) {
      const float s = ys[idx];
      const ulong at = ulong(gr) * a.n + gn;
      if (MODE == 0u) ((device bfloat*)Yraw)[at] = bfloat(s);
      else if (MODE == 1u) { const float v = max(float(bfloat(s)), 0.0f); ((device bfloat*)Yraw)[at] = bfloat(v * v); }
      else ((device float*)Yraw)[at] = s;
    }
  }
}

kernel void ergo_q8_mma_bf16(const device bfloat* X [[buffer(0)]], const device char* Wp [[buffer(1)]],
                             const device half* Ws [[buffer(2)]], device void* Y [[buffer(3)]],
                             constant Q8HeadArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat xs[32u * 40u], ws[64u * 40u]; threadgroup float ys[32u * 64u];
  ergo_q8_mma_impl<0u>(X, Wp, Ws, Y, a, xs, ws, ys, tg, tid, sg);
}
kernel void ergo_q8_mma_relu2(const device bfloat* X [[buffer(0)]], const device char* Wp [[buffer(1)]],
                              const device half* Ws [[buffer(2)]], device void* Y [[buffer(3)]],
                              constant Q8HeadArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat xs[32u * 40u], ws[64u * 40u]; threadgroup float ys[32u * 64u];
  ergo_q8_mma_impl<1u>(X, Wp, Ws, Y, a, xs, ws, ys, tg, tid, sg);
}
kernel void ergo_q8_mma_f32(const device bfloat* X [[buffer(0)]], const device char* Wp [[buffer(1)]],
                            const device half* Ws [[buffer(2)]], device void* Y [[buffer(3)]],
                            constant Q8HeadArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat xs[32u * 40u], ws[64u * 40u]; threadgroup float ys[32u * 64u];
  ergo_q8_mma_impl<2u>(X, Wp, Ws, Y, a, xs, ws, ys, tg, tid, sg);
}

// --- 18. TP=2 Sharded Shared-Expert All-Reduce + RMSNorm (symmetric 50/50 split on both Macs!) ---
kernel void ergo_pair_shared_rms_spin(volatile coherent(system) device uint* sync [[buffer(0)]],
                                      volatile coherent(system) device uint* flag [[buffer(1)]],
                                      const device ushort* mine [[buffer(2)]],
                                      volatile coherent(system) device uint* peer [[buffer(3)]],
                                      const device float* scale [[buffer(4)]],
                                      device bfloat* out [[buffer(5)]],
                                      constant GateArgs& a [[buffer(6)]],
                                      uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[32];
  ergo_pair_post_wait(sync, flag, a.x, t);
  threadgroup_barrier(mem_flags::mem_device);
  if (ERGO_TP_RANK != 0u) return;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system);
  float sq = 0.0f;
  for (uint i = t; i < a.width; i += 1024u) {
    const ulong at = ulong(r) * a.width + i;
    const uint pw = peer[at >> 1];
    const float s = ergo_bf16_bits(uint(mine[at])) + ergo_bf16_bits((pw >> ((at & 1u) * 16u)) & 0xFFFFu);
    sq = fma(s, s, sq);
  }
  const float rs = precise::rsqrt(ergo_tg_sum1024(sq, part, sg, lane) / float(a.width) + a.eps);
  device bfloat* dst = out + ulong(r) * a.width;
  for (uint i = t; i < a.width; i += 1024u) {
    const ulong at = ulong(r) * a.width + i;
    const uint pw = peer[at >> 1];
    const float s = ergo_bf16_bits(uint(mine[at])) + ergo_bf16_bits((pw >> ((at & 1u) * 16u)) & 0xFFFFu);
    dst[i] = bfloat(s * rs * scale[i]);
  }
}

kernel void ergo_pair_shared_rms_ev(const device ushort* mine [[buffer(0)]],
                                    const device ushort* peer [[buffer(1)]],
                                    const device float* scale [[buffer(2)]],
                                    device bfloat* out [[buffer(3)]],
                                    constant GateArgs& a [[buffer(4)]],
                                    uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[32];
  float sq = 0.0f;
  for (uint i = t; i < a.width; i += 1024u) {
    const ulong at = ulong(r) * a.width + i;
    const float s = ergo_bf16_bits(uint(mine[at])) + ergo_bf16_bits(uint(peer[at]));
    sq = fma(s, s, sq);
  }
  const float rs = precise::rsqrt(ergo_tg_sum1024(sq, part, sg, lane) / float(a.width) + a.eps);
  device bfloat* dst = out + ulong(r) * a.width;
  for (uint i = t; i < a.width; i += 1024u) {
    const ulong at = ulong(r) * a.width + i;
    const float s = ergo_bf16_bits(uint(mine[at])) + ergo_bf16_bits(uint(peer[at]));
    dst[i] = bfloat(s * rs * scale[i]);
  }
}

kernel void ergo_pair_shared_rms_ev_q8(const device uchar* mine [[buffer(0)]],
                                       const device uchar* peer [[buffer(1)]],
                                       const device float* scale [[buffer(2)]],
                                       device bfloat* out [[buffer(3)]],
                                       constant GateArgs& a [[buffer(4)]],
                                       uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[32];
  const uint n_groups = a.width >> 5;
  const uint row_bytes = a.width + n_groups * 2u;
  const device char* mr = (const device char*)(mine + ulong(r) * row_bytes);
  const device char* pr = (const device char*)(peer + ulong(r) * row_bytes);
  const device half* msc = (const device half*)(mine + ulong(r) * row_bytes + a.width);
  const device half* psc = (const device half*)(peer + ulong(r) * row_bytes + a.width);
  float svals[8];
  float sq = 0.0f;
  for (uint j = 0u; j < 8u; ++j) {
    const uint g = j * 32u + sg;
    const uint i = (g << 5) + lane;
    const float s = float(mr[i]) * float(msc[g]) + float(pr[i]) * float(psc[g]);
    svals[j] = s;
    sq = fma(s, s, sq);
  }
  const float rs = precise::rsqrt(ergo_tg_sum1024(sq, part, sg, lane) / float(a.width) + a.eps);
  device bfloat* dst = out + ulong(r) * a.width;
  for (uint j = 0u; j < 8u; ++j) {
    const uint g = j * 32u + sg;
    const uint i = (g << 5) + lane;
    dst[i] = bfloat(svals[j] * rs * scale[i]);
  }
}

// --- 19. Fused Single-Mac MoE Combine + Post-FFN RMSNorm + Residual Gate + Next Pre-Norm (0 branch round-trip, -63 barriers!) ---
struct CombineGateArgs { uint rows, width, topk, has_shared, has_next, pad0; float eps, pad1; };

kernel void ergo_moe_combine_local_gate_norm(const device bfloat* xout [[buffer(0)]],
                                             const device uint* where [[buffer(1)]],
                                             const device float* tw [[buffer(2)]],
                                             const device bfloat* shared [[buffer(3)]],
                                             const device float* post_w [[buffer(4)]],
                                             const device float* gates [[buffer(5)]],
                                             device float* resid [[buffer(6)]],
                                             const device float* next_w [[buffer(7)]],
                                             device bfloat* next_x [[buffer(8)]],
                                             constant CombineGateArgs& a [[buffer(9)]],
                                             uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[32];
  threadgroup uint s_pos[8];
  threadgroup float s_tw[8];
  if (t < a.topk) {
    s_pos[t] = where[ulong(r) * a.topk + t];
    s_tw[t] = tw[ulong(r) * a.topk + t];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float bv[8];
  float sq1 = 0.0f;
  const ulong r_off = ulong(r) * a.width;
  for (uint j = 0u; j < 8u; ++j) {
    const uint i = j * 1024u + t;
    if (i < a.width) {
      float acc = 0.0f;
      for (uint k = 0u; k < a.topk; ++k) {
        const uint pos = s_pos[k];
        if (pos != ERGO_NOWHERE) acc = fma(s_tw[k], float(xout[ulong(pos) * a.width + i]), acc);
      }
      if (a.has_shared != 0u) acc += float(shared[r_off + i]);
      bv[j] = acc;
      sq1 = fma(acc, acc, sq1);
    }
  }
  const float rs1 = precise::rsqrt(ergo_tg_sum1024(sq1, part, sg, lane) / float(a.width) + a.eps);

  device float* hr = resid + r_off;
  const device float* bg = gates;
  const device float* rg = gates + a.width;
  float hv[8];
  float sq2 = 0.0f;
  for (uint j = 0u; j < 8u; ++j) {
    const uint i = j * 1024u + t;
    if (i < a.width) {
      const float bn = bv[j] * rs1 * post_w[i];
      const float hval = fma(bg[i], bn, rg[i] * hr[i]);
      hr[i] = hval;
      hv[j] = hval;
      sq2 = fma(hval, hval, sq2);
    }
  }
  if (a.has_next != 0u) {
    const float rs2 = precise::rsqrt(ergo_tg_sum1024(sq2, part, sg, lane) / float(a.width) + a.eps);
    device bfloat* yr = next_x + r_off;
    for (uint j = 0u; j < 8u; ++j) {
      const uint i = j * 1024u + t;
      if (i < a.width) yr[i] = bfloat(hv[j] * rs2 * next_w[i]);
    }
  }
}

inline float ergo_xtree16(float v) {
  v += simd_shuffle_xor(v, 8);
  v += simd_shuffle_xor(v, 4);
  v += simd_shuffle_xor(v, 2);
  v += simd_shuffle_xor(v, 1);
  return v;
}

// --- 20. Coalesced 1.2 TB/s Q4_0 Dense GEMV + MMA (4.5 bpw group-32, 16 lanes/row = 2 rows/sg, 256B coalesced uint4 loads, 100% bit-identical!) ---
template <uint MODE, uint R, bool EXACT>
inline void ergo_q4_mv_fixed(const device bfloat* X, const device uchar* Wp, const device half* Ws,
                             device void* Yraw, constant Q8HeadArgs& a, uint tg_x, uint sg, uint nsg, uint lane) {
  const uint n = (tg_x * nsg + sg) * 2u + (lane >> 4);
  const uint c = lane & 15u;
  if (n >= a.n) return;
  const uint groups = a.k >> 5;
  const device uint4* w16 = (const device uint4*)(Wp + ulong(n) * (a.k >> 1));
  const device half* ws = Ws + ulong(n) * groups;
  float acc[R];
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < R; ++r) acc[r] = 0.0f;
  for (uint g = c; g < groups; g += 16u) {
    const uint4 q = w16[g];
    const float sc = float(ws[g]);
    const ulong x_off = ulong(g) << 5;
    {
      const float4 w0 = float4(float(q.x & 15u), float((q.x >> 4) & 15u), float((q.x >> 8) & 15u), float((q.x >> 12) & 15u)) - 8.0f;
      const float4 w1 = float4(float((q.x >> 16) & 15u), float((q.x >> 20) & 15u), float((q.x >> 24) & 15u), float((q.x >> 28) & 15u)) - 8.0f;
      const float4 w2 = float4(float(q.y & 15u), float((q.y >> 4) & 15u), float((q.y >> 8) & 15u), float((q.y >> 12) & 15u)) - 8.0f;
      const float4 w3 = float4(float((q.y >> 16) & 15u), float((q.y >> 20) & 15u), float((q.y >> 24) & 15u), float((q.y >> 28) & 15u)) - 8.0f;
      #pragma clang loop unroll(full)
      for (uint r = 0u; r < R; ++r) {
        if (EXACT || r < a.rows) {
          const device bfloat4* x4 = (const device bfloat4*)(X + ulong(r) * a.k + x_off);
          float p = dot(float4(x4[0]), w0) + dot(float4(x4[1]), w1)
                  + dot(float4(x4[2]), w2) + dot(float4(x4[3]), w3);
          acc[r] = fma(p, sc, acc[r]);
        }
      }
    }
    {
      const float4 w4 = float4(float(q.z & 15u), float((q.z >> 4) & 15u), float((q.z >> 8) & 15u), float((q.z >> 12) & 15u)) - 8.0f;
      const float4 w5 = float4(float((q.z >> 16) & 15u), float((q.z >> 20) & 15u), float((q.z >> 24) & 15u), float((q.z >> 28) & 15u)) - 8.0f;
      const float4 w6 = float4(float(q.w & 15u), float((q.w >> 4) & 15u), float((q.w >> 8) & 15u), float((q.w >> 12) & 15u)) - 8.0f;
      const float4 w7 = float4(float((q.w >> 16) & 15u), float((q.w >> 20) & 15u), float((q.w >> 24) & 15u), float((q.w >> 28) & 15u)) - 8.0f;
      #pragma clang loop unroll(full)
      for (uint r = 0u; r < R; ++r) {
        if (EXACT || r < a.rows) {
          const device bfloat4* x4 = (const device bfloat4*)(X + ulong(r) * a.k + x_off + 16u);
          float p = dot(float4(x4[0]), w4) + dot(float4(x4[1]), w5)
                  + dot(float4(x4[2]), w6) + dot(float4(x4[3]), w7);
          acc[r] = fma(p, sc, acc[r]);
        }
      }
    }
  }
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < R; ++r) {
    if (EXACT || r < a.rows) {
      const float s = ergo_xtree16(acc[r]);
      if (c == 0u) {
        const ulong at = ulong(r) * a.n + n;
        if (MODE == 0u) ((device bfloat*)Yraw)[at] = bfloat(s);
        else if (MODE == 1u) { const float v = max(float(bfloat(s)), 0.0f); ((device bfloat*)Yraw)[at] = bfloat(v * v); }
        else ((device float*)Yraw)[at] = s;
      }
    }
  }
}

#define DEF_Q4_MV(NAME, MODE, R, EXACT) \
kernel void NAME(const device bfloat* X [[buffer(0)]], const device uchar* Wp [[buffer(1)]], \
                 const device half* Ws [[buffer(2)]], device void* Y [[buffer(3)]], \
                 constant Q8HeadArgs& a [[buffer(4)]], uint tg_x [[threadgroup_position_in_grid]], \
                 uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
  ergo_q4_mv_fixed<MODE, R, EXACT>(X, Wp, Ws, Y, a, tg_x, sg, nsg, lane); \
}

DEF_Q4_MV(ergo_q4_mv_bf16_r1, 0u, 1u, true)
DEF_Q4_MV(ergo_q4_mv_bf16_r2, 0u, 2u, true)
DEF_Q4_MV(ergo_q4_mv_bf16_r3, 0u, 3u, true)
DEF_Q4_MV(ergo_q4_mv_bf16_r4, 0u, 4u, true)
DEF_Q4_MV(ergo_q4_mv_bf16_r9, 0u, 9u, false)
DEF_Q4_MV(ergo_q4_mv_relu2_r1, 1u, 1u, true)
DEF_Q4_MV(ergo_q4_mv_relu2_r2, 1u, 2u, true)
DEF_Q4_MV(ergo_q4_mv_relu2_r3, 1u, 3u, true)
DEF_Q4_MV(ergo_q4_mv_relu2_r4, 1u, 4u, true)
DEF_Q4_MV(ergo_q4_mv_relu2_r9, 1u, 9u, false)
DEF_Q4_MV(ergo_q4_mv_f32_r1, 2u, 1u, true)
DEF_Q4_MV(ergo_q4_mv_f32_r2, 2u, 2u, true)
DEF_Q4_MV(ergo_q4_mv_f32_r3, 2u, 3u, true)
DEF_Q4_MV(ergo_q4_mv_f32_r4, 2u, 4u, true)
DEF_Q4_MV(ergo_q4_mv_f32_r9, 2u, 9u, false)

template <uint MODE>
inline void ergo_q4_mv_gen(const device bfloat* X, const device uchar* Wp, const device half* Ws,
                           device void* Yraw, constant Q8HeadArgs& a, uint tg_x, uint sg, uint nsg, uint lane) {
  const uint n = (tg_x * nsg + sg) * 2u + (lane >> 4);
  const uint c = lane & 15u;
  if (n >= a.n) return;
  const uint groups = a.k >> 5;
  const device uint4* w16 = (const device uint4*)(Wp + ulong(n) * (a.k >> 1));
  const device half* ws = Ws + ulong(n) * groups;
  for (uint r0 = 0u; r0 < a.rows; r0 += 8u) {
    const uint nr = min(8u, a.rows - r0);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint g = c; g < groups; g += 16u) {
      const uint4 q = w16[g];
      const float sc = float(ws[g]);
      const float4 w0 = float4(float(q.x & 15u), float((q.x >> 4) & 15u), float((q.x >> 8) & 15u), float((q.x >> 12) & 15u)) - 8.0f;
      const float4 w1 = float4(float((q.x >> 16) & 15u), float((q.x >> 20) & 15u), float((q.x >> 24) & 15u), float((q.x >> 28) & 15u)) - 8.0f;
      const float4 w2 = float4(float(q.y & 15u), float((q.y >> 4) & 15u), float((q.y >> 8) & 15u), float((q.y >> 12) & 15u)) - 8.0f;
      const float4 w3 = float4(float((q.y >> 16) & 15u), float((q.y >> 20) & 15u), float((q.y >> 24) & 15u), float((q.y >> 28) & 15u)) - 8.0f;
      const float4 w4 = float4(float(q.z & 15u), float((q.z >> 4) & 15u), float((q.z >> 8) & 15u), float((q.z >> 12) & 15u)) - 8.0f;
      const float4 w5 = float4(float((q.z >> 16) & 15u), float((q.z >> 20) & 15u), float((q.z >> 24) & 15u), float((q.z >> 28) & 15u)) - 8.0f;
      const float4 w6 = float4(float(q.w & 15u), float((q.w >> 4) & 15u), float((q.w >> 8) & 15u), float((q.w >> 12) & 15u)) - 8.0f;
      const float4 w7 = float4(float((q.w >> 16) & 15u), float((q.w >> 20) & 15u), float((q.w >> 24) & 15u), float((q.w >> 28) & 15u)) - 8.0f;
      const ulong x_off = ulong(g) << 5;
      for (uint r = 0u; r < nr; ++r) {
        const device bfloat4* x4 = (const device bfloat4*)(X + ulong(r0 + r) * a.k + x_off);
        float p = dot(float4(x4[0]), w0) + dot(float4(x4[1]), w1)
                + dot(float4(x4[2]), w2) + dot(float4(x4[3]), w3)
                + dot(float4(x4[4]), w4) + dot(float4(x4[5]), w5)
                + dot(float4(x4[6]), w6) + dot(float4(x4[7]), w7);
        acc[r] = fma(p, sc, acc[r]);
      }
    }
    for (uint r = 0u; r < nr; ++r) {
      const float s = ergo_xtree16(acc[r]);
      if (c == 0u) {
        const ulong at = ulong(r0 + r) * a.n + n;
        if (MODE == 0u) ((device bfloat*)Yraw)[at] = bfloat(s);
        else if (MODE == 1u) { const float v = max(float(bfloat(s)), 0.0f); ((device bfloat*)Yraw)[at] = bfloat(v * v); }
        else ((device float*)Yraw)[at] = s;
      }
    }
  }
}

kernel void ergo_q4_mv_bf16(const device bfloat* X [[buffer(0)]], const device uchar* Wp [[buffer(1)]],
                            const device half* Ws [[buffer(2)]], device void* Y [[buffer(3)]],
                            constant Q8HeadArgs& a [[buffer(4)]], uint tg_x [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  ergo_q4_mv_gen<0u>(X, Wp, Ws, Y, a, tg_x, sg, nsg, lane);
}
kernel void ergo_q4_mv_relu2(const device bfloat* X [[buffer(0)]], const device uchar* Wp [[buffer(1)]],
                             const device half* Ws [[buffer(2)]], device void* Y [[buffer(3)]],
                             constant Q8HeadArgs& a [[buffer(4)]], uint tg_x [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  ergo_q4_mv_gen<1u>(X, Wp, Ws, Y, a, tg_x, sg, nsg, lane);
}
kernel void ergo_q4_mv_f32(const device bfloat* X [[buffer(0)]], const device uchar* Wp [[buffer(1)]],
                           const device half* Ws [[buffer(2)]], device void* Y [[buffer(3)]],
                           constant Q8HeadArgs& a [[buffer(4)]], uint tg_x [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  ergo_q4_mv_gen<2u>(X, Wp, Ws, Y, a, tg_x, sg, nsg, lane);
}

template <uint MODE>
inline void ergo_q4_mma_impl(const device bfloat* X, const device uchar* Wp, const device half* Ws,
                             device void* Yraw, constant Q8HeadArgs& a,
                             threadgroup bfloat* xs, threadgroup bfloat* ws, threadgroup float* ys,
                             uint2 tg, uint tid, uint sg) {
  constexpr uint BK = 32u, LD = 40u;
  const uint r0 = tg.y * 32u, n0 = tg.x * 64u;
  const uint sn = sg >> 1, sr = sg & 1u;
  const uint groups = a.k >> 5;
  const uint ln = tid >> 1;
  const uint hc = (tid & 1u) * 16u;
  const uint gn_w = n0 + ln;
  simdgroup_float8x8 acc[2][4];
  for (uint i = 0u; i < 2u; ++i)
    for (uint j = 0u; j < 4u; ++j) acc[i][j] = simdgroup_float8x8(0.0f);

  for (uint k0 = 0u; k0 < a.k; k0 += BK) {
    {
      const uint lr = tid >> 2, lc = (tid & 3u) * 8u;
      const uint gr = r0 + lr;
      if (gr < a.rows && k0 + lc < a.k) {
        *(threadgroup uint4*)(xs + lr * LD + lc) = *(const device uint4*)(X + ulong(gr) * a.k + k0 + lc);
      } else {
        *(threadgroup uint4*)(xs + lr * LD + lc) = uint4(0u);
      }
    }
    threadgroup bfloat4* dst = (threadgroup bfloat4*)(ws + ln * LD + hc);
    if (gn_w < a.n && k0 + hc < a.k) {
      const float sc = float(Ws[ulong(gn_w) * groups + (k0 >> 5)]);
      const uint2 q = *(const device uint2*)(Wp + ulong(gn_w) * (a.k >> 1) + ((k0 + hc) >> 1));
      dst[0] = bfloat4((float4(float(q.x & 15u), float((q.x >> 4) & 15u), float((q.x >> 8) & 15u), float((q.x >> 12) & 15u)) - 8.0f) * sc);
      dst[1] = bfloat4((float4(float((q.x >> 16) & 15u), float((q.x >> 20) & 15u), float((q.x >> 24) & 15u), float((q.x >> 28) & 15u)) - 8.0f) * sc);
      dst[2] = bfloat4((float4(float(q.y & 15u), float((q.y >> 4) & 15u), float((q.y >> 8) & 15u), float((q.y >> 12) & 15u)) - 8.0f) * sc);
      dst[3] = bfloat4((float4(float((q.y >> 16) & 15u), float((q.y >> 20) & 15u), float((q.y >> 24) & 15u), float((q.y >> 28) & 15u)) - 8.0f) * sc);
    } else {
      const bfloat4 z = bfloat4(bfloat(0.0f));
      dst[0] = z; dst[1] = z; dst[2] = z; dst[3] = z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0u; kk < BK; kk += 8u) {
      simdgroup_bfloat8x8 xa[2], wb[4];
      for (uint i = 0u; i < 2u; ++i) simdgroup_load(xa[i], xs + (sr * 16u + i * 8u) * LD + kk, LD);
      for (uint j = 0u; j < 4u; ++j) simdgroup_load(wb[j], ws + (sn * 32u + j * 8u) * LD + kk, LD, ulong2(0, 0), true);
      for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[i][j], xa[i], wb[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint i = 0u; i < 2u; ++i)
    for (uint j = 0u; j < 4u; ++j)
      simdgroup_store(acc[i][j], ys + (sr * 16u + i * 8u) * 64u + sn * 32u + j * 8u, 64u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
    const uint lr = idx >> 6, lc = idx & 63u;
    const uint gr = r0 + lr, gn = n0 + lc;
    if (gr < a.rows && gn < a.n) {
      const float s = ys[idx];
      const ulong at = ulong(gr) * a.n + gn;
      if (MODE == 0u) ((device bfloat*)Yraw)[at] = bfloat(s);
      else if (MODE == 1u) { const float v = max(float(bfloat(s)), 0.0f); ((device bfloat*)Yraw)[at] = bfloat(v * v); }
      else ((device float*)Yraw)[at] = s;
    }
  }
}

kernel void ergo_q4_mma_bf16(const device bfloat* X [[buffer(0)]], const device uchar* Wp [[buffer(1)]],
                             const device half* Ws [[buffer(2)]], device void* Y [[buffer(3)]],
                             constant Q8HeadArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat xs[32u * 40u], ws[64u * 40u]; threadgroup float ys[32u * 64u];
  ergo_q4_mma_impl<0u>(X, Wp, Ws, Y, a, xs, ws, ys, tg, tid, sg);
}
kernel void ergo_q4_mma_relu2(const device bfloat* X [[buffer(0)]], const device uchar* Wp [[buffer(1)]],
                              const device half* Ws [[buffer(2)]], device void* Y [[buffer(3)]],
                              constant Q8HeadArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat xs[32u * 40u], ws[64u * 40u]; threadgroup float ys[32u * 64u];
  ergo_q4_mma_impl<1u>(X, Wp, Ws, Y, a, xs, ws, ys, tg, tid, sg);
}
kernel void ergo_q4_mma_f32(const device bfloat* X [[buffer(0)]], const device uchar* Wp [[buffer(1)]],
                            const device half* Ws [[buffer(2)]], device void* Y [[buffer(3)]],
                            constant Q8HeadArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat xs[32u * 40u], ws[64u * 40u]; threadgroup float ys[32u * 64u];
  ergo_q4_mma_impl<2u>(X, Wp, Ws, Y, a, xs, ws, ys, tg, tid, sg);
}

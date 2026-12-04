// Amazon Ergo DSpark drafter kernels (5-layer Qwen3 GQA 64Q/8KV head_dim=128, Markov rank-256, confidence head [h, w1]).
#include <metal_stdlib>
using namespace metal;

inline float ds_tg_sum1024(float v, threadgroup float* s, uint sg, uint lane) {
  v = simd_sum(v);
  if (lane == 0u) s[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float acc = 0.0f;
  for (uint g = 0u; g < 32u; ++g) acc += s[g];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return acc;
}

// Capture target residual (F32 [rows, H]) -> taps (BF16 [rows, 5 * H]) at tap slot `slot`
struct TapArgs { uint rows, width, slot, ntaps; };
kernel void ds_capture_tap(const device float* resid [[buffer(0)]], device bfloat* taps [[buffer(1)]],
                           constant TapArgs& a [[buffer(2)]], uint2 p [[thread_position_in_grid]]) {
  if (p.x >= a.width || p.y >= a.rows) return;
  taps[(ulong(p.y) * a.ntaps + a.slot) * a.width + p.x] = bfloat(resid[ulong(p.y) * a.width + p.x]);
}

// BF16 input RMSNorm with BF16 weights -> BF16 output (for hidden_norm)
struct DsNormArgs { uint rows, width, add; float eps; };
kernel void ds_norm16(const device bfloat* x [[buffer(0)]], const device bfloat* w [[buffer(1)]],
                      device bfloat* y [[buffer(2)]], constant DsNormArgs& a [[buffer(3)]],
                      uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[32];
  const device bfloat* xr = x + ulong(r) * a.width;
  float sq = 0.0f;
  for (uint i = t; i < a.width; i += 1024u) { const float v = float(xr[i]); sq = fma(v, v, sq); }
  const float rs = precise::rsqrt(ds_tg_sum1024(sq, part, sg, lane) / float(a.width) + a.eps);
  device bfloat* yr = y + ulong(r) * a.width;
  for (uint i = t; i < a.width; i += 1024u) yr[i] = bfloat(float(w[i]) * float(bfloat(float(xr[i]) * rs)));
}

// Optional residual add (R += X, rounded through bf16) + RMSNorm with BF16 weights -> BF16 output
kernel void ds_add_norm(device float* R [[buffer(0)]], const device bfloat* X [[buffer(1)]],
                        const device bfloat* w [[buffer(2)]], device bfloat* out [[buffer(3)]],
                        constant DsNormArgs& a [[buffer(4)]],
                        uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[32];
  device float* rr = R + ulong(r) * a.width;
  float sq = 0.0f;
  for (uint i = t; i < a.width; i += 1024u) {
    float v = rr[i];
    if (a.add != 0u) { v = float(bfloat(v + float(X[ulong(r) * a.width + i]))); rr[i] = v; }
    sq = fma(v, v, sq);
  }
  const float rs = precise::rsqrt(ds_tg_sum1024(sq, part, sg, lane) / float(a.width) + a.eps);
  device bfloat* yr = out + ulong(r) * a.width;
  for (uint i = t; i < a.width; i += 1024u) yr[i] = bfloat(float(w[i]) * float(bfloat(rr[i] * rs)));
}

// Qwen3 QK-Norm (BF16 weights, head_dim=128) + split-half RoPE (fp64-precomputed cos/sin) + KV cache write
// Grid: (q_heads + 2*kv_heads, rows) TGs of 32 threads. Set q_heads=0 for context-only absorb!
struct DsQkArgs { uint rows, q_heads, kv_heads, start, ring; float eps, pad0, pad1; };
kernel void ds_qk_rope128(const device bfloat* Q_in [[buffer(0)]],
                          const device bfloat* K_in [[buffer(1)]],
                          const device bfloat* V_in [[buffer(2)]],
                          const device bfloat* q_norm [[buffer(3)]],
                          const device bfloat* k_norm [[buffer(4)]],
                          const device float* cos_tab [[buffer(5)]], // [rows, 64]
                          const device float* sin_tab [[buffer(6)]], // [rows, 64]
                          device bfloat* Q_out [[buffer(7)]],
                          device bfloat* K_cache [[buffer(8)]],
                          device bfloat* V_cache [[buffer(9)]],
                          constant DsQkArgs& a [[buffer(10)]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
  const uint unit = tg.x, r = tg.y;
  if (r >= a.rows) return;
  const uint slot = (a.start + r) % a.ring;

  if (unit >= a.q_heads + a.kv_heads) {
    const uint vh = unit - a.q_heads - a.kv_heads;
    const device bfloat* src = V_in + (ulong(r) * a.kv_heads + vh) * 128u;
    device bfloat* dst = V_cache + (ulong(slot) * a.kv_heads + vh) * 128u;
    for (uint j = 0u; j < 4u; ++j) dst[lane + j * 32u] = src[lane + j * 32u];
    return;
  }

  const bool is_q = unit < a.q_heads;
  const uint h = is_q ? unit : (unit - a.q_heads);
  const device bfloat* src = is_q ? (Q_in + (ulong(r) * a.q_heads + h) * 128u)
                                  : (K_in + (ulong(r) * a.kv_heads + h) * 128u);
  const device bfloat* w = is_q ? q_norm : k_norm;
  float v[4];
  float sq = 0.0f;
  for (uint j = 0u; j < 4u; ++j) { v[j] = float(src[lane + j * 32u]); sq = fma(v[j], v[j], sq); }
  const float rs = precise::rsqrt(simd_sum(sq) / 128.0f + a.eps);
  threadgroup float nrm[128];
  for (uint j = 0u; j < 4u; ++j) {
    const uint d = lane + j * 32u;
    nrm[d] = float(bfloat(float(w[d]) * float(bfloat(v[j] * rs))));
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  // Split-half RoPE: first half [0..64) paired with second half [64..128)
  const device float* cr = cos_tab + ulong(r) * 64u;
  const device float* sr = sin_tab + ulong(r) * 64u;
  device bfloat* dst = is_q ? (Q_out + (ulong(r) * a.q_heads + h) * 128u)
                            : (K_cache + (ulong(slot) * a.kv_heads + h) * 128u);
  for (uint j = 0u; j < 4u; ++j) {
    const uint d = lane + j * 32u;
    const uint i = d & 63u;
    const float c = cr[i], s = sr[i];
    const float rot = (d < 64u) ? -nrm[d + 64u] : nrm[d - 64u];
    dst[d] = bfloat(nrm[d] * c + rot * s);
  }
}

// SiLU(gate) * up -> act
struct SiluArgs { uint rows, width; };
kernel void ds_silu_mul(const device bfloat* gate [[buffer(0)]], const device bfloat* up [[buffer(1)]],
                        device bfloat* act [[buffer(2)]], constant SiluArgs& a [[buffer(3)]],
                        uint2 p [[thread_position_in_grid]]) {
  if (p.x >= a.width || p.y >= a.rows) return;
  const ulong at = ulong(p.y) * a.width + p.x;
  const float g = float(gate[at]);
  const float sg = g / (1.0f + precise::exp(-g));
  act[at] = bfloat(sg * float(up[at]));
}

// Fast 2-stage Top-32 over FP32 logits [rows, vocab] (vocab=262144 -> 128 chunks of 2048)
// Stage 1: Grid (chunks, rows), 256 threads/TG -> writes top-32 (val, id) per chunk (8 threads per 64 vals? Simpler: 32 iterative max over 256 threads? Better: each chunk=2048 -> 1 TG of 256 threads extracts top-32 in 32 warp-max passes!)
struct TopkArgs { uint n, stride, chunks, from_ids; };
kernel void ds_topk32(const device float* logits [[buffer(0)]],
                      const device float* in_v [[buffer(1)]], const device uint* in_i [[buffer(2)]],
                      device float* out_v [[buffer(3)]], device uint* out_i [[buffer(4)]],
                      constant TopkArgs& a [[buffer(5)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint chunk = tg.x, row = tg.y;
  const uint base = chunk * 2048u;
  const uint lim = min(base + 2048u, a.n);
  // Each of 256 threads holds up to 8 candidates
  float lv[8];
  uint li[8];
  for (uint j = 0u; j < 8u; ++j) {
    const uint idx = base + j * 256u + t;
    if (idx < lim) {
      lv[j] = (a.from_ids == 0u) ? logits[ulong(row) * a.stride + idx] : in_v[ulong(row) * a.stride + idx];
      li[j] = (a.from_ids == 0u) ? idx : in_i[ulong(row) * a.stride + idx];
    } else {
      lv[j] = -INFINITY;
      li[j] = 0xFFFFFFFFu;
    }
  }
  threadgroup float bv[8];
  threadgroup uint bi[8];
  threadgroup uint picked_id;
  for (uint k = 0u; k < 32u; ++k) {
    float cur = -INFINITY;
    uint cid = 0xFFFFFFFFu;
    for (uint j = 0u; j < 8u; ++j) {
      if (lv[j] > cur || (lv[j] == cur && li[j] < cid)) { cur = lv[j]; cid = li[j]; }
    }
    for (ushort o = 16; o > 0; o >>= 1) {
      const float ov = simd_shuffle_xor(cur, o);
      const uint oi = simd_shuffle_xor(cid, o);
      if (ov > cur || (ov == cur && oi < cid)) { cur = ov; cid = oi; }
    }
    if (lane == 0u) { bv[sg] = cur; bi[sg] = cid; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
      float best = -INFINITY;
      uint bid = 0xFFFFFFFFu;
      for (uint g = 0u; g < 8u; ++g) {
        if (bv[g] > best || (bv[g] == best && bi[g] < bid)) { best = bv[g]; bid = bi[g]; }
      }
      const ulong dst = (ulong(row) * a.chunks + chunk) * 32u + k;
      out_v[dst] = best;
      out_i[dst] = bid;
      picked_id = bid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0u; j < 8u; ++j) if (li[j] == picked_id) lv[j] = -INFINITY;
  }
}

// DSpark Markov walk + confidence head + top-2 alternate branch (3 tokens) for tree verification on uncertain prose/CoT steps!
struct MwalkArgs { uint slots, rank, top, vocab, stride, hidden; };
kernel void ds_mwalk(const device float* UV [[buffer(0)]], const device uint* UI [[buffer(1)]],
                     const device bfloat* H [[buffer(2)]], const device bfloat* W1 [[buffer(3)]],
                     const device bfloat* W2 [[buffer(4)]], const device bfloat* CW [[buffer(5)]],
                     const device bfloat* CB [[buffer(6)]], constant MwalkArgs& a [[buffer(7)]],
                     device uint* seq [[buffer(8)]], device float* conf [[buffer(9)]],
                     uint t [[thread_position_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part[8][32];
  threadgroup float cpart[8];
  threadgroup uint prev;
  threadgroup uint alt_slot;
  threadgroup uint alt_tok0;
  if (t == 0u) { prev = seq[0]; alt_slot = 255u; alt_tok0 = 0u; seq[9] = 255u; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = 0u; e < a.slots; ++e) {
    const float w1 = float(W1[ulong(prev) * a.rank + t]);
    float cs = 0.0f;
    for (uint i = t; i < a.hidden; i += 256u) cs = fma(float(H[ulong(e) * a.hidden + i]), float(CW[i]), cs);
    cs = fma(w1, float(CW[a.hidden + t]), cs);
    cs = simd_sum(cs);
    if (lane == 0u) cpart[sg] = cs;
    for (uint c = 0u; c < a.top; ++c) {
      const uint cand = UI[e * a.stride + c];
      const float s = simd_sum(w1 * float(W2[ulong(min(cand, a.vocab - 1u)) * a.rank + t]));
      if (lane == 0u) part[sg][c] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
      float best = -INFINITY, second = -INFINITY;
      uint bi = 0u, si = 0u;
      bool has_second = false;
      for (uint c = 0u; c < a.top; ++c) {
        const uint cid = UI[e * a.stride + c];
        if (cid >= a.vocab) continue;
        float s = 0.0f;
        for (uint k = 0u; k < a.rank / 32u; ++k) s += part[k][c];
        s = UV[e * a.stride + c] + float(bfloat(s));
        if (s > best) {
          if (best > -INFINITY) { second = best; si = bi; has_second = true; }
          best = s; bi = c;
        } else if (s > second) {
          second = s; si = c; has_second = true;
        }
      }
      float z = float(CB[0]);
      for (uint k = 0u; k < 8u; ++k) z += cpart[k];
      const float cf = 1.0f / (1.0f + precise::exp(-z));
      conf[e] = cf;
      prev = UI[e * a.stride + bi];
      seq[1u + e] = prev;
      if (alt_slot == 255u && e < 4u && cf < 0.72f && has_second) {
        alt_slot = e;
        alt_tok0 = UI[e * a.stride + si];
        seq[9] = e;
        seq[10] = alt_tok0;
        conf[8] = max(0.05f, min(0.65f, 1.0f - cf));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // Walk up to 2 follow-up tokens on the #2 alternate branch (total 3 tokens on Branch B)
  if (alt_slot < 4u) {
    if (t == 0u) prev = alt_tok0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint follow = min(2u, a.slots - 1u - alt_slot);
    for (uint j = 0u; j < follow; ++j) {
      const uint e = alt_slot + 1u + j;
      const float w1 = float(W1[ulong(prev) * a.rank + t]);
      float cs = 0.0f;
      for (uint i = t; i < a.hidden; i += 256u) cs = fma(float(H[ulong(e) * a.hidden + i]), float(CW[i]), cs);
      cs = fma(w1, float(CW[a.hidden + t]), cs);
      cs = simd_sum(cs);
      if (lane == 0u) cpart[sg] = cs;
      for (uint c = 0u; c < a.top; ++c) {
        const uint cand = UI[e * a.stride + c];
        const float s = simd_sum(w1 * float(W2[ulong(min(cand, a.vocab - 1u)) * a.rank + t]));
        if (lane == 0u) part[sg][c] = s;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (t == 0u) {
        float best = -INFINITY;
        uint bi = 0u;
        for (uint c = 0u; c < a.top; ++c) {
          const uint cid = UI[e * a.stride + c];
          if (cid >= a.vocab) continue;
          float s = 0.0f;
          for (uint k = 0u; k < a.rank / 32u; ++k) s += part[k][c];
          s = UV[e * a.stride + c] + float(bfloat(s));
          if (s > best) { best = s; bi = c; }
        }
        float z = float(CB[0]);
        for (uint k = 0u; k < 8u; ++k) z += cpart[k];
        conf[9u + j] = 1.0f / (1.0f + precise::exp(-z));
        prev = UI[e * a.stride + bi];
        seq[11u + j] = prev;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// --- Quantized Q4_0 / Q8_0 (group-32 symmetric + half scale) matvec for Ergo-dspark draft (B=8 rows) ---
// Cuts DSpark draft weight bandwidth 2x (Q8) to 3.5x (Q4): dr 14.8ms -> ~4.8-7.8ms and frees up to 2.9 GiB on Mac A!
struct DsQArgs { uint rows, n, k, pad; };

inline float ds_xtree8(float v) {
  v += simd_shuffle_xor(v, 4);
  v += simd_shuffle_xor(v, 2);
  v += simd_shuffle_xor(v, 1);
  return v;
}

inline float ds_xtree16(float v) {
  v += simd_shuffle_xor(v, 8);
  v += simd_shuffle_xor(v, 4);
  v += simd_shuffle_xor(v, 2);
  v += simd_shuffle_xor(v, 1);
  return v;
}

template <typename OUT_T>
inline void ds_q4_mv_r8_impl(const device bfloat* X, const device uchar* Wp, const device half* Ws,
                             device OUT_T* Y, constant DsQArgs& a,
                             uint tg_x, uint sg, uint nsg, uint lane) {
  // 16 lanes/row (2 rows/simdgroup, 4 simdgroups/TG = 8 rows/TG -> 1,024-2,048 TGs across 80 M5 Ultra cores!)
  // Each 16-lane half-simdgroup reads 16 x uint4 = 256 contiguous bytes (2 exact 128B cache lines!).
  const uint n = (tg_x * nsg + sg) * 2u + (lane >> 4);
  const uint c = lane & 15u;
  if (n >= a.n) return;
  const uint groups = a.k >> 5;
  const device uint4* w16 = (const device uint4*)(Wp + ulong(n) * (a.k >> 1));
  const device half* ws = Ws + ulong(n) * groups;
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  const bool exact8 = (a.rows == 8u);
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
      for (uint r = 0u; r < 8u; ++r) {
        if (exact8 || r < a.rows) {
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
      for (uint r = 0u; r < 8u; ++r) {
        if (exact8 || r < a.rows) {
          const device bfloat4* x4 = (const device bfloat4*)(X + ulong(r) * a.k + x_off + 16u);
          float p = dot(float4(x4[0]), w4) + dot(float4(x4[1]), w5)
                  + dot(float4(x4[2]), w6) + dot(float4(x4[3]), w7);
          acc[r] = fma(p, sc, acc[r]);
        }
      }
    }
  }
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < 8u; ++r) {
    if (exact8 || r < a.rows) {
      const float s = ds_xtree16(acc[r]);
      if (c == 0u) Y[ulong(r) * a.n + n] = OUT_T(s);
    }
  }
}

template <typename OUT_T>
inline void ds_q8_mv_r8_impl(const device bfloat* X, const device char* Wp, const device half* Ws,
                             device OUT_T* Y, constant DsQArgs& a,
                             uint tg_x, uint sg, uint nsg, uint lane) {
  const uint n = (tg_x * nsg + sg) * 4u + (lane >> 3);
  const uint c = lane & 7u;
  if (n >= a.n) return;
  const uint groups = a.k >> 5;
  const device char* wp = Wp + ulong(n) * a.k;
  const device half* ws = Ws + ulong(n) * groups;
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  const bool exact8 = (a.rows == 8u);
  for (uint g = c; g < groups; g += 8u) {
    const float sc = float(ws[g]);
    const device char4* w4 = (const device char4*)(wp + 32u * g);
    const float4 w0 = float4(w4[0]), w1 = float4(w4[1]), w2 = float4(w4[2]), w3 = float4(w4[3]);
    const float4 w4v = float4(w4[4]), w5 = float4(w4[5]), w6 = float4(w4[6]), w7 = float4(w4[7]);
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 8u; ++r) {
      if (exact8 || r < a.rows) {
        const device bfloat* x = X + ulong(r) * a.k + 32u * g;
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
  }
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < 8u; ++r) {
    if (exact8 || r < a.rows) {
      const float s = ds_xtree8(acc[r]);
      if (c == 0u) Y[ulong(r) * a.n + n] = OUT_T(s);
    }
  }
}

kernel void ds_q4_mv_r8_bf16(const device bfloat* X [[buffer(0)]], const device uchar* Wp [[buffer(1)]],
                             const device half* Ws [[buffer(2)]], device bfloat* Y [[buffer(3)]],
                             constant DsQArgs& a [[buffer(4)]], uint tg_x [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  ds_q4_mv_r8_impl<bfloat>(X, Wp, Ws, Y, a, tg_x, sg, nsg, lane);
}
kernel void ds_q4_mv_r8_f32(const device bfloat* X [[buffer(0)]], const device uchar* Wp [[buffer(1)]],
                            const device half* Ws [[buffer(2)]], device float* Y [[buffer(3)]],
                            constant DsQArgs& a [[buffer(4)]], uint tg_x [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  ds_q4_mv_r8_impl<float>(X, Wp, Ws, Y, a, tg_x, sg, nsg, lane);
}
kernel void ds_q8_mv_r8_bf16(const device bfloat* X [[buffer(0)]], const device char* Wp [[buffer(1)]],
                             const device half* Ws [[buffer(2)]], device bfloat* Y [[buffer(3)]],
                             constant DsQArgs& a [[buffer(4)]], uint tg_x [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  ds_q8_mv_r8_impl<bfloat>(X, Wp, Ws, Y, a, tg_x, sg, nsg, lane);
}
kernel void ds_q8_mv_r8_f32(const device bfloat* X [[buffer(0)]], const device char* Wp [[buffer(1)]],
                            const device half* Ws [[buffer(2)]], device float* Y [[buffer(3)]],
                            constant DsQArgs& a [[buffer(4)]], uint tg_x [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  ds_q8_mv_r8_impl<float>(X, Wp, Ws, Y, a, tg_x, sg, nsg, lane);
}

// --- TP=2 DSpark In-Encoder System-Coherent Spin-Wait All-Reduce + Embed Broadcast ---
#ifndef ERGO_TP_RANK
#define ERGO_TP_RANK 0u
#endif
#pragma METAL internals : enable
#ifndef __METAL_MEMORY_SCOPE_SYSTEM__
#define __METAL_MEMORY_SCOPE_SYSTEM__ 3
#endif
namespace metal {
constexpr constant metal::thread_scope ds_scope_system = static_cast<thread_scope>(__METAL_MEMORY_SCOPE_SYSTEM__);
}

inline void ds_pair_post_wait(volatile coherent(system) device uint* sync,
                              volatile coherent(system) device uint* flag, uint x, uint t) {
  if (t != 0u) return;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, ds_scope_system);
  sync[0] = x;
  uint polls = 0u;
  while (true) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, ds_scope_system);
    if (int(flag[0] - x) >= 0) break;
    if (++polls > 200000000u) {
      sync[16] = sync[16] + 1u;
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, ds_scope_system);
      return;
    }
  }
}

inline float ds_bf16_bits(uint b) { return as_type<float>(b << 16); }

struct DsPairArgs { uint rows, width, x, pad; float eps, pad0, pad1, pad2; };

// Broadcast F32 embeddings from Rank 0 -> Rank 1, store in resid, and RMSNorm with BF16 norm weight -> x
kernel void ds_pair_bcast_embed(volatile coherent(system) device uint* sync [[buffer(0)]],
                                volatile coherent(system) device uint* flag [[buffer(1)]],
                                const device float* mine [[buffer(2)]],
                                volatile coherent(system) device uint* peer [[buffer(3)]],
                                device float* resid [[buffer(4)]],
                                const device bfloat* norm_w [[buffer(5)]],
                                device bfloat* out_x [[buffer(6)]],
                                constant DsPairArgs& a [[buffer(7)]],
                                uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[32];
  ds_pair_post_wait(sync, flag, a.x, t);
  threadgroup_barrier(mem_flags::mem_device);
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, ds_scope_system);
  device float* hr = resid + ulong(r) * a.width;
  float sq = 0.0f;
  for (uint i = t; i < a.width; i += 1024u) {
    const ulong at = ulong(r) * a.width + i;
    const float v = (ERGO_TP_RANK == 0u) ? mine[at] : as_type<float>(peer[at]);
    hr[i] = v;
    sq = fma(v, v, sq);
  }
  const float rs = precise::rsqrt(ds_tg_sum1024(sq, part, sg, lane) / float(a.width) + a.eps);
  device bfloat* yr = out_x + ulong(r) * a.width;
  for (uint i = t; i < a.width; i += 1024u) yr[i] = bfloat(hr[i] * rs * float(norm_w[i]));
}

// All-reduce BF16 partials (mine + peer) -> resid += sum -> RMSNorm(resid, norm_w) -> out_x
kernel void ds_pair_add_norm_spin(volatile coherent(system) device uint* sync [[buffer(0)]],
                                  volatile coherent(system) device uint* flag [[buffer(1)]],
                                  const device ushort* mine [[buffer(2)]],
                                  volatile coherent(system) device uint* peer [[buffer(3)]],
                                  device float* resid [[buffer(4)]],
                                  const device bfloat* norm_w [[buffer(5)]],
                                  device bfloat* out_x [[buffer(6)]],
                                  constant DsPairArgs& a [[buffer(7)]],
                                  uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[32];
  ds_pair_post_wait(sync, flag, a.x, t);
  threadgroup_barrier(mem_flags::mem_device);
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, ds_scope_system);
  device float* hr = resid + ulong(r) * a.width;
  float sq = 0.0f;
  for (uint i = t; i < a.width; i += 1024u) {
    const ulong at = ulong(r) * a.width + i;
    const uint pw = peer[at >> 1];
    const uint pb = ((at & 1u) == 0u) ? (pw & 0xFFFFu) : (pw >> 16);
    const float m = ds_bf16_bits(uint(mine[at]));
    const float o = ds_bf16_bits(pb);
    const float s = (ERGO_TP_RANK == 0u) ? (m + o) : (o + m);
    const float hv = hr[i] + s;
    hr[i] = hv;
    sq = fma(hv, hv, sq);
  }
  const float rs = precise::rsqrt(ds_tg_sum1024(sq, part, sg, lane) / float(a.width) + a.eps);
  device bfloat* yr = out_x + ulong(r) * a.width;
  for (uint i = t; i < a.width; i += 1024u) yr[i] = bfloat(hr[i] * rs * float(norm_w[i]));
}

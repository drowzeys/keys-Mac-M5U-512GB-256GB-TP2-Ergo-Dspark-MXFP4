// Amazon Ergo DSpark drafter kernels (5-layer Qwen3 GQA 64Q/8KV head_dim=128, Markov rank-256, confidence head [h, w1]).
#include <metal_stdlib>
using namespace metal;

inline float ds_tg_sum1024(float v, threadgroup float* s, uint sg, uint lane) {
  v = simd_sum(v);
  if (lane == 0u) s[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float acc = 0.0f;
  for (uint g = 0u; g < 32u; ++g) acc += s[g];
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

// DSpark Markov walk + confidence head: exact match to glm_ax_dflash2.metal gd_mwalk!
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
  if (t == 0u) prev = seq[0];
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
      float best = -INFINITY;
      uint bi = 0u;
      for (uint c = 0u; c < a.top; ++c) {
        float s = 0.0f;
        for (uint k = 0u; k < a.rank / 32u; ++k) s += part[k][c];
        s = UV[e * a.stride + c] + float(bfloat(s));
        if (UI[e * a.stride + c] < a.vocab && s > best) { best = s; bi = c; }
      }
      float z = float(CB[0]);
      for (uint k = 0u; k < 8u; ++k) z += cpart[k];
      conf[e] = 1.0f / (1.0f + precise::exp(-z));
      prev = UI[e * a.stride + bi];
      seq[1u + e] = prev;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

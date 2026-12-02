// GLM-5.3 tensor parallel over two ranks (glm_ax/tp.zig): built only when GLM_AX_TP_RANKS=2, with GX_TP_RANK 0u or 1u.
// The indexer's candidates for the merge, each rank's attention partials per head (o, max, sum) and their merge in
// rank order, and this rank's 32 heads of a whole attention's output.
#include <metal_stdlib>
using namespace metal;

#ifndef GX_TP_RANK
#define GX_TP_RANK 0u
#endif
constant constexpr uint TOPK = 2048, LAT = 512, HEADS = 64, LH = 32, REC = 516; // REC: o[512], max, sum, 2 padding

struct gx_row {
  uint slot, pos, list, nkeys;
};

// The position this rank's slot holds (blocks of 256 alternate between the ranks).
inline uint gx_slot_pos(uint slot) { return (slot >> 8) * 512u + GX_TP_RANK * 256u + (slot & 255u); }

struct gx_cand_args {
  uint rows, r0, score_stride, pad0;
};

// A score block's rows' candidates after the local top-k: rec[r0 + r][j] = (score bits, position) of list entry j
// (j < nkeys, in slot order), count[r0 + r] = nkeys. `rows` and `score` are the block's (rows from its first);
// a row before position 2048 has no scores (every visible key is kept): its scores are left 0.
// Grid (2048, rows).
kernel void gx_tp_cands(const device float* score [[buffer(0)]], const device gx_row* rows [[buffer(1)]],
                        const device int* list [[buffer(2)]], constant gx_cand_args& a [[buffer(3)]],
                        device uint2* rec [[buffer(4)]], device uint* count [[buffer(5)]],
                        uint2 p [[thread_position_in_grid]]) {
  if (p.y >= a.rows) return;
  const gx_row row = rows[p.y];
  const uint n = min(row.nkeys, TOPK);
  const ulong R = ulong(a.r0) + p.y;
  if (p.x == 0) count[R] = n;
  if (p.x >= n) return;
  const uint slot = uint(list[row.list + p.x]);
  const float sc = row.pos < TOPK ? 0.0f : score[ulong(p.y) * a.score_stride + slot];
  rec[R * TOPK + p.x] = uint2(as_type<uint>(sc), gx_slot_pos(slot));
}

// A (row, head)'s attention blocks over this rank's keys merged as gx_sparse_combine does, without the divide:
// o (scaled to the largest max), that max, the sum. Heads [32 GX_TP_RANK, +32) into `mine`, the peer's into `theirs`,
// records [rows, 32, REC]. po [rows, blocks, 64, 512], pm, pl [rows, blocks, 64]; grid (64 heads, rows), 128 threads.
kernel void gx_tp_combine_part(const device float* po [[buffer(0)]], const device float* pm [[buffer(1)]],
                               const device float* pl [[buffer(2)]], constant int& blocks [[buffer(3)]],
                               device float* mine [[buffer(4)]], device float* theirs [[buffer(5)]],
                               uint t [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const int head = int(tg.x), row = int(tg.y);
  const long first = long(row) * blocks * HEADS + head;
  float most = -3.4028234663852886e38f;
  for (int b = 0; b < blocks; b++) most = max(most, pm[first + long(b) * HEADS]);
  float total = 0.0f;
  float4 o = float4(0.0f);
  for (int b = 0; b < blocks; b++) {
    const long at = first + long(b) * HEADS;
    const float f = fast::exp(pm[at] - most);
    total += pl[at] * f;
    o += *(const device float4*)(po + at * LAT + 4 * t) * f;
  }
  const bool own = uint(head) / LH == GX_TP_RANK;
  device float* rec = (own ? mine : theirs) + (long(row) * LH + uint(head) % LH) * REC;
  *(device float4*)(rec + 4 * t) = o;
  if (t == 0) {
    rec[LAT] = most;
    rec[LAT + 1] = total;
  }
}

// This rank's heads: rank 0's record then rank 1's merged, m = max(m0, m1), o = o0 e^(m0 - m) + o1 e^(m1 - m), l
// likewise, out = o / l (bf16 [rows, 32, 512]). Grid (32 heads, rows), 128 threads x 4 dims.
kernel void gx_tp_attn_merge(const device float* mine [[buffer(0)]], const device float* theirs [[buffer(1)]],
                             device bfloat* out [[buffer(2)]], uint t [[thread_index_in_threadgroup]],
                             uint2 tg [[threadgroup_position_in_grid]]) {
  const long at = (long(tg.y) * LH + tg.x) * REC;
  const device float* r0 = (GX_TP_RANK == 0u ? mine : theirs) + at;
  const device float* r1 = (GX_TP_RANK == 0u ? theirs : mine) + at;
  const float m0 = r0[LAT], m1 = r1[LAT], m = max(m0, m1);
  const float f0 = fast::exp(m0 - m), f1 = fast::exp(m1 - m);
  const float l = r0[LAT + 1] * f0 + r1[LAT + 1] * f1;
  const float4 o = *(const device float4*)(r0 + 4 * t) * f0 + *(const device float4*)(r1 + 4 * t) * f1;
  const float4 v = l == 0.0f ? float4(0.0f) : o / l;
  *(device bfloat4*)(out + (long(tg.y) * LH + tg.x) * LAT + 4 * t) = bfloat4(v);
}

// A whole attention's output (every head, the caches whole on both ranks): this rank's 32 heads, bf16
// [rows, 64, 512] -> [rows, 32, 512]. Grid (32 heads, rows), 128 threads x 4 dims.
kernel void gx_tp_heads(const device bfloat* in [[buffer(0)]], device bfloat* out [[buffer(1)]],
                        uint t [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const long src = (long(tg.y) * HEADS + GX_TP_RANK * LH + tg.x) * LAT + 4 * t;
  const long dst = (long(tg.y) * LH + tg.x) * LAT + 4 * t;
  *(device bfloat4*)(out + dst) = *(const device bfloat4*)(in + src);
}

// --- GPU-side in-command-buffer RDMA spin-wait & fused rank-ordered add + RMSNorm ---
struct gx_pair_args {
  uint rows, width, x, picks;
  float eps, pad0, pad1, pad2;
};

inline float gx_tp_lanes(float v) {
  for (ushort d = 16; d > 0; d >>= 1) v += simd_shuffle_xor(v, d);
  return v;
}

// 1 threadgroup, 32 threads: flush prior writes to send slot, signal host service thread, spin on RDMA flag.
kernel void gx_pair_sync(device atomic_uint* sync [[buffer(0)]], device atomic_uint* flag [[buffer(1)]],
                         constant gx_pair_args& a [[buffer(2)]], uint t [[thread_index_in_threadgroup]]) {
  if (t != 0) return;
  atomic_store_explicit(&sync[0], a.x, memory_order_relaxed);
  uint polls = 0;
  while (int(atomic_load_explicit(flag, memory_order_relaxed) - a.x) < 0) {
    if (++polls > 600000000u) {
      atomic_fetch_add_explicit(&sync[16], 1u, memory_order_relaxed);
      return;
    }
  }
}

// Row r (fp32 exact): h += (rank0 + rank1), y = bf16(w * (h / rms(h))). Grid (rows), 256 threads.
kernel void gx_pair_add_rms(const device float* mine [[buffer(0)]], device atomic_uint* peer [[buffer(1)]],
                            device float* h [[buffer(2)]], const device bfloat* w [[buffer(3)]],
                            device bfloat* y [[buffer(4)]], constant gx_pair_args& a [[buffer(5)]],
                            uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  device float* row = h + ulong(r) * a.width;
  float sq = 0.0f;
  for (uint i = t; i < a.width; i += 256) {
    const ulong at = ulong(r) * a.width + i;
    const float other = as_type<float>(atomic_load_explicit(&peer[at], memory_order_relaxed));
    const float sum = (GX_TP_RANK == 0u) ? (mine[at] + other) : (other + mine[at]);
    const float v = row[i] + sum;
    row[i] = v;
    sq = fma(v, v, sq);
  }
  sq = gx_tp_lanes(sq);
  if (lane == 0) part[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float var = 0.0f;
  for (uint g = 0; g < 8; ++g) var += part[g];
  const float rs = precise::rsqrt(var / float(a.width) + a.eps);
  device bfloat* out = y + ulong(r) * a.width;
  for (uint i = t; i < a.width; i += 256) out[i] = bfloat(float(w[i]) * (row[i] * rs));
}

// Final layer (fp32 exact, no norm): h += (rank0 + rank1). Grid (width, rows), 256 threads.
kernel void gx_pair_add(const device float* mine [[buffer(0)]], device atomic_uint* peer [[buffer(1)]],
                        device float* h [[buffer(2)]], constant gx_pair_args& a [[buffer(3)]],
                        uint2 p [[thread_position_in_grid]]) {
  if (p.x >= a.width || p.y >= a.rows) return;
  const ulong at = ulong(p.y) * a.width + p.x;
  const float other = as_type<float>(atomic_load_explicit(&peer[at], memory_order_relaxed));
  const float sum = (GX_TP_RANK == 0u) ? (mine[at] + other) : (other + mine[at]);
  h[at] += sum;
}

// bf16 partial for fast large-chunk prefill (halves RDMA bytes). Grid (width, rows), 256 threads.
kernel void gx_tp_partial_bf16(device bfloat* P [[buffer(0)]], const device bfloat* Y [[buffer(1)]],
                               const device float* wts [[buffer(2)]], const device bfloat* S [[buffer(3)]],
                               constant gx_pair_args& a [[buffer(4)]], uint2 p [[thread_position_in_grid]]) {
  if (p.x >= a.width || p.y >= a.rows) return;
  const ulong r = p.y;
  const uint k = a.picks;
  float sum = 0.0f;
  for (uint j = 0; j < k; ++j) sum += wts[r * k + j] * float(Y[(r * k + j) * a.width + p.x]);
  P[r * a.width + p.x] = bfloat(sum + float(S[r * a.width + p.x]));
}

inline float gx_bf16_bits(uint b16) { return as_type<float>(b16 << 16); }

// Row r (bf16 payload): h += (rank0 + rank1), y = bf16(w * (h / rms(h))). Grid (rows), 256 threads.
kernel void gx_pair_add_rms_bf16(const device ushort* mine [[buffer(0)]], device atomic_uint* peer [[buffer(1)]],
                                 device float* h [[buffer(2)]], const device bfloat* w [[buffer(3)]],
                                 device bfloat* y [[buffer(4)]], constant gx_pair_args& a [[buffer(5)]],
                                 uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  device float* row = h + ulong(r) * a.width;
  float sq = 0.0f;
  for (uint i = t; i < a.width; i += 256) {
    const ulong at = ulong(r) * a.width + i;
    const uint pw = atomic_load_explicit(&peer[at >> 1], memory_order_relaxed);
    const float m = gx_bf16_bits(uint(mine[at]));
    const float o = gx_bf16_bits((pw >> ((at & 1u) * 16u)) & 0xFFFFu);
    const float sum = (GX_TP_RANK == 0u) ? (m + o) : (o + m);
    const float v = row[i] + sum;
    row[i] = v;
    sq = fma(v, v, sq);
  }
  sq = gx_tp_lanes(sq);
  if (lane == 0) part[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float var = 0.0f;
  for (uint g = 0; g < 8; ++g) var += part[g];
  const float rs = precise::rsqrt(var / float(a.width) + a.eps);
  device bfloat* out = y + ulong(r) * a.width;
  for (uint i = t; i < a.width; i += 256) out[i] = bfloat(float(w[i]) * (row[i] * rs));
}

// Final layer (bf16 payload, no norm): h += (rank0 + rank1). Grid (width, rows), 256 threads.
kernel void gx_pair_add_bf16(const device ushort* mine [[buffer(0)]], device atomic_uint* peer [[buffer(1)]],
                             device float* h [[buffer(2)]], constant gx_pair_args& a [[buffer(3)]],
                             uint2 p [[thread_position_in_grid]]) {
  if (p.x >= a.width || p.y >= a.rows) return;
  const ulong at = ulong(p.y) * a.width + p.x;
  const uint pw = atomic_load_explicit(&peer[at >> 1], memory_order_relaxed);
  const float m = gx_bf16_bits(uint(mine[at]));
  const float o = gx_bf16_bits((pw >> ((at & 1u) * 16u)) & 0xFFFFu);
  const float sum = (GX_TP_RANK == 0u) ? (m + o) : (o + m);
  h[at] += sum;
}

// The host's fast wait for a command buffer (GLM_AX_TP_FAST_SYNC): its last dispatch stores the step's number
// in a shared word the host spins on (the completion handler's wake costs ~0.2 ms a step).
struct gx_fence_args { uint seq, pad0, pad1, pad2; };
kernel void gx_fence(device atomic_uint* word [[buffer(0)]], constant gx_fence_args& a [[buffer(1)]],
                     uint t [[thread_position_in_grid]]) {
  if (t == 0u) atomic_store_explicit(word, a.seq, memory_order_relaxed);
}

constant constexpr uint GX_POSTED = 0u, GX_GAVE_UP = 16u;

// System-scope coherence (as MLX's fence.metal takes it): memory the host or the link writes while a kernel runs.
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
inline void gx_pair_post_wait(volatile coherent(system) device uint* sync, volatile coherent(system) device uint* flag, uint x, uint t) {
  if (t != 0u) return;
  sync[GX_POSTED] = x;
  uint polls = 0u;
  while (true) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system);
    if (int(flag[0] - x) >= 0) break;
    if (++polls > 200000000u) {
      sync[GX_GAVE_UP] = sync[GX_GAVE_UP] + 1u;
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system);
      return;
    }
  }
}

// Decode in-encoder spin-wait (no SharedEvent, no encoder break): post, wait for peer FLAG, sum + RMSNorm.
kernel void gx_pair_add_rms_spin(volatile coherent(system) device uint* sync [[buffer(0)]], volatile coherent(system) device uint* flag [[buffer(1)]],
                                 const device float* mine [[buffer(2)]], volatile coherent(system) device uint* peer [[buffer(3)]],
                                 device float* h [[buffer(4)]], const device bfloat* w [[buffer(5)]],
                                 device bfloat* y [[buffer(6)]], constant gx_pair_args& a [[buffer(7)]],
                                 uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  gx_pair_post_wait(sync, flag, a.x, t);
  threadgroup_barrier(mem_flags::mem_device);
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system);
  device float* row = h + ulong(r) * a.width;
  float sq = 0.0f;
  for (uint i = t; i < a.width; i += 256) {
    const ulong at = ulong(r) * a.width + i;
    const float other = as_type<float>(peer[at]);
    const float sum = (GX_TP_RANK == 0u) ? (mine[at] + other) : (other + mine[at]);
    const float v = row[i] + sum;
    row[i] = v;
    sq = fma(v, v, sq);
  }
  sq = gx_tp_lanes(sq);
  if (lane == 0) part[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float var = 0.0f;
  for (uint g = 0; g < 8; ++g) var += part[g];
  const float rs = precise::rsqrt(var / float(a.width) + a.eps);
  device bfloat* out = y + ulong(r) * a.width;
  for (uint i = t; i < a.width; i += 256) out[i] = bfloat(float(w[i]) * (row[i] * rs));
}

// Final layer in-encoder spin-wait (no norm). Grid (rows) threadgroups of 256 threads.
kernel void gx_pair_add_spin(volatile coherent(system) device uint* sync [[buffer(0)]], volatile coherent(system) device uint* flag [[buffer(1)]],
                             const device float* mine [[buffer(2)]], volatile coherent(system) device uint* peer [[buffer(3)]],
                             device float* h [[buffer(4)]], constant gx_pair_args& a [[buffer(5)]],
                             uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  gx_pair_post_wait(sync, flag, a.x, t);
  threadgroup_barrier(mem_flags::mem_device);
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system);
  device float* row = h + ulong(r) * a.width;
  for (uint i = t; i < a.width; i += 256) {
    const ulong at = ulong(r) * a.width + i;
    const float other = as_type<float>(peer[at]);
    const float sum = (GX_TP_RANK == 0u) ? (mine[at] + other) : (other + mine[at]);
    row[i] += sum;
  }
}

// Prompt chunks' in-encoder spin-wait (bf16 payload, as gx_pair_add_rms_bf16's sums): no encoder break, so a chunk is
// one command buffer. The peer's words are read as link-written memory (two bf16 a 32-bit word).
kernel void gx_pair_add_rms_spin_bf16(volatile coherent(system) device uint* sync [[buffer(0)]], volatile coherent(system) device uint* flag [[buffer(1)]],
                                      const device ushort* mine [[buffer(2)]], volatile coherent(system) device uint* peer [[buffer(3)]],
                                      device float* h [[buffer(4)]], const device bfloat* w [[buffer(5)]],
                                      device bfloat* y [[buffer(6)]], constant gx_pair_args& a [[buffer(7)]],
                                      uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  gx_pair_post_wait(sync, flag, a.x, t);
  threadgroup_barrier(mem_flags::mem_device);
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system);
  device float* row = h + ulong(r) * a.width;
  float sq = 0.0f;
  for (uint i = t; i < a.width; i += 256) {
    const ulong at = ulong(r) * a.width + i;
    const uint pw = peer[at >> 1];
    const float m = gx_bf16_bits(uint(mine[at]));
    const float o = gx_bf16_bits((pw >> ((at & 1u) * 16u)) & 0xFFFFu);
    const float sum = (GX_TP_RANK == 0u) ? (m + o) : (o + m);
    const float v = row[i] + sum;
    row[i] = v;
    sq = fma(v, v, sq);
  }
  sq = gx_tp_lanes(sq);
  if (lane == 0) part[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float var = 0.0f;
  for (uint g = 0; g < 8; ++g) var += part[g];
  const float rs = precise::rsqrt(var / float(a.width) + a.eps);
  device bfloat* out = y + ulong(r) * a.width;
  for (uint i = t; i < a.width; i += 256) out[i] = bfloat(float(w[i]) * (row[i] * rs));
}

// The last layer's (no norm). Grid (rows) threadgroups of 256 threads.
kernel void gx_pair_add_spin_bf16(volatile coherent(system) device uint* sync [[buffer(0)]], volatile coherent(system) device uint* flag [[buffer(1)]],
                                  const device ushort* mine [[buffer(2)]], volatile coherent(system) device uint* peer [[buffer(3)]],
                                  device float* h [[buffer(4)]], constant gx_pair_args& a [[buffer(5)]],
                                  uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  gx_pair_post_wait(sync, flag, a.x, t);
  threadgroup_barrier(mem_flags::mem_device);
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system);
  device float* row = h + ulong(r) * a.width;
  for (uint i = t; i < a.width; i += 256) {
    const ulong at = ulong(r) * a.width + i;
    const uint pw = peer[at >> 1];
    const float m = gx_bf16_bits(uint(mine[at]));
    const float o = gx_bf16_bits((pw >> ((at & 1u) * 16u)) & 0xFFFFu);
    row[i] += (GX_TP_RANK == 0u) ? (m + o) : (o + m);
  }
}

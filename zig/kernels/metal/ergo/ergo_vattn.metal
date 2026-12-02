// Ergo's full-context attention for small windows (1-16 rows: decode and draft verify) on the tensor units, after
// prefill/attention_nax.metal (this file follows it): a threadgroup (one simdgroup) takes one query head and one
// split of the keys, scores all the window's rows against 32 keys a step (tfp::attention_nax's online softmax),
// and leaves its unnormalised sums, maximum and total for ergo_gqa_merge. Keys and values are the cache rows
// [position, kv_heads, 128]; queries [rows, q_heads, 128]. Grid (splits, q_heads), 32 threads.
struct ErgoVaArgs { uint rows, q_heads, kv_heads, start, splits, per; float scale; uint pad; };

[[kernel]] void ergo_verify_attn(const device bfloat* Q [[buffer(0)]], const device bfloat* K [[buffer(1)]],
                                 const device bfloat* V [[buffer(2)]], device float* po [[buffer(3)]],
                                 device float* pm [[buffer(4)]], device float* pl [[buffer(5)]],
                                 constant ErgoVaArgs& a [[buffer(6)]], uint lane [[thread_index_in_simdgroup]],
                                 uint3 tg [[threadgroup_position_in_grid]]) {
  using namespace tfp;
  constexpr int BK = 32;
  const int sp = int(tg.x), qh = int(tg.y);
  const int kvh = qh / int(a.q_heads / a.kv_heads);
  const int qs = int(a.q_heads) * 128, ks = int(a.kv_heads) * 128;
  const int kl = int(a.start + a.rows);
  const int blocks = (kl + BK - 1) / BK;
  const int kb0 = sp * int(a.per), kb1 = min(blocks, kb0 + int(a.per));
  const int last_kb = kl / BK, first_masked = int(a.start) / BK;
  const short q_rows = short(a.rows), k_rows = short(kl % BK);
  Q += long(qh) * 128;
  K += long(kvh) * 128 + long(kb0) * BK * ks;
  V += long(kvh) * 128 + long(kb0) * BK * ks;
  const float scale2 = a.scale * 1.44269504089f;
  const short2 home = frag_home(ushort(lane));

  frag<float> acc[8];
  TF_UNROLL
  for (short i = 0; i < 8; i++) {
    acc[i] = frag<float>(0);
  }
  float top[2] = {kMasked, kMasked}, total[2] = {0.0f, 0.0f};

  for (int kb = kb0; kb < kb1; kb++) {
    const bool last_k = kb == last_kb; // a partial last block (never met when the keys fill their blocks)
    frag<float> s[2] = {frag<float>(0), frag<float>(0)};
#pragma clang loop unroll_count(4)
    for (short d = 0; d < 8; d++) {
      frag<bfloat> q, k0, k1;
      frag_get_in(q, Q, qs, 0, 16 * d, home, q_rows, kAnyCols);
      if (last_k) {
        frag_get_t_in(k0, K, ks, 0, 16 * d, home, k_rows, kAnyCols);
        frag_get_t_in(k1, K, ks, 16, 16 * d, home, k_rows, kAnyCols);
      } else {
        frag_get_t(k0, K, ks, 0, 16 * d, home);
        frag_get_t(k1, K, ks, 16, 16 * d, home);
      }
      mma_16x32<false, true>(s[0], s[1], q, k0, k1);
    }
    TF_UNROLL
    for (short f = 0; f < 2; f++) {
      TF_UNROLL
      for (short e = 0; e < 8; e++) {
        s[f][e] *= scale2;
        if (last_k && (16 * f + home.x + TF_COL(e)) >= k_rows) s[f][e] = kMasked;
      }
    }
    if (kb >= first_masked) {
      const int r0 = int(a.start) + home.y, c0 = kb * BK + home.x;
      const int tb_start = int(a.pad >> 16), tb = int(a.pad & 0xffffu);
      TF_UNROLL
      for (short f = 0; f < 2; f++) {
        TF_UNROLL
        for (short e = 0; e < 8; e++) {
          const int row_i = home.y + (e >> 2) * 8;
          const int col_k = c0 + 16 * f + TF_COL(e);
          const bool bad = (r0 + (e >> 2) * 8) < col_k ||
                           (tb_start > 0 && row_i >= tb_start && col_k > int(a.start) + tb && col_k < int(a.start) + tb_start);
          if (bad) s[f][e] = kMasked;
        }
      }
    }

    float top_new[2] = {top[0], top[1]};
    row_fold<true>(s[0], top_new);
    row_fold<true>(s[1], top_new);
    TF_UNROLL
    for (short f = 0; f < 2; f++) {
      TF_UNROLL
      for (short e = 0; e < 8; e++) {
        s[f][e] = fast::exp2(s[f][e] - top_new[e >> 2]);
      }
    }
    float scale_old[2];
    TF_UNROLL
    for (short h = 0; h < 2; h++) {
      scale_old[h] = fast::exp2(top[h] - top_new[h]);
      top[h] = top_new[h];
      total[h] = total[h] * scale_old[h];
    }
    row_fold<false>(s[0], total);
    row_fold<false>(s[1], total);
    TF_UNROLL
    for (short i = 0; i < 8; i++) {
      TF_UNROLL
      for (short e = 0; e < 8; e++) {
        acc[i][e] = acc[i][e] * scale_old[e >> 2];
      }
    }
    simdgroup_barrier(mem_flags::mem_none);

    TF_UNROLL
    for (short d = 0; d < 8; d += 2) {
      TF_UNROLL
      for (short k = 0; k < 2; k++) {
        frag<bfloat> v0, v1;
        if (last_k) {
          frag_get_in(v0, V, ks, 16 * k, 16 * d, home, k_rows, kAnyCols);
          frag_get_in(v1, V, ks, 16 * k, 16 * d + 16, home, k_rows, kAnyCols);
        } else {
          frag_get(v0, V, ks, 16 * k, 16 * d, home);
          frag_get(v1, V, ks, 16 * k, 16 * d + 16, home);
        }
        attention_pv(acc[d], acc[d + 1], s[k], v0, v1, ushort(lane));
      }
    }
    K += BK * ks;
    V += BK * ks;
  }

  // rows home.y and home.y + 8: the split's sums (zero where it holds no key the row may see), maximum (natural
  // log units, as the merge reads it) and total
  const long os = long(a.q_heads) * a.splits * 128;
  device float* O = po + (long(qh) * a.splits + sp) * 128;
  bool dead[2];
  TF_UNROLL
  for (short h = 0; h < 2; h++) {
    const int r = home.y + 8 * h;
    dead[h] = top[h] <= 0.5f * kMasked;
    if (r < int(a.rows)) {
      const long at = (long(r) * a.q_heads + qh) * a.splits + sp;
      pm[at] = dead[h] ? -INFINITY : top[h] * 0.69314718056f;
      pl[at] = dead[h] ? 0.0f : total[h];
    }
  }
  TF_UNROLL
  for (short i = 0; i < 8; i++) {
    TF_UNROLL
    for (short e = 0; e < 8; e++) {
      if (dead[e >> 2]) acc[i][e] = 0.0f;
    }
    frag_put_in(acc[i], O, int(os), 0, 16 * i, home, q_rows, kAnyCols);
  }
}

// Ring-aware NAX verify attention for DSpark sliding-window KV cache (ring % 32 == 0 -> every 32-key block is contiguous!).
struct ErgoRingVaArgs { uint rows, q_heads, kv_heads, start, splits, per, ring, window; float scale; uint non_causal; };

[[kernel]] void ergo_ring_vattn(const device bfloat* Q [[buffer(0)]], const device bfloat* K [[buffer(1)]],
                                const device bfloat* V [[buffer(2)]], device float* po [[buffer(3)]],
                                device float* pm [[buffer(4)]], device float* pl [[buffer(5)]],
                                constant ErgoRingVaArgs& a [[buffer(6)]], uint lane [[thread_index_in_simdgroup]],
                                uint3 tg [[threadgroup_position_in_grid]]) {
  using namespace tfp;
  constexpr int BK = 32;
  const int sp = int(tg.x), qh = int(tg.y);
  const int kvh = qh / int(a.q_heads / a.kv_heads);
  const int qs = int(a.q_heads) * 128, ks = int(a.kv_heads) * 128;
  const int kl = int(a.start + a.rows);
  const int k_min = (int(a.start) + 1 > int(a.window)) ? (int(a.start) + 1 - int(a.window)) : 0;
  const int blk_lo = k_min / BK;
  const int blk_hi = (kl + BK - 1) / BK;
  const int kb0 = blk_lo + sp * int(a.per);
  const int kb1 = min(blk_hi, kb0 + int(a.per));
  const int last_kb = kl / BK;
  const int first_causal_kb = int(a.start) / BK;
  const int win_edge_kb = (kl > int(a.window)) ? ((kl - int(a.window)) / BK) : -1;
  const short q_rows = short(a.rows);
  Q += long(qh) * 128;
  const device bfloat* Kb = K + long(kvh) * 128;
  const device bfloat* Vb = V + long(kvh) * 128;
  const float scale2 = a.scale * 1.44269504089f;
  const short2 home = frag_home(ushort(lane));

  frag<float> acc[8];
  TF_UNROLL
  for (short i = 0; i < 8; i++) acc[i] = frag<float>(0);
  float top[2] = {kMasked, kMasked}, total[2] = {0.0f, 0.0f};

  for (int kb = kb0; kb < kb1; kb++) {
    const int phys_row = (kb * BK) % int(a.ring);
    const device bfloat* Kp = Kb + long(phys_row) * ks;
    const device bfloat* Vp = Vb + long(phys_row) * ks;
    frag<float> s[2] = {frag<float>(0), frag<float>(0)};
#pragma clang loop unroll_count(4)
    for (short d = 0; d < 8; d++) {
      frag<bfloat> q, k0, k1;
      frag_get_in(q, Q, qs, 0, 16 * d, home, q_rows, kAnyCols);
      frag_get_t(k0, Kp, ks, 0, 16 * d, home);
      frag_get_t(k1, Kp, ks, 16, 16 * d, home);
      mma_16x32<false, true>(s[0], s[1], q, k0, k1);
    }
    TF_UNROLL
    for (short f = 0; f < 2; f++) {
      TF_UNROLL
      for (short e = 0; e < 8; e++) s[f][e] *= scale2;
    }
    if (kb <= win_edge_kb || kb >= first_causal_kb || kb == last_kb) {
      const int c0 = kb * BK + home.x;
      TF_UNROLL
      for (short f = 0; f < 2; f++) {
        TF_UNROLL
        for (short e = 0; e < 8; e++) {
          const int row_i = home.y + (e >> 2) * 8;
          const int pos = int(a.start) + row_i;
          const int col_k = c0 + 16 * f + TF_COL(e);
          const int row_lo = (pos + 1 > int(a.window)) ? (pos + 1 - int(a.window)) : 0;
          const int row_hi = (a.non_causal != 0u) ? kl : (pos + 1);
          if (col_k < row_lo || col_k >= row_hi || col_k >= kl) s[f][e] = kMasked;
        }
      }
    }

    float top_new[2] = {top[0], top[1]};
    row_fold<true>(s[0], top_new);
    row_fold<true>(s[1], top_new);
    TF_UNROLL
    for (short f = 0; f < 2; f++) {
      TF_UNROLL
      for (short e = 0; e < 8; e++) s[f][e] = fast::exp2(s[f][e] - top_new[e >> 2]);
    }
    float scale_old[2];
    TF_UNROLL
    for (short h = 0; h < 2; h++) {
      scale_old[h] = fast::exp2(top[h] - top_new[h]);
      top[h] = top_new[h];
      total[h] = total[h] * scale_old[h];
    }
    row_fold<false>(s[0], total);
    row_fold<false>(s[1], total);
    TF_UNROLL
    for (short i = 0; i < 8; i++) {
      TF_UNROLL
      for (short e = 0; e < 8; e++) acc[i][e] = acc[i][e] * scale_old[e >> 2];
    }
    simdgroup_barrier(mem_flags::mem_none);

    TF_UNROLL
    for (short d = 0; d < 8; d += 2) {
      TF_UNROLL
      for (short k = 0; k < 2; k++) {
        frag<bfloat> v0, v1;
        frag_get(v0, Vp, ks, 16 * k, 16 * d, home);
        frag_get(v1, Vp, ks, 16 * k, 16 * d + 16, home);
        attention_pv(acc[d], acc[d + 1], s[k], v0, v1, ushort(lane));
      }
    }
  }

  const long os = long(a.q_heads) * a.splits * 128;
  device float* O = po + (long(qh) * a.splits + sp) * 128;
  bool dead[2];
  TF_UNROLL
  for (short h = 0; h < 2; h++) {
    const int r = home.y + 8 * h;
    dead[h] = top[h] <= 0.5f * kMasked;
    if (r < int(a.rows)) {
      const long at = (long(r) * a.q_heads + qh) * a.splits + sp;
      pm[at] = dead[h] ? -INFINITY : top[h] * 0.69314718056f;
      pl[at] = dead[h] ? 0.0f : total[h];
    }
  }
  TF_UNROLL
  for (short i = 0; i < 8; i++) {
    TF_UNROLL
    for (short e = 0; e < 8; e++) if (dead[e >> 2]) acc[i][e] = 0.0f;
    frag_put_in(acc[i], O, int(os), 0, 16 * i, home, q_rows, kAnyCols);
  }
}

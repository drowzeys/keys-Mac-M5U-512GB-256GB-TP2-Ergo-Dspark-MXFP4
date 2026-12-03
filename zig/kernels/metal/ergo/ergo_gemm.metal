// Ergo's dense bf16 products for prompt chunks (y = x W^T, W [N, K]) on tfp::gemm_nax, and ReLU^2 in place.
TF_GEMM_NAX_KERNEL(ergo_gemm_bf16, bfloat16_t, false, true, false, false)

// a [rows, n] = bf16(max(a, 0)^2), 8 values a thread. dims: (n, rows). Grid (n / 8, rows).
[[kernel]] void ergo_relu2_bf16(device bfloat* a [[buffer(0)]], constant uint2& dims [[buffer(1)]],
                                uint2 gid [[thread_position_in_grid]]) {
  if (gid.x * 8u >= dims.x || gid.y >= dims.y) return;
  device bfloat4* p = (device bfloat4*)(a + ulong(gid.y) * dims.x + gid.x * 8u);
  const float4 u = max(float4(p[0]), 0.0f), v = max(float4(p[1]), 0.0f);
  p[0] = bfloat4(u * u);
  p[1] = bfloat4(v * v);
}

// Q8_0 (int8 + f16 group-32 scale) dense GEMM on M5 Ultra NAX tensor units (64x64x64, 4 simdgroups = 128 threads).
struct Q8NaxArgs { uint rows, n, k, pad; };

template <uint MODE>
inline void ergo_q8_nax_impl(const device bfloat* X, const device char* Wp, const device half* Ws,
                             device void* Yraw, constant Q8NaxArgs& a,
                             threadgroup bfloat* xs, threadgroup bfloat* ws,
                             uint2 tg, ushort tid, ushort sg, ushort lane) {
  using namespace tfp;
  constexpr uint LD = 72u;
  const uint r0 = tg.y * 64u, n0 = tg.x * 64u;
  const uint sr = sg >> 1, sn = sg & 1u;
  const uint groups = a.k >> 5;
  const short2 home = frag_home(lane);
  const uint lr = tid >> 1;
  const uint gl = tid & 1u;
  const uint kc = gl * 32u;
  const uint gr_x = r0 + lr;
  const uint gn_w = n0 + lr;

  frag<float> acc[2][2];
  TF_UNROLL for (short m = 0; m < 2; ++m)
    TF_UNROLL for (short j = 0; j < 2; ++j) acc[m][j] = frag<float>(0.0f);

  for (uint k0 = 0u; k0 < a.k; k0 += 64u) {
    threadgroup uint4* xd = (threadgroup uint4*)(xs + lr * LD + kc);
    if (gr_x < a.rows && k0 + kc < a.k) {
      const device uint4* xsrc = (const device uint4*)(X + ulong(gr_x) * a.k + k0 + kc);
      xd[0] = xsrc[0]; xd[1] = xsrc[1]; xd[2] = xsrc[2]; xd[3] = xsrc[3];
    } else {
      xd[0] = uint4(0u); xd[1] = uint4(0u); xd[2] = uint4(0u); xd[3] = uint4(0u);
    }

    threadgroup bfloat4* wd = (threadgroup bfloat4*)(ws + lr * LD + kc);
    if (gn_w < a.n && k0 + kc < a.k) {
      const float sc = float(Ws[ulong(gn_w) * groups + (k0 >> 5) + gl]);
      const device char4* w4 = (const device char4*)(Wp + ulong(gn_w) * a.k + k0 + kc);
      TF_UNROLL for (short i = 0; i < 8; ++i) wd[i] = bfloat4(float4(w4[i]) * sc);
    } else {
      const bfloat4 z = bfloat4(bfloat(0.0f));
      TF_UNROLL for (short i = 0; i < 8; ++i) wd[i] = z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    TF_UNROLL for (short kk = 0; kk < 64; kk += 16) {
      frag<bfloat> a0, a1, b0, b1;
#ifndef TF_SIMD_FRAGS
      frag_get_tg(b0, ws, LD, int(sn * 32u), kk, home);
      frag_get_tg(b1, ws, LD, int(sn * 32u + 16u), kk, home);
      frag_get_tg(a0, xs, LD, int(sr * 32u), kk, home);
      frag_get_tg(a1, xs, LD, int(sr * 32u + 16u), kk, home);
#else
      frag_get_t(b0, ws, LD, int(sn * 32u), kk, home);
      frag_get_t(b1, ws, LD, int(sn * 32u + 16u), kk, home);
      frag_get(a0, xs, LD, int(sr * 32u), kk, home);
      frag_get(a1, xs, LD, int(sr * 32u + 16u), kk, home);
#endif
      mma_16x32<false, true>(acc[0][0], acc[0][1], a0, b0, b1);
      mma_16x32<false, true>(acc[1][0], acc[1][1], a1, b0, b1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  TF_UNROLL for (short m = 0; m < 2; ++m) {
    TF_UNROLL for (short j = 0; j < 2; ++j) {
      TF_UNROLL for (short e = 0; e < 8; ++e) {
        const uint rr = r0 + sr * 32u + uint(m) * 16u + uint(home.y + ((e >> 2) * 8));
        const uint cc = n0 + sn * 32u + uint(j) * 16u + uint(home.x + TF_COL(e));
        if (rr < a.rows && cc < a.n) {
          const float s = acc[m][j][e];
          const ulong at = ulong(rr) * a.n + cc;
          if (MODE == 0u) ((device bfloat*)Yraw)[at] = bfloat(s);
          else if (MODE == 1u) { const float v = max(float(bfloat(s)), 0.0f); ((device bfloat*)Yraw)[at] = bfloat(v * v); }
          else ((device float*)Yraw)[at] = s;
        }
      }
    }
  }
}

[[kernel]] void ergo_q8_nax_bf16(const device bfloat* X [[buffer(0)]], const device char* Wp [[buffer(1)]],
                                 const device half* Ws [[buffer(2)]], device void* Y [[buffer(3)]],
                                 constant Q8NaxArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                                 ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat xs[64u * 72u], ws[64u * 72u];
  ergo_q8_nax_impl<0u>(X, Wp, Ws, Y, a, xs, ws, tg, tid, sg, lane);
}
[[kernel]] void ergo_q8_nax_relu2(const device bfloat* X [[buffer(0)]], const device char* Wp [[buffer(1)]],
                                  const device half* Ws [[buffer(2)]], device void* Y [[buffer(3)]],
                                  constant Q8NaxArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                                  ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat xs[64u * 72u], ws[64u * 72u];
  ergo_q8_nax_impl<1u>(X, Wp, Ws, Y, a, xs, ws, tg, tid, sg, lane);
}
[[kernel]] void ergo_q8_nax_f32(const device bfloat* X [[buffer(0)]], const device char* Wp [[buffer(1)]],
                                const device half* Ws [[buffer(2)]], device void* Y [[buffer(3)]],
                                constant Q8NaxArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                                ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat xs[64u * 72u], ws[64u * 72u];
  ergo_q8_nax_impl<2u>(X, Wp, Ws, Y, a, xs, ws, tg, tid, sg, lane);
}

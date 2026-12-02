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

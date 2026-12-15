// C entry point for the MAX custom op: packs row-major operands into the
// layout that ripple_matmul_f32_f32p_f32p_sme_mopa (from ripple-test-suite)
// expects, then runs it.
//
// The kernel computes out = clamp(x @ w + bias, clamp_min, clamp_max) on
// 32 x 32 tiles (2 x 2 SME ZA tiles at a 512-bit streaming vector length):
//   - LHS, for each 32-row block starting at m: lhs[m*K + k*32 + i] = x[m+i][k]
//   - RHS, for each 32-column block starting at n, at offset n*(K+1):
//       32 bias values, then rhs[k*32 + j] = w[k][n+j]
// Padding rows and columns are zero.

#include <arm_sme.h>
#include <cstdlib>
#include <cstring>

#include "ripple_matmul_f32_f32p_f32p_sme_mopa.h"

namespace {
constexpr size_t kBlock = 32;
constexpr size_t kStreamingVectorBytes = 64;

// The kernel hard-codes a 512-bit streaming vector length.
bool streaming_vector_length_ok() __arm_streaming_compatible {
  return __arm_has_sme() && svcntsb() == kStreamingVectorBytes;
}

size_t round_up(size_t v) { return (v + kBlock - 1) / kBlock * kBlock; }
} // namespace

// Number of ripple_sme_pack_rhs calls, to check whether the graph compiler
// folded the packing into a constant (see bench_mnist.py).
static size_t pack_rhs_calls = 0;

extern "C" size_t ripple_sme_pack_rhs_size(size_t N, size_t K) {
  return round_up(N) * (K + 1);
}

extern "C" size_t ripple_sme_pack_rhs_calls() { return pack_rhs_calls; }

// Packs w [K, N] and bias [N] into `packed`, which holds
// ripple_sme_pack_rhs_size(N, K) floats.
extern "C" void ripple_sme_pack_rhs(float *packed, const float *w,
                                    const float *bias, size_t N, size_t K) {
  ++pack_rhs_calls;
  const size_t Np = round_up(N);
  std::memset(packed, 0, ripple_sme_pack_rhs_size(N, K) * sizeof(float));
  for (size_t nb = 0; nb < Np; nb += kBlock) {
    float *blk = packed + nb * (K + 1);
    for (size_t j = 0; j < kBlock && nb + j < N; ++j) {
      blk[j] = bias[nb + j];
      for (size_t k = 0; k < K; ++k)
        blk[kBlock + k * kBlock + j] = w[k * N + nb + j];
    }
  }
}

// out = clamp(x @ w + bias) with w and bias already packed by
// ripple_sme_pack_rhs. Only x is packed here. `out` rows are `ldo` floats
// apart, so a caller can compute a column block of a wider output: pass
// rhs_packed + n0 * (K + 1) and out + n0, with N the block width.
extern "C" int ripple_sme_linear_packed_ld(float *out, size_t ldo,
                                           const float *x,
                                           const float *rhs_packed, size_t M,
                                           size_t N, size_t K, float clamp_min,
                                           float clamp_max) {
  if (!streaming_vector_length_ok())
    return 1;
  const size_t Mp = round_up(M);
  float *lhs = static_cast<float *>(std::calloc(Mp * K, sizeof(float)));
  if (!lhs)
    return 2;
  for (size_t m = 0; m < M; ++m)
    for (size_t k = 0; k < K; ++k)
      lhs[(m / kBlock) * kBlock * K + k * kBlock + m % kBlock] = x[m * K + k];
  ripple_matmul_f32_f32p_f32p_sme_mopa(M, N, K, lhs, rhs_packed, out,
                                       /*dst_stride_row=*/ldo * sizeof(float),
                                       /*dst_stride_col=*/sizeof(float),
                                       clamp_min, clamp_max);
  std::free(lhs);
  return 0;
}

extern "C" int ripple_sme_linear_packed(float *out, const float *x,
                                        const float *rhs_packed, size_t M,
                                        size_t N, size_t K, float clamp_min,
                                        float clamp_max) {
  return ripple_sme_linear_packed_ld(out, N, x, rhs_packed, M, N, K,
                                     clamp_min, clamp_max);
}

// Packs w and bias on every call, then runs the kernel.
extern "C" int ripple_sme_linear(float *out, const float *x, const float *w,
                                 const float *bias, size_t M, size_t N,
                                 size_t K, float clamp_min, float clamp_max) {
  if (!streaming_vector_length_ok())
    return 1;
  float *rhs = static_cast<float *>(
      std::malloc(ripple_sme_pack_rhs_size(N, K) * sizeof(float)));
  if (!rhs)
    return 2;
  ripple_sme_pack_rhs(rhs, w, bias, N, K);
  const int rc =
      ripple_sme_linear_packed(out, x, rhs, M, N, K, clamp_min, clamp_max);
  std::free(rhs);
  return rc;
}

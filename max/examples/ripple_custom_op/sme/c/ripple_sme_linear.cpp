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

extern "C" int ripple_sme_linear(float *out, const float *x, const float *w,
                                 const float *bias, size_t M, size_t N,
                                 size_t K, float clamp_min, float clamp_max) {
  if (!streaming_vector_length_ok())
    return 1;
  const size_t Mp = round_up(M), Np = round_up(N);
  float *lhs = static_cast<float *>(std::calloc(Mp * K, sizeof(float)));
  float *rhs = static_cast<float *>(std::calloc(Np * (K + 1), sizeof(float)));
  if (!lhs || !rhs) {
    std::free(lhs);
    std::free(rhs);
    return 2;
  }
  for (size_t m = 0; m < M; ++m)
    for (size_t k = 0; k < K; ++k)
      lhs[(m / kBlock) * kBlock * K + k * kBlock + m % kBlock] = x[m * K + k];
  for (size_t nb = 0; nb < Np; nb += kBlock) {
    float *blk = rhs + nb * (K + 1);
    for (size_t j = 0; j < kBlock && nb + j < N; ++j) {
      blk[j] = bias[nb + j];
      for (size_t k = 0; k < K; ++k)
        blk[kBlock + k * kBlock + j] = w[k * N + nb + j];
    }
  }
  ripple_matmul_f32_f32p_f32p_sme_mopa(M, N, K, lhs, rhs, out,
                                       /*dst_stride_row=*/N * sizeof(float),
                                       /*dst_stride_col=*/sizeof(float),
                                       clamp_min, clamp_max);
  std::free(lhs);
  std::free(rhs);
  return 0;
}

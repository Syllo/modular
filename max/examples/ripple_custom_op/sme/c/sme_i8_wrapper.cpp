// C entry points for the int8 MAX custom ops, around
// ripple_matmul_i8_i8p_i8p_sme_mopa from ripple-test-suite.
//
// The kernel computes, for each output element,
//   q = clamp(roundeven(float(bias[n] + sum_k lhs[m][k] * rhs[k][n])
//                       * scale[n] + zero_point), clamp_min, clamp_max)
// on 32 x 32 int32 tiles (SMOPA, 4 k values per step). Layouts, with
// Kp = K rounded up to 4 and kg = k / 4:
//   - LHS, for each 32-row panel p: lhs[p*32*Kp + kg*128 + i*4 + k%4]
//     = x[p*32 + i][k]
//   - RHS, for each 32-column block b, (Kp/4 + 2) * 128 bytes: 32 int32
//     biases, then rhs[kg*128 + j*4 + k%4] = w[k][b*32 + j], then 32 float
//     scales. bench_mnist.py / mnist_int8.py build it with numpy.
// The kernel doesn't subtract an input zero point: fold it into the bias.

#include <arm_sme.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <pthread.h>
#include <sched.h>

#include "ripple_matmul_i8_i8p_i8p_sme_mopa.h"

// From sme_f32_wrapper.cpp.
bool ripple_sme_pin_to_cluster(size_t cluster, cpu_set_t *saved);
void ripple_sme_restore_affinity(const cpu_set_t *saved);

namespace {
constexpr size_t kBlock = 32;
constexpr size_t kGroup = 4;

size_t round_up(size_t v, size_t to) { return (v + to - 1) / to * to; }

int8_t saturate(float v) {
  return static_cast<int8_t>(std::fmin(127.0f, std::fmax(-128.0f, v)));
}
} // namespace

extern "C" size_t ripple_sme_i8_pack_lhs_size(size_t M, size_t K) {
  return round_up(M, kBlock) * round_up(K, kGroup);
}

extern "C" size_t ripple_sme_i8_pack_rhs_size(size_t N, size_t K) {
  return round_up(N, kBlock) / kBlock * (round_up(K, kGroup) / kGroup + 2) *
         kBlock * kGroup;
}

// The packed layout keeps each group of 4 k values of a row together, so
// when K is a multiple of 4 packing is a 32 x K/4 transpose of 32-bit words:
// panel32[kg*32 + i] = row32(i)[kg]. `load` returns the word of row i,
// group kg. Rows past M are zero.
template <typename Load>
void pack_panels(int8_t *dst, size_t M, size_t K, size_t panel_begin,
                 size_t panel_end, Load load) {
  const size_t groups = K / kGroup;
  for (size_t p = panel_begin; p < panel_end; ++p) {
    uint32_t *panel = reinterpret_cast<uint32_t *>(dst + p * kBlock * K);
    const size_t rows = M - p * kBlock < kBlock ? M - p * kBlock : kBlock;
    for (size_t i = 0; i < rows; ++i)
      for (size_t g = 0; g < groups; ++g)
        panel[g * kBlock + i] = load(p * kBlock + i, g);
    for (size_t i = rows; i < kBlock; ++i)
      for (size_t g = 0; g < groups; ++g)
        panel[g * kBlock + i] = 0;
  }
}

// Packs panels [panel_begin, panel_end) of int8 x [M, K]. Padding is zero.
extern "C" void ripple_sme_i8_pack_lhs(int8_t *dst, const int8_t *x, size_t M,
                                       size_t K, size_t panel_begin,
                                       size_t panel_end) {
  const size_t Kp = round_up(K, kGroup);
  if (K == Kp) {
    pack_panels(dst, M, K, panel_begin, panel_end, [&](size_t m, size_t g) {
      uint32_t word;
      std::memcpy(&word, x + m * K + g * kGroup, sizeof(word));
      return word;
    });
    return;
  }
  for (size_t p = panel_begin; p < panel_end; ++p) {
    int8_t *panel = dst + p * kBlock * Kp;
    std::memset(panel, 0, kBlock * Kp);
    for (size_t i = 0; i < kBlock && p * kBlock + i < M; ++i) {
      const int8_t *row = x + (p * kBlock + i) * K;
      for (size_t k = 0; k < K; ++k)
        panel[(k / kGroup) * kBlock * kGroup + i * kGroup + k % kGroup] =
            row[k];
    }
  }
}

// Quantizes float x [M, K] to q = round(x * inv_scale) + zero_point,
// saturated to int8, and packs it like ripple_sme_i8_pack_lhs.
extern "C" void ripple_sme_quant_pack_lhs(int8_t *dst, const float *x,
                                          size_t M, size_t K, float inv_scale,
                                          int32_t zero_point,
                                          size_t panel_begin,
                                          size_t panel_end) {
  const size_t Kp = round_up(K, kGroup);
  const float zp = static_cast<float>(zero_point);
  auto quant = [&](float v) {
    return static_cast<uint8_t>(saturate(std::nearbyint(v * inv_scale) + zp));
  };
  if (K == Kp) {
    pack_panels(dst, M, K, panel_begin, panel_end, [&](size_t m, size_t g) {
      const float *v = x + m * K + g * kGroup;
      return uint32_t(quant(v[0])) | uint32_t(quant(v[1])) << 8 |
             uint32_t(quant(v[2])) << 16 | uint32_t(quant(v[3])) << 24;
    });
    return;
  }
  for (size_t p = panel_begin; p < panel_end; ++p) {
    int8_t *panel = dst + p * kBlock * Kp;
    std::memset(panel, 0, kBlock * Kp);
    for (size_t i = 0; i < kBlock && p * kBlock + i < M; ++i) {
      const float *row = x + (p * kBlock + i) * K;
      for (size_t k = 0; k < K; ++k)
        panel[(k / kGroup) * kBlock * kGroup + i * kGroup + k % kGroup] =
            static_cast<int8_t>(quant(row[k]));
    }
  }
}

// out [M, N] int8, rows `ldo` bytes apart, from packed operands. For a
// column block starting at n0 (a multiple of 32), pass
// rhs_packed + ripple_sme_i8_pack_rhs_size(n0, K) and out + n0.
// Returns 1 without SME at a 512-bit streaming vector length, 3 if the
// thread can't be pinned to `cluster`.
extern "C" int ripple_sme_i8_matmul_on_cluster(
    size_t cluster, int8_t *out, size_t ldo, const int8_t *lhs_packed,
    const int8_t *rhs_packed, size_t M, size_t N, size_t K, int32_t clamp_min,
    int32_t clamp_max, int32_t zero_point) {
  if (!__arm_has_sme() || svcntsb() != 64)
    return 1;
  cpu_set_t saved;
  if (!ripple_sme_pin_to_cluster(cluster, &saved))
    return 3;
  ripple_matmul_i8_i8p_i8p_sme_mopa(M, N, K, lhs_packed, rhs_packed, out,
                                    /*dst_stride_row=*/ldo,
                                    /*dst_stride_col=*/1, clamp_min,
                                    clamp_max, zero_point);
  ripple_sme_restore_affinity(&saved);
  return 0;
}

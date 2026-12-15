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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <pthread.h>
#include <sched.h>
#include <vector>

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

namespace {
// CPU sets of the clusters, ordered by cluster_id, read once from sysfs.
// Cores in a cluster share one SME unit on the CPUs we tested.
const std::vector<cpu_set_t> &cluster_cpu_sets() {
  static const std::vector<cpu_set_t> sets = [] {
    std::map<int, cpu_set_t> by_id;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
      char path[96];
      std::snprintf(path, sizeof(path),
                    "/sys/devices/system/cpu/cpu%d/topology/cluster_id", cpu);
      FILE *f = std::fopen(path, "r");
      if (!f)
        break;
      int id = 0;
      if (std::fscanf(f, "%d", &id) == 1) {
        cpu_set_t &set = by_id.try_emplace(id).first->second;
        CPU_SET(cpu, &set);
      }
      std::fclose(f);
    }
    // RIPPLE_SME_CORE_OFFSET=<i> narrows each set to the cluster's i-th
    // core (wrapping), to pin SME threads to one core instead of the cluster.
    const char *offset_env = std::getenv("RIPPLE_SME_CORE_OFFSET");
    std::vector<cpu_set_t> result;
    for (auto &entry : by_id) {
      cpu_set_t set = entry.second;
      if (offset_env && *offset_env) {
        std::vector<int> cpus;
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
          if (CPU_ISSET(cpu, &set))
            cpus.push_back(cpu);
        CPU_ZERO(&set);
        CPU_SET(cpus[std::strtoul(offset_env, nullptr, 10) % cpus.size()],
                &set);
      }
      result.push_back(set);
    }
    return result;
  }();
  return sets;
}
} // namespace

extern "C" size_t ripple_sme_num_clusters() {
  return cluster_cpu_sets().size();
}

// Pins the calling thread to `cluster`'s cores and saves its old affinity
// in `saved`. Also used by sme_i8_wrapper.cpp.
bool ripple_sme_pin_to_cluster(size_t cluster, cpu_set_t *saved) {
  const std::vector<cpu_set_t> &sets = cluster_cpu_sets();
  pthread_t self = pthread_self();
  return cluster < sets.size() &&
         pthread_getaffinity_np(self, sizeof(*saved), saved) == 0 &&
         pthread_setaffinity_np(self, sizeof(cpu_set_t), &sets[cluster]) == 0;
}

void ripple_sme_restore_affinity(const cpu_set_t *saved) {
  pthread_setaffinity_np(pthread_self(), sizeof(*saved), saved);
}

// ripple_sme_linear_packed_ld on a core of `cluster`: pins the calling thread
// to that cluster's cores for the call, then restores its affinity. Returns 3
// if the cluster doesn't exist or the thread can't be pinned.
extern "C" int ripple_sme_linear_packed_ld_on_cluster(
    size_t cluster, float *out, size_t ldo, const float *x,
    const float *rhs_packed, size_t M, size_t N, size_t K, float clamp_min,
    float clamp_max) {
  const std::vector<cpu_set_t> &sets = cluster_cpu_sets();
  if (cluster >= sets.size())
    return 3;
  pthread_t self = pthread_self();
  cpu_set_t saved;
  if (pthread_getaffinity_np(self, sizeof(saved), &saved) != 0 ||
      pthread_setaffinity_np(self, sizeof(cpu_set_t), &sets[cluster]) != 0)
    return 3;
  const int rc = ripple_sme_linear_packed_ld(out, ldo, x, rhs_packed, M, N, K,
                                             clamp_min, clamp_max);
  pthread_setaffinity_np(self, sizeof(saved), &saved);
  return rc;
}

// Activation packing for the two-phase path: the graph runs a pack op, then
// a matmul op on the packed activations (see sme_ops.mojo).

extern "C" size_t ripple_sme_pack_lhs_size(size_t M, size_t K) {
  return round_up(M) * K;
}

// Scalar version: packs panels [panel_begin, panel_end) of x [M, K] into
// 32-row panels, with zeros for padding rows.
extern "C" void ripple_sme_pack_lhs_scalar(float *dst, const float *x,
                                           size_t M, size_t K,
                                           size_t panel_begin,
                                           size_t panel_end) {
  for (size_t p = panel_begin; p < panel_end; ++p) {
    float *panel = dst + p * kBlock * K;
    for (size_t i = 0; i < kBlock; ++i) {
      const size_t m = p * kBlock + i;
      if (m < M) {
        for (size_t k = 0; k < K; ++k)
          panel[k * kBlock + i] = x[m * K + k];
      } else {
        for (size_t k = 0; k < K; ++k)
          panel[k * kBlock + i] = 0.0f;
      }
    }
  }
}

// out = clamp(lhs @ rhs) on already packed operands, M rows starting at the
// panel `lhs_packed` points to; `out` rows are `ldo` floats apart.
extern "C" int ripple_sme_matmul_prepacked_ld(float *out, size_t ldo,
                                              const float *lhs_packed,
                                              const float *rhs_packed,
                                              size_t M, size_t N, size_t K,
                                              float clamp_min,
                                              float clamp_max) {
  if (!streaming_vector_length_ok())
    return 1;
  ripple_matmul_f32_f32p_f32p_sme_mopa(M, N, K, lhs_packed, rhs_packed, out,
                                       /*dst_stride_row=*/ldo * sizeof(float),
                                       /*dst_stride_col=*/sizeof(float),
                                       clamp_min, clamp_max);
  return 0;
}

// ripple_sme_matmul_prepacked_ld pinned to `cluster` for the call.
extern "C" int ripple_sme_matmul_prepacked_ld_on_cluster(
    size_t cluster, float *out, size_t ldo, const float *lhs_packed,
    const float *rhs_packed, size_t M, size_t N, size_t K, float clamp_min,
    float clamp_max) {
  const std::vector<cpu_set_t> &sets = cluster_cpu_sets();
  if (cluster >= sets.size())
    return 3;
  pthread_t self = pthread_self();
  cpu_set_t saved;
  if (pthread_getaffinity_np(self, sizeof(saved), &saved) != 0 ||
      pthread_setaffinity_np(self, sizeof(cpu_set_t), &sets[cluster]) != 0)
    return 3;
  const int rc = ripple_sme_matmul_prepacked_ld(
      out, ldo, lhs_packed, rhs_packed, M, N, K, clamp_min, clamp_max);
  pthread_setaffinity_np(self, sizeof(saved), &saved);
  return rc;
}

// SME floor for the MNIST MLP: runs the Ripple SME matmul kernel on each
// layer's shapes with pre-packed operands, one thread per CPU cluster pinned
// to it, rows split by share0 like ripple_sme_matmul_prepacked_pinned.
// Packing isn't timed.
//
// Usage: sme_layers_bench [--i8] <batch> <share0> [<share0> ...]
// --i8 times ripple_matmul_i8_i8p_i8p_sme_mopa instead of the f32 kernel.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <pthread.h>
#include <sched.h>
#include <string>
#include <vector>

#include "ripple_matmul_f32_f32p_f32p_sme_mopa.h"
#include "ripple_matmul_i8_i8p_i8p_sme_mopa.h"

namespace {
constexpr size_t kBlock = 32;
constexpr int kReps = 30;
size_t round_up(size_t v) { return (v + kBlock - 1) / kBlock * kBlock; }
bool use_i8 = false;

std::vector<cpu_set_t> clusters() {
  std::map<int, cpu_set_t> by_id;
  for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
    char path[96];
    std::snprintf(path, sizeof(path),
                  "/sys/devices/system/cpu/cpu%d/topology/cluster_id", cpu);
    FILE *f = std::fopen(path, "r");
    if (!f)
      break;
    int id = 0;
    if (std::fscanf(f, "%d", &id) == 1)
      CPU_SET(cpu, &by_id.try_emplace(id).first->second);
    std::fclose(f);
  }
  std::vector<cpu_set_t> result;
  for (auto &e : by_id)
    result.push_back(e.second);
  return result;
}

// Same split as _cluster_start in sme_ops.mojo.
size_t cluster_start(size_t c, size_t n_clusters, size_t work, double share0) {
  if (c == 0)
    return 0;
  if (c >= n_clusters)
    return work;
  double rest = (1 - share0) / double(n_clusters - 1);
  double frac = share0 + double(c - 1) * rest;
  return std::min(work, size_t(frac * double(work) + 0.5));
}

struct Layer {
  size_t K, N;
};

struct Job {
  const cpu_set_t *cpus;
  pthread_barrier_t *barrier;
  const void *lhs, *rhs;
  void *out;
  size_t m0, rows, N, K;
  double busy_s = 0;  // median per-rep time of this thread's own slice
};

void *run_job(void *arg) {
  Job *job = static_cast<Job *>(arg);
  pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), job->cpus);
  std::vector<double> times;
  for (int r = 0; r < kReps + 1; ++r) {
    pthread_barrier_wait(job->barrier);
    auto t0 = std::chrono::steady_clock::now();
    if (job->rows && use_i8)
      ripple_matmul_i8_i8p_i8p_sme_mopa(
          job->rows, job->N, job->K,
          static_cast<const int8_t *>(job->lhs) + job->m0 * job->K, job->rhs,
          static_cast<int8_t *>(job->out) + job->m0 * job->N, job->N, 1, -128,
          127, 0);
    else if (job->rows)
      ripple_matmul_f32_f32p_f32p_sme_mopa(
          job->rows, job->N, job->K,
          static_cast<const float *>(job->lhs) + job->m0 * job->K, job->rhs,
          static_cast<float *>(job->out) + job->m0 * job->N,
          job->N * sizeof(float), sizeof(float), -1e30f, 1e30f);
    times.push_back(
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count());
    pthread_barrier_wait(job->barrier);
  }
  times.erase(times.begin());  // warmup
  std::nth_element(times.begin(), times.begin() + times.size() / 2,
                   times.end());
  job->busy_s = times[times.size() / 2];
  return nullptr;
}

// Median wall time of one layer, in seconds; also fills per-cluster times.
double time_layer(const std::vector<cpu_set_t> &cpus, size_t M, Layer layer,
                  double share0, std::vector<double> &per_cluster) {
  const size_t Mp = round_up(M), Np = round_up(layer.N);
  // Buffers sized for f32; the int8 layouts (K a multiple of 4) are smaller.
  // Small values keep int8 accumulators and the scale away from overflow.
  std::vector<float> lhs(Mp * layer.K, use_i8 ? 0.0f : 0.25f);
  std::vector<float> rhs(Np * (layer.K + 2), use_i8 ? 0.0f : 0.5f);
  std::vector<float> out(M * layer.N);
  const size_t n = cpus.size(), work = Mp / kBlock;
  pthread_barrier_t barrier;
  pthread_barrier_init(&barrier, nullptr, unsigned(n + 1));
  std::vector<Job> jobs(n);
  std::vector<pthread_t> threads(n);
  for (size_t c = 0; c < n; ++c) {
    size_t first = cluster_start(c, n, work, share0);
    size_t last = cluster_start(c + 1, n, work, share0);
    size_t m0 = first * kBlock;
    size_t rows = last > first ? std::min(last * kBlock, M) - m0 : 0;
    jobs[c] = Job{&cpus[c], &barrier, lhs.data(), rhs.data(), out.data(),
                  m0,       rows,     layer.N,    layer.K};
    pthread_create(&threads[c], nullptr, run_job, &jobs[c]);
  }
  std::vector<double> walls;
  for (int r = 0; r < kReps + 1; ++r) {
    pthread_barrier_wait(&barrier);
    auto t0 = std::chrono::steady_clock::now();
    pthread_barrier_wait(&barrier);
    walls.push_back(
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count());
  }
  for (auto &t : threads)
    pthread_join(t, nullptr);
  pthread_barrier_destroy(&barrier);
  per_cluster.clear();
  for (auto &j : jobs)
    per_cluster.push_back(j.busy_s);
  walls.erase(walls.begin());
  std::nth_element(walls.begin(), walls.begin() + walls.size() / 2,
                   walls.end());
  return walls[walls.size() / 2];
}
} // namespace

int main(int argc, char **argv) {
  if (argc > 1 && std::string(argv[1]) == "--i8") {
    use_i8 = true;
    ++argv;
    --argc;
  }
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s [--i8] <batch> <share0> [<share0> ...]\n",
                 argv[0]);
    return 1;
  }
  const size_t M = std::strtoul(argv[1], nullptr, 10);
  const std::vector<Layer> layers = {{784, 256}, {256, 128}, {128, 10}};
  const std::vector<cpu_set_t> cpus = clusters();
  std::printf("%s, batch %zu, %zu clusters, median of %d reps\n",
              use_i8 ? "int8" : "f32", M, cpus.size(), kReps);
  for (int a = 2; a < argc; ++a) {
    const double share0 = std::strtod(argv[a], nullptr);
    double total = 0;
    std::printf("share0 %.3f\n", share0);
    for (Layer layer : layers) {
      std::vector<double> per;
      double s = time_layer(cpus, M, layer, share0, per);
      total += s;
      double useful = 2.0 * M * layer.N * layer.K / s / 1e9;
      double padded = 2.0 * round_up(M) * round_up(layer.N) * layer.K / s / 1e9;
      std::printf("  %4zu -> %3zu: %7.3f ms  %6.0f GOP/s useful, %6.0f "
                  "padded; per cluster ms:",
                  layer.K, layer.N, s * 1e3, useful, padded);
      for (double p : per)
        std::printf(" %.3f", p * 1e3);
      std::printf("\n");
    }
    std::printf("  total %.3f ms\n", total * 1e3);
  }
  return 0;
}

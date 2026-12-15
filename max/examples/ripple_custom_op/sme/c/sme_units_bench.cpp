// Counts SME units: runs the Ripple SME matmul kernel alone, one pinned
// thread per listed core, and reports the total throughput.
//
// Usage: sme_units_bench <core list> [<core list> ...]
//   e.g. sme_units_bench 0 6 6,7 6,12 0,6,12
// If two cores share an SME unit, running both gives about the throughput of
// one; cores with their own units add up.

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <pthread.h>
#include <sched.h>
#include <string>
#include <thread>
#include <vector>

#include "ripple_matmul_f32_f32p_f32p_sme_mopa.h"

namespace {
constexpr size_t M = 256, N = 256, K = 512;
constexpr double kSeconds = 1.0;

struct Result {
  long calls = 0;
};

void worker(int core, std::atomic<int> *ready, const std::atomic<bool> *go,
            const std::atomic<bool> *stop, Result *result) {
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(core, &set);
  if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set) != 0) {
    std::fprintf(stderr, "cannot pin to core %d\n", core);
    std::exit(1);
  }
  // Packed operands of the right sizes; the values don't matter.
  std::vector<float> lhs(M * K, 1.0f), rhs(N * (K + 1), 0.5f), out(M * N);
  ++*ready;
  while (!go->load())
    ;
  long calls = 0;
  while (!stop->load()) {
    ripple_matmul_f32_f32p_f32p_sme_mopa(M, N, K, lhs.data(), rhs.data(),
                                         out.data(), N * sizeof(float),
                                         sizeof(float), -1e30f, 1e30f);
    ++calls;
  }
  result->calls = calls;
}

std::vector<int> parse_cores(const std::string &list) {
  std::vector<int> cores;
  size_t start = 0;
  while (start < list.size()) {
    size_t end = list.find(',', start);
    if (end == std::string::npos)
      end = list.size();
    std::string item = list.substr(start, end - start);
    size_t dash = item.find('-');
    if (dash == std::string::npos) {
      cores.push_back(std::stoi(item));
    } else {
      for (int c = std::stoi(item.substr(0, dash));
           c <= std::stoi(item.substr(dash + 1)); ++c)
        cores.push_back(c);
    }
    start = end + 1;
  }
  return cores;
}

void run(const std::string &list) {
  std::vector<int> cores = parse_cores(list);
  std::vector<Result> results(cores.size());
  std::vector<std::thread> threads;
  std::atomic<int> ready{0};
  std::atomic<bool> go{false}, stop{false};
  for (size_t i = 0; i < cores.size(); ++i)
    threads.emplace_back(worker, cores[i], &ready, &go, &stop, &results[i]);
  while (ready.load() != static_cast<int>(cores.size()))
    ;
  auto begin = std::chrono::steady_clock::now();
  go = true;
  std::this_thread::sleep_for(std::chrono::duration<double>(kSeconds));
  stop = true;
  for (auto &t : threads)
    t.join();
  double secs = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - begin)
                    .count();
  const double flops = 2.0 * M * N * K;
  double total = 0;
  std::string per_core;
  for (size_t i = 0; i < cores.size(); ++i) {
    double gflops = results[i].calls * flops / secs / 1e9;
    total += gflops;
    per_core += " " + std::to_string(cores[i]) + ":" +
                std::to_string(static_cast<int>(gflops + 0.5));
  }
  std::printf("cores %-12s threads %2zu  total %7.1f GFLOP/s  per core%s\n",
              list.c_str(), cores.size(), total, per_core.c_str());
}
} // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <core list> [<core list> ...]\n", argv[0]);
    return 1;
  }
  for (int i = 1; i < argc; ++i)
    run(argv[i]);
  return 0;
}

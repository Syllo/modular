//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions:
// https://llvm.org/LICENSE.txt
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//

// Activation packing microbenchmark from finding 7. Both functions come
// from libripple_sme.so. Reports the minimum of 20 runs, as the original
// experiment did. Pin the process to a large-cluster core with taskset.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef void (*packer)(float *, const float *, size_t, size_t, size_t, size_t);
void ripple_sme_pack_lhs_scalar(float *, const float *, size_t, size_t, size_t,
                                size_t);
void ripple_sme_pack_lhs_ripple(float *, const float *, size_t, size_t, size_t,
                                size_t);

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + 1e-9 * t.tv_nsec;
}

static double bench(packer pack, float *dst, const float *x, size_t m,
                    size_t k) {
  size_t panels = (m + 31) / 32;
  double best = 1e9;
  for (int r = 0; r < 20; ++r) {
    double t = now();
    pack(dst, x, m, k, 0, panels);
    t = now() - t;
    if (t < best)
      best = t;
  }
  return best;
}

int main(void) {
  const size_t shapes[][2] = {
      {10000, 784}, {10000, 256}, {1000, 784}, {37, 13}, {5, 784}};
  int failed = 0;
  for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); ++s) {
    size_t m = shapes[s][0], k = shapes[s][1], panels = (m + 31) / 32;
    size_t n = panels * 32 * k;
    float *x = malloc(m * k * sizeof(float));
    float *a = malloc(n * sizeof(float));
    float *b = malloc(n * sizeof(float));
    if (!x || !a || !b) {
      fprintf(stderr, "allocation failed\n");
      free(x);
      free(a);
      free(b);
      return 1;
    }
    for (size_t i = 0; i < m * k; ++i)
      x[i] = (float)(i % 1000) * 0.5f;
    memset(a, 0x7f, n * sizeof(float));
    memset(b, 0x7f, n * sizeof(float));
    ripple_sme_pack_lhs_scalar(a, x, m, k, 0, panels);
    ripple_sme_pack_lhs_ripple(b, x, m, k, 0, panels);
    int same = memcmp(a, b, n * sizeof(float)) == 0;
    failed |= !same;
    double scalar = bench(ripple_sme_pack_lhs_scalar, a, x, m, k);
    double ripple = bench(ripple_sme_pack_lhs_ripple, b, x, m, k);
    printf("M=%5zu K=%4zu same=%s scalar %8.3f ms ripple %8.3f ms\n", m, k,
           same ? "yes" : "NO", scalar * 1e3, ripple * 1e3);
    free(x);
    free(a);
    free(b);
  }
  return failed;
}

#include <ripple.h>

// out[i] = in[i] + 1 for i in [0, n). Ripple vectorizes over 8 lanes and
// masks the partial last block.
void ripple_add_one(float *restrict out, const float *restrict in, long n) {
  ripple_block_t BS = ripple_set_block_shape(0, 8);
  ripple_parallel(BS, 0);
  for (long i = 0; i < n; ++i)
    out[i] = in[i] + 1.0f;
}

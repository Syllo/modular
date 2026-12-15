// Ripple version of the activation packing for the SME matmul: x [M, K] to
// 32-row panels, dst[p * 32 * K + k * 32 + i] = x[p * 32 + i][k], with zeros
// for padding rows. Compiled for the core's non-streaming vector unit, not
// SME (see build_sme.sh).

#include <ripple.h>
#include <stddef.h>

#define PANEL 32
// k values per block: one 128-bit vector of floats.
#define K_LANES 4

// Full panel, k in [0, k_end) with k_end a multiple of K_LANES: no masking.
static void pack_full_panel(float *restrict panel, const float *restrict x,
                            size_t K, size_t k_end) {
  // Lane (kk, i): dimension 0 walks k (contiguous loads from a row of x),
  // dimension 1 walks the panel's rows (contiguous stores into the panel).
  ripple_block_t BS = ripple_set_block_shape(0, K_LANES, PANEL);
  size_t kk = ripple_id(BS, 0);
  size_t i = ripple_id(BS, 1);
  for (size_t k0 = 0; k0 < k_end; k0 += K_LANES)
    panel[(k0 + kk) * PANEL + i] = x[i * K + k0 + kk];
}

// Packs panels [panel_begin, panel_end).
void ripple_sme_pack_lhs_ripple(float *restrict dst, const float *restrict x,
                                size_t M, size_t K, size_t panel_begin,
                                size_t panel_end) {
  const size_t k_vec = K / K_LANES * K_LANES;
  for (size_t p = panel_begin; p < panel_end; ++p) {
    float *panel = dst + p * PANEL * K;
    const float *rows = x + p * PANEL * K;
    const size_t m0 = p * PANEL;
    const int full = m0 + PANEL <= M;
    if (full)
      pack_full_panel(panel, rows, K, k_vec);
    // Scalar edges: the k remainder of full panels, and the whole last
    // partial panel (rows past M are zero).
    for (size_t i = 0; i < PANEL; ++i) {
      const int valid = m0 + i < M;
      for (size_t k = full ? k_vec : 0; k < K; ++k)
        panel[k * PANEL + i] = valid ? rows[i * K + k] : 0.0f;
    }
  }
}

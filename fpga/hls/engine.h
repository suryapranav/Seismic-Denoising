// One-layer U-Net engine for the PYNQ-Z2. Bit-exact with fpga/sw/int_ref.py.
// See docs/superpowers/specs/2026-12-04-pynq-z2-unet-accelerator-design.md.
#pragma once
#include <cstdint>

enum { MODE_CONV3 = 0, MODE_CONV3_POOL = 1, MODE_UP2 = 2 };

// Pointers are already offset to this layer's data and channel region (channel-major, int16).
//   in:   conv3 (cin, h_out, w_out); conv3_pool (cin, 2*h_out, 2*w_out); up2 (cin, h_out/2, w_out/2)
//   out:  (cout, h_out, w_out)
//   w:    conv (cout, cin, 3, 3); up2 (cout, cin, 2, 2) indexed [ky][kx]
//   bias: (cout) at accumulator scale;  rq: (cout, 3) = M_pos, M_neg, S
void unet_engine(const int16_t *in, int16_t *out, const int8_t *w, const int32_t *bias,
                 const int32_t *rq, int mode, int act, int cin, int cout, int h_out, int w_out);

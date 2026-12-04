// Functional version: straightforward loops, bit-exact with fpga/sw/int_ref.py.
// Performance pragmas come in Task 8. Plain C++ integer types so the testbench also builds with clang.
// Requires arithmetic right shift of negative values (true for HLS, GCC and Clang).
#include "engine.h"

static const int64_t QMAX = 32767;

static int16_t requant(int64_t acc, int32_t m_pos, int32_t m_neg, int32_t s, int act) {
    const int64_t m = (act && acc < 0) ? m_neg : m_pos;
    int64_t y = (acc * m + ((int64_t)1 << (s - 1))) >> s;
    if (y > QMAX) y = QMAX;
    if (y < -QMAX) y = -QMAX;
    return (int16_t)y;
}

// Input value at (c, y, x) of the layer's logical input; zero outside (same padding).
static int16_t read_in(const int16_t *in, int mode, int c, int y, int x, int h, int w) {
    if (y < 0 || y >= h || x < 0 || x >= w) return 0;
    if (mode == MODE_CONV3_POOL) {                         // stored map is 2h x 2w: 2x2 max on the fly
        const int W2 = 2 * w;
        const int16_t *p = in + ((int64_t)c * 2 * h + 2 * y) * W2 + 2 * x;
        int16_t a = p[0] > p[1] ? p[0] : p[1];
        int16_t b = p[W2] > p[W2 + 1] ? p[W2] : p[W2 + 1];
        return a > b ? a : b;
    }
    return in[((int64_t)c * h + y) * w + x];
}

void unet_engine(const int16_t *in, int16_t *out, const int8_t *w, const int32_t *bias,
                 const int32_t *rq, int mode, int act, int cin, int cout, int h_out, int w_out) {
#pragma HLS INTERFACE m_axi port = in offset = slave bundle = gin depth = 102400
#pragma HLS INTERFACE m_axi port = out offset = slave bundle = gout depth = 51200
#pragma HLS INTERFACE m_axi port = w offset = slave bundle = gpar depth = 18432
#pragma HLS INTERFACE m_axi port = bias offset = slave bundle = gpar depth = 64
#pragma HLS INTERFACE m_axi port = rq offset = slave bundle = gpar depth = 192
#pragma HLS INTERFACE s_axilite port = mode
#pragma HLS INTERFACE s_axilite port = act
#pragma HLS INTERFACE s_axilite port = cin
#pragma HLS INTERFACE s_axilite port = cout
#pragma HLS INTERFACE s_axilite port = h_out
#pragma HLS INTERFACE s_axilite port = w_out
#pragma HLS INTERFACE s_axilite port = return
    for (int o = 0; o < cout; ++o) {
        const int32_t m_pos = rq[3 * o], m_neg = rq[3 * o + 1], s = rq[3 * o + 2];
        for (int y = 0; y < h_out; ++y) {
            for (int x = 0; x < w_out; ++x) {
                int64_t acc = bias[o];
                if (mode == MODE_UP2) {
                    const int iy = y >> 1, ix = x >> 1, ky = y & 1, kx = x & 1;
                    const int h_in = h_out >> 1, w_in = w_out >> 1;
                    for (int i = 0; i < cin; ++i)
                        acc += (int64_t)in[((int64_t)i * h_in + iy) * w_in + ix] *
                               w[(((int64_t)o * cin + i) * 2 + ky) * 2 + kx];
                } else {
                    for (int i = 0; i < cin; ++i)
                        for (int ky = 0; ky < 3; ++ky)
                            for (int kx = 0; kx < 3; ++kx)
                                acc += (int64_t)read_in(in, mode, i, y + ky - 1, x + kx - 1, h_out, w_out) *
                                       w[(((int64_t)o * cin + i) * 3 + ky) * 3 + kx];
                }
                out[((int64_t)o * h_out + y) * w_out + x] = requant(acc, m_pos, m_neg, s, act);
            }
        }
    }
}

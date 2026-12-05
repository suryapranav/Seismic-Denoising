// One-layer U-Net engine, bit-exact with fpga/sw/int_ref.py.
//
// Structure (v1): per call, burst-load the layer's weights, biases, requant table and input feature
// map into on-chip memory (2x2 max-pooling is applied while streaming it in), then compute one output value
// at a time with a pipelined multiply-accumulate loop over (input channel, tap): about 1 MAC/cycle,
// ~0.35 s per trace at 100 MHz. Wider parallelism is a later optimization.
//
// Plain C++ integer types so the same testbench also builds with clang/gcc. Requires arithmetic right
// shift of negative values (true for Vitis HLS, GCC and Clang).
#include "engine.h"

static const int64_t QMAX = 32767;
static const int MAX_IN = 102400;   // largest layer input held on chip: dec4, 16 x 80 x 80
static const int MAX_W = 18432;     // largest layer weights: 32 x 64 x 9
static const int MAX_C = 64;
static const int MAX_POOL_W = 80;   // pooled output width bound (actual max is 40)

static int16_t requant(int64_t acc, int32_t m_pos, int32_t m_neg, int32_t s, int act) {
    const int64_t m = (act && acc < 0) ? m_neg : m_pos;
    int64_t y = (acc * m + ((int64_t)1 << (s - 1))) >> s;
    if (y > QMAX) y = QMAX;
    if (y < -QMAX) y = -QMAX;
    return (int16_t)y;
}

void unet_engine(const int16_t *in, int16_t *out, const int8_t *w, const int32_t *bias,
                 const int32_t *rq, int mode, int act, int cin, int cout, int h_out, int w_out) {
#pragma HLS INTERFACE m_axi port = in offset = slave bundle = gin depth = 102400 max_read_burst_length = 256
#pragma HLS INTERFACE m_axi port = out offset = slave bundle = gout depth = 51200 max_write_burst_length = 256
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
    static int16_t ibuf[MAX_IN];
    // ibuf spans ~90 BRAMs; a registered read (latency 2) keeps the output mux off the MAC path.
#pragma HLS RESOURCE variable = ibuf core = RAM_1P_BRAM latency = 2
    static int16_t rowmax[MAX_POOL_W];
    static int8_t wbuf[MAX_W];
    static int32_t bbuf[MAX_C];
    static int32_t rqbuf[3 * MAX_C];

    const int taps = (mode == MODE_UP2) ? 4 : 9;
    const int n_w = cout * cin * taps;
load_w:
    for (int k = 0; k < n_w; ++k) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT max = 18432
        wbuf[k] = w[k];
    }
load_b:
    for (int o = 0; o < cout; ++o) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT max = 64
        bbuf[o] = bias[o];
    }
load_rq:
    for (int k = 0; k < 3 * cout; ++k) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT max = 192
        rqbuf[k] = rq[k];
    }

    // On-chip input: conv3 -> (cin, h_out, w_out); conv3_pool -> pooled to (cin, h_out, w_out);
    // up2 -> (cin, h_out/2, w_out/2).
    const int h_in = (mode == MODE_UP2) ? h_out / 2 : h_out;
    const int w_in = (mode == MODE_UP2) ? w_out / 2 : w_out;
    if (mode == MODE_CONV3_POOL) {
        // Stream the full-resolution input once, in order. Even rows: keep the max of each horizontal
        // pair in rowmax. Odd rows: combine with rowmax and append the pooled value to ibuf, which is
        // written in order and never read here (a read-modify-write of the large ibuf missed timing).
        const int w2 = 2 * w_out, n = cin * 2 * h_out * w2;
        int xx = 0, p = 0;
        bool odd_row = false;
        int16_t left = 0;
    load_pool:
        for (int k = 0; k < n; ++k) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT max = 51200
#pragma HLS DEPENDENCE variable = rowmax inter false
            const int16_t v = in[k];
            const int16_t pair = v > left ? v : left;
            if (xx & 1) {
                if (odd_row) {
                    const int16_t up = rowmax[xx >> 1];
                    ibuf[p] = pair > up ? pair : up;
                    ++p;
                } else {
                    rowmax[xx >> 1] = pair;
                }
            }
            left = v;
            if (xx == w2 - 1) {
                xx = 0;
                odd_row = !odd_row;
            } else {
                ++xx;
            }
        }
    } else {
        const int n = cin * h_in * w_in;
    load_in:
        for (int k = 0; k < n; ++k) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT max = 102400
            ibuf[k] = in[k];
        }
    }

    const int plane = h_in * w_in;
compute:
    for (int o = 0; o < cout; ++o) {
#pragma HLS LOOP_TRIPCOUNT max = 64
        const int32_t m_pos = rqbuf[3 * o], m_neg = rqbuf[3 * o + 1], s = rqbuf[3 * o + 2];
        for (int y = 0; y < h_out; ++y) {
#pragma HLS LOOP_TRIPCOUNT max = 80
            for (int x = 0; x < w_out; ++x) {
#pragma HLS LOOP_TRIPCOUNT max = 80
                int64_t acc = bbuf[o];
                if (mode == MODE_UP2) {
                    const int base = (y >> 1) * w_in + (x >> 1);
                    const int kk = ((y & 1) << 1) | (x & 1);
                mac_up:
                    for (int i = 0; i < cin; ++i) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT max = 64
                        acc += (int64_t)ibuf[i * plane + base] * wbuf[(o * cin + i) * 4 + kk];
                    }
                } else {
                mac_conv:
                    for (int t = 0; t < cin * 9; ++t) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT max = 576
                        const int i = t / 9, ky = (t % 9) / 3, kx = t % 3;
                        const int yy = y + ky - 1, xx = x + kx - 1;
                        const bool inside = yy >= 0 && yy < h_in && xx >= 0 && xx < w_in;
                        const int16_t v = inside ? ibuf[i * plane + yy * w_in + xx] : (int16_t)0;
                        acc += (int64_t)v * wbuf[o * cin * 9 + t];
                    }
                }
                out[(o * h_out + y) * w_out + x] = requant(acc, m_pos, m_neg, s, act);
            }
        }
    }
}

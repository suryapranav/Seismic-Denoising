// One-layer U-Net engine, bit-exact with fpga/sw/int_ref.py.
//
// Structure (v2): per call, burst-load the layer's weights (split into LANES banks, one per output
// channel computed in parallel), biases, requant table and input feature map into on-chip memory
// (2x2 max-pooling is applied while streaming the input in). One pipelined loop then walks every
// (output pixel, tap) pair once per block of LANES output channels: each cycle reads one input value
// and feeds it to LANES multipliers. While a pixel accumulates, a single requant unit drains the
// previous pixel's LANES results into an on-chip output buffer, which is burst-written to DDR at the
// end. About cout/LANES * pixels * taps cycles per layer: ~3M per trace at LANES = 16.
//
// Plain C++ integer types so the same testbench also builds with clang/gcc. Requires arithmetic right
// shift of negative values (true for Vitis HLS, GCC and Clang).
#include "engine.h"

static const int64_t QMAX = 32767;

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
    static int16_t obuf[MAX_OUT];
    static int16_t rowmax[MAX_POOL_W];
    static int8_t wbuf[LANES][MAX_W_LANE];   // lane j: output channels j, j + LANES, ... (cin * taps each)
#pragma HLS ARRAY_PARTITION variable = wbuf complete dim = 1
    static int32_t bbuf[MAX_C], mpos[MAX_C], mneg[MAX_C], shift[MAX_C];

    const int taps = (mode == MODE_UP2) ? 4 : 9;
    const int R = cin * taps;                // weights per output channel (stride in a lane's bank)
    const int T = (mode == MODE_UP2) ? cin : R;   // values accumulated per output (>= LANES); up2 uses 1 of 4 taps
    const int n_w = cout * R;
    {
        int lane = 0, base = 0, r = 0;
    load_w:
        for (int k = 0; k < n_w; ++k) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT max = 18432
            wbuf[lane][base + r] = w[k];
            if (r == R - 1) {
                r = 0;
                if (lane == LANES - 1) {
                    lane = 0;
                    base += R;
                } else {
                    ++lane;
                }
            } else {
                ++r;
            }
        }
    }
load_b:
    for (int o = 0; o < cout; ++o) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT max = 64
        bbuf[o] = bias[o];
    }
    {
        int o = 0, f = 0;
    load_rq:
        for (int k = 0; k < 3 * cout; ++k) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT max = 192
            const int32_t v = rq[k];
            if (f == 0) mpos[o] = v;
            else if (f == 1) mneg[o] = v;
            else shift[o] = v;
            if (f == 2) {
                f = 0;
                ++o;
            } else {
                ++f;
            }
        }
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

    const int plane_in = h_in * w_in, plane_out = h_out * w_out;
    const int n_ob = (cout + LANES - 1) / LANES;
    const int n = n_ob * plane_out * T;
    int64_t acc[LANES], held[LANES];
#pragma HLS ARRAY_PARTITION variable = acc complete
#pragma HLS ARRAY_PARTITION variable = held complete
    int t = 0, i = 0, ky = 0, kx = 0, ibase = 0;      // tap within the pixel: input channel i, (ky, kx)
    int x = 0, y = 0, pix = 0, ob = 0, wb = 0;        // output pixel, channel block, its weight base
    int held_ob = 0, held_pix = 0;                    // pixel whose results wait in held[]
    bool have = false;
compute:
    for (int k = 0; k < n; ++k) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT max = 921600
        // Drain lane t of the previous pixel (t < LANES <= T, so all lanes drain before held[] is
        // overwritten at t == T - 1; when T == LANES the read of held[t] comes first).
        if (have && t < LANES) {
            const int o = held_ob * LANES + t;
            if (o < cout)
                obuf[o * plane_out + held_pix] = requant(held[t] + bbuf[o], mpos[o], mneg[o], shift[o], act);
        }
        int16_t v;
        int roff;
        if (mode == MODE_UP2) {
            v = ibuf[ibase + (y >> 1) * w_in + (x >> 1)];
            roff = i * 4 + (((y & 1) << 1) | (x & 1));
        } else {
            const int yy = y + ky - 1, xx = x + kx - 1;
            const bool inside = yy >= 0 && yy < h_in && xx >= 0 && xx < w_in;
            v = inside ? ibuf[ibase + yy * w_in + xx] : (int16_t)0;
            roff = t;
        }
        for (int j = 0; j < LANES; ++j) {
#pragma HLS UNROLL
            acc[j] = (t == 0 ? (int64_t)0 : acc[j]) + (int64_t)v * wbuf[j][wb + roff];
        }
        if (t == T - 1) {
            for (int j = 0; j < LANES; ++j) {
#pragma HLS UNROLL
                held[j] = acc[j];
            }
            held_ob = ob;
            held_pix = pix;
            have = true;
            t = 0;
            i = 0;
            ky = 0;
            kx = 0;
            ibase = 0;
            if (x == w_out - 1) {
                x = 0;
                if (y == h_out - 1) {
                    y = 0;
                    pix = 0;
                    ++ob;
                    wb += R;
                } else {
                    ++y;
                    ++pix;
                }
            } else {
                ++x;
                ++pix;
            }
        } else {
            ++t;
            if (mode == MODE_UP2) {
                ++i;
                ibase += plane_in;
            } else if (kx == 2) {
                kx = 0;
                if (ky == 2) {
                    ky = 0;
                    ++i;
                    ibase += plane_in;
                } else {
                    ++ky;
                }
            } else {
                ++kx;
            }
        }
    }
drain:
    for (int j = 0; j < LANES; ++j) {
#pragma HLS PIPELINE II = 1
        const int o = held_ob * LANES + j;
        if (have && o < cout)
            obuf[o * plane_out + held_pix] = requant(held[j] + bbuf[o], mpos[o], mneg[o], shift[o], act);
    }

    const int n_out = cout * plane_out;
store:
    for (int k = 0; k < n_out; ++k) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT max = 51200
        out[k] = obuf[k];
    }
}

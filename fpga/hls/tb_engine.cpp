// Testbench: runs the 14 layer calls per trace exactly as the board driver does and compares every
// layer's output region with the golden vectors from fpga/make_golden.py.
//
//   tb_engine <params_dir> <golden_dir> [max_traces]
// Exit code 0 only if every value of every layer of every trace matches.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "engine.h"

template <typename T>
static std::vector<T> load(const std::string &path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(2); }
    std::streamsize n = f.tellg();
    f.seekg(0);
    std::vector<T> v(n / sizeof(T));
    f.read(reinterpret_cast<char *>(v.data()), n);
    return v;
}

struct Layer {   // field order of layers.bin (fpga/sw/params.py Layer without name)
    int32_t mode, act, cin, cout, h_out, w_out, in_buf, in_ch_off, out_buf, out_ch_off, w_off, b_off, rq_off;
};

int main(int argc, char **argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s params_dir golden_dir [max_traces]\n", argv[0]); return 2; }
    const std::string pd = argv[1], gd = argv[2];
    auto weights = load<int8_t>(pd + "/weights.bin");
    auto bias = load<int32_t>(pd + "/bias.bin");
    auto rq = load<int32_t>(pd + "/requant.bin");
    auto lrec = load<int32_t>(pd + "/layers.bin");
    auto brec = load<int32_t>(pd + "/buffers.bin");
    const size_t nfields = sizeof(Layer) / sizeof(int32_t);
    std::vector<Layer> layers(lrec.size() / nfields);
    for (size_t i = 0; i < layers.size(); ++i) layers[i] = *reinterpret_cast<const Layer *>(&lrec[i * nfields]);
    const size_t nbuf = brec.size() / 3;

    // Every layer must fit the engine's on-chip buffers, and accumulate over at least LANES values
    // (the shared requant unit drains one lane per cycle while the next pixel accumulates).
    for (size_t k = 0; k < layers.size(); ++k) {
        const Layer &L = layers[k];
        const int taps = L.mode == MODE_UP2 ? 4 : 9, R = L.cin * taps, T = L.mode == MODE_UP2 ? L.cin : R;
        const long in_vals = (long)L.cin * (L.mode == MODE_UP2 ? (L.h_out / 2) * (L.w_out / 2) : L.h_out * L.w_out);
        const long w_lane = (long)((L.cout + LANES - 1) / LANES) * R;
        const char *why = T < LANES ? "accumulation length < LANES"
                        : w_lane > MAX_W_LANE ? "weights per lane > MAX_W_LANE"
                        : (long)L.cout * L.h_out * L.w_out > MAX_OUT ? "output > MAX_OUT"
                        : in_vals > MAX_IN ? "input > MAX_IN"
                        : L.cout > MAX_C ? "cout > MAX_C"
                        : L.mode == MODE_CONV3_POOL && L.w_out > MAX_POOL_W ? "pooled width > MAX_POOL_W" : nullptr;
        if (why) { std::fprintf(stderr, "layer %02d does not fit the engine (LANES %d): %s\n", (int)k, LANES, why); return 2; }
    }

    int ntr = std::atoi(load<char>(gd + "/count.txt").data());
    if (argc > 3) ntr = std::min(ntr, std::atoi(argv[3]));
    auto input = load<int16_t>(gd + "/input.bin");
    std::vector<std::vector<int16_t>> golden(layers.size());
    for (size_t k = 0; k < layers.size(); ++k) {
        char name[32];
        std::snprintf(name, sizeof name, "/layer_%02d.bin", (int)k);   // no %zu: old MinGW printf on Windows
        golden[k] = load<int16_t>(gd + name);
    }

    // Buffers are allocated once and reused across traces, as on the board. SLACK: C/RTL co-simulation
    // copies each pointer's full m_axi depth (engine.cpp pragmas), even past the layer's region, so
    // every array gets room for the largest depth after any offset into it.
    const size_t SLACK = 102400;
    std::vector<std::vector<int16_t>> bufs(nbuf);
    for (size_t b = 0; b < nbuf; ++b) bufs[b].assign((size_t)brec[3 * b] * brec[3 * b + 1] * brec[3 * b + 2] + SLACK, 0);
    weights.resize(weights.size() + SLACK, 0);
    bias.resize(bias.size() + SLACK, 0);
    rq.resize(rq.size() + SLACK, 0);
    auto plane = [&](int b) { return (size_t)brec[3 * b + 1] * brec[3 * b + 2]; };

    const size_t xsize = (size_t)brec[0] * brec[1] * brec[2];
    long mismatches = 0;
    for (int t = 0; t < ntr; ++t) {
        std::copy(input.begin() + t * xsize, input.begin() + (t + 1) * xsize, bufs[0].begin());
        for (size_t k = 0; k < layers.size(); ++k) {
            const Layer &L = layers[k];
            int16_t *out = bufs[L.out_buf].data() + (size_t)L.out_ch_off * plane(L.out_buf);
            unet_engine(bufs[L.in_buf].data() + (size_t)L.in_ch_off * plane(L.in_buf), out,
                        weights.data() + L.w_off, bias.data() + L.b_off, rq.data() + 3 * (size_t)L.rq_off,
                        L.mode, L.act, L.cin, L.cout, L.h_out, L.w_out);
            const size_t n = (size_t)L.cout * L.h_out * L.w_out;
            const int16_t *g = golden[k].data() + (size_t)t * n;
            for (size_t i = 0; i < n; ++i) {
                if (out[i] != g[i]) {
                    if (mismatches == 0) {
                        size_t hw = (size_t)L.h_out * L.w_out;
                        std::printf("FAIL first mismatch: trace %d layer %02d channel %d y %d x %d: got %d expected %d\n",
                                    t, (int)k, (int)(i / hw), (int)((i % hw) / L.w_out), (int)(i % L.w_out), out[i], g[i]);
                    }
                    ++mismatches;
                }
            }
        }
    }
    if (mismatches) {
        std::printf("FAIL %d traces x %d layers, %ld mismatches\n", ntr, (int)layers.size(), mismatches);
        return 1;
    }
    std::printf("PASS %d traces x %d layers, 0 mismatches\n", ntr, (int)layers.size());
    return 0;
}

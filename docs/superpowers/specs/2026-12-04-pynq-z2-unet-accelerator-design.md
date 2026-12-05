# PYNQ-Z2 demo: width-8 U-Net denoiser on the FPGA

Phase 3 of the project (see `README.md`). Status: approved 2026-12-04.

## Intent

Show the noise-to-semiclean denoiser running on a PYNQ-Z2. **Success is a working demo.** A Jupyter notebook on the board takes a noisy STEAD trace, runs the U-Net on the FPGA fabric, and plots the noisy, denoised and clean traces with their SNR. Next to that, it shows the same trace through an ARM-only run, with timings for both.

The demo has to be honest. The fabric computes the trained width-8 U-Net, and its output matches a bit-exact integer model of that network. That integer model in turn matches the float model's test SNR.

## Goals

1. An integer export of the width-8 checkpoints, plus a pure-integer numpy reference that computes exactly what the hardware will. On the full test split it stays within 0.1 dB of float at 0 dB input (float ≈ 8.83 dB).
2. One reusable HLS engine that runs every layer of the U-Net, one call per layer, driven from Python on the ARM.
3. A Vivado project that builds a PYNQ overlay (`.bit` + `.hwh`) from scripts.
4. A demo notebook on the board, with one bitstream serving all three noise-level models (−5, 0, +5 dB) by swapping weight files.

## Non-goals

- Maximum throughput or real-time streaming from a seismometer. Latency matters only enough that the demo feels responsive.
- Training, calibration or the SVD semiclean step on the board. Those are training-time only.
- A fully on-chip layer pipeline (approach C below), and other widths than 8.
- Closing the +5 dB gap with the paper (an open discrepancy, unrelated to deployment).

## Anti-goals: failure even if it "works"

- FPGA output that differs from the integer reference without an explanation. Every mismatch is a bug until proven otherwise.
- A demo whose FPGA path secretly falls back to the ARM.
- Quantization ranges taken from test data or clean data. Calibration uses noisy *training* inputs only, as in `04_quantize.py`.

## Constraints

- **Board:** PYNQ-Z2 (Zynq XC7Z020: 53k LUT, 106k FF, 220 DSP48E1, 140 BRAM36 ≈ 630 KB, dual Cortex-A9 at 650 MHz, 512 MB DDR3).
- **Image:** the PYNQ image (v3.0.x) with numpy and scipy available on the board. PyTorch is not assumed on the board.
- **Tools:** Vivado and Vitis HLS run on a Linux or Windows x86 machine, not on macOS. The free (Standard/WebPACK) edition covers the XC7Z020. 2022.1 matches PYNQ 3.0.x and is recommended. Steps that need these tools are marked **[x86]**. Everything else runs on the Mac.
- **Access (decided 2026-12-04, revised the same day):** the [x86] steps run on the user's **Windows** machine with Vivado/Vitis HLS (a Linux machine also works), run by the user from a bundle (`fpga/make_hw_bundle.sh` → `run_all.bat` or `run_all.sh`). Each run writes `fpga/build/hw_summary.txt`, which the user sends back. To keep round trips few, every engine change is first checked bit-exact with the same testbench compiled by clang on the Mac. The PYNQ-Z2 is **not set up yet**. Everything up to and including the bitstream proceeds without it. The board steps (driver, notebook, gate 4) wait for it, and the plan includes a short board-setup checklist for the user: flash PYNQ v3.0.x matching the Vivado version, put it on the network, and enable SSH.
- **Model:** `checkpoints/semiclean_snr{+0,-5,+5}_a{0.1,0.15,0.01}_t0.7_w8.pt`, retrained 2026-12-04 on MPS (the original Colab files were not available). Width 8, 91,498 parameters, about 32.9 M MAC per trace.
- **Reference figures:** every gate is measured against the float SNR of *these* retrained checkpoints, as logged in `results/results.csv`, not against the older CUDA figures. 0 dB retrain: 8.83 dB, identical to the README. A retrain that falls more than 0.2 dB short of the README (−5 dB: 4.60, +5 dB: 10.68) is still usable for the demo, but it gets noted in the README and retrained with another seed before golden vectors are frozen. (My call.)

## The network as the engine sees it

Width 8, input zero-padded from 78×78 to 80×80. "Cat" is `torch.cat([up_output, skip], 1)` in that order.

| Call | Layer | In → out channels | Spatial (out) | Input read | Kernel | MAC |
|---|---|---|---|---|---|---|
| 1 | enc1 | 2 → 8 | 80×80 | direct | 3×3 | 0.92 M |
| 2 | enc2 | 8 → 16 | 40×40 | 2×2 max-pool of enc1 | 3×3 | 1.84 M |
| 3 | enc3 | 16 → 32 | 20×20 | pool of enc2 | 3×3 | 1.84 M |
| 4 | enc4 | 32 → 32 | 10×10 | pool of enc3 | 3×3 | 0.92 M |
| 5 | bottleneck | 32 → 64 | 5×5 | pool of enc4 | 3×3 | 0.46 M |
| 6 | up1 | 64 → 32 | 10×10 | direct | 2×2 s2 transposed | 0.20 M |
| 7 | dec1 | cat(up1, enc4) 64 → 32 | 10×10 | direct | 3×3 | 1.84 M |
| 8 | up2 | 32 → 32 | 20×20 | direct | transposed | 0.41 M |
| 9 | dec2 | cat(up2, enc3) 64 → 32 | 20×20 | direct | 3×3 | 7.37 M |
| 10 | up3 | 32 → 16 | 40×40 | direct | transposed | 0.82 M |
| 11 | dec3 | cat(up3, enc2) 32 → 16 | 40×40 | direct | 3×3 | 7.37 M |
| 12 | up4 | 16 → 8 | 80×80 | direct | transposed | 0.82 M |
| 13 | dec4 | cat(up4, enc1) 16 → 8 | 80×80 | direct | 3×3 | 7.37 M |
| 14 | out | 8 → 2 | 80×80 | direct | 3×3, no activation | 0.92 M |

Every layer except `out` is followed by LeakyReLU(0.1). Dropout is inactive at inference and is not built.

## Approaches considered

| | Approach | Trade-off | Verdict |
|---|---|---|---|
| A | **hls4ml** converts the model automatically | Least hand-written code, but transposed conv, concatenation and per-layer precision are its weak spots. Streaming 80×80 maps is finicky, and there's no guarantee it ends in a demo. | Rejected |
| B | **Hand-written HLS engine, layer by layer from DDR** | More code, but each piece is small and checkable against a numpy reference. About 33 M MAC at 64 MAC/cycle and 100 MHz is about 5 ms of compute. | **Chosen** (agreed in conversation) |
| C | **Fully on-chip pipeline**, one hardware stage per layer | Fastest, but skip buffers and 16-bit maps crowd the 630 KB of BRAM, and it's hard to close timing. Too risky for a first demo. | Rejected |

## Design

### Split between ARM and fabric

```
ARM (Python)                                          Fabric (HLS engine)
standardize trace → STFT (scipy, 78×78 complex)
→ stack real/imag → quantize to int16, pad to 80×80
→ for each of 14 calls: write registers, start ─────→ conv / pool-read / transposed conv,
                                                       bias, LeakyReLU, requantize, write DDR
→ crop out layer to 78×78 → dequantize → ISTFT → plot + SNR
```

The STFT parameters are the same as in `common.py`: Hann window, 155 samples, scipy's default 50% overlap.

### Number formats (my call; differs from the README's "chosen" configuration)

- **Weights:** int8. Biases are integers at the accumulator's scale.
- **Activations:** **int16 at every layer**, ranges at the true maximum over the calibration set.

  The README's final configuration was int8 activations with int16 at four layers. Its own table shows int8 weights with int16 activations everywhere is equally lossless (8.82 vs 8.83 dB). Since feature maps live in DDR, int16 everywhere costs nothing that matters. It also removes mixed precision from the hardware: one datatype, one datapath. int16 × int8 fits a DSP48E1 (25 × 18) as cheaply as int8 × int8.
- **Accumulator:** 48 bits, which is native to the DSP48. The worst case is 64·9 terms × 2¹⁵ × 2⁷, which overflows 32 bits.
- **Requantization** per output channel: `y = clamp((acc · M + round) >> S, ±32767)`.
  - LeakyReLU is folded in by using a separate multiplier for negative accumulators: `M_neg = round(0.1 · M_pos)`. That's exact up to multiplier rounding, with no 13/128 approximation needed.
  - The multiplier width (16 to 24 bits) is the builder's call. Pick it so `acc · M` fits in int64 and the reference model shows no measurable SNR change.
- **Mixed scales in concatenations.** The two halves of a concat buffer come from different layers, so they have different scales. Fold each input channel's activation scale into the float weights *before* per-output-channel weight quantization: `W'[o,i] = W[o,i] · s_in[i]`. The integer dot product then needs no per-input scaling. This differs slightly from `04_quantize.py`, which quantized raw weights, and the integer reference measures its effect.
- **Calibration:** the activation scale of each layer is taken from its post-LeakyReLU output (what gets stored), as the true max over the same 1,280 noisy training inputs `04_quantize.py` uses. Input and output scales are fixed per checkpoint.

### Memory and concatenation without copies

All feature maps live in DDR as int16, channel-major (C, H, W), allocated once with `pynq.allocate`.

Each concat buffer of 2C channels is allocated up front:
- The `up` layer writes channels 0..C−1.
- The matching encoder layer writes its output directly into channels C..2C−1 of the same buffer.
- The next encoder reads that region in pool mode.

Concatenation is therefore free: the decoder conv just reads 2C contiguous channels.

### Engine (one HLS IP, `m_axi` to DDR through an HP port, `s_axilite` control)

One call per layer. Per-call registers:

- addresses: input, output, weights, bias, requant table
- channels in and out, and output height and width
- mode:
  - `conv3` reads the input directly.
  - `conv3_pool` reads the input as a 2×2 max-pool on the fly, from a map twice the output size.
  - `up2` is a 2×2 stride-2 transposed conv. It is computed as a 1×1 conv producing 4·Cout values per input pixel, written to pixel-shuffled output addresses.
- activation on/off (off only for `out`)

`same` zero padding at the borders is handled inside the engine. The ARM pads only the 78→80 input. The padded rows and columns then carry bias values after `enc1`, exactly as in PyTorch, so the reference model must keep them, not zero them.

**Left to the builder:** the micro-architecture (line buffers vs. whole-map tiles, the MAC parallelism split between input and output channels, and whether weights are preloaded or loaded per call). The constraints are that it fits the XC7Z020 at 100 MHz with room to spare, and that the U-Net takes **under 100 ms per trace** on the fabric (soft target, not a gate).

### Export format

`fpga/export.py` (Mac) turns one checkpoint into:
- a single binary parameter blob: all layers' int8 weights in the engine's order, integer biases, and requant multipliers and shifts
- a JSON layer table: per call, mode, shapes, blob offsets and which buffer is input/output
- the input and output scales

The board driver is just a loop over the layer table. Swapping noise levels means loading another blob and table into the same bitstream.

Proposed layout (the builder may adjust):

```
fpga/
  export.py           checkpoint → blob + layer table; calibration
  int_ref.py          pure-integer numpy U-Net (the golden model)
  eval_int_ref.py     test-split SNR: float vs integer reference
  hls/                engine source, C testbench reading golden vectors
  vivado/             Tcl to build the block design and bitstream
  board/              driver.py, demo.ipynb, demo data
```

### Demo notebook (on the board)

- **Data:** 20 test traces at 0 dB (and optionally −5 and +5), exported from the Mac with the same seeds as training, as `.npz`. Each trace has its noisy and clean versions.
- **For a selected trace:**
  - plot noisy, FPGA-denoised and clean traces (standardized units, as in training)
  - show input SNR and output SNR
  - show the U-Net time on the fabric and end-to-end time including STFT/ISTFT
- **ARM baseline:** the same trace through a float numpy U-Net on the Cortex-A9, with its SNR and time.
- **Check cell:** compares FPGA output against the integer reference on all demo traces and reports any mismatching values. It must report zero.

## Verification gates (each must pass before the next step starts)

1. **Integer reference (Mac):** integer SNR on the full 1,484-trace test split is within 0.1 dB of float, at all three noise levels. If it isn't, fix the number formats here, not in hardware. Any fix is allowed, including ones that change the engine's datapath (one shared scale per concat buffer, per-input-channel rescaling, wider weights). No HLS work starts before this gate passes, so the engine's datapath is frozen only after it. (My call.)
2. **HLS C simulation [x86]:** the engine's output is bit-identical to `int_ref.py` for every layer, on at least 20 traces.
3. **HLS co-simulation [x86]: optional (decided 2026-12-05).** Skipped by default (`run_all fast`), because the
   engine is bit-exact in C simulation and gate 4 checks the real hardware end to end. Run it (`run_all full`)
   only if gate 4 fails in a way that points at the generated hardware rather than the driver.
4. **On the board:** bit-identical on all demo traces. The notebook runs top to bottom from a fresh kernel.

## Left to the builder

The engine's micro-architecture and parallelism; requant multiplier width (within the rule above); file layout details; Vivado block-design specifics (HP port, clocking, interrupt vs polling); the notebook's visual layout.

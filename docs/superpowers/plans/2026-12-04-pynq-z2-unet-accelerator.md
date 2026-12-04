# PYNQ-Z2 U-Net Accelerator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the trained width-8 noise-to-semiclean U-Net on the PYNQ-Z2 fabric, bit-exact with an integer reference model, and demo it in a board notebook.

**Architecture:**
- **Mac (Python):** exports each checkpoint to integer parameters. A pure-integer numpy model defines the exact arithmetic (the golden model).
- **Fabric:** one Vitis HLS engine runs one layer per call, reading and writing int16 feature maps in DDR. The ARM drives 14 calls per trace from Python and does STFT/ISTFT around them.

**Tech Stack:**
- Python 3 with numpy, scipy, torch (Mac only) and pytest
- Vitis HLS and Vivado 2022.1 on a remote Linux host over SSH
- PYNQ v3.0.x on the board

**Spec:** `docs/superpowers/specs/2026-12-04-pynq-z2-unet-accelerator-design.md`

## Global Constraints

- **Model:** width 8, 91,498 parameters, checkpoints `checkpoints/semiclean_snr{+0,-5,+5}_a{0.1,0.15,0.01}_t0.7_w8.pt`.
- **Numbers:**
  - weights int8, symmetric, per output channel
  - activations int16 at every layer, symmetric, per tensor, range = true max over calibration
  - accumulator 48 bits on hardware, int64 in numpy
  - biases int32 at accumulator scale
- **Requantize:** `y = clamp((acc · M + (1 << (S−1))) >> S, −32767, 32767)`, arithmetic shift. With activation, `M = M_pos if acc ≥ 0 else M_neg`, where `M_neg = round(0.1 · M_pos)`. Without activation (`out` only), `M_neg = M_pos`.
- **Concat scales:** fold each input channel's activation scale into the float weights before weight quantization: `W'[o,i] = W[o,i] · s_in[i]`.
- **Calibration:** 20 × 64 = 1,280 noisy *training* inputs (same construction as `04_quantize.py`), post-LeakyReLU outputs. Never test or clean data.
- **STFT:** Hann window, `nperseg=155`, scipy default overlap. Input 78×78 is zero-padded to 80×80 on the ARM.
- **Gates:**
  1. integer test SNR within 0.1 dB of float at −5/0/+5 dB (full 1,484-trace test split)
  2. HLS csim bit-identical on ≥ 20 traces, every layer
  3. cosim bit-identical on ≥ 2 traces
  4. board bit-identical on all demo traces
- **Fabric:** XC7Z020, 100 MHz. Soft target: U-Net under 100 ms per trace on the fabric.
- **Remote host:** read from env vars `PYNQ_BUILD_HOST` (ssh target) and `PYNQ_BUILD_DIR` (remote checkout dir). Never hard-code them.
- **No hidden fallback:** the board demo's FPGA path never falls back to the ARM.
- **Python environment:** all Mac commands run from the repo root with `.venv` active. Generated files go under `fpga/build/` (gitignored).
- **Branch:** work happens on `pynq-demo`, not `main`.

## Review Focus

1. **Inputs beyond the calibrated range** (louder field data, a different SNR) must saturate to ±32767, never wrap. The driver reports a saturation count. Tested in Tasks 3, 5 (golden saturating trace) and 7.
2. **Malformed traces** (wrong length, NaN or inf, constant or zero trace that standardization would divide by zero) raise `ValueError` with a clear message instead of producing garbage. Tested in Task 6.
3. **Parameter files of the wrong format version,** or truncated files, are refused when loaded. Tested in Task 1.
4. **Back-to-back traces on reused DDR buffers** must give the same result as each trace run alone, so no stale data survives in concat buffers. Tested in Task 6 (software engine) and Task 9 (hardware).
5. **Rounding of negative accumulators** must be floor-based on both sides: the arithmetic shift in numpy and `ap_int >>` in HLS. Tested in Task 3 (pinned values) and covered bit-exactly by Gate 2.

---

### Task 1: Package skeleton, test harness and parameter format

**Files:**
- Create: `fpga/__init__.py`, `fpga/sw/__init__.py` (empty)
- Create: `fpga/sw/params.py`
- Create: `tests/conftest.py`, `tests/fpga/test_params.py`
- Modify: `.gitignore` (add `fpga/build/`)

**Interfaces:**
- Produces (in `fpga/sw/params.py`, numpy-only, no torch import):
  - Mode constants: `MODE_CONV3 = 0`, `MODE_CONV3_POOL = 1`, `MODE_UP2 = 2`, and `FORMAT_VERSION = 1`.
  - `@dataclass(frozen=True) class Layer` with fields:
    - `name: str`, `mode: int`, `act: bool`
    - `cin: int`, `cout: int`, `h_out: int`, `w_out: int`
    - `in_buf: str`, `in_ch_off: int`, `out_buf: str`, `out_ch_off: int`
    - `w_off: int`, `b_off: int`, `rq_off: int` (element offsets into the arrays below)
  - `BUFFERS: dict[str, tuple[int, int, int]]` (C, H, W), in this order:
    - `x` (2,80,80), `cat4` (16,80,80), `cat3` (32,40,40), `cat2` (64,20,20), `cat1` (64,10,10)
    - `b` (64,5,5), `d1` (32,10,10), `d2` (32,20,20), `d3` (16,40,40), `d4` (8,80,80), `y` (2,80,80)
  - `LAYER_PLAN: list[tuple]`, the 14 calls as `(name, mode, act, cin, cout, h_out, w_out, in_buf, in_ch_off, out_buf, out_ch_off)`. Offsets are filled later by export.

    | Call | Mode | Reads | Writes |
    |---|---|---|---|
    | enc1 | conv3 | `x` | `cat4[8:16]` |
    | enc2 | conv3_pool | `cat4[8:16]` | `cat3[16:32]` |
    | enc3 | conv3_pool | `cat3[16:32]` | `cat2[32:64]` |
    | enc4 | conv3_pool | `cat2[32:64]` | `cat1[32:64]` |
    | bottleneck | conv3_pool | `cat1[32:64]` | `b` |
    | up1 | up2 | `b` | `cat1[0:32]` |
    | dec1 | conv3 | `cat1` | `d1` |
    | up2 | up2 | `d1` | `cat2[0:32]` |
    | dec2 | conv3 | `cat2` | `d2` |
    | up3 | up2 | `d2` | `cat3[0:16]` |
    | dec3 | conv3 | `cat3` | `d3` |
    | up4 | up2 | `d3` | `cat4[0:8]` |
    | dec4 | conv3 | `cat4` | `d4` |
    | out | conv3, act=False | `d4` | `y` |

  - `@dataclass class Params` with fields:
    - `layers: list[Layer]`, `buffers: dict`
    - `weights: np.ndarray` (int8, flat), `bias: np.ndarray` (int32, flat), `requant: np.ndarray` (int32, shape (n_ch, 3) as M_pos, M_neg, S)
    - `s_input: float`, `s_output: float`, `mult_bits: int`, `meta: dict`
  - `save_params(p: Params, out_dir: str) -> None` writes:
    - `weights.bin`, `bias.bin`, `requant.bin`
    - `layers.bin`: int32 records of 14 fields in the Layer field order. `in_buf` and `out_buf` are written as indices into `BUFFERS` order, `act` as 0/1, and the name is omitted.
    - `buffers.bin`: int32 (C,H,W) triples in `BUFFERS` order
    - `meta.json`: `format_version`, layer names, scales, `mult_bits`, `snr`, `ckpt`, and the byte size of each file
  - `load_params(dir: str) -> Params` raises `ValueError` on a format_version mismatch or a file size that differs from `meta.json`.
  - Weight layout per layer:
    - conv3: `[cout][cin][3][3]`
    - up2: `[cout][cin][2][2]` indexed `[ky][kx]`, where output pixel `(2y+ky, 2x+kx)` takes input pixel `(y, x)`

- [ ] **Step 1: Create branch `pynq-demo`; install pytest** (`pip install pytest` in `.venv`); add `fpga/build/` to `.gitignore`; `tests/conftest.py` inserts the repo root into `sys.path`.
- [ ] **Step 2: Write failing tests** in `tests/fpga/test_params.py`:
  - `test_layer_plan_matches_unet`: build `model.UNet(width=8)` and assert that for each `LAYER_PLAN` row:
    - `cin` and `cout` match the corresponding torch module's weight shape (for ConvTranspose2d the shape is `(cin, cout, 2, 2)`)
    - `out_ch_off + cout <= BUFFERS[out_buf][0]`
    - `h_out, w_out == BUFFERS[out_buf][1:]`
    - concat-reading layers have `cin == BUFFERS[in_buf][0]`
  - `test_roundtrip`: save and load a small synthetic Params, and all arrays and scalars come back equal.
  - `test_rejects_wrong_version` and `test_rejects_truncated_file`: `pytest.raises(ValueError)`.
- [ ] **Step 3: Run** `python -m pytest tests/fpga/test_params.py -v`. Expected: FAIL (module missing).
- [ ] **Step 4: Implement `fpga/sw/params.py`** per the Interfaces above.
- [ ] **Step 5: Run** the same command. Expected: 4 passed.
- [ ] **Step 6: Commit** the design doc, this plan and Task 1 files: `feat(fpga): parameter format and layer plan for PYNQ engine`.

### Task 2: Float numpy U-Net (ARM baseline)

**Files:**
- Create: `fpga/sw/np_unet.py`, `tests/fpga/test_np_unet.py`

**Interfaces:**
- Produces:
  - `float_params_from_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, np.ndarray]`. This is the only function that touches torch; it imports torch lazily inside the function.
  - `save_float_params(fp, path)` and `load_float_params(path) -> dict` (npz).
  - `run_unet_float(fp: dict, x: np.ndarray) -> np.ndarray` takes x of shape (N,2,78,78) float32 and returns the same shape. It pads to 80, runs the same graph as `model.UNet.forward` in eval mode, and crops.

- [ ] **Step 1: Write failing test** `test_matches_torch`. Use a seeded `UNet(width=8)` in eval mode and `x = randn(3,2,78,78)`, then assert `np.abs(run_unet_float(fp, x) - model(x)).max() < 1e-4`.
- [ ] **Step 2: Run** `python -m pytest tests/fpga/test_np_unet.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** using numpy only. Convolution via im2col plus matmul in float32, max-pool via reshape, transposed conv via einsum plus pixel interleave.
- [ ] **Step 4: Run** it. Expected: PASS.
- [ ] **Step 5: Commit** `feat(fpga): numpy float U-Net for ARM baseline`.

### Task 3: Integer export and integer reference model

**Files:**
- Create: `fpga/sw/int_ref.py` (numpy only), `fpga/export.py` (Mac, uses torch, `common`, `03_train`)
- Create: `tests/fpga/test_int_ref.py`

**Interfaces:**
- Consumes: `Params`, `Layer`, `BUFFERS`, `LAYER_PLAN`, `save_params` (Task 1); `float_params_from_state_dict`, `save_float_params` (Task 2).
- Produces in `fpga/sw/int_ref.py`:
  - `requant(acc: np.ndarray[int64], m_pos, m_neg, s: np.ndarray[int32] (C,), act: bool) -> np.ndarray[int16]`. `acc` has shape (N,C,H,W). Assert `abs(acc).max() < 2**46`.
  - `alloc_buffers(p: Params, n: int) -> dict[str, np.ndarray]`: zeroed int16 arrays of shape (n,C,H,W).
  - `run_layer(p: Params, layer: Layer, bufs: dict) -> None`: reads `bufs[in_buf][:, in_ch_off:in_ch_off+cin]` and writes `bufs[out_buf][:, out_ch_off:out_ch_off+cout]`. In conv3_pool mode it takes a 2×2 max of the input region first. Zero `same` padding.
  - `quantize_input(p, x: (N,2,78,78) float32) -> (N,2,80,80) int16`: round half away from zero (`np.round` is banker's rounding; don't use it), clamp, zero-pad.
  - `run_unet_int(p, x_q, keep=False) -> np.ndarray | tuple[np.ndarray, list[np.ndarray]]` returns y (N,2,80,80) int16. With `keep=True` it also returns a copy of each layer's output region in call order.
  - `dequantize_output(p, y_q) -> (N,2,78,78) float32` crops to 78.
- Produces in `fpga/export.py`:
  - `calibrate(model: UNet, x_cal: np.ndarray, batch: int = 64) -> dict[str, float]`. Keys are `"input"` plus the 14 layer names; values are the max |post-activation output| across all batches.
  - `build_params(model: UNet, absmax: dict[str, float], mult_bits: int = 16) -> Params`. It applies the fold rule from Global Constraints. `s_in[i]` for a concat input channel is the scale of the layer that wrote it (`s_input` for `x`). It picks `M` in `[2**(mult_bits-1), 2**mult_bits)` and `S` such that `M·2^-S ≈ s_w[o]/s_out`, computes `bias_q = round(b/s_w[o])`, and raises if any `bias_q` exceeds int32.
  - `export_checkpoint(ckpt: str, snr: int, out_dir: str, calib_batches: int = 20) -> Params`.
  - CLI wrapping it: `python fpga/export.py --ckpt <pt> --snr {-5,0,5} --out fpga/build/params_snr<+d>`. It writes the params files plus `float_params.npz`, rebuilding calibration data exactly like `04_quantize.py` (`build_split` with `noise_rng = default_rng(1000+snr)`, first 1,280 training inputs).

- [ ] **Step 1: Write failing tests:**
  - `test_requant_pinned`: `acc=[5,-5,0,-1]`, `m_pos=3`, `m_neg=1`, `s=1`, `act=True` gives `[8, -2, 0, 0]`. These are `(15+1)>>1=8`, `(-5+1)>>1=-2`, `(0+1)>>1=0` and `(-1+1)>>1=0`.
  - `test_requant_saturates_no_wrap`: `acc=±2**40`, `M=2**15`, `S=15`, `act=False` gives exactly `[32767, -32767]`.
  - `test_up2_matches_torch`: one `ConvTranspose2d(4,2,2,2)` with integer weights, unit scales and zero bias, against `run_layer` in up2 mode: equal.
  - `test_pool_conv_matches_torch`: same idea for conv3_pool against `conv(maxpool(x))`.
  - `test_int_close_to_float`: seeded `UNet(width=8)`, calibrate on `randn(64,2,78,78)`, then `build_params` and `run_unet_int` on 8 new inputs. Assert the relative L2 error against the float model output is below `1e-2`.
  - `test_export_cli_smoke` (skip if `checkpoints/semiclean_snr+0_a0.1_t0.7_w8.pt` is missing): run `export_checkpoint` into `tmp_path`, `load_params` succeeds, and there are 14 layers.
- [ ] **Step 2: Run** `python -m pytest tests/fpga/test_int_ref.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `fpga/sw/int_ref.py`.** All arithmetic in int64, batched over N; conv via im2col and `np.einsum` on int64.
- [ ] **Step 4: Implement `fpga/export.py`.**
- [ ] **Step 5: Run** the tests. Expected: all pass.
- [ ] **Step 6: Commit** `feat(fpga): integer export and bit-exact numpy reference`.

### Task 4: Gate 1: integer SNR on the full test split

**Files:**
- Create: `fpga/eval_int_ref.py`
- Modify: `README.md` (Phase 3 section and status table)

**Interfaces:**
- Consumes: `export_checkpoint`, `load_params`, `quantize_input`, `run_unet_int`, `dequantize_output`, `run_unet_float`.
- Produces:
  - CLI `python fpga/eval_int_ref.py --params fpga/build/params_snr<+d> --snr <d>`. It prints float (numpy) SNR, integer SNR and their difference on all 1,484 test traces.
  - It appends a row to `results/int_ref_results.csv` with columns `time, snr, ckpt, mult_bits, snr_float, snr_int, diff`.

- [ ] **Step 1: Confirm all three width-8 checkpoints exist** and read their float SNRs from `results/results.csv`. Compare them to the README's 4.60 / 8.83 / 10.68 dB. If one is more than 0.2 dB short, retrain it with `--seed 43` before continuing (spec rule).
- [ ] **Step 2: Export all three:** run `python fpga/export.py ...` for snr 0, −5 and 5. Expected: three `fpga/build/params_snr*/` dirs, each with `meta.json`.
- [ ] **Step 3: Run the eval for all three.** Expected: `diff >= -0.10` for every noise level, and `snr_float` within 0.01 dB of the PyTorch figure. **If any diff < −0.10: stop.** Run a sensitivity check per layer and report it before changing the number formats, because the spec allows datapath changes only here.
- [ ] **Step 4: Update the README.** Add a Phase 3 table (float vs integer at three noise levels) and set the status rows accordingly.
- [ ] **Step 5: Commit** `feat(fpga): gate 1 integer reference evaluation`.

### Task 5: Golden vectors and demo data

**Files:**
- Create: `fpga/make_golden.py`, `fpga/make_demo_data.py`

**Interfaces:**
- Consumes: `load_params`, `quantize_input`, `run_unet_int(keep=True)`.
- Produces:
  - `python fpga/make_golden.py --params <dir> --snr <d> --n 20 --out fpga/build/golden_snr<+d>` writes:
    - `input.bin`: int16, shape (n+1,2,80,80). It holds the first n test traces plus one **saturating trace**: test trace 0 with its float input multiplied by 8 before quantization.
    - `layer_XX.bin`: int16, the output region of call XX (00–13) for all n+1 traces, shape (n+1, cout, h_out, w_out).
    - `count.txt`: holds n+1.
  - `python fpga/make_demo_data.py --snr <d> --n 20 --out fpga/build/board/demo_snr<+d>.npz` writes keys `noisy` (n,6000), `clean` (n,6000) (both standardized, same seeds as training) and `trace_index` (n,).

- [ ] **Step 1: Test** `test_golden_saturating_trace_clamps` (in `tests/fpga/test_int_ref.py`): run `run_unet_int` on an input scaled ×8. Assert that some layer output reaches ±32767, that the minimum is never below −32767, and that the outputs are deterministic across two runs.
- [ ] **Step 2: Implement both scripts;** run them for snr 0 (golden) and for all three SNRs (demo data).
- [ ] **Step 3: Verify:** `ls fpga/build/golden_snr+0` shows `input.bin`, `layer_00.bin`…`layer_13.bin` and `count.txt`. The sizes match the shapes above.
- [ ] **Step 4: Commit** `feat(fpga): golden vectors and demo data export`.

### Task 6: Board driver with a software engine (Mac-testable)

**Files:**
- Create: `fpga/board/__init__.py`, `fpga/board/driver.py`, `tests/fpga/test_driver.py`

**Interfaces:**
- Consumes: `Params`, `load_params`, `int_ref.*`, `load_float_params`, `run_unet_float`.
- Produces:
  - An engine contract: `engine.alloc(p: Params) -> None`, `engine.set_input(x_q: (2,80,80) int16)`, `engine.run(p: Params, layer: Layer) -> None`, `engine.get_output() -> (2,80,80) int16`, and `engine.saturation_count() -> int` (the number of ±32767 values in all output regions of the last run).
  - `class SoftEngine`: the contract implemented with `int_ref.run_layer` at N=1.
  - `class Denoiser(params_dir: str, engine)`:
    - `.denoise(trace: np.ndarray) -> DenoiseResult` returns a dataclass with fields `denoised: (6000,) float32` (standardized units), `unet_s: float`, `total_s: float` and `saturated: int`.
    - `.denoise_float(trace) -> DenoiseResult` is the ARM float baseline via `run_unet_float`.
    - `denoise` raises `ValueError` if the trace is not 1-D of length 6000, contains non-finite values, or has a standard deviation below 1e-12.
  - STFT/ISTFT use scipy with the Global Constraints settings. This module must not import `common` or torch.

- [ ] **Step 1: Write failing tests** (they use synthetic params from `build_params` on a seeded model, written to `tmp_path`):
  - `test_soft_matches_int_ref`: `Denoiser(SoftEngine)` U-Net output equals `run_unet_int` exactly.
  - `test_back_to_back_independent`: running trace A then trace B gives B's output identical to running B on a fresh Denoiser.
  - `test_rejects_bad_traces`: `ValueError` for length 5999, a NaN, and `np.zeros(6000)`.
  - `test_saturation_reported`: an input ×8 gives `saturated > 0`; a normal input gives 0.
- [ ] **Step 2: Run** `python -m pytest tests/fpga/test_driver.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `driver.py`** (SoftEngine and Denoiser only; HwEngine comes in Task 9).
- [ ] **Step 4: Run** the tests, then the full `python -m pytest tests -v`. Expected: all pass.
- [ ] **Step 5: Commit** `feat(fpga): board driver with software engine`.

### Task 7: HLS engine, functionally correct (Gate 2)

**Prerequisite:** the user has given `PYNQ_BUILD_HOST` and `PYNQ_BUILD_DIR`. The host has Vitis HLS 2022.1, and `XILINX_HLS_SETTINGS` points to its `settings64.sh` (default `/tools/Xilinx/Vitis_HLS/2022.1/settings64.sh`). Check with `ssh $PYNQ_BUILD_HOST 'source $XILINX_HLS_SETTINGS && vitis_hls -version'`.

**Files:**
- Create: `fpga/hls/engine.h`, `fpga/hls/engine.cpp`, `fpga/hls/tb_engine.cpp`, `fpga/hls/run_hls.tcl`, `fpga/remote/hls.sh`

**Interfaces:**
- Consumes: `fpga/build/params_snr+0/{weights,bias,requant,layers,buffers}.bin` and `fpga/build/golden_snr+0/*` (Tasks 1, 5).
- Produces:
  - Top function:
    ```cpp
    void unet_engine(const int16_t *in, int16_t *out, const int8_t *w, const int32_t *bias,
                     const int32_t *rq, int mode, int act, int cin, int cout, int h_out, int w_out);
    ```
    The pointers are already offset to the layer's data and channel region. Each pointer gets its own `m_axi` bundle with `offset=slave`; the scalars and return use `s_axilite`.
  - `run_hls.tcl` takes one tclarg: `csim`, `synth`, `cosim` or `export`. Part `xc7z020clg400-1`, clock 10 ns. IP export goes to `fpga/build/ip/`.
  - `fpga/remote/hls.sh <step>` rsyncs `fpga/` (including `fpga/build/params_snr+0` and `golden_snr+0`) to the host, runs `vitis_hls -f fpga/hls/run_hls.tcl -tclargs <step>`, and rsyncs `fpga/build/hls_reports/` back. It exits nonzero if the remote step fails.
  - Testbench behaviour: loads params and golden vectors, runs the 14 calls per trace in `layers.bin` order on host-allocated buffers, compares every layer's output region to `layer_XX.bin`, and prints `PASS <n> traces x 14 layers, 0 mismatches` or the first mismatch (trace, layer, channel, y, x, got, expected). It returns nonzero on any mismatch.

- [ ] **Step 1: Write `tb_engine.cpp` and a stub `unet_engine`** that writes zeros. Run `fpga/remote/hls.sh csim`. Expected: FAIL, with the first mismatch at layer 00.
- [ ] **Step 2: Implement `unet_engine`** straightforwardly (no performance pragmas yet). Use `ap_int<48>` for the accumulator and `ap_int` arithmetic right shift for requantization.
- [ ] **Step 3: Run** `fpga/remote/hls.sh csim`. Expected: `PASS 21 traces x 14 layers, 0 mismatches` (20 normal plus 1 saturating).
- [ ] **Step 4: Commit** `feat(fpga): HLS engine passes bit-exact csim (gate 2)`.

### Task 8: HLS performance, co-simulation and IP export (Gate 3)

**Files:**
- Modify: `fpga/hls/engine.cpp`, `fpga/hls/run_hls.tcl`

- [ ] **Step 1: Add pragmas** (pipelining, partitioning, MAC parallelism: the builder's choice) and run `fpga/remote/hls.sh synth`. Expected in the report:
  - timing estimate ≤ 10 ns
  - DSP ≤ 180, BRAM36 ≤ 110, LUT ≤ 40k (headroom for the block design)
  - Σ over the 14 calls of the reported latency at their shapes is under 10 M cycles (100 ms). Compute it from per-shape trip counts, or from a cosim run if the latency is data-dependent.
- [ ] **Step 2: Re-run csim.** Expected: still `0 mismatches`.
- [ ] **Step 3: Run cosim** with the testbench limited to 2 traces (`-tclargs cosim` sets `NTRACES=2`). Expected: `PASS 2 traces x 14 layers, 0 mismatches`, and the RTL simulation reports pass.
- [ ] **Step 4: Run** `fpga/remote/hls.sh export`. Expected: `fpga/build/ip/` holds the packaged IP (zip) on the host and is synced back.
- [ ] **Step 5: Commit** `perf(fpga): pipelined engine, cosim bit-exact (gate 3)`. Record the latency and utilization in the README.

### Task 9: Vivado overlay, hardware engine, board setup checklist

**Files:**
- Create: `fpga/vivado/build_overlay.tcl`, `fpga/remote/vivado.sh`, `fpga/README.md`
- Modify: `fpga/board/driver.py` (add `HwEngine`)

**Interfaces:**
- Produces:
  - `fpga/build/overlay/unet.bit` and `unet.hwh` (the same basename, as PYNQ requires).
  - `class HwEngine(bitfile: str)`, implementing the Task 6 engine contract:
    - allocates every `BUFFERS` entry plus the weights, bias and requant arrays with `pynq.allocate`
    - for each layer, writes physical addresses with the channel offset applied (`off_ch × H × W × 2` bytes), writes the scalars, starts the IP and polls `ap_done`
    - never calls int_ref
  - `fpga/README.md` holds the **board setup checklist** for the user:
    - flash PYNQ v3.0.x for PYNQ-Z2 to a micro-SD card
    - set the boot jumper to SD, connect Ethernet, power on
    - open `http://<board>:9090` (password `xilinx`)
    - enable SSH and note the board's address for `PYNQ_BOARD_HOST`
    - it also documents the remote build env vars

- [ ] **Step 1: Write `build_overlay.tcl`:**
  - Zynq PS7 with the PYNQ-Z2 preset (board files from the TUL `pynq-z2` repository, fetched by the script on the host into `fpga/build/boards/`)
  - FCLK0 at 100 MHz, S_AXI_HP0 enabled
  - engine `s_axilite` on M_AXI_GP0 via SmartConnect, and every `m_axi` bundle to HP0 via SmartConnect
  - synthesis, implementation and bitstream, then copy the `.bit` and `.hwh` to `fpga/build/overlay/`
- [ ] **Step 2: Run** `fpga/remote/vivado.sh`. Expected: bitstream generated, post-route WNS ≥ 0 ns, and the utilization report is synced back.
- [ ] **Step 3: Implement `HwEngine`.** It can't be tested on the Mac: guard the import with `try: import pynq` so the Mac tests still pass, then run `python -m pytest tests -v`. Expected: all pass.
- [ ] **Step 4: Write `fpga/README.md`** with the checklist and the build commands.
- [ ] **Step 5: Commit** `feat(fpga): PYNQ overlay build and hardware engine`.
- [ ] **Step 6: Stop and hand the board checklist to the user.** Task 10 waits until they confirm the board is up and give `PYNQ_BOARD_HOST`.

### Task 10: Deploy, demo notebook, Gate 4

**Prerequisite:** board is set up and `ssh xilinx@$PYNQ_BOARD_HOST` works.

**Files:**
- Create: `fpga/board/deploy.sh`, `fpga/board/demo.ipynb`, `fpga/board/check_board.py`
- Modify: `README.md` (Phase 3 results)

**Interfaces:**
- Consumes: `Denoiser`, `HwEngine`, `SoftEngine`, `fpga/build/{overlay,params_snr*,board}`.
- Produces:
  - `deploy.sh` copies `fpga/sw`, `fpga/board`, `fpga/__init__.py`, the overlay, the params dirs and the demo npz files to `/home/xilinx/jupyter_notebooks/seismic/` on the board.
  - `check_board.py --snr <d>` runs every demo trace through `HwEngine` and through `SoftEngine`. It prints `BOARD PASS <n> traces, 0 mismatching values` or the mismatches, and exits nonzero on any mismatch.
  - The notebook's cells are:
    1. load the overlay
    2. noise-level picker (−5/0/+5) that loads the matching params into the same bitstream
    3. trace picker
    4. plot noisy, FPGA-denoised and clean traces with input and output SNR
    5. timing table: fabric U-Net, end-to-end, and ARM float baseline with its SNR
    6. saturation count
    7. the bit-exact check over all demo traces

- [ ] **Step 1: Run** `fpga/board/deploy.sh`, then `ssh xilinx@$PYNQ_BOARD_HOST 'cd ~/jupyter_notebooks/seismic && sudo -E python3 -m fpga.board.check_board --snr 0'`. Expected: `BOARD PASS 20 traces, 0 mismatching values` (Gate 4). Repeat for −5 and +5.
- [ ] **Step 2: Write `demo.ipynb`,** deploy it, and run it top to bottom from a fresh kernel on the board with `jupyter nbconvert --execute`. Expected: no errors, the check cell reports 0 mismatches, and the fabric U-Net time is printed (soft target < 100 ms).
- [ ] **Step 3: Update the README:** Phase 3 status done, a results table (SNR float/int/board and timings at three noise levels) and a screenshot or plot from the notebook.
- [ ] **Step 4: Commit** `feat(fpga): PYNQ-Z2 demo notebook, bit-exact on board (gate 4)`.

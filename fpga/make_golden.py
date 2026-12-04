"""Golden vectors for the HLS testbench: integer input and every layer's output region.

  python fpga/make_golden.py --params fpga/build/params_snr+0 --snr 0 --n 20 --out fpga/build/golden_snr+0

Writes input.bin (n+1, 2, 80, 80) int16, layer_00.bin..layer_13.bin (n+1, cout, h_out, w_out) int16
and count.txt. The last trace is a saturating one: test trace 0 with its input multiplied by 8.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fpga.sw.int_ref import quantize_input, run_unet_int   # noqa: E402
from fpga.sw.params import Params, load_params             # noqa: E402

SATURATE_GAIN = 8.0


def saturating_input(p: Params, x: np.ndarray) -> np.ndarray:
    """Quantized input far beyond the calibrated range: exercises clamping in every layer."""
    return quantize_input(p, np.asarray(x, np.float32) * np.float32(SATURATE_GAIN))


def main():
    from fpga.eval_int_ref import test_split
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", required=True)
    ap.add_argument("--snr", type=int, choices=[-5, 0, 5], required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    p = load_params(args.params)
    X, _, _ = test_split(args.snr)
    x_q = np.concatenate([quantize_input(p, X[:args.n]), saturating_input(p, X[:1])])
    _, snaps = run_unet_int(p, x_q, keep=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    x_q.astype(np.int16).tofile(out / "input.bin")
    for k, s in enumerate(snaps):
        s.astype(np.int16).tofile(out / f"layer_{k:02d}.bin")
    (out / "count.txt").write_text(f"{len(x_q)}\n")
    n_sat = sum(int((np.abs(s[-1]) == 32767).sum()) for s in snaps)
    print(f"Golden vectors: {len(x_q)} traces x {len(snaps)} layers -> {out} "
          f"(saturating trace clamps {n_sat:,} values)")


if __name__ == "__main__":
    main()

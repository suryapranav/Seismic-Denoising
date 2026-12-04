"""Gate 1: float vs bit-exact integer U-Net on the full test split.

  python fpga/eval_int_ref.py --params fpga/build/params_snr+0 --snr 0

Rebuilds the noisy test data with the same seeds as 03_train.py (noise for train, val, test drawn
in that order from default_rng(1000 + snr)). Appends a row to results/int_ref_results.csv.
"""
import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import (add_gaussian_noise, from_stft, load_subset, snr_db, split_by_event,   # noqa: E402
                    stack_real_imag, standardize, to_stft, unstack_real_imag)
from fpga.sw.int_ref import dequantize_output, quantize_input, run_unet_int   # noqa: E402
from fpga.sw.np_unet import load_float_params, run_unet_float               # noqa: E402
from fpga.sw.params import load_params                                       # noqa: E402


def test_split(snr: int):
    """(noisy STFT stacked (N,2,78,78), clean reference traces (N,6000), test indices)."""
    waves, meta = load_subset()
    splits = split_by_event(meta)
    clean = standardize(waves)
    rng = np.random.default_rng(1000 + snr)
    noisy = [add_gaussian_noise(clean[idx], snr, rng) for idx in splits]   # train, val, test order
    test = splits[2]
    return stack_real_imag(to_stft(noisy[2])), from_stft(to_stft(clean[test])), test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", required=True)
    ap.add_argument("--snr", type=int, choices=[-5, 0, 5], required=True)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()
    t0 = time.time()
    p = load_params(args.params)
    fp = load_float_params(Path(args.params) / "float_params.npz")
    X, clean_ref, _ = test_split(args.snr)

    out_f, out_i = [], []
    for i in range(0, len(X), args.batch):
        xb = X[i:i + args.batch]
        out_f.append(run_unet_float(fp, xb))
        out_i.append(dequantize_output(p, run_unet_int(p, quantize_input(p, xb))))
    to_wave = lambda a: from_stft(unstack_real_imag(np.concatenate(a)))
    s_f = snr_db(clean_ref, to_wave(out_f)).mean()
    s_i = snr_db(clean_ref, to_wave(out_i)).mean()
    print(f"{args.snr:+d} dB input, {len(X):,} test traces: float {s_f:.2f} dB | integer {s_i:.2f} dB | "
          f"diff {s_i - s_f:+.3f} dB | {time.time() - t0:.0f}s")

    path = ROOT / "results" / "int_ref_results.csv"
    row = {"time": datetime.now().isoformat(timespec="seconds"), "snr": args.snr,
           "ckpt": p.meta.get("ckpt", ""), "mult_bits": p.mult_bits, "snr_float": round(s_f, 3),
           "snr_int": round(s_i, 3), "diff": round(s_i - s_f, 3)}
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


if __name__ == "__main__":
    main()

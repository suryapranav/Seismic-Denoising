"""Demo traces for the board notebook: noisy and clean test traces, standardized, same seeds as training.

  python fpga/make_demo_data.py --snr 0 --n 20 --out fpga/build/board/demo_snr+0.npz
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import add_gaussian_noise, load_subset, split_by_event, standardize   # noqa: E402


def demo_traces(snr: int, n: int):
    waves, meta = load_subset()
    splits = split_by_event(meta)
    clean = standardize(waves)
    rng = np.random.default_rng(1000 + snr)
    noisy = [add_gaussian_noise(clean[idx], snr, rng) for idx in splits]   # train, val, test order
    test = splits[2]
    return noisy[2][:n], clean[test][:n], test[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snr", type=int, choices=[-5, 0, 5], required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    noisy, clean, idx = demo_traces(args.snr, args.n)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, noisy=noisy.astype(np.float32), clean=clean.astype(np.float32),
             trace_index=idx, snr=args.snr)
    print(f"{len(noisy)} demo traces at {args.snr:+d} dB -> {args.out}")


if __name__ == "__main__":
    main()

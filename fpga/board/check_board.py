"""Gate 4 on the PYNQ-Z2: the FPGA must match the integer reference value for value on every demo trace.

Run on the board from the deploy folder (Jupyter terminal, as root with the PYNQ environment):
  python3 -m fpga.board.check_board --snr 0            # add --profile for per-layer FPGA times

Also reports the denoising SNR and U-Net time of the FPGA path and of the float ARM baseline.
Exit code 0 only if there are no mismatching values.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

from ..sw import int_ref
from .driver import Denoiser, HwEngine, SoftEngine, to_input


def snr_db(clean, est):
    return float(10 * np.log10(np.mean(clean ** 2) / np.mean((est - clean) ** 2)))


def make_hw_engine(bitfile):
    return HwEngine(bitfile)


def check(params_dir, demo_npz, hw_engine) -> dict:
    hw = Denoiser(params_dir, hw_engine)
    soft = Denoiser(params_dir, SoftEngine())
    with np.load(demo_npz) as z:
        noisy, clean = z["noisy"], z["clean"]
    mismatches, first = 0, None
    snr_in, snr_fpga, snr_float, t_fpga, t_float, sat = [], [], [], [], [], 0
    for i, (y, x) in enumerate(zip(noisy, clean)):
        x_q = int_ref.quantize_input(hw.p, to_input(y.astype(np.float32)))[0]
        got, want = hw.run_unet_q(x_q), soft.run_unet_q(x_q)
        bad = int((got != want).sum())
        if bad and first is None:
            c, r, col = np.argwhere(got != want)[0]
            first = (i, int(c), int(r), int(col), int(got[c, r, col]), int(want[c, r, col]))
        mismatches += bad
        ref = x.astype(np.float64)
        rh, rf = hw.denoise(y), hw.denoise_float(y)
        sat += rh.saturated
        snr_in.append(snr_db(ref, y.astype(np.float64)))
        snr_fpga.append(snr_db(ref, rh.denoised))
        snr_float.append(snr_db(ref, rf.denoised))
        t_fpga.append(rh.unet_s)
        t_float.append(rf.unet_s)
    return {"traces": len(noisy), "mismatches": mismatches, "first_mismatch": first, "saturated": sat,
            "snr_in": float(np.mean(snr_in)), "snr_fpga": float(np.mean(snr_fpga)),
            "snr_float": float(np.mean(snr_float)), "unet_s_fpga": float(np.mean(t_fpga)),
            "unet_s_float": float(np.mean(t_float))}


def profile_layers(params_dir, demo_npz, hw_engine, trace=0, repeats=3) -> list:
    """Wall time of each engine call (one U-Net layer) on one demo trace: [(layer name, MAC, seconds)]."""
    import time
    d = Denoiser(params_dir, hw_engine)
    with np.load(demo_npz) as z:
        y = z["noisy"][trace]
    x_q = int_ref.quantize_input(d.p, to_input(y.astype(np.float32)))[0]
    rows = []
    for layer in d.p.layers:
        rows.append([layer.name, layer.cout * layer.h_out * layer.w_out * layer.cin * (1 if layer.mode == 2 else 9),
                     float("inf")])
    for _ in range(repeats):                  # keep the fastest of a few runs
        d.engine.set_input(x_q)
        for row, layer in zip(rows, d.p.layers):
            t0 = time.perf_counter()
            d.engine.run(d.p, layer)
            row[2] = min(row[2], time.perf_counter() - t0)
    return [tuple(r) for r in rows]


def profile_report(rows) -> str:
    lines = [f"{'layer':12s}{'MAC':>12s}{'time':>10s}{'MAC/cycle @100MHz':>20s}"]
    for name, mac, s in rows:
        lines.append(f"{name:12s}{mac:>12,d}{1e3 * s:>8.2f}ms{mac / (s * 1e8):>20.2f}")
    mac, s = sum(r[1] for r in rows), sum(r[2] for r in rows)
    lines.append(f"{'total':12s}{mac:>12,d}{1e3 * s:>8.2f}ms{mac / (s * 1e8):>20.2f}")
    return "\n".join(lines)


def report(r: dict) -> str:
    lines = []
    if r["mismatches"]:
        t, c, y, x, got, want = r["first_mismatch"]
        lines.append(f"BOARD FAIL {r['traces']} traces, {r['mismatches']} mismatching values "
                     f"(first: trace {t} channel {c} y {y} x {x}: FPGA {got}, reference {want})")
    else:
        lines.append(f"BOARD PASS {r['traces']} traces, 0 mismatching values")
    lines.append(f"SNR in {r['snr_in']:.2f} dB -> FPGA {r['snr_fpga']:.2f} dB | ARM float {r['snr_float']:.2f} dB")
    lines.append(f"U-Net time per trace: FPGA {1e3 * r['unet_s_fpga']:.1f} ms | ARM float "
                 f"{1e3 * r['unet_s_float']:.1f} ms ({r['unet_s_float'] / r['unet_s_fpga']:.1f}x)")
    lines.append(f"saturated values (all traces): {r['saturated']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser()
    ap.add_argument("--snr", type=int, choices=[-5, 0, 5], default=0)
    ap.add_argument("--params", help="default: fpga/build/params_snr<+d>")
    ap.add_argument("--demo", help="default: fpga/build/board/demo_snr<+d>.npz")
    ap.add_argument("--bit", default=str(root / "fpga/build/overlay/unet.bit"))
    ap.add_argument("--profile", action="store_true", help="also time each layer on the FPGA")
    args = ap.parse_args(argv)
    tag = f"{args.snr:+d}"
    params = args.params or root / f"fpga/build/params_snr{tag}"
    demo = args.demo or root / f"fpga/build/board/demo_snr{tag}.npz"
    if args.profile:
        print(profile_report(profile_layers(params, demo, make_hw_engine(args.bit))))
    r = check(params, demo, make_hw_engine(args.bit))
    print(report(r))
    return 1 if r["mismatches"] else 0


if __name__ == "__main__":
    sys.exit(main())

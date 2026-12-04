"""Export a trained U-Net checkpoint to the integer parameter format the FPGA engine runs.

  python fpga/export.py --ckpt checkpoints/semiclean_snr+0_a0.1_t0.7_w8.pt --snr 0 --out fpga/build/params_snr+0

Calibration: true max |post-activation| over the first calib_batches*64 noisy TRAINING inputs,
rebuilt with the same seeds as 03_train.py / 04_quantize.py. No test or clean data.
"""
import argparse
import importlib
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fpga.sw.int_ref import QMAX, round_away                       # noqa: E402
from fpga.sw.np_unet import float_params_from_state_dict, save_float_params   # noqa: E402
from fpga.sw.params import BUFFERS, LAYER_PLAN, MODE_UP2, Layer, Params, save_params   # noqa: E402
from model import UNet                                              # noqa: E402

WQMAX = 127


@torch.no_grad()
def calibrate(model: UNet, x_cal: np.ndarray, batch: int = 64) -> dict:
    """Max |value| at the input and at each layer's stored (post-LeakyReLU) output."""
    model.eval()
    names = [row[0] for row in LAYER_PLAN]
    absmax = {n: 0.0 for n in ["input"] + names}
    act = nn.LeakyReLU(0.1)

    def hook(name):
        def f(_m, _i, out):
            v = out if name == "out" else act(out)
            absmax[name] = max(absmax[name], float(v.abs().max()))
        return f

    handles = [getattr(model, n).register_forward_hook(hook(n)) for n in names]
    try:
        for i in range(0, len(x_cal), batch):
            x = torch.from_numpy(np.ascontiguousarray(x_cal[i:i + batch], np.float32))
            absmax["input"] = max(absmax["input"], float(x.abs().max()))
            model(x)
    finally:
        for h in handles:
            h.remove()
    return absmax


def _multiplier(r: float, bits: int):
    """M in [2**(bits-1), 2**bits) and S >= 1 with M * 2**-S ~= r."""
    e = math.floor(math.log2(r))
    s = bits - 1 - e
    m = int(round_away(r * 2.0 ** s))
    if m >= 2 ** bits:
        m //= 2
        s -= 1
    assert 1 <= s <= 62, f"shift {s} out of range for ratio {r}"
    return m, s


def build_params(model: UNet, absmax: dict, mult_bits: int = 16) -> Params:
    sd = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in model.state_dict().items()}
    s_act = {k: max(v, 1e-12) / QMAX for k, v in absmax.items()}
    chan_scale = {name: np.zeros(c) for name, (c, _, _) in BUFFERS.items()}
    chan_scale["x"][:] = s_act["input"]

    layers, weights, biases, requants = [], [], [], []
    w_off = b_off = 0
    for row in LAYER_PLAN:
        name, mode, act, cin, cout, h_out, w_out, in_buf, in_off, out_buf, out_off = row
        s_in = chan_scale[in_buf][in_off:in_off + cin]
        assert (s_in > 0).all(), f"{name} reads channels nothing has written yet"
        w = sd[f"{name}.weight"]
        if mode == MODE_UP2:
            w = w.transpose(1, 0, 2, 3)                     # PyTorch (cin,cout,k,k) -> (cout,cin,k,k)
        w = w * s_in[None, :, None, None]                   # fold input-channel scales
        s_w = np.maximum(np.abs(w).reshape(cout, -1).max(axis=1), 1e-30) / WQMAX
        wq = np.clip(round_away(w / s_w[:, None, None, None]), -WQMAX, WQMAX).astype(np.int8)
        bq = round_away(sd[f"{name}.bias"] / s_w)
        if np.abs(bq).max() >= 2 ** 31:
            raise OverflowError(f"{name}: bias does not fit int32")
        s_out = s_act[name]
        rq = []
        for o in range(cout):
            m, s = _multiplier(s_w[o] / s_out, mult_bits)
            rq.append((m, int(round_away(0.1 * m)) if act else m, s))
        layers.append(Layer(*row, w_off=w_off, b_off=b_off, rq_off=b_off))
        weights.append(wq.ravel())
        biases.append(bq.astype(np.int32))
        requants.append(np.asarray(rq, np.int32))
        chan_scale[out_buf][out_off:out_off + cout] = s_out
        w_off += wq.size
        b_off += cout

    return Params(layers=layers, buffers=dict(BUFFERS), weights=np.concatenate(weights),
                  bias=np.concatenate(biases), requant=np.concatenate(requants),
                  s_input=s_act["input"], s_output=s_act["out"], mult_bits=mult_bits,
                  meta={"absmax": absmax})


def calibration_inputs(snr: int, calib_batches: int, tau: float = 0.7) -> np.ndarray:
    """First calib_batches*64 noisy training inputs, exactly as 04_quantize.py builds them."""
    from common import add_gaussian_noise, load_subset, split_by_event, stack_real_imag, standardize, to_stft
    waves, meta = load_subset()
    train, _, _ = split_by_event(meta)
    clean = standardize(waves)
    rng = np.random.default_rng(1000 + snr)            # train split is generated first from this rng
    noisy = add_gaussian_noise(clean[train], snr, rng)
    return stack_real_imag(to_stft(noisy[: calib_batches * 64]))


def export_checkpoint(ckpt: str, snr: int, out_dir, calib_batches: int = 20) -> Params:
    model = UNet(width=8)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()
    p = build_params(model, calibrate(model, calibration_inputs(snr, calib_batches)))
    p.meta.update(snr=snr, ckpt=str(Path(ckpt).name), calib_inputs=calib_batches * 64)
    save_params(p, out_dir)
    save_float_params(float_params_from_state_dict(model.state_dict()), Path(out_dir) / "float_params.npz")
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--snr", type=int, choices=[-5, 0, 5], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib-batches", type=int, default=20)
    args = ap.parse_args()
    p = export_checkpoint(args.ckpt, args.snr, args.out, args.calib_batches)
    print(f"Exported {len(p.layers)} layers, {p.weights.size:,} int8 weights to {args.out} "
          f"(s_input {p.s_input:.4g}, s_output {p.s_output:.4g})")


if __name__ == "__main__":
    main()

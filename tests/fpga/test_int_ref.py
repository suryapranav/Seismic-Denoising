from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from fpga.sw.int_ref import (alloc_buffers, dequantize_output, quantize_input, requant, run_layer,
                             run_unet_int)
from fpga.sw.params import MODE_CONV3_POOL, MODE_UP2, Layer, Params, load_params
from model import UNet

ROOT = Path(__file__).resolve().parents[2]
CKPT0 = ROOT / "checkpoints" / "semiclean_snr+0_a0.1_t0.7_w8.pt"


def test_requant_pinned():
    acc = np.array([5, -5, 0, -1], dtype=np.int64).reshape(1, 1, 1, 4)
    y = requant(acc, np.array([3]), np.array([1]), np.array([1]), act=True)
    assert y.dtype == np.int16
    np.testing.assert_array_equal(y.ravel(), [8, -2, 0, 0])


def test_requant_saturates_no_wrap():
    acc = np.array([2 ** 40, -2 ** 40], dtype=np.int64).reshape(1, 1, 1, 2)
    y = requant(acc, np.array([2 ** 15]), np.array([2 ** 15]), np.array([15]), act=False)
    np.testing.assert_array_equal(y.ravel(), [32767, -32767])


def _one_layer_params(layer, buffers, w_cout_cin_kk):
    cout = layer.cout
    return Params(layers=[layer], buffers=buffers,
                  weights=w_cout_cin_kk.astype(np.int8).ravel(),
                  bias=np.zeros(cout, np.int32),
                  requant=np.tile(np.array([[2, 2, 1]], np.int32), (cout, 1)),   # (2a+1)>>1 == a
                  s_input=1.0, s_output=1.0, mult_bits=16)


def test_up2_matches_torch():
    torch.manual_seed(0)
    m = nn.ConvTranspose2d(4, 2, 2, stride=2, bias=False)
    with torch.no_grad():
        m.weight.copy_(torch.randint(-5, 6, m.weight.shape).float())
    x = torch.randint(-50, 51, (2, 4, 3, 3)).float()
    layer = Layer("u", MODE_UP2, False, 4, 2, 6, 6, "a", 0, "o", 0, 0, 0, 0)
    p = _one_layer_params(layer, {"a": (4, 3, 3), "o": (2, 6, 6)},
                          m.weight.detach().numpy().transpose(1, 0, 2, 3))
    bufs = alloc_buffers(p, 2)
    bufs["a"][:] = x.numpy().astype(np.int16)
    run_layer(p, layer, bufs)
    np.testing.assert_array_equal(bufs["o"], m(x).detach().numpy().astype(np.int16))


def test_pool_conv_matches_torch():
    torch.manual_seed(1)
    m = nn.Conv2d(3, 2, 3, padding=1, bias=False)
    with torch.no_grad():
        m.weight.copy_(torch.randint(-5, 6, m.weight.shape).float())
    x = torch.randint(-50, 51, (2, 3, 6, 6)).float()
    layer = Layer("p", MODE_CONV3_POOL, False, 3, 2, 3, 3, "a", 0, "o", 0, 0, 0, 0)
    p = _one_layer_params(layer, {"a": (3, 6, 6), "o": (2, 3, 3)}, m.weight.detach().numpy())
    bufs = alloc_buffers(p, 2)
    bufs["a"][:] = x.numpy().astype(np.int16)
    run_layer(p, layer, bufs)
    np.testing.assert_array_equal(bufs["o"], m(F.max_pool2d(x, 2)).detach().numpy().astype(np.int16))


def _model_with_dequantized_weights(model, p):
    """Float UNet whose weights are exactly the int8 weights the integer model uses."""
    from fpga.sw.params import BUFFERS
    s_act = {k: v / 32767 for k, v in p.meta["absmax"].items()}
    chan = {n: np.zeros(c) for n, (c, _, _) in BUFFERS.items()}
    chan["x"][:] = s_act["input"]
    sd = {k: v.clone() for k, v in model.state_dict().items()}
    for l in p.layers:
        s_in = chan[l.in_buf][l.in_ch_off:l.in_ch_off + l.cin]
        k = 2 if l.mode == MODE_UP2 else 3
        wq = p.weights[l.w_off:l.w_off + l.cout * l.cin * k * k].reshape(l.cout, l.cin, k, k)
        w = sd[f"{l.name}.weight"].numpy().astype(np.float64)
        w = w.transpose(1, 0, 2, 3) if l.mode == MODE_UP2 else w
        s_w = np.abs(w * s_in[None, :, None, None]).reshape(l.cout, -1).max(1) / 127
        wd = wq * s_w[:, None, None, None] / s_in[None, :, None, None]
        wd = wd.transpose(1, 0, 2, 3) if l.mode == MODE_UP2 else wd
        sd[f"{l.name}.weight"] = torch.tensor(wd, dtype=torch.float32)
        chan[l.out_buf][l.out_ch_off:l.out_ch_off + l.cout] = s_act[l.name]
    m = UNet(width=8).eval()
    m.load_state_dict(sd)
    return m


def test_int_arithmetic_matches_float_with_same_weights():
    """Integer datapath (int16 activations, requant, folded concat scales) adds < 0.1% error
    over a float model using the same int8 weights. Weight rounding itself is measured by gate 1."""
    from fpga.export import build_params, calibrate
    torch.manual_seed(0)
    model = UNet(width=8).eval()
    rng = np.random.default_rng(0)
    p = build_params(model, calibrate(model, rng.standard_normal((64, 2, 78, 78)).astype(np.float32)))
    x = rng.standard_normal((8, 2, 78, 78)).astype(np.float32)
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).numpy()
        ref_wq = _model_with_dequantized_weights(model, p)(torch.from_numpy(x)).numpy()
    out = dequantize_output(p, run_unet_int(p, quantize_input(p, x)))
    rel = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)
    assert rel(out, ref_wq) < 1e-3, rel(out, ref_wq)
    assert rel(out, ref) < 2e-2, rel(out, ref)              # sanity: random weights, int8 rounding ~1%


@pytest.mark.skipif(not CKPT0.exists(), reason="width-8 checkpoint not trained")
def test_export_cli_smoke(tmp_path):
    from fpga.export import export_checkpoint
    export_checkpoint(str(CKPT0), 0, tmp_path, calib_batches=2)
    p = load_params(tmp_path)
    assert len(p.layers) == 14
    assert (tmp_path / "float_params.npz").exists()


def test_golden_saturating_trace_clamps():
    from fpga.export import build_params, calibrate
    from fpga.make_golden import saturating_input
    torch.manual_seed(0)
    model = UNet(width=8).eval()
    rng = np.random.default_rng(0)
    p = build_params(model, calibrate(model, rng.standard_normal((64, 2, 78, 78)).astype(np.float32)))
    x_q = saturating_input(p, rng.standard_normal((1, 2, 78, 78)).astype(np.float32))
    _, snaps = run_unet_int(p, x_q, keep=True)
    _, again = run_unet_int(p, x_q, keep=True)
    assert np.abs(x_q).max() == 32767
    assert any(np.abs(s).max() == 32767 for s in snaps)
    assert min(int(s.min()) for s in snaps) >= -32767
    assert all(np.array_equal(a, b) for a, b in zip(snaps, again))

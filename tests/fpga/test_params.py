import json

import numpy as np
import pytest
import torch.nn as nn

from fpga.sw.params import (BUFFERS, LAYER_PLAN, MODE_UP2, Layer, Params, load_params,
                            save_params)
from model import UNet


def test_layer_plan_matches_unet():
    model = UNet(width=8)
    assert len(LAYER_PLAN) == 14
    for (name, mode, act, cin, cout, h_out, w_out, in_buf, in_ch_off, out_buf, out_ch_off) in LAYER_PLAN:
        m = getattr(model, name)
        if isinstance(m, nn.ConvTranspose2d):
            assert mode == MODE_UP2
            assert m.weight.shape == (cin, cout, 2, 2), name
        else:
            assert m.weight.shape == (cout, cin, 3, 3), name
        assert out_ch_off + cout <= BUFFERS[out_buf][0], name
        assert (h_out, w_out) == BUFFERS[out_buf][1:], name
        assert in_ch_off + cin <= BUFFERS[in_buf][0], name
        if name.startswith("dec"):
            assert cin == BUFFERS[in_buf][0], name
        assert act == (name != "out"), name


def _synthetic_params():
    layers = []
    w_off = b_off = 0
    for row in LAYER_PLAN:
        name, mode, act, cin, cout = row[:5]
        layers.append(Layer(*row, w_off=w_off, b_off=b_off, rq_off=b_off))
        w_off += cout * cin * (4 if mode == MODE_UP2 else 9)
        b_off += cout
    rng = np.random.default_rng(0)
    return Params(layers=layers, buffers=dict(BUFFERS),
                  weights=rng.integers(-127, 128, w_off).astype(np.int8),
                  bias=rng.integers(-1000, 1000, b_off).astype(np.int32),
                  requant=rng.integers(1, 2 ** 15, (b_off, 3)).astype(np.int32),
                  s_input=0.01, s_output=0.002, mult_bits=16, meta={"snr": 0, "ckpt": "x.pt"})


def test_roundtrip(tmp_path):
    p = _synthetic_params()
    save_params(p, tmp_path)
    q = load_params(tmp_path)
    assert q.layers == p.layers
    assert q.buffers == p.buffers
    for a in ("weights", "bias", "requant"):
        np.testing.assert_array_equal(getattr(q, a), getattr(p, a))
        assert getattr(q, a).dtype == getattr(p, a).dtype
    assert (q.s_input, q.s_output, q.mult_bits) == (p.s_input, p.s_output, p.mult_bits)
    assert q.meta["snr"] == 0


def test_rejects_wrong_version(tmp_path):
    save_params(_synthetic_params(), tmp_path)
    meta = json.loads((tmp_path / "meta.json").read_text())
    meta["format_version"] = 999
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="format_version"):
        load_params(tmp_path)


def test_rejects_truncated_file(tmp_path):
    save_params(_synthetic_params(), tmp_path)
    data = (tmp_path / "weights.bin").read_bytes()
    (tmp_path / "weights.bin").write_bytes(data[:-10])
    with pytest.raises(ValueError, match="weights.bin"):
        load_params(tmp_path)

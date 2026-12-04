import numpy as np
import torch

from fpga.sw.np_unet import (float_params_from_state_dict, load_float_params, run_unet_float,
                             save_float_params)
from model import UNet


def _model():
    torch.manual_seed(0)
    return UNet(width=8).eval()


def test_matches_torch():
    model = _model()
    x = np.random.default_rng(0).standard_normal((3, 2, 78, 78)).astype(np.float32)
    fp = float_params_from_state_dict(model.state_dict())
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).numpy()
    out = run_unet_float(fp, x)
    assert out.shape == (3, 2, 78, 78)
    assert np.abs(out - ref).max() < 1e-4


def test_save_load_roundtrip(tmp_path):
    fp = float_params_from_state_dict(_model().state_dict())
    save_float_params(fp, tmp_path / "f.npz")
    fq = load_float_params(tmp_path / "f.npz")
    assert set(fq) == set(fp)
    for k in fp:
        np.testing.assert_array_equal(fq[k], fp[k])

import numpy as np
import pytest
import torch

from fpga.sw.int_ref import quantize_input, run_unet_int
from fpga.sw.np_unet import float_params_from_state_dict, save_float_params
from fpga.sw.params import load_params, save_params
from model import UNet


@pytest.fixture(scope="module")
def params_dir(tmp_path_factory):
    from fpga.export import build_params, calibrate
    torch.manual_seed(0)
    model = UNet(width=8).eval()
    x_cal = np.random.default_rng(0).standard_normal((64, 2, 78, 78)).astype(np.float32)
    d = tmp_path_factory.mktemp("params")
    save_params(build_params(model, calibrate(model, x_cal)), d)
    save_float_params(float_params_from_state_dict(model.state_dict()), d / "float_params.npz")
    return d


def _x_q(params_dir, seed, gain=0.5):
    x = np.random.default_rng(seed).standard_normal((1, 2, 78, 78)).astype(np.float32) * gain
    return quantize_input(load_params(params_dir), x)[0]


def test_soft_matches_int_ref(params_dir):
    from fpga.board.driver import Denoiser, SoftEngine
    d = Denoiser(params_dir, SoftEngine())
    x_q = _x_q(params_dir, 1)
    np.testing.assert_array_equal(d.run_unet_q(x_q), run_unet_int(load_params(params_dir), x_q[None])[0])


def test_back_to_back_independent(params_dir):
    from fpga.board.driver import Denoiser, SoftEngine
    a, b = _x_q(params_dir, 2), _x_q(params_dir, 3)
    d = Denoiser(params_dir, SoftEngine())
    d.run_unet_q(a)
    np.testing.assert_array_equal(d.run_unet_q(b), Denoiser(params_dir, SoftEngine()).run_unet_q(b))


@pytest.mark.parametrize("trace", [np.zeros(5999), np.r_[np.ones(5999), np.nan], np.zeros(6000),
                                   np.ones((2, 3000))])
def test_rejects_bad_traces(params_dir, trace):
    from fpga.board.driver import Denoiser, SoftEngine
    with pytest.raises(ValueError):
        Denoiser(params_dir, SoftEngine()).denoise(trace)


def test_saturation_reported(params_dir):
    from fpga.board.driver import Denoiser, SoftEngine
    d = Denoiser(params_dir, SoftEngine())
    d.run_unet_q(_x_q(params_dir, 4, gain=0.5))
    assert d.engine.saturation_count() == 0
    d.run_unet_q(_x_q(params_dir, 4, gain=8.0))
    assert d.engine.saturation_count() > 0


def test_denoise_returns_trace_and_timings(params_dir):
    from fpga.board.driver import Denoiser, SoftEngine
    d = Denoiser(params_dir, SoftEngine())
    trace = np.random.default_rng(5).standard_normal(6000).astype(np.float32)
    r, rf = d.denoise(trace), d.denoise_float(trace)
    for res in (r, rf):
        assert res.denoised.shape == (6000,) and res.denoised.dtype == np.float32
        assert np.isfinite(res.denoised).all()
        assert 0 < res.unet_s <= res.total_s
    rel = np.linalg.norm(r.denoised - rf.denoised) / np.linalg.norm(rf.denoised)
    assert rel < 2e-2, rel


def test_denoise_matches_evaluation_pipeline(params_dir):
    """The driver must feed the trace in training units (no re-standardizing of the noisy trace),
    exactly like fpga/eval_int_ref.py: STFT -> quantize -> integer U-Net -> dequantize -> ISTFT."""
    from common import from_stft, stack_real_imag, to_stft, unstack_real_imag
    from fpga.board.driver import Denoiser, SoftEngine
    from fpga.sw.int_ref import dequantize_output
    p = load_params(params_dir)
    rng = np.random.default_rng(9)
    noisy = (rng.standard_normal(6000) * 1.7 + 0.3).astype(np.float32)   # not unit variance, not zero mean
    x = stack_real_imag(to_stft(noisy[None]))
    want = from_stft(unstack_real_imag(dequantize_output(p, run_unet_int(p, quantize_input(p, x)))))[0]
    got = Denoiser(params_dir, SoftEngine()).denoise(noisy).denoised
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-5)

import numpy as np
import pytest

from tests.fpga import fake_pynq
from tests.fpga.test_driver import _x_q, params_dir  # noqa: F401  (fixture)


def _denoisers(params_dir, **fake):
    from fpga.board.driver import Denoiser, HwEngine, SoftEngine
    hw = Denoiser(params_dir, HwEngine("unet.bit", pynq=fake_pynq.make(**fake)))
    return hw, Denoiser(params_dir, SoftEngine())


def test_hw_engine_matches_soft_engine(params_dir):
    hw, soft = _denoisers(params_dir)
    x_q = _x_q(params_dir, 11)
    np.testing.assert_array_equal(hw.run_unet_q(x_q), soft.run_unet_q(x_q))
    assert hw.engine.ip.calls == 14


def test_hw_engine_addr64_register_names(params_dir):
    hw, soft = _denoisers(params_dir, regs=fake_pynq.REG_ADDR64)
    x_q = _x_q(params_dir, 12)
    np.testing.assert_array_equal(hw.run_unet_q(x_q), soft.run_unet_q(x_q))


def test_hw_back_to_back_independent(params_dir):
    hw, soft = _denoisers(params_dir)
    a, b = _x_q(params_dir, 13), _x_q(params_dir, 14)
    hw.run_unet_q(a)
    np.testing.assert_array_equal(hw.run_unet_q(b), soft.run_unet_q(b))


def test_hw_saturation_matches_soft(params_dir):
    hw, soft = _denoisers(params_dir)
    x_q = _x_q(params_dir, 15, gain=8.0)
    hw.run_unet_q(x_q)
    soft.run_unet_q(x_q)
    assert hw.engine.saturation_count() == soft.engine.saturation_count() > 0


def test_hw_timeout_raises_no_fallback(params_dir):
    from fpga.board.driver import Denoiser, HwEngine
    d = Denoiser(params_dir, HwEngine("unet.bit", pynq=fake_pynq.make(never_done=True), timeout_s=0.05))
    with pytest.raises(TimeoutError, match="enc1"):
        d.run_unet_q(_x_q(params_dir, 16))


def test_hw_missing_register_is_reported(params_dir):
    from fpga.board.driver import HwEngine
    regs = {k: v for k, v in fake_pynq.REG_2020.items() if k != "rq"}
    with pytest.raises(KeyError, match="rq"):
        HwEngine("unet.bit", pynq=fake_pynq.make(regs=regs))

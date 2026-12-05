import numpy as np
import pytest

from tests.fpga import fake_pynq
from tests.fpga.test_driver import params_dir  # noqa: F401  (fixture)


@pytest.fixture
def demo_npz(tmp_path):
    rng = np.random.default_rng(7)
    clean = rng.standard_normal((3, 6000)).astype(np.float32)
    noisy = (clean + rng.standard_normal((3, 6000))).astype(np.float32)
    path = tmp_path / "demo.npz"
    np.savez(path, noisy=noisy, clean=clean, trace_index=np.arange(3), snr=0)
    return path


def test_check_board_passes_when_fpga_matches(params_dir, demo_npz):
    from fpga.board.check_board import check
    from fpga.board.driver import HwEngine
    r = check(params_dir, demo_npz, HwEngine("unet.bit", pynq=fake_pynq.make()))
    assert r["traces"] == 3 and r["mismatches"] == 0
    assert np.isfinite(r["snr_fpga"]) and np.isfinite(r["snr_float"])
    assert r["unet_s_fpga"] > 0 and r["unet_s_float"] > 0


def test_check_board_reports_mismatch(params_dir, demo_npz, monkeypatch):
    from fpga.board import check_board
    from fpga.board.driver import HwEngine
    real = fake_pynq.compute_layer
    monkeypatch.setattr(fake_pynq, "compute_layer", lambda *a: (real(*a) + 1).astype(np.int16))
    r = check_board.check(params_dir, demo_npz, HwEngine("unet.bit", pynq=fake_pynq.make()))
    assert r["mismatches"] > 0
    assert "FAIL" in check_board.report(r)


def test_main_exit_code(params_dir, demo_npz, monkeypatch, capsys):
    from fpga.board import check_board
    from fpga.board.driver import HwEngine
    monkeypatch.setattr(check_board, "make_hw_engine",
                        lambda bit: HwEngine(bit, pynq=fake_pynq.make()))
    code = check_board.main(["--params", str(params_dir), "--demo", str(demo_npz), "--bit", "unet.bit"])
    assert code == 0
    assert "BOARD PASS 3 traces, 0 mismatching values" in capsys.readouterr().out


def test_profile_layers(params_dir, demo_npz):
    from fpga.board.check_board import profile_layers, profile_report
    from fpga.board.driver import HwEngine
    rows = profile_layers(params_dir, demo_npz, HwEngine("unet.bit", pynq=fake_pynq.make()), repeats=1)
    assert [r[0] for r in rows][:2] == ["enc1", "enc2"] and len(rows) == 14
    assert sum(r[1] for r in rows) == 33_126_400          # MACs of the width-8 U-Net
    assert all(r[2] > 0 for r in rows)
    assert "total" in profile_report(rows)

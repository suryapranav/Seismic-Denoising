"""Runs every code cell of fpga/board/demo.ipynb against the simulated PYNQ board."""
import json
import os
from pathlib import Path

import pytest

matplotlib = pytest.importorskip("matplotlib")

from tests.fpga import fake_pynq

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "fpga/board/demo.ipynb"
BUILD = ROOT / "fpga/build"


@pytest.mark.skipif(not all((BUILD / f"params_snr{s}").exists() and (BUILD / f"board/demo_snr{s}.npz").exists()
                            for s in ("+0", "-5", "+5")),
                    reason="needs the exported params and demo data in fpga/build")
def test_demo_notebook_runs(monkeypatch, capsys):
    matplotlib.use("Agg")
    from fpga.board import driver
    real = driver.HwEngine
    monkeypatch.setattr(driver, "HwEngine", lambda bit: real(bit, pynq=fake_pynq.make()))
    monkeypatch.chdir(NOTEBOOK.parent)          # Jupyter starts the kernel in the notebook's folder
    cells = [c for c in json.loads(NOTEBOOK.read_text())["cells"] if c["cell_type"] == "code"]
    ns = {"__name__": "__main__"}
    for c in cells:
        exec(compile("".join(c["source"]), str(NOTEBOOK), "exec"), ns)
    ns["show"](snr=5, trace=3)                  # what the widget's Run Interact button calls
    ns["bit_exact"](snr=-5, traces=range(2))
    out = capsys.readouterr().out
    assert "FPGA overlay loaded" in out
    assert out.count("BIT-EXACT") == 2 and "MISMATCH" not in out
    assert "BOARD PASS 20 traces, 0 mismatching values" in out
    assert "FPGA (int8/int16)" in out and "ARM float32" in out

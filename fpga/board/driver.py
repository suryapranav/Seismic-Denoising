"""Board-side driver: trace -> STFT -> U-Net (engine) -> ISTFT.

Runs on the PYNQ board (numpy + scipy) and on the Mac. An engine runs one layer per call:
  SoftEngine  integer reference in numpy (Mac tests, and the board's bit-exact check)
  HwEngine    the FPGA overlay (added with the overlay; never falls back to software)
"""
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import istft, stft

from ..sw import int_ref
from ..sw.np_unet import load_float_params, run_unet_float
from ..sw.params import Layer, Params, load_params

TRACE_LEN = 6000
NPERSEG = 155
WINDOW = "hann"


@dataclass
class DenoiseResult:
    denoised: np.ndarray      # (6000,) float32, standardized units
    unet_s: float             # U-Net time only
    total_s: float            # standardize + STFT + U-Net + ISTFT
    saturated: int            # values clamped at +/-32767 in the last run (0 for the float path)


class SoftEngine:
    """Engine contract implemented with the integer reference (batch of one)."""

    def alloc(self, p: Params) -> None:
        self.p = p
        self.bufs = int_ref.alloc_buffers(p, 1)

    def set_input(self, x_q: np.ndarray) -> None:
        self.bufs["x"][0] = x_q

    def run(self, p: Params, layer: Layer) -> None:
        int_ref.run_layer(p, layer, self.bufs)

    def get_output(self) -> np.ndarray:
        return self.bufs["y"][0].copy()

    def saturation_count(self) -> int:
        return sum(int((np.abs(self.bufs[l.out_buf][0, l.out_ch_off:l.out_ch_off + l.cout])
                        == int_ref.QMAX).sum()) for l in self.p.layers)


def check_trace(trace) -> np.ndarray:
    x = np.asarray(trace, dtype=np.float64)
    if x.shape != (TRACE_LEN,):
        raise ValueError(f"expected a 1-D trace of {TRACE_LEN} samples (60 s at 100 Hz), got shape {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("trace contains NaN or infinite values")
    if x.std() < 1e-12:
        raise ValueError("trace is constant: cannot be standardized")
    return x


def standardize(x: np.ndarray) -> np.ndarray:
    return ((x - x.mean()) / x.std()).astype(np.float32)


def to_input(x: np.ndarray) -> np.ndarray:
    """(6000,) -> (1, 2, 78, 78) float32 real/imag STFT."""
    _, _, z = stft(x, window=WINDOW, nperseg=NPERSEG)
    return np.stack([z.real, z.imag])[None].astype(np.float32)


def to_trace(y: np.ndarray) -> np.ndarray:
    """(1, 2, 78, 78) -> (6000,) float32."""
    _, x = istft(y[0, 0] + 1j * y[0, 1], window=WINDOW, nperseg=NPERSEG)
    return x[:TRACE_LEN].astype(np.float32)


class Denoiser:
    def __init__(self, params_dir, engine):
        self.params_dir = Path(params_dir)
        self.p = load_params(self.params_dir)
        self.fp = load_float_params(self.params_dir / "float_params.npz")
        self.engine = engine
        self.engine.alloc(self.p)

    def run_unet_q(self, x_q: np.ndarray) -> np.ndarray:
        """(2, 80, 80) int16 -> (2, 80, 80) int16 through the engine, one call per layer."""
        self.engine.set_input(x_q)
        for layer in self.p.layers:
            self.engine.run(self.p, layer)
        return self.engine.get_output()

    def denoise(self, trace) -> DenoiseResult:
        t0 = time.perf_counter()
        x = to_input(standardize(check_trace(trace)))
        x_q = int_ref.quantize_input(self.p, x)[0]
        t1 = time.perf_counter()
        y_q = self.run_unet_q(x_q)
        t2 = time.perf_counter()
        out = to_trace(int_ref.dequantize_output(self.p, y_q[None]))
        return DenoiseResult(out, t2 - t1, time.perf_counter() - t0, self.engine.saturation_count())

    def denoise_float(self, trace) -> DenoiseResult:
        """ARM-only baseline: float32 numpy U-Net."""
        t0 = time.perf_counter()
        x = to_input(standardize(check_trace(trace)))
        t1 = time.perf_counter()
        y = run_unet_float(self.fp, x)
        t2 = time.perf_counter()
        return DenoiseResult(to_trace(y), t2 - t1, time.perf_counter() - t0, 0)

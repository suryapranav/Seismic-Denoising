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
    denoised: np.ndarray      # (6000,) float32, same units as the input trace
    unet_s: float             # U-Net time only
    total_s: float            # STFT + U-Net + ISTFT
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


class HwEngine:
    """Engine contract on the FPGA overlay. Never falls back to software: a hang raises TimeoutError.

    Feature maps, weights, biases and requant tables live in pynq-allocated DDR buffers. The HP port
    is not cache-coherent, so the CPU flushes what it wrote before the engine reads it and invalidates
    what the engine wrote before reading it back.
    """

    POINTERS = ("in_r", "out_r", "w", "bias", "rq")
    SCALARS = ("mode", "act", "cin", "cout", "h_out", "w_out")

    def __init__(self, bitfile, pynq=None, ip_name="unet_engine_0", timeout_s=5.0):
        if pynq is None:
            import pynq
        self.pynq = pynq
        self.overlay = pynq.Overlay(str(bitfile))
        self.ip = getattr(self.overlay, ip_name)
        self.timeout_s = timeout_s
        regs = self.overlay.ip_dict[ip_name]["registers"]
        self.ctrl = regs["CTRL"]["address_offset"] if "CTRL" in regs else 0x00
        self.reg = {}                       # name -> (low offset, high offset or None)
        for name in self.POINTERS + self.SCALARS:
            if name in regs:
                self.reg[name] = (regs[name]["address_offset"], None)
            elif name + "_1" in regs:
                hi = regs.get(name + "_2")
                self.reg[name] = (regs[name + "_1"]["address_offset"], hi["address_offset"] if hi else None)
            else:
                raise KeyError(f"register '{name}' not found in {ip_name}; registers: {sorted(regs)}")

    def _write(self, name, value):
        lo, hi = self.reg[name]
        self.ip.write(lo, int(value) & 0xFFFFFFFF)
        if hi is not None:
            self.ip.write(hi, (int(value) >> 32) & 0xFFFFFFFF)

    def alloc(self, p: Params) -> None:
        self.p = p
        alloc = self.pynq.allocate
        self.bufs = {}
        for name, (c, h, w) in p.buffers.items():
            self.bufs[name] = alloc(shape=(c * h * w,), dtype=np.int16)
            self.bufs[name][:] = 0
        self.weights = alloc(shape=p.weights.shape, dtype=np.int8)
        self.bias = alloc(shape=p.bias.shape, dtype=np.int32)
        self.requant = alloc(shape=(p.requant.size,), dtype=np.int32)
        self.weights[:] = p.weights
        self.bias[:] = p.bias
        self.requant[:] = p.requant.ravel()
        for b in list(self.bufs.values()) + [self.weights, self.bias, self.requant]:
            b.flush()

    def set_input(self, x_q: np.ndarray) -> None:
        self.bufs["x"][:] = np.asarray(x_q, np.int16).ravel()
        self.bufs["x"].flush()

    def run(self, p: Params, layer: Layer) -> None:
        c_in, h_in, w_in = p.buffers[layer.in_buf]
        c_out, h_out, w_out = p.buffers[layer.out_buf]
        self._write("in_r", self.bufs[layer.in_buf].physical_address + 2 * layer.in_ch_off * h_in * w_in)
        self._write("out_r", self.bufs[layer.out_buf].physical_address + 2 * layer.out_ch_off * h_out * w_out)
        self._write("w", self.weights.physical_address + layer.w_off)
        self._write("bias", self.bias.physical_address + 4 * layer.b_off)
        self._write("rq", self.requant.physical_address + 12 * layer.rq_off)
        for name in self.SCALARS:
            self._write(name, int(getattr(layer, name)))
        self.ip.write(self.ctrl, 1)                                  # ap_start
        deadline = time.perf_counter() + self.timeout_s
        while not (self.ip.read(self.ctrl) & 0x2):                   # ap_done
            if time.perf_counter() > deadline:
                raise TimeoutError(f"FPGA engine did not finish layer {layer.name} within {self.timeout_s} s")

    def get_output(self) -> np.ndarray:
        y = self.bufs["y"]
        y.invalidate()
        return np.array(y).reshape(self.p.buffers["y"]).astype(np.int16)

    def saturation_count(self) -> int:
        n = 0
        for l in self.p.layers:
            buf = self.bufs[l.out_buf]
            buf.invalidate()
            c, h, w = self.p.buffers[l.out_buf]
            region = np.asarray(buf).reshape(c, h, w)[l.out_ch_off:l.out_ch_off + l.cout]
            n += int((np.abs(region.astype(np.int32)) == int_ref.QMAX).sum())
        return n


def check_trace(trace) -> np.ndarray:
    x = np.asarray(trace, dtype=np.float64)
    if x.shape != (TRACE_LEN,):
        raise ValueError(f"expected a 1-D trace of {TRACE_LEN} samples (60 s at 100 Hz), got shape {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("trace contains NaN or infinite values")
    if x.std() < 1e-12:
        raise ValueError("trace is constant: nothing to denoise")
    return x.astype(np.float32)


def to_input(x: np.ndarray) -> np.ndarray:
    """(6000,) -> (1, 2, 78, 78) float32 real/imag STFT."""
    _, _, z = stft(x, window=WINDOW, nperseg=NPERSEG)
    return np.stack([z.real, z.imag])[None].astype(np.float32)


def to_trace(y: np.ndarray) -> np.ndarray:
    """(1, 2, 78, 78) -> (6000,) float32."""
    _, x = istft(y[0, 0] + 1j * y[0, 1], window=WINDOW, nperseg=NPERSEG)
    return x[:TRACE_LEN].astype(np.float32)


class Denoiser:
    """Denoises one 60 s trace (6000 samples at 100 Hz).

    The trace must be in the units the model was trained in: noisy = clean + noise, where the clean
    signal was standardized to zero mean and unit variance. The noisy trace is NOT re-standardized
    (that would rescale the input away from what the model saw in training).
    """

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
        x = to_input(check_trace(trace))
        x_q = int_ref.quantize_input(self.p, x)[0]
        t1 = time.perf_counter()
        y_q = self.run_unet_q(x_q)
        t2 = time.perf_counter()
        out = to_trace(int_ref.dequantize_output(self.p, y_q[None]))
        return DenoiseResult(out, t2 - t1, time.perf_counter() - t0, self.engine.saturation_count())

    def denoise_float(self, trace) -> DenoiseResult:
        """ARM-only baseline: float32 numpy U-Net."""
        t0 = time.perf_counter()
        x = to_input(check_trace(trace))
        t1 = time.perf_counter()
        y = run_unet_float(self.fp, x)
        t2 = time.perf_counter()
        return DenoiseResult(to_trace(y), t2 - t1, time.perf_counter() - t0, 0)

"""A stand-in for the `pynq` package that behaves like the PYNQ-Z2 with the unet_engine overlay.

- allocate() returns CPU-side buffers backed by a fake DDR. Like the Zynq's non-coherent HP port,
  CPU writes reach DDR only on flush(), and engine writes become visible to the CPU only after
  invalidate(). A driver that forgets either gets stale data, as it would on the board.
- Overlay(...).unet_engine_0 decodes the engine's registers exactly as engine.h defines them
  (pointers already offset, shapes per mode) and computes the layer on the fake DDR.
"""
from types import SimpleNamespace

import numpy as np

from fpga.sw.int_ref import compute_layer
from fpga.sw.params import MODE_CONV3_POOL, MODE_UP2

DDR_BASE = 0x1000_0000
DDR = np.zeros(32 << 20, dtype=np.uint8)
_next = [0]


class FakeBuffer(np.ndarray):
    def flush(self):
        n = self.nbytes
        DDR[self.physical_address - DDR_BASE:self.physical_address - DDR_BASE + n] = \
            np.frombuffer(self.tobytes(), np.uint8)

    def invalidate(self):
        n = self.nbytes
        raw = DDR[self.physical_address - DDR_BASE:self.physical_address - DDR_BASE + n]
        self[...] = np.frombuffer(raw.tobytes(), self.dtype).reshape(self.shape)

    def freebuffer(self):
        pass


def allocate(shape, dtype):
    arr = np.zeros(shape, dtype=dtype).view(FakeBuffer)
    off = (_next[0] + 63) // 64 * 64
    _next[0] = off + arr.nbytes
    assert _next[0] <= DDR.size, "fake DDR full"
    arr.physical_address = DDR_BASE + off
    return arr


def _ddr(addr, dtype, count):
    start = addr - DDR_BASE
    assert 0 <= start and start % np.dtype(dtype).itemsize == 0, hex(addr)
    return DDR[start:start + count * np.dtype(dtype).itemsize].view(dtype)


REG_2020 = {"CTRL": 0x00, "in_r": 0x10, "out_r": 0x18, "w": 0x20, "bias": 0x28, "rq": 0x30, "mode": 0x38,
            "act": 0x40, "cin": 0x48, "cout": 0x50, "h_out": 0x58, "w_out": 0x60}
REG_ADDR64 = {"CTRL": 0x00, "in_r_1": 0x10, "in_r_2": 0x14, "out_r_1": 0x1c, "out_r_2": 0x20, "w_1": 0x28,
              "w_2": 0x2c, "bias_1": 0x34, "bias_2": 0x38, "rq_1": 0x40, "rq_2": 0x44, "mode": 0x4c,
              "act": 0x54, "cin": 0x5c, "cout": 0x64, "h_out": 0x6c, "w_out": 0x74}


class FakeEngineIP:
    def __init__(self, regs, never_done=False):
        self.offsets = regs
        self.by_offset = {v: k for k, v in regs.items()}
        self.values = {}
        self.never_done = never_done
        self.done = False
        self.calls = 0

    def _val(self, name):
        if name in self.offsets:
            return self.values.get(name, 0)
        return self.values.get(name + "_1", 0) | (self.values.get(name + "_2", 0) << 32)

    def write(self, offset, value):
        name = self.by_offset[offset]
        if name == "CTRL":
            if value & 1:
                self._start()
            return
        self.values[name] = int(value) & 0xFFFFFFFF

    def read(self, offset):
        if self.by_offset[offset] != "CTRL":
            return self.values.get(self.by_offset[offset], 0)
        status = 0x4 | (0x2 if self.done else 0)        # idle, done (done clears on read)
        self.done = False
        return status

    def _start(self):
        self.calls += 1
        if self.never_done:
            return
        mode, act = self._val("mode"), self._val("act")
        cin, cout, h, w = self._val("cin"), self._val("cout"), self._val("h_out"), self._val("w_out")
        hi, wi = (2 * h, 2 * w) if mode == MODE_CONV3_POOL else (h // 2, w // 2) if mode == MODE_UP2 else (h, w)
        k = 2 if mode == MODE_UP2 else 3
        x = _ddr(self._val("in_r"), np.int16, cin * hi * wi).reshape(1, cin, hi, wi)
        wt = _ddr(self._val("w"), np.int8, cout * cin * k * k).reshape(cout, cin, k, k)
        b = _ddr(self._val("bias"), np.int32, cout)
        rq = _ddr(self._val("rq"), np.int32, 3 * cout).reshape(cout, 3)
        out = compute_layer(x, wt, b, rq, mode, bool(act))
        _ddr(self._val("out_r"), np.int16, out.size)[:] = out.ravel()
        self.done = True


class Overlay:
    regs = REG_2020
    never_done = False

    def __init__(self, bitfile, download=True):
        self.bitfile = bitfile
        self.unet_engine_0 = FakeEngineIP(self.regs, self.never_done)
        self.ip_dict = {"unet_engine_0": {"registers": {
            n: {"address_offset": o, "size": 32, "access": "read-write"} for n, o in self.regs.items()}}}


def make(regs=REG_2020, never_done=False):
    """A fake `pynq` module; regs picks the register naming (Vitis HLS 2020.1 or 64-bit addresses)."""
    ov = type("Overlay", (Overlay,), {"regs": regs, "never_done": never_done})
    return SimpleNamespace(allocate=allocate, Overlay=ov)

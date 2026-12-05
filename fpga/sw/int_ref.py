"""Bit-exact integer model of the FPGA engine: the golden reference.

Every value here is what the hardware must produce. numpy only (runs on the PYNQ board).
Arithmetic is int64 (the hardware accumulator is 48 bits; |acc| < 2**46 is asserted).
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .params import MODE_CONV3_POOL, MODE_UP2, Layer, Params

QMAX = 32767
ACC_LIMIT = 2 ** 46


def round_away(x):
    """Round half away from zero (np.round is banker's rounding)."""
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def requant(acc, m_pos, m_neg, s, act: bool) -> np.ndarray:
    """acc (N,C,H,W) int64; m_pos, m_neg, s per channel (C,). Returns int16."""
    acc = np.asarray(acc, dtype=np.int64)
    assert np.abs(acc).max(initial=0) < ACC_LIMIT, "accumulator exceeds 46 bits"
    shape = (1, -1, 1, 1)
    mp = np.asarray(m_pos, np.int64).reshape(shape)
    s = np.asarray(s, np.int64).reshape(shape)
    m = np.where(acc >= 0, mp, np.asarray(m_neg, np.int64).reshape(shape)) if act else mp
    y = (acc * m + (np.int64(1) << (s - 1))) >> s
    return np.clip(y, -QMAX, QMAX).astype(np.int16)


def alloc_buffers(p: Params, n: int) -> dict:
    return {name: np.zeros((n, *shape), dtype=np.int16) for name, shape in p.buffers.items()}


def _pool2(x):
    n, c, h, w = x.shape
    return x.reshape(n, c, h // 2, 2, w // 2, 2).max(axis=(3, 5))


def _layer_weights(p: Params, layer: Layer):
    k = 2 if layer.mode == MODE_UP2 else 3
    n = layer.cout * layer.cin * k * k
    return p.weights[layer.w_off:layer.w_off + n].reshape(layer.cout, layer.cin, k, k).astype(np.int64)


def compute_layer(x, w, bias, rq, mode: int, act: bool) -> np.ndarray:
    """One engine call on plain arrays. x (N,Cin,Hin,Win) int16 as stored (2x size for pool mode),
    w (Cout,Cin,k,k) int8, bias (Cout,) int32, rq (Cout,3) int32. Returns (N,Cout,Hout,Wout) int16."""
    x = np.asarray(x).astype(np.int64)
    w = np.asarray(w).astype(np.int64)
    if mode == MODE_UP2:
        n, _, h, wd = x.shape
        acc = np.einsum("niyx,oiab->noyaxb", x, w).reshape(n, w.shape[0], 2 * h, 2 * wd)
    else:
        if mode == MODE_CONV3_POOL:
            x = _pool2(x)
        xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
        patches = sliding_window_view(xp, (3, 3), axis=(2, 3))     # (N,Cin,H,W,3,3)
        acc = np.einsum("nchwij,ocij->nohw", patches, w, optimize=True)
    acc = acc + np.asarray(bias).astype(np.int64)[None, :, None, None]
    rq = np.asarray(rq)
    return requant(acc, rq[:, 0], rq[:, 1], rq[:, 2], act)


def run_layer(p: Params, layer: Layer, bufs: dict) -> None:
    out = compute_layer(bufs[layer.in_buf][:, layer.in_ch_off:layer.in_ch_off + layer.cin],
                        _layer_weights(p, layer), p.bias[layer.b_off:layer.b_off + layer.cout],
                        p.requant[layer.rq_off:layer.rq_off + layer.cout], layer.mode, layer.act)
    assert out.shape[2:] == (layer.h_out, layer.w_out), (layer.name, out.shape)
    bufs[layer.out_buf][:, layer.out_ch_off:layer.out_ch_off + layer.cout] = out


def quantize_input(p: Params, x: np.ndarray) -> np.ndarray:
    """(N,2,78,78) float -> (N,2,80,80) int16, zero-padded at the bottom/right."""
    q = np.clip(round_away(np.asarray(x, np.float64) / p.s_input), -QMAX, QMAX).astype(np.int16)
    _, h, w = p.buffers["x"]
    return np.pad(q, ((0, 0), (0, 0), (0, h - q.shape[2]), (0, w - q.shape[3])))


def run_unet_int(p: Params, x_q: np.ndarray, keep: bool = False):
    bufs = alloc_buffers(p, len(x_q))
    bufs["x"][:] = x_q
    snaps = []
    for layer in p.layers:
        run_layer(p, layer, bufs)
        if keep:
            snaps.append(bufs[layer.out_buf][:, layer.out_ch_off:layer.out_ch_off + layer.cout].copy())
    y = bufs["y"].copy()
    return (y, snaps) if keep else y


def dequantize_output(p: Params, y_q: np.ndarray, size: int = 78) -> np.ndarray:
    return (y_q[..., :size, :size].astype(np.float32) * np.float32(p.s_output))

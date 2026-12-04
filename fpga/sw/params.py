"""Parameter format shared by the integer reference, the HLS testbench and the board driver.

numpy only (runs on the PYNQ board). See docs/superpowers/specs/2026-12-04-pynq-z2-unet-accelerator-design.md.
"""
import json
from dataclasses import astuple, dataclass, field, fields
from pathlib import Path

import numpy as np

MODE_CONV3 = 0          # 3x3 conv, input read directly
MODE_CONV3_POOL = 1     # 3x3 conv on a 2x2 max-pool of the input (input is 2x the output size)
MODE_UP2 = 2            # 2x2 stride-2 transposed conv (input is half the output size)
FORMAT_VERSION = 1

# Feature-map buffers in DDR, (C, H, W), int16, channel-major. Order defines buffer ids.
BUFFERS = {
    "x": (2, 80, 80),
    "cat4": (16, 80, 80),     # [up4 | enc1]
    "cat3": (32, 40, 40),     # [up3 | enc2]
    "cat2": (64, 20, 20),     # [up2 | enc3]
    "cat1": (64, 10, 10),     # [up1 | enc4]
    "b": (64, 5, 5),
    "d1": (32, 10, 10),
    "d2": (32, 20, 20),
    "d3": (16, 40, 40),
    "d4": (8, 80, 80),
    "y": (2, 80, 80),
}

C, P, U = MODE_CONV3, MODE_CONV3_POOL, MODE_UP2
# (name, mode, act, cin, cout, h_out, w_out, in_buf, in_ch_off, out_buf, out_ch_off)
LAYER_PLAN = [
    ("enc1", C, True, 2, 8, 80, 80, "x", 0, "cat4", 8),
    ("enc2", P, True, 8, 16, 40, 40, "cat4", 8, "cat3", 16),
    ("enc3", P, True, 16, 32, 20, 20, "cat3", 16, "cat2", 32),
    ("enc4", P, True, 32, 32, 10, 10, "cat2", 32, "cat1", 32),
    ("bottleneck", P, True, 32, 64, 5, 5, "cat1", 32, "b", 0),
    ("up1", U, True, 64, 32, 10, 10, "b", 0, "cat1", 0),
    ("dec1", C, True, 64, 32, 10, 10, "cat1", 0, "d1", 0),
    ("up2", U, True, 32, 32, 20, 20, "d1", 0, "cat2", 0),
    ("dec2", C, True, 64, 32, 20, 20, "cat2", 0, "d2", 0),
    ("up3", U, True, 32, 16, 40, 40, "d2", 0, "cat3", 0),
    ("dec3", C, True, 32, 16, 40, 40, "cat3", 0, "d3", 0),
    ("up4", U, True, 16, 8, 80, 80, "d3", 0, "cat4", 0),
    ("dec4", C, True, 16, 8, 80, 80, "cat4", 0, "d4", 0),
    ("out", C, False, 8, 2, 80, 80, "d4", 0, "y", 0),
]
del C, P, U


@dataclass(frozen=True)
class Layer:
    name: str
    mode: int
    act: bool
    cin: int
    cout: int
    h_out: int
    w_out: int
    in_buf: str
    in_ch_off: int
    out_buf: str
    out_ch_off: int
    w_off: int       # element offset into Params.weights
    b_off: int       # element offset into Params.bias
    rq_off: int      # row offset into Params.requant

    @property
    def taps(self):
        return 4 if self.mode == MODE_UP2 else 9


@dataclass
class Params:
    layers: list
    buffers: dict
    weights: np.ndarray      # int8, flat
    bias: np.ndarray         # int32, flat
    requant: np.ndarray      # int32, (n_channels, 3): M_pos, M_neg, S
    s_input: float
    s_output: float
    mult_bits: int
    meta: dict = field(default_factory=dict)


_ARRAYS = {"weights.bin": ("weights", np.int8), "bias.bin": ("bias", np.int32),
           "requant.bin": ("requant", np.int32)}


def _layers_records(layers):
    ids = {name: i for i, name in enumerate(BUFFERS)}
    rows = []
    for l in layers:
        vals = list(astuple(l))[1:]                         # drop name
        names = [f.name for f in fields(Layer)][1:]
        rec = [int(ids[v]) if n in ("in_buf", "out_buf") else int(v) for n, v in zip(names, vals)]
        rows.append(rec)
    return np.asarray(rows, dtype=np.int32)


def save_params(p: Params, out_dir) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    blobs = {
        "weights.bin": np.ascontiguousarray(p.weights, np.int8).tobytes(),
        "bias.bin": np.ascontiguousarray(p.bias, np.int32).tobytes(),
        "requant.bin": np.ascontiguousarray(p.requant, np.int32).tobytes(),
        "layers.bin": _layers_records(p.layers).tobytes(),
        "buffers.bin": np.asarray(list(p.buffers.values()), np.int32).tobytes(),
    }
    for name, data in blobs.items():
        (out / name).write_bytes(data)
    meta = dict(p.meta)
    meta.update(format_version=FORMAT_VERSION, s_input=p.s_input, s_output=p.s_output,
                mult_bits=p.mult_bits, layers=[l.name for l in p.layers],
                buffers={k: list(v) for k, v in p.buffers.items()},
                sizes={name: len(data) for name, data in blobs.items()})
    (out / "meta.json").write_text(json.dumps(meta, indent=1))


def load_params(in_dir) -> Params:
    d = Path(in_dir)
    meta = json.loads((d / "meta.json").read_text())
    if meta.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{d}: format_version {meta.get('format_version')} != {FORMAT_VERSION}")
    for name, size in meta["sizes"].items():
        actual = (d / name).stat().st_size
        if actual != size:
            raise ValueError(f"{d / name}: {actual} bytes, meta.json says {size} (truncated or stale)")
    arrays = {attr: np.fromfile(d / fname, dtype=dt) for fname, (attr, dt) in _ARRAYS.items()}
    arrays["requant"] = arrays["requant"].reshape(-1, 3)
    buffers = {k: tuple(v) for k, v in meta["buffers"].items()}
    names_by_id = list(buffers)
    recs = np.fromfile(d / "layers.bin", dtype=np.int32).reshape(len(meta["layers"]), -1)
    field_names = [f.name for f in fields(Layer)][1:]
    layers = []
    for name, rec in zip(meta["layers"], recs):
        kw = dict(zip(field_names, (int(v) for v in rec)))
        kw["in_buf"], kw["out_buf"] = names_by_id[kw["in_buf"]], names_by_id[kw["out_buf"]]
        kw["act"] = bool(kw["act"])
        layers.append(Layer(name=name, **kw))
    reserved = {"format_version", "s_input", "s_output", "mult_bits", "layers", "buffers", "sizes"}
    return Params(layers=layers, buffers=buffers, s_input=meta["s_input"], s_output=meta["s_output"],
                  mult_bits=meta["mult_bits"], meta={k: v for k, v in meta.items() if k not in reserved},
                  **arrays)

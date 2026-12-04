"""Float32 numpy U-Net (same graph as model.UNet in eval mode): the ARM-only baseline.

numpy only at runtime (runs on the PYNQ board); torch is imported only to convert a state dict.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

ENC = ["enc1", "enc2", "enc3", "enc4"]
DEC = [("up1", "dec1"), ("up2", "dec2"), ("up3", "dec3"), ("up4", "dec4")]


def float_params_from_state_dict(sd) -> dict:
    return {k: v.detach().cpu().numpy().astype(np.float32) for k, v in sd.items()}


def save_float_params(fp: dict, path) -> None:
    np.savez(path, **fp)


def load_float_params(path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def leaky(x):
    return np.where(x >= 0, x, np.float32(0.1) * x)


def conv3(x, w, b):
    """'same' 3x3 conv. x (N,Cin,H,W), w (Cout,Cin,3,3)."""
    n, cin, h, wd = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    patches = sliding_window_view(xp, (3, 3), axis=(2, 3))          # (N,Cin,H,W,3,3)
    out = np.einsum("nchwij,ocij->nohw", patches, w, optimize=True)
    return (out + b[None, :, None, None]).astype(np.float32)


def pool2(x):
    n, c, h, w = x.shape
    return x.reshape(n, c, h // 2, 2, w // 2, 2).max(axis=(3, 5))


def up2(x, w, b):
    """2x2 stride-2 transposed conv. w (Cin,Cout,2,2) in PyTorch layout."""
    n, _, h, wd = x.shape
    out = np.einsum("niyx,ioab->noyaxb", x, w, optimize=True).reshape(n, w.shape[1], 2 * h, 2 * wd)
    return (out + b[None, :, None, None]).astype(np.float32)


def run_unet_float(fp: dict, x: np.ndarray) -> np.ndarray:
    """x (N,2,78,78) float32 -> (N,2,78,78) float32."""
    h, w = x.shape[-2:]
    ph, pw = (-h) % 16, (-w) % 16
    d = np.pad(x.astype(np.float32), ((0, 0), (0, 0), (0, ph), (0, pw)))
    skips = []
    for i, name in enumerate(ENC):
        d = leaky(conv3(pool2(d) if i else d, fp[f"{name}.weight"], fp[f"{name}.bias"]))
        skips.append(d)
    d = leaky(conv3(pool2(d), fp["bottleneck.weight"], fp["bottleneck.bias"]))
    for (up, dec), skip in zip(DEC, reversed(skips)):
        d = leaky(up2(d, fp[f"{up}.weight"], fp[f"{up}.bias"]))
        d = leaky(conv3(np.concatenate([d, skip], axis=1), fp[f"{dec}.weight"], fp[f"{dec}.bias"]))
    return conv3(d, fp["out.weight"], fp["out.bias"])[..., :h, :w]

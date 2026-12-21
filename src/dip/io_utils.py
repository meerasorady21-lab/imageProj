"""Image loading / saving and value-range helpers.

Pillow is used only to decode and encode files; every processing step
is done on NumPy arrays.
"""
from __future__ import annotations

import os

import numpy as np
from PIL import Image

from . import L

MAX_SIDE = 512  # images are resized so the longest side is at most 512 px


def rgb_to_gray(rgb: np.ndarray) -> np.ndarray:
    """Luminance conversion (ITU-R BT.601 weights): Y = 0.299R + 0.587G + 0.114B."""
    rgb = rgb.astype(np.float64)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def load_gray(path: str, max_side: int | None = MAX_SIDE) -> np.ndarray:
    """Load any image file as an 8-bit grayscale NumPy array."""
    img = Image.open(path)
    img = img.convert("RGB") if img.mode not in ("L", "RGB") else img
    if max_side and max(img.size) > max_side:
        scale = max_side / max(img.size)
        new_size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
        img = img.resize(new_size, Image.BICUBIC)
    arr = np.asarray(img)
    if arr.ndim == 3:
        arr = rgb_to_gray(arr)
    return to_uint8(arr)


def to_uint8(img: np.ndarray) -> np.ndarray:
    """Clip to [0, L-1] and round. (The 'saturate' approach from the slides.)"""
    return np.clip(np.round(img), 0, L - 1).astype(np.uint8)


def scale_to_range(img: np.ndarray, k: float = L - 1) -> np.ndarray:
    """Full-range scaling from the 'Image Operations' slides:
    fm = f - min(f);  fs = K * fm / max(fm).
    Used for displaying results that leave [0, 255] (Laplacian, spectra...)."""
    img = img.astype(np.float64)
    fm = img - img.min()
    mx = fm.max()
    if mx == 0:
        return np.zeros_like(fm)
    return k * fm / mx


def save_gray(img: np.ndarray, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    Image.fromarray(to_uint8(img)).save(path)

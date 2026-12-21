"""Intensity (point) transformations  s = T(r).

Slides: 'Image Operations' (negative, log, power-law/gamma, contrast
stretching, thresholding, piecewise-linear functions).
All functions take an image with values in [0, L-1] and return float
values in [0, L-1] (the caller rounds when saving).
"""
from __future__ import annotations

import numpy as np

from . import L


def negative(img: np.ndarray) -> np.ndarray:
    """s = L - 1 - r"""
    return (L - 1) - img.astype(np.float64)


def log_transform(img: np.ndarray) -> np.ndarray:
    """s = c * log(1 + r), with c chosen so that r = L-1 maps to s = L-1."""
    c = (L - 1) / np.log(L)
    return c * np.log1p(img.astype(np.float64))


def gamma_transform(img: np.ndarray, gamma: float, c: float = 1.0) -> np.ndarray:
    """Power law  s = c * r^gamma, computed on r normalised to [0, 1].

    gamma < 1 brightens dark images (expands dark levels),
    gamma > 1 darkens bright / washed-out images.
    """
    r = img.astype(np.float64) / (L - 1)
    return np.clip(c * np.power(r, gamma), 0, 1) * (L - 1)


def auto_gamma(img: np.ndarray, target_mean: float = 0.5) -> float:
    """Choose gamma so that the mean intensity is mapped to target_mean:
    m^gamma = target  ->  gamma = log(target) / log(m)   (m normalised)."""
    m = float(np.clip(img.mean() / (L - 1), 1e-3, 0.999))
    return float(np.clip(np.log(target_mean) / np.log(m), 0.2, 5.0))


def contrast_stretch(img: np.ndarray, r_min: float | None = None,
                     r_max: float | None = None) -> np.ndarray:
    """Linear contrast stretching: maps [r_min, r_max] onto [0, L-1]
    (values outside are clipped). With no limits it is min-max stretching."""
    f = img.astype(np.float64)
    r_min = f.min() if r_min is None else r_min
    r_max = f.max() if r_max is None else r_max
    if r_max <= r_min:
        return f.copy()
    return np.clip((f - r_min) / (r_max - r_min), 0, 1) * (L - 1)


def percentile_stretch(img: np.ndarray, low: float = 1.0, high: float = 99.0) -> np.ndarray:
    """Contrast stretching whose limits are the low/high percentiles.
    Ignoring the extreme 1% makes it robust to a few outlier pixels
    (e.g. salt-and-pepper noise), which would otherwise stop a min-max
    stretch from doing anything."""
    r_min, r_max = np.percentile(img, [low, high])
    return contrast_stretch(img, r_min, r_max)


def piecewise_linear(img: np.ndarray, r1: float, s1: float, r2: float, s2: float) -> np.ndarray:
    """Three-segment contrast-stretching function through (0,0), (r1,s1),
    (r2,s2), (L-1,L-1) - the classic textbook contrast-stretching curve."""
    xp = [0, r1, r2, L - 1]
    fp = [0, s1, s2, L - 1]
    return np.interp(img.astype(np.float64), xp, fp)


def threshold(img: np.ndarray, t: float) -> np.ndarray:
    """Binary image: L-1 where r > t, 0 otherwise."""
    return np.where(img > t, L - 1, 0).astype(np.float64)

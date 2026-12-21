"""Histogram processing - implemented FROM SCRATCH with NumPy.

Slides: 'Histogram Processing'.
    h(r_k) = n_k                       (histogram)
    p(r_k) = n_k / MN                  (normalised histogram)
    s_k = T(r_k) = (L-1)/MN * sum_{j=0..k} n_j   (histogram equalisation)
"""
from __future__ import annotations

import numpy as np

from . import L


def histogram(img: np.ndarray, levels: int = L) -> np.ndarray:
    """h(r_k) = n_k: number of pixels having gray level r_k.

    Implemented by counting, without np.histogram: every pixel value is
    used as an index and its counter is incremented (np.add.at performs
    the 'for each pixel: h[value] += 1' loop in C).
    """
    vals = np.asarray(img).astype(np.int64).ravel()
    if vals.size and (vals.min() < 0 or vals.max() >= levels):
        raise ValueError("pixel values must be integers in [0, levels-1]")
    h = np.zeros(levels, dtype=np.int64)
    np.add.at(h, vals, 1)
    return h


def normalized_histogram(img: np.ndarray, levels: int = L) -> np.ndarray:
    """p(r_k) = n_k / MN  (sums to 1)."""
    h = histogram(img, levels)
    return h / h.sum()


def cumulative_sum(values: np.ndarray) -> np.ndarray:
    """Running sum written as an explicit loop (step 2 of the slide algorithm)."""
    out = np.zeros(len(values), dtype=np.float64)
    acc = 0.0
    for k, v in enumerate(values):
        acc += v
        out[k] = acc
    return out


def equalization_mapping(img: np.ndarray, levels: int = L, variant: str = "course") -> np.ndarray:
    """Return the look-up table s_k = T(r_k) for k = 0..L-1.

    Slide algorithm:
      1. obtain the histogram
      2. for each gray level k compute the cumulative sum  sum_{j<=k} n_j
      3. scale it by (max gray level) / (number of pixels)
      4. discretise (round)
      5. (applied in equalize()) replace each level k by the result of 4

    variant="course": s_k = round((L-1) * cdf_k / MN)   <- formula in the slides
    variant="opencv": s_k = round((L-1) * (cdf_k - cdf_min) / (MN - cdf_min))
        This is the formula OpenCV's equalizeHist uses: it subtracts the
        first non-zero CDF value so that the darkest level present maps to 0.
    """
    img = np.asarray(img)
    h = histogram(img, levels)
    cdf = cumulative_sum(h)                       # step 2
    mn = img.size
    if variant == "course":
        s = (levels - 1) * cdf / mn               # step 3
    elif variant == "opencv":
        cdf_min = cdf[np.nonzero(h)[0][0]]
        if mn == cdf_min:                         # constant image
            return np.arange(levels, dtype=np.float64)
        s = (levels - 1) * (cdf - cdf_min) / (mn - cdf_min)
        s = np.clip(s, 0, None)
    else:
        raise ValueError(variant)
    return np.floor(s + 0.5)                      # step 4 (round half up)


def equalize(img: np.ndarray, levels: int = L, variant: str = "course") -> np.ndarray:
    """Histogram equalisation (step 5: map every pixel through the LUT)."""
    lut = equalization_mapping(img, levels, variant)
    return lut[np.asarray(img).astype(np.int64)]


def match_histogram(img: np.ndarray, target_hist: np.ndarray, levels: int = L) -> np.ndarray:
    """Histogram specification (slides 15-21):
    s_k = T(r_k) from the input, G(z_q) from the specified histogram,
    and each s_k is mapped to the smallest z_q with G(z_q) >= s_k (G^-1)."""
    t = equalization_mapping(img, levels)                       # T(r)
    p_z = np.asarray(target_hist, dtype=np.float64)
    p_z = p_z / p_z.sum()
    g = np.floor((levels - 1) * cumulative_sum(p_z) + 0.5)      # G(z)
    inv = np.searchsorted(g, t, side="left").clip(0, levels - 1)  # G^-1(s)
    return inv[np.asarray(img).astype(np.int64)].astype(np.float64)


def histogram_stats(img: np.ndarray) -> dict:
    """Mean and variance (slide 26) plus intensity-range information."""
    f = np.asarray(img).astype(np.float64)
    m = f.mean()
    var = ((f - m) ** 2).mean()
    p1, p99 = np.percentile(f, [1, 99])
    p = normalized_histogram(np.asarray(img).astype(np.uint8))
    nz = p[p > 0]
    return {
        "min": float(f.min()), "max": float(f.max()),
        "mean": float(m), "variance": float(var), "std": float(np.sqrt(var)),
        "p1": float(p1), "p99": float(p99),
        "dynamic_range_1_99": float(p99 - p1),
        "entropy_bits": float(-(nz * np.log2(nz)).sum()),
        "dark_fraction(<64)": float((f < 64).mean()),
        "bright_fraction(>191)": float((f > 191).mean()),
    }

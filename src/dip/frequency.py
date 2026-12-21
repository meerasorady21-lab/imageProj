"""Frequency-domain filtering with the FFT.

Slides: 'Image Enhancement in Frequency Domain'.

Procedure (slides 17-18):
  1. multiply the input by (-1)^(x+y) to centre the transform
  2. compute F(u,v) (FFT)
  3. multiply by a filter H(u,v)
  4. inverse FFT
  5. take the real part
  6. multiply by (-1)^(x+y) again

D(u,v) = [(u - M/2)^2 + (v - N/2)^2]^(1/2)

    Ideal LPF        H = 1 if D <= D0 else 0
    Butterworth LPF  H = 1 / (1 + (D/D0)^(2n))
    Gaussian LPF     H = exp(-D^2 / (2 D0^2))
    High-pass        H_hp = 1 - H_lp
"""
from __future__ import annotations

import numpy as np

from .spatial import pad as spatial_pad

FILTER_TYPES = ("ideal", "butterworth", "gaussian")


def centering_matrix(shape) -> np.ndarray:
    """(-1)^(x+y)"""
    x = np.arange(shape[0])[:, None]
    y = np.arange(shape[1])[None, :]
    return np.where((x + y) % 2 == 0, 1.0, -1.0)


def centered_dft(img: np.ndarray) -> np.ndarray:
    """F(u,v) of f(x,y)(-1)^(x+y): the zero frequency moves to (M/2, N/2).
    (Equivalent to np.fft.fftshift(np.fft.fft2(img)) for even sizes.)"""
    f = np.asarray(img, dtype=np.float64)
    return np.fft.fft2(f * centering_matrix(f.shape))


def magnitude_spectrum(img: np.ndarray) -> np.ndarray:
    """Centred magnitude spectrum for display:  log(1 + |F(u,v)|)
    (the log transformation slide uses exactly this example)."""
    return np.log1p(np.abs(centered_dft(img)))


def distance_grid(shape) -> np.ndarray:
    """D(u,v): distance of every (u,v) from the centre (M/2, N/2)."""
    m, n = shape
    u = np.arange(m)[:, None] - m / 2
    v = np.arange(n)[None, :] - n / 2
    return np.sqrt(u ** 2 + v ** 2)


def lowpass(shape, d0: float, kind: str = "gaussian", order: int = 2) -> np.ndarray:
    d = distance_grid(shape)
    d0 = max(float(d0), 1e-6)
    if kind == "ideal":
        return (d <= d0).astype(np.float64)
    if kind == "butterworth":
        return 1.0 / (1.0 + (d / d0) ** (2 * order))
    if kind == "gaussian":
        return np.exp(-(d ** 2) / (2 * d0 ** 2))
    raise ValueError(kind)


def highpass(shape, d0: float, kind: str = "gaussian", order: int = 2) -> np.ndarray:
    """H_hp(u,v) = 1 - H_lp(u,v)"""
    return 1.0 - lowpass(shape, d0, kind, order)


def high_frequency_emphasis(shape, d0: float, a: float = 1.0, b: float = 0.5,
                            kind: str = "gaussian", order: int = 2) -> np.ndarray:
    """H_hfe = a + b * H_hp  (the 'high frequency emphasis' result in the slides):
    keeps the low frequencies (a) and boosts the high ones (a + b)."""
    return a + b * highpass(shape, d0, kind, order)


def apply_filter(img: np.ndarray, h_func, d0: float, pad_mode: str = "reflect", **kw):
    """Filter img with a transfer function built by h_func(shape, d0, **kw).

    pad_mode: 'none'    - exactly the 6 steps of the slides. The DFT treats
                          the image as periodic, so the top edge 'leaks' into
                          the bottom one (wrap-around error).
              'reflect' / 'zero' - the image is padded to 2M x 2N first (as in
                          the textbook) to avoid wrap-around, then cropped.
    D0 is always given relative to the ORIGINAL image size; when padding
    doubles the transform size the cutoff is scaled by the same factor so
    the filter keeps the same physical meaning (cycles per pixel).
    Returns (filtered_image, H, F_centered) so the caller can display them.
    """
    f = np.asarray(img, dtype=np.float64)
    m, n = f.shape
    if pad_mode == "none":
        fp, scale = f, 1.0
    else:
        a, b = m // 2, n // 2
        fp = spatial_pad(f, a, b, "zero" if pad_mode == "zero" else "reflect")
        scale = fp.shape[0] / m
    c = centering_matrix(fp.shape)
    F = np.fft.fft2(fp * c)                     # steps 1-2
    H = h_func(fp.shape, d0 * scale, **kw)      # step 3
    g = np.real(np.fft.ifft2(F * H)) * c        # steps 4-6
    if pad_mode != "none":
        g = g[a:a + m, b:b + n]
    return g, H, F


def filter_image(img, d0: float, kind: str = "gaussian", band: str = "low",
                 order: int = 2, pad_mode: str = "reflect") -> np.ndarray:
    func = lowpass if band == "low" else highpass
    g, _, _ = apply_filter(img, func, d0, pad_mode, kind=kind, order=order)
    return g

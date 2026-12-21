"""Full-reference quality metrics, implemented with NumPy.

MSE  = 1/(MN) * sum (f - g)^2
PSNR = 10 log10( (L-1)^2 / MSE )            [dB]  - higher is better
SSIM (Wang et al., 2004):
    SSIM(x,y) = ((2 mu_x mu_y + C1)(2 sigma_xy + C2)) /
                ((mu_x^2 + mu_y^2 + C1)(sigma_x^2 + sigma_y^2 + C2))
    computed in an 11x11 Gaussian window (sigma = 1.5) around every pixel
    and averaged; C1 = (0.01 L')^2, C2 = (0.03 L')^2 with L' = 255.
    It compares local luminance, contrast and structure, so it follows
    perceived quality better than MSE/PSNR.
"""
from __future__ import annotations

import numpy as np

from .spatial import gaussian_kernel_1d, separable_correlate

DATA_RANGE = 255.0


def mse(ref: np.ndarray, img: np.ndarray) -> float:
    d = np.asarray(ref, dtype=np.float64) - np.asarray(img, dtype=np.float64)
    return float(np.mean(d ** 2))


def psnr(ref: np.ndarray, img: np.ndarray, data_range: float = DATA_RANGE) -> float:
    e = mse(ref, img)
    if e == 0:
        return float("inf")
    return float(10.0 * np.log10(data_range ** 2 / e))


def ssim(ref: np.ndarray, img: np.ndarray, data_range: float = DATA_RANGE,
         win_size: int = 11, sigma: float = 1.5, return_map: bool = False):
    x = np.asarray(ref, dtype=np.float64)
    y = np.asarray(img, dtype=np.float64)
    w = gaussian_kernel_1d(win_size, sigma)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    def filt(a):
        # 'reflect' border + crop of the half window, like scikit-image
        return separable_correlate(a, w, "reflect")

    mu_x, mu_y = filt(x), filt(y)
    sxx = filt(x * x) - mu_x ** 2
    syy = filt(y * y) - mu_y ** 2
    sxy = filt(x * y) - mu_x * mu_y
    num = (2 * mu_x * mu_y + c1) * (2 * sxy + c2)
    den = (mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2)
    smap = num / den
    p = (win_size - 1) // 2
    value = float(smap[p:-p, p:-p].mean())
    return (value, smap) if return_map else value


def edge_preservation(ref: np.ndarray, img: np.ndarray) -> float:
    """Correlation between the Sobel gradient magnitudes of the reference and
    the processed image (1 = edges perfectly kept). Used in experiment 2 to
    separate 'removes noise' from 'keeps edges'."""
    from .spatial import sobel_magnitude
    a = sobel_magnitude(ref).ravel()
    b = sobel_magnitude(img).ravel()
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else 0.0


def all_metrics(ref, img) -> dict:
    return {"MSE": mse(ref, img), "PSNR": psnr(ref, img), "SSIM": ssim(ref, img)}

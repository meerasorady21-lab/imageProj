"""Spatial-domain filtering - implemented FROM SCRATCH with NumPy.

Slides: 'Image Enhancement in Spatial Domain'.

    g(x, y) = sum_{s=-a..a} sum_{t=-b..b} w(s, t) f(x+s, y+t)

with a = (m-1)/2, b = (n-1)/2 for an m x n mask. This is exactly the
formula on the slide (correlation). For symmetric kernels (mean,
Gaussian, Laplacian) correlation and convolution give the same result.

Boundary handling ('Strange things happen at the edges!') is explicit:
the image is padded by a rows / b columns on each side before filtering.
    'zero'      - pad with black (0) pixels
    'replicate' - repeat the border pixel           (aaa|abcd|ddd)
    'wrap'      - wrap around to the opposite side  (bcd|abcd|abc)
    'reflect'   - mirror without repeating the edge (cb|abcd|cb)
"""
from __future__ import annotations

import numpy as np

PAD_MODES = ("zero", "replicate", "wrap", "reflect")


# ----------------------------------------------------------------------------
# Padding (written by hand with index arrays, no np.pad)
# ----------------------------------------------------------------------------
def _pad_indices(n: int, p: int, mode: str) -> np.ndarray:
    """Indices into a length-n axis for positions -p .. n-1+p."""
    idx = np.arange(-p, n + p)
    if mode == "replicate":
        return np.clip(idx, 0, n - 1)
    if mode == "wrap":
        return idx % n
    if mode == "reflect":
        if n == 1:
            return np.zeros_like(idx)
        period = 2 * (n - 1)
        idx = np.abs(idx) % period
        return np.where(idx >= n, period - idx, idx)
    raise ValueError(f"unknown padding mode {mode!r}")


def pad(img: np.ndarray, a: int, b: int, mode: str = "replicate") -> np.ndarray:
    """Pad an image with a rows (top & bottom) and b columns (left & right)."""
    f = np.asarray(img, dtype=np.float64)
    m, n = f.shape
    if mode == "zero":
        out = np.zeros((m + 2 * a, n + 2 * b), dtype=np.float64)
        out[a:a + m, b:b + n] = f
        return out
    rows = _pad_indices(m, a, mode)
    cols = _pad_indices(n, b, mode)
    return f[rows[:, None], cols[None, :]]


# ----------------------------------------------------------------------------
# Linear filtering
# ----------------------------------------------------------------------------
def correlate2d(img: np.ndarray, kernel: np.ndarray, mode: str = "replicate") -> np.ndarray:
    """Spatial filtering  g(x,y) = sum_s sum_t w(s,t) f(x+s, y+t).

    Instead of a slow double loop over every pixel, we loop over the
    m*n kernel coefficients. For each coefficient w(s,t) we take the
    whole padded image shifted by (s,t) and add w(s,t) times it to the
    output. The result is identical to sliding the mask pixel by pixel,
    but each step works on the whole image at once.
    """
    w = np.asarray(kernel, dtype=np.float64)
    m, n = w.shape
    if m % 2 == 0 or n % 2 == 0:  # (1 x n or m x 1 masks are allowed)
        raise ValueError("kernel sizes must be odd")
    a, b = (m - 1) // 2, (n - 1) // 2
    fp = pad(img, a, b, mode)
    rows, cols = np.asarray(img).shape
    g = np.zeros((rows, cols), dtype=np.float64)
    for s in range(-a, a + 1):
        for t in range(-b, b + 1):
            coeff = w[s + a, t + b]
            if coeff != 0:
                g += coeff * fp[a + s: a + s + rows, b + t: b + t + cols]
    return g


def separable_correlate(img: np.ndarray, k1d: np.ndarray, mode: str = "replicate") -> np.ndarray:
    """Filter with the separable kernel w = k1d^T k1d (e.g. Gaussian, box):
    first every row with k1d, then every column. Same result as the 2-D
    mask, but 2*n instead of n*n multiply-adds per pixel."""
    k = np.asarray(k1d, dtype=np.float64).ravel()
    rows_done = correlate2d(img, k[None, :], mode)
    return correlate2d(rows_done, k[:, None], mode)


def convolve2d(img: np.ndarray, kernel: np.ndarray, mode: str = "replicate") -> np.ndarray:
    """True convolution = correlation with the kernel rotated by 180 degrees."""
    return correlate2d(img, np.asarray(kernel)[::-1, ::-1], mode)


def mean_kernel(size: int) -> np.ndarray:
    """Box (averaging) filter: every coefficient 1/(size*size)."""
    return np.full((size, size), 1.0 / (size * size))


def weighted_average_kernel() -> np.ndarray:
    """The 3x3 weighted averaging mask from the slides (1 2 1 / 2 4 2 / 1 2 1)/16."""
    return np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float64) / 16.0


def gaussian_sigma_for_size(size: int) -> float:
    """Default sigma for a given Gaussian kernel size (same rule as OpenCV:
    sigma = 0.3*((size-1)*0.5 - 1) + 0.8), so results can be compared."""
    return 0.3 * ((size - 1) * 0.5 - 1) + 0.8


def gaussian_kernel_1d(size: int, sigma: float | None = None) -> np.ndarray:
    if sigma is None or sigma <= 0:
        sigma = gaussian_sigma_for_size(size)
    a = (size - 1) // 2
    s = np.arange(-a, a + 1, dtype=np.float64)
    g1 = np.exp(-(s ** 2) / (2 * sigma ** 2))
    return g1 / g1.sum()


def gaussian_kernel(size: int, sigma: float | None = None) -> np.ndarray:
    """Sampled 2-D Gaussian  w(s,t) = exp(-(s^2+t^2) / (2 sigma^2)), normalised to sum 1.
    It equals the outer product of two 1-D Gaussians (separable)."""
    g1 = gaussian_kernel_1d(size, sigma)
    return np.outer(g1, g1)


def mean_filter(img, size=3, mode="replicate", separable=True):
    if separable:
        return separable_correlate(img, np.full(size, 1.0 / size), mode)
    return correlate2d(img, mean_kernel(size), mode)


def gaussian_filter(img, size=5, sigma=None, mode="replicate", separable=True):
    if separable:
        return separable_correlate(img, gaussian_kernel_1d(size, sigma), mode)
    return correlate2d(img, gaussian_kernel(size, sigma), mode)


# ----------------------------------------------------------------------------
# Non-linear (order-statistics) filtering
# ----------------------------------------------------------------------------
def order_statistic_filter(img: np.ndarray, size: int = 3, mode: str = "replicate",
                           stat: str = "median", chunk_rows: int = 64) -> np.ndarray:
    """Median / min / max filter: sort the size*size neighbourhood of every
    pixel and keep the middle / smallest / largest value.

    The neighbourhoods of a block of rows are gathered into an array of
    shape (rows, cols, size*size) and np.median is taken along the last
    axis. Rows are processed in chunks to keep memory bounded.
    """
    a = (size - 1) // 2
    fp = pad(img, a, a, mode)
    rows, cols = np.asarray(img).shape
    out = np.empty((rows, cols), dtype=np.float64)
    func = {"median": np.median, "min": np.min, "max": np.max}[stat]
    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        stack = np.empty((r1 - r0, cols, size * size), dtype=np.float64)
        k = 0
        for s in range(size):
            for t in range(size):
                stack[:, :, k] = fp[r0 + s: r1 + s, t: t + cols]
                k += 1
        out[r0:r1] = func(stack, axis=2)
    return out


def median_filter(img, size=3, mode="replicate"):
    return order_statistic_filter(img, size, mode, "median")


# ----------------------------------------------------------------------------
# Sharpening (derivatives)
# ----------------------------------------------------------------------------
LAPLACIAN_4 = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
LAPLACIAN_8 = np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], dtype=np.float64)
SOBEL_X = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
SOBEL_Y = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)


def laplacian(img, variant: str = "4", mode="replicate"):
    """Second derivative  del^2 f = f(x+1,y)+f(x-1,y)+f(x,y+1)+f(x,y-1)-4f(x,y)."""
    return correlate2d(img, LAPLACIAN_4 if variant == "4" else LAPLACIAN_8, mode)


def laplacian_sharpen(img, amount: float = 1.0, variant: str = "4", mode="replicate"):
    """g(x,y) = f(x,y) - c * del^2 f(x,y).  (centre coefficient is negative,
    so the Laplacian is subtracted). With c = 1 and the 4-neighbour mask this
    is the single mask [0 -1 0; -1 5 -1; 0 -1 0] from the slides."""
    f = np.asarray(img, dtype=np.float64)
    return f - amount * laplacian(f, variant, mode)


def sobel_magnitude(img, mode="replicate"):
    """Gradient magnitude M(x,y) ~= |Gx| + |Gy| using the Sobel operators."""
    gx = correlate2d(img, SOBEL_X, mode)
    gy = correlate2d(img, SOBEL_Y, mode)
    return np.abs(gx) + np.abs(gy)


# ----------------------------------------------------------------------------
# Noise analysis helpers used by the automatic pipeline
# ----------------------------------------------------------------------------
NOISE_MASK = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)


def estimate_gaussian_noise_sigma(img) -> float:
    """Fast noise-standard-deviation estimate (Immerkaer, 1996).

    The mask above is the difference of two Laplacian masks; it cancels
    smooth image structure (constant regions and ramps) so its response is
    dominated by noise.  sigma = sqrt(pi/2) / (6 (W-2)(H-2)) * sum |response|.
    """
    f = np.asarray(img, dtype=np.float64)
    h, w = f.shape
    resp = correlate2d(f, NOISE_MASK, "replicate")[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2) * np.abs(resp).sum() / (6.0 * (w - 2) * (h - 2)))


def impulse_noise_fraction(img, diff_threshold: float = 60.0) -> float:
    """Fraction of pixels that look like salt-and-pepper impulses: they sit at
    (or very near) 0 or 255 AND differ strongly from their 3x3 median."""
    f = np.asarray(img, dtype=np.float64)
    med = median_filter(f, 3)
    extreme = (f <= 5) | (f >= 250)
    return float((extreme & (np.abs(f - med) > diff_threshold)).mean())

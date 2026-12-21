"""Unit tests that check the from-scratch code against the worked examples
in the course slides. Run:  python tests/test_core.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from dip import frequency as fq  # noqa: E402
from dip import histogram as hs  # noqa: E402
from dip import intensity as it  # noqa: E402
from dip import metrics as mt  # noqa: E402
from dip import pixel_relations as pr  # noqa: E402
from dip import spatial as sp  # noqa: E402


def test_histogram_equalization_slide_example():
    """'Histogram Processing' slides 10-12: 4x4 image, gray scale [0, 9]."""
    img = np.array([[2, 3, 3, 2],
                    [4, 2, 4, 3],
                    [3, 2, 3, 5],
                    [2, 4, 2, 4]])
    assert list(hs.histogram(img, 10)) == [0, 0, 6, 5, 4, 1, 0, 0, 0, 0]
    lut = hs.equalization_mapping(img, 10)
    assert list(lut[2:6]) == [3, 6, 8, 9]          # 3.3->3, 6.1->6, 8.4->8, 9->9
    expected = np.array([[3, 6, 6, 3],
                         [8, 3, 8, 6],
                         [6, 3, 6, 9],
                         [3, 8, 3, 8]])
    assert np.array_equal(hs.equalize(img, 10), expected)


def test_average_filter_slide_example():
    """Spatial slides p10: 3x3 average of the neighbourhood = 98.3333."""
    nb = np.array([[106, 104, 100], [108, 99, 98], [95, 90, 85]], dtype=float)
    g = sp.correlate2d(nb, sp.mean_kernel(3), "replicate")
    assert abs(g[1, 1] - 98.3333) < 1e-3


def test_median_slide_example():
    """Spatial slides p21: [0,0,1,1,1,1,1,2,7] -> the 7 is replaced by 1."""
    nb = np.array([[0, 1, 1], [1, 7, 1], [2, 0, 1]], dtype=float)
    assert sp.median_filter(nb, 3)[1, 1] == 1


def test_padding_modes():
    row = np.array([[1, 2, 3, 4]], dtype=float)
    assert list(sp.pad(row, 0, 2, "zero")[0]) == [0, 0, 1, 2, 3, 4, 0, 0]
    assert list(sp.pad(row, 0, 2, "replicate")[0]) == [1, 1, 1, 2, 3, 4, 4, 4]
    assert list(sp.pad(row, 0, 2, "wrap")[0]) == [3, 4, 1, 2, 3, 4, 1, 2]
    assert list(sp.pad(row, 0, 2, "reflect")[0]) == [3, 2, 1, 2, 3, 4, 3, 2]


def test_laplacian_single_mask():
    """f - del^2 f equals filtering with [0 -1 0; -1 5 -1; 0 -1 0] (slide 50)."""
    rng = np.random.default_rng(0)
    f = rng.integers(0, 256, (20, 20)).astype(float)
    one_mask = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=float)
    assert np.allclose(sp.laplacian_sharpen(f, 1.0), sp.correlate2d(f, one_mask))


def test_centering_equals_fftshift():
    """Multiplying by (-1)^(x+y) == fftshift for even sizes."""
    rng = np.random.default_rng(1)
    f = rng.random((16, 20))
    assert np.allclose(fq.centered_dft(f), np.fft.fftshift(np.fft.fft2(f)))


def test_lowpass_highpass_complementary():
    h_lp = fq.lowpass((32, 32), 5, "butterworth")
    assert np.allclose(h_lp + fq.highpass((32, 32), 5, "butterworth"), 1)


def test_gamma_and_negative():
    f = np.array([[0, 255]], dtype=float)
    assert list(it.negative(f)[0]) == [255, 0]
    assert np.allclose(it.gamma_transform(f, 0.5), f)   # end points are fixed


def test_metrics():
    a = np.full((32, 32), 100.0)
    assert mt.mse(a, a) == 0 and mt.psnr(a, a) == float("inf")
    assert abs(mt.ssim(a, a) - 1) < 1e-9
    assert abs(mt.psnr(a, a + 10) - 10 * np.log10(255 ** 2 / 100)) < 1e-9


def test_adjacency():
    img = np.array([[0, 1, 1],
                    [0, 1, 0],
                    [0, 0, 1]])
    V = {1}
    assert pr.is_adjacent(img, (1, 1), (2, 2), V, "8")
    assert not pr.is_adjacent(img, (1, 1), (2, 2), V, "4")
    # (0,1)-(1,1) are 4-adjacent; (0,2)-(1,1) are 8- but not m-adjacent
    assert pr.is_adjacent(img, (0, 2), (1, 1), V, "8")
    assert not pr.is_adjacent(img, (0, 2), (1, 1), V, "m")
    assert pr.label_components(img, 4)[1] == 2
    assert pr.label_components(img, 8)[1] == 1


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"{len(tests)} tests passed")

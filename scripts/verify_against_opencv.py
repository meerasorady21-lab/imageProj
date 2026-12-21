"""Compare the from-scratch implementations with OpenCV / scikit-image.

Spec: 'Implement histogram equalization and one spatial convolution filter
from scratch with NumPy, including explicit boundary handling. Compare
against OpenCV results.'

Output: results/verification/opencv_comparison.csv  (+ a figure)
"""
import os
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import structural_similarity

from common import clean_path, load_split, log_experiment, out_dir, write_csv
from dip import histogram as hs
from dip import metrics as mt
from dip import spatial as sp
from dip.io_utils import load_gray, to_uint8

BORDER = {"zero": cv2.BORDER_CONSTANT, "replicate": cv2.BORDER_REPLICATE,
          "wrap": cv2.BORDER_WRAP, "reflect": cv2.BORDER_REFLECT_101}


def timed(func, *a, repeat=3, **kw):
    best, out = 1e9, None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = func(*a, **kw)
        best = min(best, time.perf_counter() - t0)
    return out, 1000 * best


def cv_filter(img, k, mode):
    """cv2.filter2D does not accept BORDER_WRAP, so for 'wrap' the image is
    padded with cv2.copyMakeBorder first and the result cropped."""
    f = img.astype(np.float64)
    if mode != "wrap":
        return cv2.filter2D(f, -1, k, borderType=BORDER[mode])
    a = k.shape[0] // 2
    fp = cv2.copyMakeBorder(f, a, a, a, a, cv2.BORDER_WRAP)
    return cv2.filter2D(fp, -1, k)[a:-a, a:-a]


def compare(name, ours, ref, t_ours, t_ref, note=""):
    d = np.abs(ours.astype(np.int32) - ref.astype(np.int32))
    return {"test": name, "max_abs_diff": int(d.max()), "mean_abs_diff": round(float(d.mean()), 4),
            "pixels_different_%": round(100 * float((d > 0).mean()), 3),
            "ours_ms": round(t_ours, 2), "opencv_ms": round(t_ref, 2), "note": note}


def main():
    split = load_split()
    img = load_gray(clean_path("camera" if "camera" in split["test_clean"] + split["dev_clean"]
                               else split["dev_clean"][0]), None)
    rows = []

    # ---------------- histogram equalisation ----------------
    ref, t_ref = timed(cv2.equalizeHist, img)
    ours_c, t1 = timed(hs.equalize, img, variant="course")
    ours_o, t2 = timed(hs.equalize, img, variant="opencv")
    rows.append(compare("HistEq (course formula) vs cv2.equalizeHist", to_uint8(ours_c), ref, t1, t_ref,
                        "camera: cdf_min/MN is tiny so both formulas round to the same LUT"))
    low = load_gray(os.path.join(os.path.dirname(clean_path("x")), "..", "real", "moon.png"), None)
    ref_l = cv2.equalizeHist(low)
    rows.append(compare("HistEq (course formula) vs cv2 on 'moon' (low contrast)",
                        to_uint8(hs.equalize(low)), ref_l, 0, 0,
                        "course formula keeps s_min = (L-1)cdf_min/MN > 0, OpenCV maps the darkest level to 0"))
    rows.append(compare("HistEq (cdf_min formula) vs cv2 on 'moon'",
                        to_uint8(hs.equalize(low, variant="opencv")), ref_l, 0, 0, "identical"))
    rows.append(compare("HistEq (cdf_min formula) vs cv2.equalizeHist", to_uint8(ours_o), ref, t2, t_ref,
                        "same formula as OpenCV -> identical"))
    h_ref = cv2.calcHist([img], [0], None, [256], [0, 256]).ravel().astype(int)
    rows.append({"test": "histogram() vs cv2.calcHist",
                 "max_abs_diff": int(np.abs(hs.histogram(img) - h_ref).max()), "note": "counts"})

    # ---------------- linear filters with every border mode ----------------
    for mode in sp.PAD_MODES:
        for size in (3, 7):
            k = sp.mean_kernel(size)
            ours, t1 = timed(sp.correlate2d, img, k, mode)
            ref, t_ref = timed(cv_filter, img, k, mode)
            rows.append(compare(f"Mean {size}x{size} border={mode} vs cv2.filter2D",
                                to_uint8(ours), to_uint8(ref), t1, t_ref,
                                "identical"))
    for size in (3, 5, 9):
        ours, t1 = timed(sp.gaussian_filter, img, size, None, "reflect")
        sig = sp.gaussian_sigma_for_size(size)
        ref, t_ref = timed(cv2.GaussianBlur, img.astype(np.float64), (size, size), sig,
                           borderType=cv2.BORDER_REFLECT_101)
        rows.append(compare(f"Gaussian {size}x{size} vs cv2.GaussianBlur", to_uint8(ours), to_uint8(ref), t1, t_ref,
                            f"same sigma={sig:.2f}. (With sigma=0 OpenCV uses fixed tabulated "
                            "kernels for sizes <= 7, e.g. [1 2 1]/4, which differ by up to 3 levels)"))
    lap_ours, t1 = timed(sp.laplacian, img, "4", "replicate")
    lap_ref, t_ref = timed(cv2.filter2D, img.astype(np.float64), -1, sp.LAPLACIAN_4,
                           borderType=cv2.BORDER_REPLICATE)
    rows.append({**compare("Laplacian 4-neighbour vs cv2.filter2D (float)", np.round(lap_ours),
                           np.round(lap_ref), t1, t_ref), "max_abs_diff_float": float(np.abs(lap_ours - lap_ref).max())})

    # ---------------- median ----------------
    for size in (3, 5):
        ours, t1 = timed(sp.median_filter, img, size, "replicate")
        ref, t_ref = timed(cv2.medianBlur, img, size)
        rows.append(compare(f"Median {size}x{size} vs cv2.medianBlur", to_uint8(ours), ref, t1, t_ref,
                            "cv2.medianBlur replicates the border"))

    # ---------------- metrics ----------------
    noisy = to_uint8(img + np.random.default_rng(0).normal(0, 20, img.shape))
    s_ours = mt.ssim(img, noisy)
    s_ref = structural_similarity(img, noisy, data_range=255, gaussian_weights=True,
                                  sigma=1.5, use_sample_covariance=False)
    rows.append({"test": "SSIM ours vs skimage", "max_abs_diff": round(abs(s_ours - s_ref), 6),
                 "note": f"ours={s_ours:.5f} skimage={s_ref:.5f}"})
    rows.append({"test": "PSNR ours vs cv2.PSNR",
                 "max_abs_diff": round(abs(mt.psnr(img, noisy) - cv2.PSNR(img, noisy)), 6)})

    d = out_dir("verification")
    write_csv(os.path.join(d, "opencv_comparison.csv"), rows)
    for r in rows:
        print(f"{r['test']:<55} max|diff|={r['max_abs_diff']}  {r.get('note', '')}")

    # figure: HE ours vs OpenCV + histograms
    fig, ax = plt.subplots(2, 3, figsize=(12, 7))
    for j, (title, im) in enumerate([("input", img), ("ours (course formula)", to_uint8(ours_c)),
                                      ("cv2.equalizeHist", cv2.equalizeHist(img))]):
        ax[0, j].imshow(im, cmap="gray", vmin=0, vmax=255)
        ax[0, j].set_title(title)
        ax[0, j].axis("off")
        ax[1, j].bar(range(256), hs.histogram(im), width=1, color="k")
        ax[1, j].set_xlim(0, 255)
    fig.tight_layout()
    fig.savefig(os.path.join(d, "hist_eq_ours_vs_opencv.png"), dpi=110)
    plt.close(fig)

    # figure: boundary handling (zero / replicate / wrap) with a large mean filter
    fig, ax = plt.subplots(1, 4, figsize=(14, 4))
    ax[0].imshow(img, cmap="gray", vmin=0, vmax=255)
    ax[0].set_title("original")
    for j, mode in enumerate(("zero", "replicate", "wrap"), start=1):
        ax[j].imshow(sp.mean_filter(img, 31, mode), cmap="gray", vmin=0, vmax=255)
        ax[j].set_title(f"31x31 mean, {mode} padding")
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "boundary_handling.png"), dpi=110)
    plt.close(fig)

    log_experiment("verification", "from-scratch vs OpenCV", {"image": "camera"},
                   "; ".join(f"{r['test']}: {r['max_abs_diff']}" for r in rows))


if __name__ == "__main__":
    main()

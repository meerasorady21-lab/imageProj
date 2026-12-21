"""Experiment 3 - frequency-domain filtering, and spatial vs frequency smoothing.

 a) centred magnitude spectra of clean / noisy / blurred images
 b) ideal, Butterworth (n=2) and Gaussian low-pass at several cutoffs D0
    on Gaussian-noise images vs the spatial Gaussian filter: PSNR, SSIM,
    detail loss and processing time
 c) ringing: line profile across a sharp edge (ideal vs Butterworth vs Gaussian)
 d) wrap-around: no padding vs padding to 2M x 2N
 e) high-pass filters and high-frequency emphasis vs Laplacian sharpening
    on blurred images
 f) processing time vs image size and kernel size
Development images only. Outputs in results/exp3_frequency/
"""
import os
import time

import matplotlib.pyplot as plt
import numpy as np

from common import clean_path, degraded_path, load_split, log_experiment, out_dir, write_csv
from dip import frequency as fq
from dip import metrics as mt
from dip import spatial as sp
from dip.io_utils import load_gray, scale_to_range, to_uint8

CUTOFFS = [10, 20, 30, 45, 60, 80, 120]
SPATIAL_SIZES = [3, 5, 7, 9, 13, 17]


def timed(func, *a, **kw):
    t0 = time.perf_counter()
    out = func(*a, **kw)
    return out, 1000 * (time.perf_counter() - t0)


def main():
    split = load_split()
    names = split["dev_clean"]
    d = out_dir("exp3_frequency")
    show = "grace_hopper" if "grace_hopper" in names else names[0]

    # ---------------- a) spectra ----------------
    ref = load_gray(clean_path(show), None)
    imgs = [("clean", ref), ("Gaussian noise", load_gray(degraded_path(show, "gauss"), None)),
            ("blur", load_gray(degraded_path(show, "blur"), None)),
            ("salt & pepper", load_gray(degraded_path(show, "saltpepper"), None))]
    fig, ax = plt.subplots(2, 4, figsize=(15, 7.5))
    for j, (t, im) in enumerate(imgs):
        ax[0, j].imshow(im, cmap="gray", vmin=0, vmax=255)
        ax[0, j].set_title(t)
        ax[1, j].imshow(fq.magnitude_spectrum(im), cmap="gray")
        ax[1, j].set_title("log(1+|F(u,v)|), centred")
        ax[0, j].axis("off")
        ax[1, j].axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "exp3a_spectra.png"), dpi=95)
    plt.close(fig)

    # ---------------- b) LPF sweep vs spatial Gaussian ----------------
    rows = []
    for name in names:
        ref = load_gray(clean_path(name), None)
        noisy = load_gray(degraded_path(name, "gauss"), None)
        rows.append({"image": name, "domain": "-", "filter": "noisy input", "param": 0,
                     "PSNR": mt.psnr(ref, noisy), "SSIM": mt.ssim(ref, noisy),
                     "edge_pres": mt.edge_preservation(ref, noisy), "ms": 0})
        for kind in fq.FILTER_TYPES:
            for d0 in CUTOFFS:
                out, ms = timed(fq.filter_image, noisy, d0, kind, "low")
                out = to_uint8(out)
                rows.append({"image": name, "domain": "frequency", "filter": f"{kind} LPF", "param": d0,
                             "PSNR": mt.psnr(ref, out), "SSIM": mt.ssim(ref, out),
                             "edge_pres": mt.edge_preservation(ref, out), "ms": ms})
        for k in SPATIAL_SIZES:
            out, ms = timed(sp.gaussian_filter, noisy, k)
            out = to_uint8(out)
            rows.append({"image": name, "domain": "spatial", "filter": "gaussian kernel", "param": k,
                         "PSNR": mt.psnr(ref, out), "SSIM": mt.ssim(ref, out),
                         "edge_pres": mt.edge_preservation(ref, out), "ms": ms})
    write_csv(os.path.join(d, "exp3b_all.csv"), rows)
    summary = []
    for key in sorted({(r["domain"], r["filter"], r["param"]) for r in rows}, key=lambda x: (x[1], x[2])):
        sel = [r for r in rows if (r["domain"], r["filter"], r["param"]) == key]
        summary.append({"domain": key[0], "filter": key[1], "D0_or_size": key[2],
                        "mean_PSNR": round(np.mean([r["PSNR"] for r in sel]), 2),
                        "mean_SSIM": round(np.mean([r["SSIM"] for r in sel]), 4),
                        "edge_preservation": round(np.mean([r["edge_pres"] for r in sel]), 4),
                        "mean_ms": round(np.mean([r["ms"] for r in sel]), 1)})
    write_csv(os.path.join(d, "exp3b_summary.csv"), summary)
    for s in summary:
        print(f"{s['filter']:<16}{s['D0_or_size']:>4}  PSNR {s['mean_PSNR']:6.2f}  SSIM {s['mean_SSIM']:.4f} "
              f" edges {s['edge_preservation']:.3f}  {s['mean_ms']:6.1f} ms")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for kind, st in zip(fq.FILTER_TYPES, ["o-", "s-", "^-"]):
        sel = [s for s in summary if s["filter"] == f"{kind} LPF"]
        for i, m in enumerate(["mean_PSNR", "mean_SSIM", "edge_preservation"]):
            ax[i].plot([s["D0_or_size"] for s in sel], [s[m] for s in sel], st, label=f"{kind} LPF")
    base = next(s for s in summary if s["filter"] == "noisy input")
    for i, m in enumerate(["mean_PSNR", "mean_SSIM", "edge_preservation"]):
        ax[i].axhline(base[m], color="gray", ls="--", label="noisy input")
        best_sp = max((s for s in summary if s["domain"] == "spatial"), key=lambda s: s[m])
        ax[i].axhline(best_sp[m], color="k", ls=":", label=f"best spatial Gaussian ({best_sp['D0_or_size']}x{best_sp['D0_or_size']})")
        ax[i].set_xlabel("cutoff D0")
        ax[i].set_title(m)
        ax[i].grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(d, "exp3b_cutoff_sweep.png"), dpi=100)
    plt.close(fig)

    # visual: ideal / butterworth / gaussian at 3 cutoffs + filters H(u,v)
    ref = load_gray(clean_path(show), None)
    noisy = load_gray(degraded_path(show, "gauss"), None)
    fig, ax = plt.subplots(3, 5, figsize=(16, 10))
    for i, kind in enumerate(fq.FILTER_TYPES):
        g, H, _ = fq.apply_filter(noisy, fq.lowpass, 30, "none", kind=kind)
        ax[i, 0].imshow(fq.lowpass(noisy.shape, 30, kind), cmap="gray")
        ax[i, 0].set_title(f"{kind} H(u,v), D0=30")
        for j, d0 in enumerate((15, 30, 60, 120), start=1):
            out = to_uint8(fq.filter_image(noisy, d0, kind, "low"))
            ax[i, j].imshow(out, cmap="gray", vmin=0, vmax=255)
            ax[i, j].set_title(f"{kind} D0={d0}\nPSNR {mt.psnr(ref, out):.1f}  SSIM {mt.ssim(ref, out):.2f}", fontsize=9)
    for a in ax.ravel():
        a.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "exp3b_lowpass_visual.png"), dpi=90)
    plt.close(fig)

    # ---------------- c) ringing: line profile across an edge ----------------
    edge_img = load_gray(clean_path("phantom" if "phantom" in names else names[0]), None)
    row = edge_img.shape[0] // 2
    fig, ax = plt.subplots(1, 4, figsize=(17, 4))
    ax[0].imshow(edge_img, cmap="gray")
    ax[0].axhline(row, color="r")
    ax[0].set_title("profile row (red)")
    ax[0].axis("off")
    for j, d0 in enumerate((15, 30, 60), start=1):
        ax[j].plot(edge_img[row], "k", lw=1, label="original")
        for kind, c in zip(fq.FILTER_TYPES, ["r", "b", "g"]):
            ax[j].plot(fq.filter_image(edge_img, d0, kind, "low")[row], c, lw=1, label=kind)
        ax[j].set_title(f"D0 = {d0}: ideal LPF oscillates (ringing)")
        ax[j].set_xlim(0, edge_img.shape[1])
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(d, "exp3c_ringing_profile.png"), dpi=95)
    plt.close(fig)
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.6))
    for j, kind in enumerate(fq.FILTER_TYPES):
        ax[j].imshow(fq.filter_image(edge_img, 15, kind, "low"), cmap="gray")
        ax[j].set_title(f"{kind} LPF, D0=15")
        ax[j].axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "exp3c_ringing_images.png"), dpi=95)
    plt.close(fig)

    # ---------------- d) wrap-around (padding) ----------------
    doc = load_gray(degraded_path("doc_arial" if "doc_arial" in names else names[0], "illum"), None)
    fig, ax = plt.subplots(1, 3, figsize=(12, 5))
    ax[0].imshow(doc, cmap="gray", vmin=0, vmax=255)
    ax[0].set_title("input")
    for j, pm in enumerate(("none", "reflect"), start=1):
        ax[j].imshow(fq.filter_image(doc, 4, "gaussian", "low", pad_mode=pm), cmap="gray", vmin=0, vmax=255)
        ax[j].set_title(f"Gaussian LPF D0=4, padding={pm}")
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "exp3d_wraparound.png"), dpi=95)
    plt.close(fig)

    # ---------------- e) high-pass and sharpening of blurred images ----------------
    ref = load_gray(clean_path(show), None)
    fig, ax = plt.subplots(3, 3, figsize=(12, 12))
    for i, kind in enumerate(fq.FILTER_TYPES):
        for j, d0 in enumerate((15, 30, 80)):
            hp = fq.filter_image(ref, d0, kind, "high")
            ax[i, j].imshow(scale_to_range(hp), cmap="gray")
            ax[i, j].set_title(f"{kind} HPF D0={d0}")
            ax[i, j].axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "exp3e_highpass.png"), dpi=85)
    plt.close(fig)

    sharp_rows = []
    for name in names:
        ref = load_gray(clean_path(name), None)
        bl = load_gray(degraded_path(name, "blur"), None)
        cands = {"blurred input": bl}
        for amt in (0.5, 1.0, 1.5):
            cands[f"Laplacian c={amt}"] = to_uint8(sp.laplacian_sharpen(bl, amt))
        for d0 in (20, 40, 80):
            for b in (1.0, 2.0):
                g, _, _ = fq.apply_filter(bl, fq.high_frequency_emphasis, d0, "reflect", a=1.0, b=b)
                cands[f"HFE D0={d0} b={b}"] = to_uint8(g)
        for k, im in cands.items():
            sharp_rows.append({"image": name, "method": k, "PSNR": mt.psnr(ref, im), "SSIM": mt.ssim(ref, im)})
    sharp_sum = []
    for m in dict.fromkeys(r["method"] for r in sharp_rows):
        sel = [r for r in sharp_rows if r["method"] == m]
        sharp_sum.append({"method": m, "mean_PSNR": round(np.mean([r["PSNR"] for r in sel]), 2),
                          "mean_SSIM": round(np.mean([r["SSIM"] for r in sel]), 4)})
    write_csv(os.path.join(d, "exp3e_sharpening_blur.csv"), sharp_sum)
    print("\nSharpening blurred images:")
    for s in sharp_sum:
        print(f"  {s['method']:<20} PSNR {s['mean_PSNR']:6.2f}  SSIM {s['mean_SSIM']:.4f}")

    # ---------------- f) processing time vs size ----------------
    big = load_gray(clean_path(show), None).astype(float)
    timing = []
    for n in (128, 256, 512, 1024):
        im = np.resize(big, (n, n))
        _, t_fft = timed(fq.filter_image, im, n / 10, "gaussian", "low")
        _, t_fft_np = timed(fq.filter_image, im, n / 10, "gaussian", "low", pad_mode="none")
        for k in (5, 15, 31):
            _, t_sep = timed(sp.gaussian_filter, im, k)
            _, t_2d = timed(sp.gaussian_filter, im, k, None, "replicate", False)
            timing.append({"size": n, "kernel": k, "spatial_2D_ms": round(t_2d, 1),
                           "spatial_separable_ms": round(t_sep, 1),
                           "FFT_padded_ms": round(t_fft, 1), "FFT_unpadded_ms": round(t_fft_np, 1)})
    write_csv(os.path.join(d, "exp3f_timing.csv"), timing)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for k, st in zip((5, 15, 31), ["o-", "s-", "^-"]):
        sel = [t for t in timing if t["kernel"] == k]
        ax.plot([t["size"] for t in sel], [t["spatial_2D_ms"] for t in sel], st, label=f"spatial {k}x{k} (2-D mask)")
    sel = [t for t in timing if t["kernel"] == 5]
    ax.plot([t["size"] for t in sel], [t["FFT_padded_ms"] for t in sel], "k*-", lw=2, label="FFT (any D0, padded)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("image size N (N x N)")
    ax.set_ylabel("time [ms]")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(d, "exp3f_timing.png"), dpi=100)
    plt.close(fig)

    best = max((s for s in summary if s["domain"] == "frequency"), key=lambda s: s["mean_SSIM"])
    best_sp = max((s for s in summary if s["domain"] == "spatial"), key=lambda s: s["mean_SSIM"])
    log_experiment("exp3", "spatial vs frequency smoothing, ringing, HPF/HFE", {"cutoffs": CUTOFFS},
                   f"best LPF {best['filter']} D0={best['D0_or_size']} SSIM {best['mean_SSIM']}; "
                   f"best spatial {best_sp['D0_or_size']}x{best_sp['D0_or_size']} SSIM {best_sp['mean_SSIM']}")


if __name__ == "__main__":
    main()

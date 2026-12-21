"""Experiment 1 - intensity transformations vs histogram equalisation
under low contrast, uneven illumination and low light.

Question: which point operation restores the image best, and when does
'enhancement' make the image WORSE?

All scores are against the clean reference (development images only).
Outputs in results/exp1_intensity/
"""
import os

import matplotlib.pyplot as plt
import numpy as np

from common import clean_path, degraded_path, load_split, log_experiment, out_dir, write_csv
from dip import histogram as hs
from dip import intensity as it
from dip import metrics as mt
from dip.io_utils import load_gray, to_uint8
from dip.pipeline import illumination_estimate

DEGRADATIONS = ["clean", "lowcontrast", "illum", "lowlight_gauss"]


def illum_correct(f, d0=4.0):
    bg = illumination_estimate(f, d0)
    bg = np.maximum(bg, 0.05 * bg.max())
    return it.percentile_stretch(f * bg.mean() / bg)


METHODS = {
    "none": lambda f: f.astype(float),
    "gamma 0.5": lambda f: it.gamma_transform(f, 0.5),
    "gamma 1.5": lambda f: it.gamma_transform(f, 1.5),
    "gamma auto": lambda f: it.gamma_transform(f, it.auto_gamma(f)),
    "min-max stretch": lambda f: it.contrast_stretch(f),
    "1-99% stretch": lambda f: it.percentile_stretch(f),
    "0.5-99.5% stretch": lambda f: it.percentile_stretch(f, 0.5, 99.5),
    "gamma auto + stretch": lambda f: it.percentile_stretch(it.gamma_transform(f, it.auto_gamma(f))),
    "hist. equalization": lambda f: hs.equalize(f),
    "illum. correction + stretch": illum_correct,
}


def main():
    split = load_split()
    names = split["dev_clean"]
    d = out_dir("exp1_intensity")
    rows = []
    for deg in DEGRADATIONS:
        for name in names:
            ref = load_gray(clean_path(name), None)
            src = ref if deg == "clean" else load_gray(degraded_path(name, deg), None)
            base = mt.ssim(ref, src)
            for meth, func in METHODS.items():
                out = to_uint8(func(src))
                s = mt.ssim(ref, out)
                rows.append({"degradation": deg, "image": name, "method": meth,
                             "PSNR": round(mt.psnr(ref, out), 3), "SSIM": round(s, 4),
                             "SSIM_change": round(s - base, 4)})
    write_csv(os.path.join(d, "exp1_all.csv"), rows)

    # summary table: mean PSNR / SSIM per (degradation, method), and how often it got worse
    summary = []
    for deg in DEGRADATIONS:
        for meth in METHODS:
            sel = [r for r in rows if r["degradation"] == deg and r["method"] == meth]
            summary.append({"degradation": deg, "method": meth,
                            "mean_PSNR": round(np.mean([r["PSNR"] for r in sel]), 2),
                            "mean_SSIM": round(np.mean([r["SSIM"] for r in sel]), 4),
                            "worse_than_input_(SSIM)": f"{sum(r['SSIM_change'] < -0.005 for r in sel)}/{len(sel)}"})
    write_csv(os.path.join(d, "exp1_summary.csv"), summary)
    best = {}
    for deg in DEGRADATIONS:
        sel = [s for s in summary if s["degradation"] == deg]
        best[deg] = max(sel, key=lambda s: s["mean_SSIM"])["method"]
        print(f"\n== {deg} ==")
        for s in sel:
            print(f"  {s['method']:<28} PSNR {s['mean_PSNR']:6.2f}  SSIM {s['mean_SSIM']:.4f}  worse: {s['worse_than_input_(SSIM)']}")

    # ---- figure: one image, every method, with histograms --------------------
    show = ["none", "gamma auto", "1-99% stretch", "hist. equalization", "illum. correction + stretch"]
    for name, deg in [("grace_hopper", "lowcontrast"), ("grace_hopper", "illum"),
                      ("doc_arial", "illum"), ("grace_hopper", "lowlight_gauss")]:
        src = load_gray(degraded_path(name, deg), None)
        ref = load_gray(clean_path(name), None)
        fig, ax = plt.subplots(2, len(show) + 1, figsize=(3 * (len(show) + 1), 5.6))
        panels = [("clean reference", ref)] + [(m, to_uint8(METHODS[m](src))) for m in show]
        for j, (t, im) in enumerate(panels):
            ax[0, j].imshow(im, cmap="gray", vmin=0, vmax=255)
            sub = "" if j == 0 else f"\nSSIM {mt.ssim(ref, im):.3f}"
            ax[0, j].set_title(("input (" + deg + ")" if t == "none" else t) + sub, fontsize=9)
            ax[0, j].axis("off")
            ax[1, j].bar(range(256), hs.histogram(im), width=1, color="k")
            ax[1, j].set_xlim(0, 255)
            ax[1, j].set_yticks([])
        fig.tight_layout()
        fig.savefig(os.path.join(d, f"exp1_{deg}_{name}.png"), dpi=95)
        plt.close(fig)

    # ---- figure: the transformation functions T(r) ---------------------------
    name = "grace_hopper"
    r = np.arange(256)
    src = load_gray(degraded_path(name, "lowcontrast"), None)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for g in (0.4, 0.67, 1.0, 1.5, 2.5):
        ax.plot(r, it.gamma_transform(r, g), label=f"gamma {g}")
    ax.plot(r, it.percentile_stretch(np.clip(r, *np.percentile(src, [1, 99]))) * 0 +
            it.contrast_stretch(r, *np.percentile(src, [1, 99])), "k--", label="stretch (low-contrast img)")
    ax.plot(r, hs.equalization_mapping(src), "r:", lw=2, label="HE mapping (low-contrast img)")
    ax.set_xlabel("input r")
    ax.set_ylabel("output s = T(r)")
    ax.legend(fontsize=8)
    ax.set_title("Transformation functions")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "exp1_transfer_functions.png"), dpi=100)
    plt.close(fig)

    log_experiment("exp1", "intensity transforms vs HE", {"images": names, "methods": list(METHODS)},
                   "best by SSIM: " + ", ".join(f"{k}={v}" for k, v in best.items()))


if __name__ == "__main__":
    main()

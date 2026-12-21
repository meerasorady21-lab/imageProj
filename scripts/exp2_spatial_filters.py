"""Experiment 2 - mean vs median vs Gaussian filtering at several kernel
sizes for two noise types (Gaussian, salt-and-pepper), two levels each.

Measures noise removal (PSNR, SSIM) and edge preservation (correlation of
Sobel gradient magnitudes with the clean image). Development images only.
Outputs in results/exp2_spatial/
"""
import os
import time

import matplotlib.pyplot as plt
import numpy as np

from common import clean_path, load_split, log_experiment, out_dir, write_csv
from dip import degradations as dg
from dip import metrics as mt
from dip import spatial as sp
from dip.io_utils import load_gray, to_uint8

NOISES = {
    "gauss s=10": lambda f, r: dg.gaussian_noise(f, 10, r),
    "gauss s=25": lambda f, r: dg.gaussian_noise(f, 25, r),
    "s&p 5%": lambda f, r: dg.salt_and_pepper(f, 0.05, r),
    "s&p 20%": lambda f, r: dg.salt_and_pepper(f, 0.20, r),
}
FILTERS = {
    "mean": lambda f, k: sp.mean_filter(f, k),
    "median": lambda f, k: sp.median_filter(f, k),
    "gaussian": lambda f, k: sp.gaussian_filter(f, k),   # sigma = 0.3((k-1)/2-1)+0.8
}
SIZES = [3, 5, 7, 9]


def main():
    split = load_split()
    names = split["dev_clean"]
    d = out_dir("exp2_spatial")
    rng = np.random.default_rng(7)
    rows = []
    for name in names:
        ref = load_gray(clean_path(name), None)
        for nname, nfunc in NOISES.items():
            noisy = nfunc(ref, rng)
            rows.append({"image": name, "noise": nname, "filter": "none", "size": 0,
                         "PSNR": mt.psnr(ref, noisy), "SSIM": mt.ssim(ref, noisy),
                         "edge_pres": mt.edge_preservation(ref, noisy), "ms": 0.0})
            for fname, ffunc in FILTERS.items():
                for k in SIZES:
                    t0 = time.perf_counter()
                    out = to_uint8(ffunc(noisy, k))
                    ms = 1000 * (time.perf_counter() - t0)
                    rows.append({"image": name, "noise": nname, "filter": fname, "size": k,
                                 "PSNR": mt.psnr(ref, out), "SSIM": mt.ssim(ref, out),
                                 "edge_pres": mt.edge_preservation(ref, out), "ms": ms})
    write_csv(os.path.join(d, "exp2_all.csv"), rows)

    summary = []
    for nname in NOISES:
        for fname in ["none"] + list(FILTERS):
            for k in ([0] if fname == "none" else SIZES):
                sel = [r for r in rows if r["noise"] == nname and r["filter"] == fname and r["size"] == k]
                summary.append({"noise": nname, "filter": fname, "size": k,
                                "mean_PSNR": round(np.mean([r["PSNR"] for r in sel]), 2),
                                "mean_SSIM": round(np.mean([r["SSIM"] for r in sel]), 4),
                                "edge_preservation": round(np.mean([r["edge_pres"] for r in sel]), 4),
                                "mean_ms": round(np.mean([r["ms"] for r in sel]), 1)})
    write_csv(os.path.join(d, "exp2_summary.csv"), summary)
    best = {}
    for nname in NOISES:
        sel = [s for s in summary if s["noise"] == nname]
        b = max(sel, key=lambda s: s["mean_SSIM"])
        best[nname] = f"{b['filter']} {b['size']}x{b['size']}"
        print(f"\n== {nname} ==")
        for s in sel:
            print(f"  {s['filter']:<9}{s['size']:>2}  PSNR {s['mean_PSNR']:6.2f}  SSIM {s['mean_SSIM']:.4f}  "
                  f"edges {s['edge_preservation']:.3f}  {s['mean_ms']:7.1f} ms")

    # ---- curves -------------------------------------------------------------
    fig, ax = plt.subplots(3, len(NOISES), figsize=(4 * len(NOISES), 9.5), sharex=True)
    for j, nname in enumerate(NOISES):
        base = next(s for s in summary if s["noise"] == nname and s["filter"] == "none")
        for i, metric in enumerate(["mean_PSNR", "mean_SSIM", "edge_preservation"]):
            for fname, style in zip(FILTERS, ["o-", "s-", "^-"]):
                ys = [next(s[metric] for s in summary if s["noise"] == nname and s["filter"] == fname
                           and s["size"] == k) for k in SIZES]
                ax[i, j].plot(SIZES, ys, style, label=fname)
            ax[i, j].axhline(base[metric], color="gray", ls="--", label="noisy input")
            ax[i, j].set_ylabel(metric)
            ax[i, j].grid(alpha=0.3)
        ax[0, j].set_title(nname)
        ax[2, j].set_xlabel("kernel size")
    ax[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(d, "exp2_curves.png"), dpi=100)
    plt.close(fig)

    # ---- visual: zoomed crops around edges -------------------------------------
    name = "grace_hopper" if "grace_hopper" in names else names[0]
    ref = load_gray(clean_path(name), None)
    r = np.random.default_rng(11)
    cy, cx = ref.shape[0] // 2, ref.shape[1] // 2
    crop = (slice(cy - 80, cy + 80), slice(cx - 80, cx + 80))
    for nname in ("gauss s=25", "s&p 20%"):
        noisy = NOISES[nname](ref, r)
        fig, ax = plt.subplots(3, 5, figsize=(14, 8.6))
        for i, fname in enumerate(FILTERS):
            panels = [("noisy", noisy)] + [(f"{fname} {k}x{k}", to_uint8(FILTERS[fname](noisy, k))) for k in SIZES]
            for j, (t, im) in enumerate(panels):
                ax[i, j].imshow(im[crop], cmap="gray", vmin=0, vmax=255)
                ax[i, j].set_title(f"{t}\nPSNR {mt.psnr(ref, im):.1f} SSIM {mt.ssim(ref, im):.2f}", fontsize=8)
                ax[i, j].axis("off")
        fig.suptitle(f"{nname}: noise removal vs edge preservation (centre crop)")
        fig.tight_layout()
        fig.savefig(os.path.join(d, f"exp2_visual_{nname.replace(' ', '_').replace('%', 'pct').replace('&', 'and').replace('=', '')}.png"), dpi=95)
        plt.close(fig)

    log_experiment("exp2", "mean/median/gaussian x sizes x noise", {"sizes": SIZES, "noises": list(NOISES)},
                   "best by SSIM: " + ", ".join(f"{k}: {v}" for k, v in best.items()))


if __name__ == "__main__":
    main()

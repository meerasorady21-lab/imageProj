"""Image analysis on representative examples (spec section 2, bullet 2):
histograms, intensity ranges, pixel neighbourhoods and 4-/8-adjacency.

Outputs in results/exp0_analysis/
"""
import os

import matplotlib.pyplot as plt
import numpy as np

from common import clean_path, degraded_path, log_experiment, out_dir, real_path, write_csv
from dip import histogram as hs
from dip import pixel_relations as pr
from dip import spatial as sp
from dip.io_utils import load_gray

CASES = [
    ("clean: grace_hopper", clean_path("grace_hopper")),
    ("Gaussian noise", degraded_path("grace_hopper", "gauss")),
    ("salt & pepper", degraded_path("grace_hopper", "saltpepper")),
    ("uneven illumination", degraded_path("grace_hopper", "illum")),
    ("low contrast", degraded_path("grace_hopper", "lowcontrast")),
    ("low light + noise", degraded_path("grace_hopper", "lowlight_gauss")),
    ("real: page (uneven light)", real_path("page")),
    ("real: moon (low contrast)", real_path("moon")),
]


def main():
    d = out_dir("exp0_analysis")
    rows = []
    fig, ax = plt.subplots(len(CASES), 2, figsize=(10, 2.6 * len(CASES)),
                           gridspec_kw={"width_ratios": [1, 1.6]})
    for i, (title, path) in enumerate(CASES):
        img = load_gray(path, None)
        st = hs.histogram_stats(img)
        st["noise_sigma_est"] = sp.estimate_gaussian_noise_sigma(img)
        st["impulse_fraction"] = sp.impulse_noise_fraction(img)
        rows.append({"image": title, **{k: round(v, 3) for k, v in st.items()}})
        ax[i, 0].imshow(img, cmap="gray", vmin=0, vmax=255)
        ax[i, 0].set_title(title, fontsize=9)
        ax[i, 0].axis("off")
        ax[i, 1].bar(range(256), hs.histogram(img), width=1, color="k")
        ax[i, 1].set_xlim(0, 255)
        ax[i, 1].set_title(f"min={st['min']:.0f} max={st['max']:.0f} mean={st['mean']:.0f} "
                           f"std={st['std']:.0f}  1-99%: [{st['p1']:.0f},{st['p99']:.0f}]", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(d, "histograms.png"), dpi=100)
    plt.close(fig)
    write_csv(os.path.join(d, "intensity_statistics.csv"), rows)

    # ---- pixel neighbourhood: same 5x5 patch, clean vs noisy ----------------
    clean = load_gray(clean_path("grace_hopper"), None)
    sp_img = load_gray(degraded_path("grace_hopper", "saltpepper"), None)
    x, y = 200, 250
    with open(os.path.join(d, "neighbourhood_5x5.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"5x5 neighbourhood centred at (x={x}, y={y})\n\nclean:\n")
        fh.write(np.array2string(pr.neighborhood(clean, x, y, 5)))
        fh.write("\n\nsalt & pepper:\n")
        nb = pr.neighborhood(sp_img, x, y, 5)
        fh.write(np.array2string(nb))
        c3 = pr.neighborhood(sp_img, x, y, 3)
        fh.write(f"\n\n3x3 around centre, sorted: {sorted(c3.ravel().tolist())}"
                 f"\n -> median = {np.median(c3):.0f}, mean = {c3.mean():.1f}"
                 f"\n N4 coords of p: {pr.n4(x, y)}\n N8 coords of p: {pr.n8(x, y)}\n")

    # ---- 4- vs 8-adjacency: connected components of a thresholded image ---
    text = load_gray(real_path("page"), None)
    binary = text < np.percentile(text, 20)  # dark (ink) pixels, V = {1}
    lab4, n4c = pr.label_components(binary, 4)
    lab8, n8c = pr.label_components(binary, 8)
    # same threshold after removing the illumination (division by the LPF estimate)
    from dip.pipeline import illumination_estimate
    bg = illumination_estimate(text, 4.0)
    corrected = text * bg.mean() / np.maximum(bg, 0.05 * bg.max())
    binary_c = corrected < np.percentile(corrected, 20)
    _, n8c_corr = pr.label_components(binary_c, 8)
    fig, ax = plt.subplots(1, 4, figsize=(17, 4))
    ax[0].imshow(binary, cmap="gray")
    ax[0].set_title("binary (darkest 20%, V={1})")
    ax[1].imshow(lab4, cmap="nipy_spectral")
    ax[1].set_title(f"4-connected components: {n4c}")
    ax[2].imshow(lab8, cmap="nipy_spectral")
    ax[2].set_title(f"8-connected components: {n8c}")
    ax[3].imshow(binary_c, cmap="gray")
    ax[3].set_title(f"same threshold after illumination\ncorrection ({n8c_corr} 8-components)")
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "adjacency_4_vs_8.png"), dpi=100)
    plt.close(fig)

    # salt-and-pepper impulses: how many are isolated under 4 vs 8 adjacency
    salt = sp_img == 255
    _, s4 = pr.label_components(salt[:128, :128], 4)
    _, s8 = pr.label_components(salt[:128, :128], 8)
    summary = (f"page: {n4c} 4-components vs {n8c} 8-components; "
               f"salt pixels (128x128 crop): {s4} 4-components vs {s8} 8-components")
    with open(os.path.join(d, "adjacency_summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(summary + "\n8-adjacency merges diagonal touches, so it always gives <= components "
                 "than 4-adjacency. Isolated noise impulses form 1-pixel components under both.\n")
    print(summary)
    log_experiment("exp0", "histogram/range/neighbourhood/adjacency analysis", {"cases": len(CASES)}, summary)


if __name__ == "__main__":
    main()

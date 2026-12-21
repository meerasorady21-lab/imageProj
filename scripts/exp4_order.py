"""Experiment 4 - processing order + stage ablation, on DEVELOPMENT images.

Orders compared (every stage in 'auto' mode):
  O1 denoise -> illumination -> contrast -> sharpen     (denoise first)
  O2 contrast -> denoise -> illumination -> sharpen     (enhance then denoise)
  O3 illumination -> contrast -> sharpen -> denoise     (denoise last)
  O4 sharpen -> denoise -> contrast -> illumination     (sharpen first)
plus ablations of O1 that drop one stage each.

The best order (highest mean SSIM over all degradations) is frozen into
config/frozen_pipeline.json, which experiment 5 uses on the test set.
Outputs in results/exp4_order/
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np

from common import CONFIG, clean_path, degraded_path, load_split, log_experiment, out_dir, write_csv
from dip import metrics as mt
from dip import pipeline as pl
from dip.io_utils import load_gray

ORDERS = {
    "O1 denoise>illum>contrast>sharpen": ["denoise", "illumination", "contrast", "sharpen"],
    "O2 contrast>denoise>illum>sharpen": ["contrast", "denoise", "illumination", "sharpen"],
    "O3 illum>contrast>sharpen>denoise": ["illumination", "contrast", "sharpen", "denoise"],
    "O4 sharpen>denoise>contrast>illum": ["sharpen", "denoise", "contrast", "illumination"],
}
# variants of O1 (same order, one setting changed) - suggested by experiments 1-3
O1 = ["denoise", "illumination", "contrast", "sharpen"]
VARIANTS = {
    "O1 + dark: gamma only": {"contrast": {"dark_method": "gamma"}},
    "O1 + stretch 0.5-99.5%": {"contrast": {"low_pct": 0.5, "high_pct": 99.5}},
    "O1 + sharpen HFE D0=40 b=2": {"sharpen": {"method_if_blurred": "hfe", "d0": 40.0, "hfe_b": 2.0}},
    "O1 + Laplacian c=1.0": {"sharpen": {"amount": 1.0}},
}
ABLATIONS = {
    "O1 without denoise": ["illumination", "contrast", "sharpen"],
    "O1 without illumination": ["denoise", "contrast", "sharpen"],
    "O1 without contrast": ["denoise", "illumination", "sharpen"],
    "O1 without sharpen": ["denoise", "illumination", "contrast"],
}


CANDIDATES = {**{k: {"order": v} for k, v in ORDERS.items()},
              **{k: {"order": O1, **v} for k, v in VARIANTS.items()},
              **{k: {"order": v} for k, v in ABLATIONS.items()}}


def deep_merge(a, b):
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in a.items()}
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = v
    return out


def evaluate(names, recipes, candidates, rows):
    for name in names:
        ref = load_gray(clean_path(name), None)
        for rec in recipes:
            src = load_gray(degraded_path(name, rec), None)
            for oname, conf in candidates.items():
                out, rep = pl.run(src, conf)
                rows.append({"image": name, "degradation": rec, "order": oname,
                             "PSNR": mt.psnr(ref, out), "SSIM": mt.ssim(ref, out),
                             "ms": rep["timing_ms"]["total"],
                             "decisions": "; ".join(f"{k}:{v['method']}" for k, v in rep["decisions"].items())})


def main():
    split = load_split()
    names = split["dev_clean"]
    recipes = split["recipes"]
    d = out_dir("exp4_order")
    rows = []
    for name in names:
        ref = load_gray(clean_path(name), None)
        for rec in recipes:
            src = load_gray(degraded_path(name, rec), None)
            rows.append({"image": name, "degradation": rec, "order": "no processing",
                         "PSNR": mt.psnr(ref, src), "SSIM": mt.ssim(ref, src), "ms": 0})
    evaluate(names, recipes, CANDIDATES, rows)

    # pass 2: combine every O1 variant that improved mean SSIM over plain O1
    def mean_ssim(lab):
        return np.mean([r["SSIM"] for r in rows if r["order"] == lab])
    base = mean_ssim("O1 denoise>illum>contrast>sharpen")
    good = [k for k in VARIANTS if mean_ssim(k) > base + 1e-4]
    print("variants that improved O1:", good)
    if len(good) >= 2:
        combo = {"order": O1}
        for k in good:
            combo = deep_merge(combo, VARIANTS[k])
        CANDIDATES["O1 + all improving variants"] = combo
        VARIANTS["O1 + all improving variants"] = combo
        evaluate(names, recipes, {"O1 + all improving variants": combo}, rows)
    write_csv(os.path.join(d, "exp4_all.csv"), rows)

    labels = ["no processing"] + list(CANDIDATES)
    table = []
    for lab in labels:
        entry = {"order": lab}
        for rec in recipes:
            sel = [r for r in rows if r["order"] == lab and r["degradation"] == rec]
            entry[f"{rec}_SSIM"] = round(np.mean([r["SSIM"] for r in sel]), 4)
        sel = [r for r in rows if r["order"] == lab]
        entry["mean_SSIM"] = round(np.mean([r["SSIM"] for r in sel]), 4)
        entry["mean_PSNR"] = round(np.mean([r["PSNR"] for r in sel]), 2)
        entry["mean_ms"] = round(np.mean([r["ms"] for r in sel]), 1)
        table.append(entry)
    write_csv(os.path.join(d, "exp4_summary.csv"), table)
    for t in table:
        print(f"{t['order']:<36} SSIM {t['mean_SSIM']:.4f}  PSNR {t['mean_PSNR']:6.2f}  {t['mean_ms']:7.1f} ms")

    best = max((t for t in table if t["order"] in ORDERS or t["order"] in VARIANTS),
               key=lambda t: t["mean_SSIM"])
    frozen = pl.merge_config(CANDIDATES[best["order"]])
    os.makedirs(CONFIG, exist_ok=True)
    with open(os.path.join(CONFIG, "frozen_pipeline.json"), "w", encoding="utf-8") as fh:
        json.dump({"selected_by": "exp4_order.py on development images (max mean SSIM)",
                   "selected_order": best["order"], "config": frozen}, fh, indent=2)
    print("\nfrozen:", best["order"])

    # heat-map style figure
    fig, ax = plt.subplots(figsize=(13, 0.55 * len(table) + 1.5))
    mat = np.array([[t[f"{r}_SSIM"] for r in recipes] for t in table])
    im = ax.imshow(mat, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(recipes)), recipes, rotation=20)
    ax.set_yticks(range(len(table)), [t["order"] for t in table])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=7,
                    color="w" if mat[i, j] < mat.mean() else "k")
    fig.colorbar(im, label="mean SSIM (dev)")
    ax.set_title("Experiment 4: processing order and stage ablation (mean SSIM per degradation)")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "exp4_order_heatmap.png"), dpi=100)
    plt.close(fig)

    # visual of the orders on one combined case
    name = "grace_hopper" if "grace_hopper" in names else names[0]
    ref = load_gray(clean_path(name), None)
    src = load_gray(degraded_path(name, "lowlight_gauss"), None)
    fig, ax = plt.subplots(1, 6, figsize=(20, 4))
    panels = [("clean", ref), ("input: low light + noise", src)]
    for oname, order in ORDERS.items():
        panels.append((oname, pl.run(src, {"order": order})[0]))
    for a, (t, im) in zip(ax, panels):
        a.imshow(im, cmap="gray", vmin=0, vmax=255)
        a.set_title(t + ("" if t == "clean" else f"\nSSIM {mt.ssim(ref, im):.3f}"), fontsize=8)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "exp4_orders_visual.png"), dpi=90)
    plt.close(fig)

    log_experiment("exp4", "processing order + ablation (dev)", {"orders": ORDERS},
                   f"selected {best['order']} mean SSIM {best['mean_SSIM']}")


if __name__ == "__main__":
    main()

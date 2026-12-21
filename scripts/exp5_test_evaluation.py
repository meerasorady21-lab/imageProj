"""Experiment 5 - evaluate the FROZEN pipeline on the held-out test images.

* test images with a clean reference: PSNR / SSIM before and after, runtime
* failure cases: the cases where SSIM decreased most
* real test images (no reference): documented no-reference criteria
  (brightness, dynamic range, entropy, estimated noise, clipping) + a
  visual check-list - NOT invented reference scores.
Intermediate outputs of representative cases are saved.
Outputs in results/exp5_test/
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np

from common import CONFIG, clean_path, degraded_path, load_split, log_experiment, out_dir, real_path, write_csv
from dip import histogram as hs
from dip import metrics as mt
from dip import pipeline as pl
from dip import spatial as sp
from dip.io_utils import load_gray


def no_ref_stats(img):
    st = hs.histogram_stats(img)
    return {"mean": round(st["mean"], 1), "range_1_99": round(st["dynamic_range_1_99"], 1),
            "entropy": round(st["entropy_bits"], 3),
            "noise_sigma_est": round(sp.estimate_gaussian_noise_sigma(img), 2),
            "clipped_%": round(100 * float(((img == 0) | (img == 255)).mean()), 2)}


def main():
    split = load_split()
    with open(os.path.join(CONFIG, "frozen_pipeline.json"), encoding="utf-8") as fh:
        frozen = json.load(fh)
    cfg = frozen["config"]
    d = out_dir("exp5_test")
    inter = out_dir("exp5_test", "pipeline_outputs")

    rows = []
    for name in split["test_clean"]:
        ref = load_gray(clean_path(name), None)
        for rec in split["recipes"]:
            src = load_gray(degraded_path(name, rec), None)
            out, rep = pl.run(src, cfg)
            rows.append({"image": name, "degradation": rec,
                         "PSNR_in": round(mt.psnr(ref, src), 2), "PSNR_out": round(mt.psnr(ref, out), 2),
                         "SSIM_in": round(mt.ssim(ref, src), 4), "SSIM_out": round(mt.ssim(ref, out), 4),
                         "MSE_out": round(mt.mse(ref, out), 1), "runtime_ms": rep["timing_ms"]["total"],
                         "decisions": "; ".join(f"{k}:{v['method']}" for k, v in rep["decisions"].items())})
            rows[-1]["dSSIM"] = round(rows[-1]["SSIM_out"] - rows[-1]["SSIM_in"], 4)
            rows[-1]["dPSNR"] = round(rows[-1]["PSNR_out"] - rows[-1]["PSNR_in"], 2)
    write_csv(os.path.join(d, "exp5_test_all.csv"), rows)

    per_deg = []
    for rec in split["recipes"]:
        sel = [r for r in rows if r["degradation"] == rec]
        per_deg.append({"degradation": rec,
                        "PSNR_in": round(np.mean([r["PSNR_in"] for r in sel]), 2),
                        "PSNR_out": round(np.mean([r["PSNR_out"] for r in sel]), 2),
                        "SSIM_in": round(np.mean([r["SSIM_in"] for r in sel]), 4),
                        "SSIM_out": round(np.mean([r["SSIM_out"] for r in sel]), 4),
                        "improved_(SSIM)": f"{sum(r['dSSIM'] > 0.005 for r in sel)}/{len(sel)}",
                        "worse_(SSIM)": f"{sum(r['dSSIM'] < -0.005 for r in sel)}/{len(sel)}",
                        "runtime_ms": round(np.mean([r["runtime_ms"] for r in sel]), 1)})
    per_deg.append({"degradation": "ALL",
                    "PSNR_in": round(np.mean([r["PSNR_in"] for r in rows]), 2),
                    "PSNR_out": round(np.mean([r["PSNR_out"] for r in rows]), 2),
                    "SSIM_in": round(np.mean([r["SSIM_in"] for r in rows]), 4),
                    "SSIM_out": round(np.mean([r["SSIM_out"] for r in rows]), 4),
                    "improved_(SSIM)": f"{sum(r['dSSIM'] > 0.005 for r in rows)}/{len(rows)}",
                    "worse_(SSIM)": f"{sum(r['dSSIM'] < -0.005 for r in rows)}/{len(rows)}",
                    "runtime_ms": round(np.mean([r["runtime_ms"] for r in rows]), 1)})
    write_csv(os.path.join(d, "exp5_test_summary.csv"), per_deg)
    for p in per_deg:
        print(f"{p['degradation']:<15} PSNR {p['PSNR_in']:6.2f} -> {p['PSNR_out']:6.2f}   SSIM {p['SSIM_in']:.3f} -> "
              f"{p['SSIM_out']:.3f}   better {p['improved_(SSIM)']}, worse {p['worse_(SSIM)']}, {p['runtime_ms']} ms")

    # ---- failure cases -------------------------------------------------------
    worst = sorted(rows, key=lambda r: r["dSSIM"])[:4]
    write_csv(os.path.join(d, "exp5_failure_cases.csv"), worst)
    fig, ax = plt.subplots(len(worst), 3, figsize=(11, 3.6 * len(worst)))
    for i, r in enumerate(worst):
        ref = load_gray(clean_path(r["image"]), None)
        src = load_gray(degraded_path(r["image"], r["degradation"]), None)
        out, _ = pl.run(src, cfg)
        for j, (t, im) in enumerate([("clean", ref), (f"input {r['degradation']}  SSIM {r['SSIM_in']:.3f}", src),
                                     (f"output  SSIM {r['SSIM_out']:.3f}", out)]):
            ax[i, j].imshow(im, cmap="gray", vmin=0, vmax=255)
            ax[i, j].set_title(f"{r['image']}: {t}", fontsize=8)
            ax[i, j].axis("off")
        ax[i, 2].text(0, -0.08, r["decisions"], transform=ax[i, 2].transAxes, fontsize=6, va="top")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "exp5_failure_cases.png"), dpi=90)
    plt.close(fig)

    # ---- before/after grid for each degradation on one test image -----------
    name = split["test_clean"][0]
    for name in split["test_clean"][:3]:
        ref = load_gray(clean_path(name), None)
        recs = split["recipes"]
        fig, ax = plt.subplots(2, len(recs), figsize=(2.6 * len(recs), 5.6))
        for j, rec in enumerate(recs):
            src = load_gray(degraded_path(name, rec), None)
            out, _ = pl.run(src, cfg)
            ax[0, j].imshow(src, cmap="gray", vmin=0, vmax=255)
            ax[0, j].set_title(f"{rec}\nSSIM {mt.ssim(ref, src):.3f}", fontsize=8)
            ax[1, j].imshow(out, cmap="gray", vmin=0, vmax=255)
            ax[1, j].set_title(f"output\nSSIM {mt.ssim(ref, out):.3f}", fontsize=8)
            ax[0, j].axis("off")
            ax[1, j].axis("off")
        fig.tight_layout()
        fig.savefig(os.path.join(d, f"exp5_before_after_{name}.png"), dpi=90)
        plt.close(fig)

    # ---- intermediate outputs for representative cases ----------------------
    reps = [(split["test_clean"][0], "lowlight_gauss"), (split["test_clean"][1], "illum_sp")]
    docs = [n for n in split["test_clean"] if n.startswith("doc_")]
    if docs:
        reps.append((docs[0], "illum"))
    for name, rec in reps:
        out, rep = pl.run(load_gray(degraded_path(name, rec), None), cfg)
        pl.save_run(rep, out, inter, f"{name}__{rec}")

    # ---- real test images (no reference) ------------------------------------
    real_rows = []
    fig, ax = plt.subplots(len(split["test_real"]), 2, figsize=(9, 4 * len(split["test_real"])), squeeze=False)
    for i, name in enumerate(split["test_real"]):
        src = load_gray(real_path(name), None)
        out, rep = pl.run(src, cfg)
        pl.save_run(rep, out, inter, f"real_{name}")
        b, a = no_ref_stats(src), no_ref_stats(out)
        real_rows.append({"image": name, **{f"{k}_before": v for k, v in b.items()},
                          **{f"{k}_after": v for k, v in a.items()},
                          "runtime_ms": rep["timing_ms"]["total"],
                          "decisions": "; ".join(f"{k}:{v['method']}" for k, v in rep["decisions"].items())})
        ax[i, 0].imshow(src, cmap="gray", vmin=0, vmax=255)
        ax[i, 0].set_title(f"{name} (real, input)")
        ax[i, 1].imshow(out, cmap="gray", vmin=0, vmax=255)
        ax[i, 1].set_title("pipeline output")
        ax[i, 0].axis("off")
        ax[i, 1].axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "exp5_real_test_images.png"), dpi=90)
    plt.close(fig)
    write_csv(os.path.join(d, "exp5_real_noref.csv"), real_rows)
    for r in real_rows:
        print(r["image"], r["decisions"], "| range", r["range_1_99_before"], "->", r["range_1_99_after"],
              "| noise", r["noise_sigma_est_before"], "->", r["noise_sigma_est_after"],
              "| clipped%", r["clipped_%_before"], "->", r["clipped_%_after"])

    allrow = per_deg[-1]
    log_experiment("exp5", "frozen pipeline on held-out test set", {"order": cfg["order"]},
                   f"PSNR {allrow['PSNR_in']}->{allrow['PSNR_out']}, SSIM {allrow['SSIM_in']}->{allrow['SSIM_out']}, "
                   f"better {allrow['improved_(SSIM)']}, worse {allrow['worse_(SSIM)']}")


if __name__ == "__main__":
    main()

"""The enhancement / restoration pipeline.

Stages (default order, justified in experiment 4):
    1. denoise       - median (impulse noise) or Gaussian (Gaussian noise)
    2. illumination  - estimate the illumination with a very-low-cutoff
                       Gaussian low-pass filter (frequency domain) and divide
                       it out (shading correction by division/multiplication,
                       'Image Operations' slides)
    3. contrast      - gamma and/or contrast stretching (or histogram eq.)
    4. sharpen       - Laplacian sharpening  g = f - c * del^2 f

Every stage can be 'auto' (decided from measurements of the image), a
fixed method, or 'none'. Every decision is written to `report["decisions"]`
together with the measurement that caused it, so the result can be
explained.
"""
from __future__ import annotations

import copy
import json
import os
import time

import numpy as np

from . import frequency as fq
from . import histogram as hs
from . import intensity as it
from . import spatial as sp
from .io_utils import save_gray, scale_to_range, to_uint8

DEFAULT_CONFIG = {
    "order": ["denoise", "illumination", "contrast", "sharpen"],
    "pad_mode": "replicate",
    "denoise": {
        "method": "auto",            # auto | none | mean | median | gaussian | glpf
        "size": 3,                   # kernel size for mean / median / gaussian
        "sigma": 0.0,                # Gaussian sigma (0 -> derived from size)
        "d0": 60.0,                  # cutoff for the frequency-domain option
        "impulse_threshold": 0.004,  # auto: impulse fraction above -> median
        "noise_sigma_threshold": 6.0  # auto: estimated sigma above -> gaussian
    },
    "illumination": {
        "method": "auto",            # auto | none | divide
        "d0": 4.0,                   # Gaussian LPF cutoff used to estimate i(x,y)
        "strength": 1.0,             # 0..1, fraction of the shading removed
        "nu_min": 0.42,              # auto: apply when nu_min < non-uniformity < nu_max
        "nu_max": 1.0,
        "background_fraction_min": 0.45,  # ... and >= 45% pixels lie near the background
        "paper_min": 180.0           # ... and the best-lit background (P90 of i) is bright paper
    },
    "contrast": {
        "method": "auto",            # auto | none | stretch | gamma | gamma_stretch | equalize
        "gamma": 0.0,                # 0 -> automatic gamma
        "low_pct": 1.0,
        "high_pct": 99.0,
        "dark_mean_threshold": 85.0,     # dark = mean below this ...
        "dark_method": "gamma_stretch",  # what auto does for dark images (chosen in exp4)
        "range_threshold": 120.0         # ... act only if the 1-99% range is below this
                                         # (dev set: clean >= 154, low contrast / low light <= 96)
    },
    "sharpen": {
        "method": "auto",            # auto | none | laplacian | hfe
        "method_if_blurred": "laplacian",  # what auto applies when blur is detected (exp4)
        "amount": 0.6,               # c in g = f - c del^2 f
        "d0": 40.0, "hfe_a": 1.0, "hfe_b": 0.8,
        "max_noise_sigma": 4.0,      # auto: do not sharpen noisy images (measured on the INPUT)
        "hf_ratio_threshold": 0.002  # auto: sharpen when the INPUT has little HF energy
                                     # (dev set: blurred 0-0.0029, clean mostly > 0.002)
    },
}


def merge_config(user: dict | None) -> dict:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    for k, v in (user or {}).items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k].update(v)
        else:
            cfg[k] = v
    return cfg


def high_frequency_ratio(img: np.ndarray) -> float:
    """Share of spectral energy (DC excluded) beyond D > min(M,N)/4.
    Blurred images have very little energy at high frequencies."""
    F = np.abs(fq.centered_dft(img)) ** 2
    d = fq.distance_grid(F.shape)
    F[d == 0] = 0
    total = F.sum()
    return float(F[d > min(F.shape) / 4].sum() / total) if total > 0 else 0.0


def illumination_estimate(img, d0, pad_mode="reflect"):
    """i(x,y) ~ very smooth version of f: Gaussian low-pass filter with a
    tiny cutoff keeps only the slowly varying illumination component."""
    return fq.filter_image(img, d0, "gaussian", "low", pad_mode=pad_mode)


def nonuniformity(bg: np.ndarray) -> float:
    """(P95 - P5) / mean of the illumination estimate: 0 for flat lighting."""
    p5, p95 = np.percentile(bg, [5, 95])
    return float((p95 - p5) / max(bg.mean(), 1e-6))


def background_fraction(f: np.ndarray, bg: np.ndarray) -> float:
    """Fraction of pixels within +-10% of the local background estimate.
    High for documents / microscopy (a uniform 'paper' with sparse objects),
    low for natural scenes whose large objects ARE the low frequencies."""
    return float((np.abs(f / np.maximum(bg, 1.0) - 1.0) < 0.1).mean())


# ----------------------------------------------------------------------------
# Stages. Each returns (new_image, decision_dict)
# ----------------------------------------------------------------------------
def stage_denoise(f, c, pad_mode, ctx):
    method = c["method"]
    info = {}
    if method == "auto":
        imp = sp.impulse_noise_fraction(f)
        sig = sp.estimate_gaussian_noise_sigma(f)
        info.update(impulse_fraction=round(imp, 5), noise_sigma_est=round(sig, 2))
        if imp > c["impulse_threshold"]:
            # exp2: 3x3 median gives the best SSIM up to 20% density; 5x5 only
            # pays off (in PSNR) for very dense impulse noise
            method, size = "median", (3 if imp < 0.15 else 5)
            info["reason"] = f"impulse fraction {imp:.4f} > {c['impulse_threshold']} -> salt-and-pepper -> median {size}x{size}"
        elif sig > c["noise_sigma_threshold"]:
            method = "gaussian"
            # exp2: sigma ~10 -> 3x3 best, sigma ~25 -> 5x5/7x7 best
            size = 3 if sig < 10 else (5 if sig < 18 else 7)
            info["reason"] = f"noise sigma ~{sig:.1f} > {c['noise_sigma_threshold']} -> Gaussian {size}x{size}"
        else:
            info["reason"] = f"impulse {imp:.4f}, sigma ~{sig:.1f}: no significant noise -> skip"
            return f, {**info, "method": "none"}
    else:
        size = int(c["size"])
    if method == "none":
        return f, {**info, "method": "none"}
    if method == "mean":
        g = sp.mean_filter(f, size, pad_mode)
    elif method == "median":
        g = sp.median_filter(f, size, pad_mode)
    elif method == "gaussian":
        g = sp.gaussian_filter(f, size, c.get("sigma") or None, pad_mode)
    elif method == "glpf":
        g = fq.filter_image(f, c["d0"], "gaussian", "low")
        size = None
    else:
        raise ValueError(method)
    return g, {**info, "method": method, "size": size}


def stage_illumination(f, c, pad_mode, ctx):
    bg = illumination_estimate(f, c["d0"])
    bg = np.maximum(bg, 0.05 * max(bg.max(), 1.0))  # avoid dividing by ~0
    nu = nonuniformity(bg)
    bf = background_fraction(f, bg)
    paper = float(np.percentile(bg, 90))
    info = {"nonuniformity": round(nu, 3), "background_fraction": round(bf, 3), "paper_level": round(paper, 1)}
    method = c["method"]
    if method == "auto":
        # Rule tuned on the development set (experiment 1 / docs/EXPERIMENT_LOG.md):
        # natural scenes have nu > 1 even when evenly lit (their big objects are the
        # low frequencies), so dividing would erase real content -> only correct
        # images with a uniform background and a moderate shading.
        # Second run of exp4: false positives (microscopy, compressed natural
        # images) cost up to -0.5 SSIM, true positives gain a little -> the
        # detector must be strict: a document is bright paper with dark ink.
        if (c["nu_min"] < nu < c["nu_max"] and bf >= c["background_fraction_min"]
                and paper >= c["paper_min"]):
            method = "divide"
            info["reason"] = (f"non-uniformity {nu:.2f} in ({c['nu_min']}, {c['nu_max']}), {bf:.0%} background-like "
                              f"pixels, bright paper ({paper:.0f}) -> shaded document -> divide by i(x,y)")
        else:
            why = ("lighting is flat" if nu <= c["nu_min"] else
                   "low-frequency content is scene structure, not lighting" if nu >= c["nu_max"] else
                   "too few background-like pixels" if bf < c["background_fraction_min"] else
                   f"background not bright paper ({paper:.0f} < {c['paper_min']})")
            info["reason"] = f"non-uniformity {nu:.2f}, background {bf:.0%}: {why} -> skip"
            return f, {**info, "method": "none"}, bg
    if method == "none":
        return f, {**info, "method": "none"}, bg
    # g = f * (i_ref / i)^strength, i_ref = best-lit level (P95 of i), so the
    # paper everywhere gets the brightness it has where the light is best
    gain = np.power(np.percentile(bg, 95) / bg, c["strength"])
    return f * gain, {**info, "method": "divide", "strength": c["strength"]}, bg


def stage_contrast(f, c, pad_mode, ctx):
    method = c["method"]
    stats = hs.histogram_stats(to_uint8(f))
    info = {"mean": round(stats["mean"], 1), "range_1_99": round(stats["dynamic_range_1_99"], 1)}
    if method == "auto":
        rng = stats["dynamic_range_1_99"]
        if rng >= c["range_threshold"]:
            # a low mean alone is not a degradation (e.g. a night scene or a
            # black background): only a narrow histogram is
            info["reason"] = f"1-99% range {rng:.0f} >= {c['range_threshold']}: histogram spans the gray scale -> skip"
            return f, {**info, "method": "none"}
        if stats["mean"] < c["dark_mean_threshold"]:
            method = c.get("dark_method", "gamma_stretch")
            info["reason"] = (f"narrow range {rng:.0f} and dark (mean {stats['mean']:.0f}) -> gamma < 1"
                              + (" then stretch" if method == "gamma_stretch" else ""))
        else:
            method = "stretch"
            info["reason"] = f"narrow range {rng:.0f} < {c['range_threshold']} (low contrast) -> stretch"
    if method == "none":
        return f, {**info, "method": "none"}
    if method == "stretch":
        return it.percentile_stretch(f, c["low_pct"], c["high_pct"]), {**info, "method": method}
    if method in ("gamma", "gamma_stretch"):
        u8 = to_uint8(f)
        g_val = c["gamma"] if c["gamma"] else it.auto_gamma(u8)
        g = it.gamma_transform(u8, g_val)
        if method == "gamma_stretch":
            g = it.percentile_stretch(g, c["low_pct"], c["high_pct"])
        return g, {**info, "method": method, "gamma": round(g_val, 3)}
    if method == "equalize":
        return hs.equalize(to_uint8(f)), {**info, "method": method}
    raise ValueError(method)


def stage_sharpen(f, c, pad_mode, ctx):
    method = c["method"]
    info = {}
    if method == "auto":
        # Measured on the INPUT image: after denoising every image has little
        # high-frequency energy, so a blur test there would mistake 'smoothed'
        # for 'blurred' and sharpen the residual noise (found in experiment 4).
        sig, hfr = ctx["input_noise_sigma"], ctx["input_hf_ratio"]
        info.update(input_noise_sigma=round(sig, 2), input_hf_ratio=round(hfr, 4))
        if sig > c["max_noise_sigma"]:
            info["reason"] = f"input noise ~{sig:.1f} > {c['max_noise_sigma']}: sharpening would amplify it -> skip"
            return f, {**info, "method": "none"}
        if hfr >= c["hf_ratio_threshold"]:
            info["reason"] = f"high-frequency ratio {hfr:.3f} >= {c['hf_ratio_threshold']}: not blurred -> skip"
            return f, {**info, "method": "none"}
        method = c.get("method_if_blurred", "laplacian")
        info["reason"] = (f"low HF energy {hfr:.3f} and low noise -> "
                          + ("Laplacian sharpening" if method == "laplacian" else "high-frequency emphasis"))
    if method == "none":
        return f, {**info, "method": "none"}
    if method == "laplacian":
        return sp.laplacian_sharpen(f, c["amount"], "4", pad_mode), {**info, "method": method, "amount": c["amount"]}
    if method == "hfe":
        g, _, _ = fq.apply_filter(f, fq.high_frequency_emphasis, c["d0"], "reflect",
                                  a=c["hfe_a"], b=c["hfe_b"], kind="gaussian")
        return g, {**info, "method": method}
    raise ValueError(method)


STAGES = {"denoise": stage_denoise, "illumination": stage_illumination,
          "contrast": stage_contrast, "sharpen": stage_sharpen}


def run(img: np.ndarray, config: dict | None = None) -> tuple[np.ndarray, dict]:
    """Run the pipeline. Returns (final uint8 image, report).
    report["intermediate"] holds the uint8 output of every stage."""
    cfg = merge_config(config)
    f = np.asarray(img, dtype=np.float64)
    report = {"config": cfg, "decisions": {}, "timing_ms": {}, "intermediate": {"0_input": to_uint8(f)}}
    t_all = time.perf_counter()
    # analysis of the input image, done once before any processing
    ctx = {"input_noise_sigma": sp.estimate_gaussian_noise_sigma(f),
           "input_hf_ratio": high_frequency_ratio(f)}
    report["input_analysis"] = {k: round(v, 4) for k, v in ctx.items()}
    for i, name in enumerate(cfg["order"], start=1):
        t0 = time.perf_counter()
        out = STAGES[name](f, cfg[name], cfg["pad_mode"], ctx)
        if name == "illumination":
            f, dec, bg = out
            report["intermediate"][f"{i}_{name}_estimate"] = to_uint8(scale_to_range(bg))
        else:
            f, dec = out
        f = np.clip(f, 0, 255)  # keep a valid gray-level range between stages
        report["decisions"][name] = dec
        report["timing_ms"][name] = round(1000 * (time.perf_counter() - t0), 2)
        report["intermediate"][f"{i}_{name}"] = to_uint8(f)
    report["timing_ms"]["total"] = round(1000 * (time.perf_counter() - t_all), 2)
    return to_uint8(f), report


def save_run(report: dict, final: np.ndarray, out_dir: str, stem: str) -> None:
    """Save every intermediate image, the final result and a JSON log."""
    os.makedirs(out_dir, exist_ok=True)
    for key, im in report["intermediate"].items():
        save_gray(im, os.path.join(out_dir, f"{stem}_{key}.png"))
    save_gray(final, os.path.join(out_dir, f"{stem}_final.png"))
    log = {k: v for k, v in report.items() if k != "intermediate"}
    with open(os.path.join(out_dir, f"{stem}_log.json"), "w", encoding="utf-8") as fh:
        json.dump(log, fh, indent=2)

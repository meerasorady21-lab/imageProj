"""Command-line pipeline: enhance / restore any image.

Examples
--------
  # automatic (frozen) pipeline, saves every intermediate stage
  python run_pipeline.py photo.jpg

  # force the methods and parameters
  python run_pipeline.py photo.jpg --denoise median --size 5 --contrast gamma --gamma 0.6 --sharpen none

  # compare with a clean reference (prints MSE / PSNR / SSIM)
  python run_pipeline.py noisy.png --reference clean.png

  # process a whole folder
  python run_pipeline.py my_photos/ --out outputs/batch
"""
import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

from dip import metrics as mt  # noqa: E402
from dip import pipeline as pl  # noqa: E402
from dip.io_utils import load_gray  # noqa: E402

FROZEN = os.path.join(ROOT, "config", "frozen_pipeline.json")


def build_config(args):
    cfg = {}
    if os.path.exists(FROZEN) and not args.default_config:
        with open(FROZEN, encoding="utf-8") as fh:
            cfg = json.load(fh)["config"]
    cfg = pl.merge_config(cfg)
    if args.order:
        cfg["order"] = args.order.split(",")
    if args.pad:
        cfg["pad_mode"] = args.pad
    if args.denoise:
        cfg["denoise"]["method"] = args.denoise
    if args.size:
        cfg["denoise"]["size"] = args.size
    if args.denoise_d0:
        cfg["denoise"]["d0"] = args.denoise_d0
    if args.illumination:
        cfg["illumination"]["method"] = args.illumination
    if args.illum_d0:
        cfg["illumination"]["d0"] = args.illum_d0
    if args.contrast:
        cfg["contrast"]["method"] = args.contrast
    if args.gamma:
        cfg["contrast"]["gamma"] = args.gamma
    if args.sharpen:
        cfg["sharpen"]["method"] = args.sharpen
    if args.amount is not None:
        cfg["sharpen"]["amount"] = args.amount
    return cfg


def main():
    ap = argparse.ArgumentParser(description="Robust image enhancement and restoration pipeline")
    ap.add_argument("input", help="image file or folder")
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs"), help="output folder")
    ap.add_argument("--reference", help="clean reference image (to compute MSE/PSNR/SSIM)")
    ap.add_argument("--default-config", action="store_true", help="ignore config/frozen_pipeline.json")
    ap.add_argument("--order", help="comma separated, e.g. denoise,illumination,contrast,sharpen")
    ap.add_argument("--pad", choices=["zero", "replicate", "wrap", "reflect"], help="border handling")
    ap.add_argument("--denoise", choices=["auto", "none", "mean", "median", "gaussian", "glpf"])
    ap.add_argument("--size", type=int, help="kernel size for mean/median/gaussian (odd)")
    ap.add_argument("--denoise-d0", type=float, help="cutoff D0 for the frequency-domain denoiser")
    ap.add_argument("--illumination", choices=["auto", "none", "divide"])
    ap.add_argument("--illum-d0", type=float, help="cutoff D0 of the illumination estimate")
    ap.add_argument("--contrast", choices=["auto", "none", "stretch", "gamma", "gamma_stretch", "equalize"])
    ap.add_argument("--gamma", type=float, help="gamma value (0 = automatic)")
    ap.add_argument("--sharpen", choices=["auto", "none", "laplacian", "hfe"])
    ap.add_argument("--amount", type=float, help="Laplacian sharpening strength c")
    ap.add_argument("--max-side", type=int, default=512, help="resize longest side (0 = keep size)")
    args = ap.parse_args()

    cfg = build_config(args)
    if os.path.isdir(args.input):
        files = sorted(f for ext in ("png", "jpg", "jpeg", "bmp", "tif", "tiff")
                       for f in glob.glob(os.path.join(args.input, f"*.{ext}")))
    else:
        files = [args.input]
    for path in files:
        stem = os.path.splitext(os.path.basename(path))[0]
        img = load_gray(path, args.max_side or None)
        out, rep = pl.run(img, cfg)
        pl.save_run(rep, out, os.path.join(args.out, stem), stem)
        print(f"\n{path}  ({img.shape[1]}x{img.shape[0]})  -> {os.path.join(args.out, stem)}")
        for stage, dec in rep["decisions"].items():
            print(f"  {stage:<13}{dec['method']:<14}{dec.get('reason', '')}")
        print(f"  time: {rep['timing_ms']['total']:.0f} ms")
        if args.reference:
            ref = load_gray(args.reference, args.max_side or None)
            if ref.shape == img.shape:
                print("  input :", {k: round(v, 4) for k, v in mt.all_metrics(ref, img).items()})
                print("  output:", {k: round(v, 4) for k, v in mt.all_metrics(ref, out).items()})
            else:
                print("  reference has a different size - metrics skipped")


if __name__ == "__main__":
    main()

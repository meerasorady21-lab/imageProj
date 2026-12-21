"""Build the image dataset.

1. Collect the source images:
     - built-in sample images that ship with scikit-image / Matplotlib
       (public-domain or freely licensed; provenance written to provenance.csv)
     - YOUR OWN photos placed in dataset/source/user_clean (good-quality photos
       to be degraded) and dataset/source/user_real (photos that are already
       degraded: low light, uneven lighting, noisy, blurred).
2. Convert to 8-bit grayscale, longest side <= 512 px.
3. Generate controlled degradations from every clean reference with a fixed
   random seed (Gaussian noise, salt & pepper, uneven illumination, blur,
   low contrast and combinations).
4. Freeze a train/test split: 10 images are reserved for final testing.

Run:  python scripts/build_dataset.py            (keeps an existing split)
      python scripts/build_dataset.py --resplit  (draws a new split)
"""
import argparse
import csv
import glob
import json
import os
import shutil

import matplotlib
import numpy as np
import skimage

from common import DATASET, SPLIT_FILE
from dip.degradations import RECIPES
from dip.io_utils import load_gray, save_gray

SEED = 2026
N_TEST = 10

SKI = os.path.join(os.path.dirname(skimage.__file__), "data")
MPL = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "sample_data")

# (name, file, source, license/provenance note)
BUILTIN_CLEAN = [
    ("astronaut", f"{SKI}/astronaut.png", "scikit-image data", "NASA, public domain"),
    ("brick", f"{SKI}/brick.png", "scikit-image data", "CC0 texture"),
    ("camera", f"{SKI}/camera.png", "scikit-image data", "cameraman, scikit-image (CC0)"),
    ("cell", f"{SKI}/cell.png", "scikit-image data", "microscopy, CC0"),
    ("chelsea", f"{SKI}/chelsea.png", "scikit-image data", "Stefan van der Walt, CC0"),
    ("coffee", f"{SKI}/coffee.png", "scikit-image data", "Rachel Michetti, CC0"),
    ("coins", f"{SKI}/coins.png", "scikit-image data", "Greek coins, Brooklyn Museum, public domain"),
    ("grass", f"{SKI}/grass.png", "scikit-image data", "CC0 texture"),
    ("gravel", f"{SKI}/gravel.png", "scikit-image data", "CC0 texture"),
    ("motorcycle", f"{SKI}/motorcycle_left.png", "scikit-image data", "Middlebury stereo 2014"),
    ("phantom", f"{SKI}/phantom.png", "scikit-image data", "Shepp-Logan phantom, public domain"),
    ("rocket", f"{SKI}/rocket.jpg", "scikit-image data", "SpaceX launch, public domain"),
    ("ihc", f"{SKI}/ihc.png", "scikit-image data", "immunohistochemistry, CC0"),
    ("retina", f"{SKI}/retina.jpg", "scikit-image data", "Hakan Lindgren / Wikimedia CC"),
    ("grace_hopper", f"{MPL}/grace_hopper.jpg", "matplotlib sample_data", "US Navy, public domain"),
]

# Real images that are ALREADY degraded (no clean reference exists).
BUILTIN_REAL = [
    ("moon", f"{SKI}/moon.png", "scikit-image data", "low contrast (narrow histogram)"),
    ("page", f"{SKI}/page.png", "scikit-image data", "scanned page, uneven illumination"),
    ("text", f"{SKI}/text.png", "scikit-image data", "low-contrast noisy text"),
    ("hubble", f"{SKI}/hubble_deep_field.jpg", "scikit-image data", "very dark (low light)"),
    ("clock_motion", f"{SKI}/clock_motion.png", "scikit-image data", "real motion blur"),
    ("microaneurysms", f"{SKI}/microaneurysms.png", "scikit-image data", "low contrast medical"),
]

DOC_TEXT = (
    "Digital image processing improves pictures for human viewers and for machines. "
    "A point operation changes each pixel using only its own gray level, while a "
    "neighbourhood operation also looks at the pixels around it. Histogram "
    "equalization spreads the gray levels over the full range. Median filters remove "
    "impulse noise and keep edges. In the frequency domain, low frequencies describe "
    "slowly varying regions such as illumination, and high frequencies describe edges, "
    "fine detail and noise. Uneven lighting of a scanned page can be removed by "
    "dividing the image by an estimate of the illumination."
)
DOCS = [("doc_arial", "arial.ttf", 17), ("doc_times", "times.ttf", 19),
        ("doc_courier", "cour.ttf", 16)]


def render_document(font_file, size, seed):
    """Synthetic clean document page (black text on white paper) used as a
    reference for the 'scanned documents' case, where real clean/degraded
    pairs are hard to obtain. Generated, so no copyright issues."""
    from PIL import Image, ImageDraw, ImageFont
    import textwrap
    font = ImageFont.truetype(os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts", font_file), size)
    img = Image.new("L", (400, 512), 235)
    draw = ImageDraw.Draw(img)
    r = np.random.default_rng(seed)
    y = 24
    draw.text((24, y), "Lecture notes - Image Enhancement", fill=20, font=font)
    y += int(size * 2.2)
    words = DOC_TEXT.split()
    while y < 470:
        start = int(r.integers(0, len(words) - 30))
        para = " ".join(words[start:start + 30])
        for line in textwrap.wrap(para, width=int(640 / size * 1.0)):
            if y > 480:
                break
            draw.text((24, y), line, fill=int(r.integers(10, 40)), font=font)
            y += int(size * 1.35)
        draw.line((24, y + 4, 376, y + 4), fill=120, width=1)
        y += int(size * 1.2)
    return np.asarray(img)


IMG_EXT = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")


def user_images(folder):
    files = []
    for ext in IMG_EXT:
        files += glob.glob(os.path.join(folder, ext))
        files += glob.glob(os.path.join(folder, ext.upper()))
    return sorted(set(files))


def safe_name(path):
    stem = os.path.splitext(os.path.basename(path))[0].lower()
    return "user_" + "".join(ch if ch.isalnum() else "_" for ch in stem)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resplit", action="store_true")
    args = ap.parse_args()

    for sub in ("source/user_clean", "source/user_real"):
        os.makedirs(os.path.join(DATASET, sub), exist_ok=True)
    for sub in ("clean", "real", "degraded"):
        shutil.rmtree(os.path.join(DATASET, sub), ignore_errors=True)
        os.makedirs(os.path.join(DATASET, sub))

    clean = list(BUILTIN_CLEAN)
    real = list(BUILTIN_REAL)
    for p in user_images(os.path.join(DATASET, "source", "user_clean")):
        clean.append((safe_name(p), p, "student photo", "own photo, good quality"))
    for p in user_images(os.path.join(DATASET, "source", "user_real")):
        real.append((safe_name(p), p, "student photo", "own photo, real degradation"))

    provenance = []
    for kind, items in (("clean", clean), ("real", real)):
        for name, path, source, note in items:
            img = load_gray(path)
            save_gray(img, os.path.join(DATASET, kind, f"{name}.png"))
            provenance.append({"name": name, "type": kind, "source": source,
                               "original_file": os.path.basename(path), "note": note,
                               "size": f"{img.shape[1]}x{img.shape[0]}"})

    for i, (name, font_file, size) in enumerate(DOCS):
        save_gray(render_document(font_file, size, SEED + i), os.path.join(DATASET, "clean", f"{name}.png"))
        clean.append((name, None, "synthetic", f"rendered text page ({font_file})"))
        provenance.append({"name": name, "type": "clean", "source": "synthetic (build_dataset.py)",
                           "original_file": "-", "note": f"rendered text page, font {font_file}",
                           "size": "400x512"})

    # ---- controlled degradations (seeded) ---------------------------------
    rng = np.random.default_rng(SEED)
    n_deg = 0
    for name, *_ in clean:
        f = load_gray(os.path.join(DATASET, "clean", f"{name}.png"), None)
        for recipe, func in RECIPES.items():
            save_gray(func(f, rng), os.path.join(DATASET, "degraded", f"{name}__{recipe}.png"))
            n_deg += 1

    with open(os.path.join(DATASET, "provenance.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(provenance[0].keys()))
        w.writeheader()
        w.writerows(provenance)

    # ---- fixed split -------------------------------------------------------
    clean_names = [c[0] for c in clean]
    real_names = [r[0] for r in real]
    split = None
    if os.path.exists(SPLIT_FILE) and not args.resplit:
        with open(SPLIT_FILE, encoding="utf-8") as fh:
            split = json.load(fh)
        known = set(split["dev_clean"] + split["test_clean"] + split["dev_real"] + split["test_real"])
        # new images added later always go to the development set
        split["dev_clean"] += [n for n in clean_names if n not in known]
        split["dev_real"] += [n for n in real_names if n not in known]
        # drop images that no longer exist
        for key, pool in (("dev_clean", clean_names), ("test_clean", clean_names),
                          ("dev_real", real_names), ("test_real", real_names)):
            split[key] = [n for n in split[key] if n in pool]
    if split is None:
        r = np.random.default_rng(SEED)
        n_test_real = min(3, len(real_names))
        n_test_clean = N_TEST - n_test_real
        # stratified: one synthetic document goes to the test set, the rest
        # of the clean test images are drawn from the natural images
        docs = [n for n in clean_names if n.startswith("doc_")]
        natural = [n for n in clean_names if not n.startswith("doc_")]
        dperm = [docs[i] for i in r.permutation(len(docs))]
        nperm = [natural[i] for i in r.permutation(len(natural))]
        n_doc_test = 1 if docs else 0
        test_clean = dperm[:n_doc_test] + nperm[:n_test_clean - n_doc_test]
        rperm = [real_names[i] for i in r.permutation(len(real_names))]
        split = {
            "seed": SEED,
            "recipes": list(RECIPES.keys()),
            "test_clean": sorted(test_clean),
            "dev_clean": sorted(n for n in clean_names if n not in test_clean),
            "test_real": sorted(rperm[:n_test_real]),
            "dev_real": sorted(rperm[n_test_real:]),
        }
    with open(SPLIT_FILE, "w", encoding="utf-8") as fh:
        json.dump(split, fh, indent=2)

    total = len(clean) + len(real)
    print(f"source images: {total} ({len(clean)} clean references, {len(real)} real degraded)")
    print(f"degraded images generated: {n_deg}")
    print(f"test: {len(split['test_clean'])} clean + {len(split['test_real'])} real | "
          f"dev: {len(split['dev_clean'])} clean + {len(split['dev_real'])} real")
    if total < 30:
        print(f"WARNING: the spec asks for >= 30 distinct images; add {30 - total} more of "
              "your own photos to dataset/source/user_clean or dataset/source/user_real.")


if __name__ == "__main__":
    main()

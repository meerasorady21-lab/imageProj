"""Interactive application  -  run with:   streamlit run app.py

Tabs
  1. Pipeline       - full enhancement pipeline, every parameter exposed,
                      intermediate outputs, decisions, metrics, save to disk
  2. Intensity      - gamma / log / stretching / negative + T(r) curve
  3. Histogram      - histogram equalisation: mapping table and histograms
  4. Spatial        - mean / median / Gaussian / Laplacian / Sobel, padding modes
  5. Frequency      - ideal / Butterworth / Gaussian low- and high-pass,
                      spectra and transfer function
  6. Neighbourhood  - pixel values around (x, y) for manual traces
"""
import datetime as dt
import io
import json
import os
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image

matplotlib.use("Agg")
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

from dip import frequency as fq  # noqa: E402
from dip import histogram as hs  # noqa: E402
from dip import intensity as it  # noqa: E402
from dip import metrics as mt  # noqa: E402
from dip import pipeline as pl  # noqa: E402
from dip import pixel_relations as pr  # noqa: E402
from dip import spatial as sp  # noqa: E402
from dip.io_utils import load_gray, save_gray, scale_to_range, to_uint8  # noqa: E402

st.set_page_config(page_title="Image Enhancement & Restoration", layout="wide")
DATASET = os.path.join(ROOT, "dataset")
FROZEN = os.path.join(ROOT, "config", "frozen_pipeline.json")


# --------------------------------------------------------------------------- helpers
def list_dataset():
    items = {}
    for sub in ("degraded", "real", "clean"):
        folder = os.path.join(DATASET, sub)
        if os.path.isdir(folder):
            for f in sorted(os.listdir(folder)):
                if f.lower().endswith(".png"):
                    items[f"{sub}/{f}"] = os.path.join(folder, f)
    return items


def reference_for(key):
    """degraded/<name>__<recipe>.png -> clean/<name>.png"""
    if key.startswith("degraded/"):
        name = key.split("/", 1)[1].split("__")[0]
        p = os.path.join(DATASET, "clean", f"{name}.png")
        return p if os.path.exists(p) else None
    return None


def load_upload(file, max_side):
    return load_gray(io.BytesIO(file.getvalue()), max_side)


def hist_fig(img, title="", color="k"):
    fig, ax = plt.subplots(figsize=(4, 2.2))
    ax.bar(range(256), hs.histogram(to_uint8(img)), width=1, color=color)
    ax.set_xlim(0, 255)
    ax.set_yticks([])
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    return fig


def show(img, caption):
    st.image(to_uint8(img), caption=caption, width="stretch", clamp=True)


def metric_line(ref, img):
    if ref is None or ref.shape != img.shape:
        return ""
    m = mt.all_metrics(ref, img)
    return f"MSE {m['MSE']:.1f} | PSNR {m['PSNR']:.2f} dB | SSIM {m['SSIM']:.4f}"


# --------------------------------------------------------------------------- input
st.sidebar.title("Input image")
src_kind = st.sidebar.radio("Source", ["Upload an image", "Dataset image"])
max_side = st.sidebar.select_slider("Resize longest side to", [128, 256, 384, 512, 768, 1024], value=512)
img, ref, label = None, None, "image"
if src_kind == "Upload an image":
    up = st.sidebar.file_uploader("Any photo (converted to grayscale)", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
    if up:
        img, label = load_upload(up, max_side), os.path.splitext(up.name)[0]
    up_ref = st.sidebar.file_uploader("Optional clean reference (for PSNR/SSIM)", type=["png", "jpg", "jpeg", "bmp", "tif"])
    if up_ref:
        ref = load_upload(up_ref, max_side)
else:
    items = list_dataset()
    if not items:
        st.sidebar.warning("Dataset not built yet: run  python scripts/build_dataset.py")
    else:
        key = st.sidebar.selectbox("Image", list(items), index=0)
        img, label = load_gray(items[key], max_side), os.path.splitext(os.path.basename(key))[0]
        rp = reference_for(key)
        if rp:
            ref = load_gray(rp, max_side)
            st.sidebar.caption("Clean reference found automatically.")

if img is None:
    st.title("Robust Image Enhancement and Restoration System")
    st.info("Choose an image in the sidebar (upload any unseen photo, or pick one from the dataset).")
    st.stop()

if ref is not None and ref.shape != img.shape:
    st.sidebar.warning("Reference size differs from the image - metrics disabled.")
    ref = None
st.sidebar.image(img, caption=f"{label}  ({img.shape[1]}x{img.shape[0]})", width="stretch")

tabs = st.tabs(["1 Pipeline", "2 Intensity", "3 Histogram", "4 Spatial", "5 Frequency", "6 Neighbourhood"])

# =========================================================================== 1 pipeline
with tabs[0]:
    base_cfg = pl.merge_config(json.load(open(FROZEN, encoding="utf-8"))["config"] if os.path.exists(FROZEN) else None)
    st.subheader("Full pipeline")
    o1, o2 = st.columns([3, 1])
    order = o1.multiselect("Stage order (remove / re-add stages to change the order)",
                           ["denoise", "illumination", "contrast", "sharpen"], default=base_cfg["order"])
    pad_mode = o2.selectbox("Border handling", list(sp.PAD_MODES), index=list(sp.PAD_MODES).index(base_cfg["pad_mode"]))
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("**1. Denoise**")
        dn = st.selectbox("method", ["auto", "none", "mean", "median", "gaussian", "glpf"], key="dn")
        dn_size = st.slider("kernel size", 3, 15, 3, step=2, key="dns")
        dn_sigma = st.slider("Gaussian sigma (0 = from size)", 0.0, 5.0, 0.0, 0.1, key="dnsig")
        dn_d0 = st.slider("GLPF cutoff D0", 5, 200, 60, key="dnd0")
    with c2:
        st.markdown("**2. Illumination**")
        il = st.selectbox("method", ["auto", "none", "divide"], key="il")
        il_d0 = st.slider("estimate cutoff D0", 1.0, 20.0, float(base_cfg["illumination"]["d0"]), 0.5)
        il_st = st.slider("strength", 0.0, 1.0, float(base_cfg["illumination"]["strength"]), 0.05)
    with c3:
        st.markdown("**3. Contrast**")
        ct = st.selectbox("method", ["auto", "none", "stretch", "gamma", "gamma_stretch", "equalize"], key="ct")
        ct_g = st.slider("gamma (0 = automatic)", 0.0, 3.0, 0.0, 0.05)
        ct_lo, ct_hi = st.slider("stretch percentiles", 0.0, 100.0, (1.0, 99.0), 0.5)
    with c4:
        st.markdown("**4. Sharpen**")
        sh = st.selectbox("method", ["auto", "none", "laplacian", "hfe"], key="sh")
        sh_amt = st.slider("Laplacian amount c", 0.0, 3.0, float(base_cfg["sharpen"]["amount"]), 0.1)
        sh_d0 = st.slider("HFE cutoff D0", 5.0, 150.0, float(base_cfg["sharpen"]["d0"]), 1.0)
        sh_b = st.slider("HFE boost b", 0.0, 3.0, float(base_cfg["sharpen"]["hfe_b"]), 0.1)

    cfg = pl.merge_config(base_cfg)
    cfg["order"], cfg["pad_mode"] = order, pad_mode
    cfg["denoise"].update(method=dn, size=dn_size, sigma=dn_sigma, d0=dn_d0)
    cfg["illumination"].update(method=il, d0=il_d0, strength=il_st)
    cfg["contrast"].update(method=ct, gamma=ct_g, low_pct=ct_lo, high_pct=ct_hi)
    cfg["sharpen"].update(method=sh, amount=sh_amt, d0=sh_d0, hfe_b=sh_b)

    out, rep = pl.run(img, cfg)
    st.markdown("**Decisions** (auto mode explains every choice)")
    st.table([{"stage": k, "method": v["method"], "reason / measurement": v.get("reason", "manual setting"),
               "time ms": rep["timing_ms"][k]} for k, v in rep["decisions"].items()])
    st.caption(f"total time {rep['timing_ms']['total']:.0f} ms")
    if ref is not None:
        st.success(f"Input:  {metric_line(ref, img)}\n\nOutput: {metric_line(ref, out)}")

    keys = list(rep["intermediate"].keys())
    cols = st.columns(min(len(keys) + 1, 6))
    for i, k in enumerate(keys):
        with cols[i % len(cols)]:
            show(rep["intermediate"][k], k)
    with cols[len(keys) % len(cols)]:
        show(out, "FINAL")
    h1, h2 = st.columns(2)
    h1.pyplot(hist_fig(img, "input histogram"))
    h2.pyplot(hist_fig(out, "output histogram", "tab:blue"))

    if st.button("Save intermediate and final outputs"):
        folder = os.path.join(ROOT, "outputs", "app", f"{label}_{dt.datetime.now():%Y%m%d_%H%M%S}")
        pl.save_run(rep, out, folder, label)
        st.success(f"Saved to {folder}")

# =========================================================================== 2 intensity
with tabs[1]:
    st.subheader("Intensity transformations  s = T(r)")
    kind = st.radio("Transformation", key="it_kind", options= ["gamma (power law)", "log", "negative", "contrast stretching",
                                       "piecewise linear", "threshold"], horizontal=True)
    r = np.arange(256, dtype=float)
    if kind.startswith("gamma"):
        g = st.slider("gamma", 0.1, 5.0, float(round(it.auto_gamma(img), 2)), 0.05,
                      help="<1 brightens dark images, >1 darkens. Default = automatic gamma for this image.")
        T = lambda x: it.gamma_transform(x, g)  # noqa: E731
    elif kind == "log":
        T = it.log_transform
    elif kind == "negative":
        T = it.negative
    elif kind == "contrast stretching":
        lo, hi = st.slider("input range mapped to [0,255]", 0, 255, (int(np.percentile(img, 1)), int(np.percentile(img, 99))))
        T = lambda x: it.contrast_stretch(x, lo, hi)  # noqa: E731
    elif kind == "piecewise linear":
        r1, s1 = st.slider("(r1, s1)", 0, 255, (70, 30))
        r2, s2 = st.slider("(r2, s2)", 0, 255, (180, 220))
        T = lambda x: it.piecewise_linear(x, r1, s1, r2, s2)  # noqa: E731
    else:
        t = st.slider("threshold", 0, 255, 128)
        T = lambda x: it.threshold(x, t)  # noqa: E731
    res = T(img)
    a, b, c = st.columns([1, 1, 0.8])
    with a:
        show(img, "input")
        st.pyplot(hist_fig(img, "input"))
    with b:
        show(res, "output")
        st.pyplot(hist_fig(res, "output", "tab:blue"))
    with c:
        fig, ax = plt.subplots(figsize=(3.5, 3.5))
        ax.plot(r, T(r), "b")
        ax.plot(r, r, "k:", lw=0.8)
        ax.set_xlabel("r (input)")
        ax.set_ylabel("s (output)")
        ax.set_title("T(r)")
        st.pyplot(fig)
        if ref is not None:
            st.caption(metric_line(ref, res))

# =========================================================================== 3 histogram
with tabs[2]:
    st.subheader("Histogram equalisation (from scratch)")
    variant = st.radio("Formula", ["course", "opencv"], horizontal=True,
                       help="course: s_k = round((L-1)/MN * sum n_j);  opencv: subtracts cdf_min first")
    lut = hs.equalization_mapping(img, variant=variant)
    eq = lut[img]
    a, b, c = st.columns(3)
    with a:
        show(img, "input")
        st.pyplot(hist_fig(img, "input histogram"))
    with b:
        show(eq, "equalised")
        st.pyplot(hist_fig(eq, "equalised histogram", "tab:blue"))
    with c:
        fig, ax = plt.subplots(figsize=(3.5, 3.5))
        ax.plot(lut, "r")
        ax.set_title("mapping s_k = T(r_k)")
        ax.set_xlabel("r_k")
        st.pyplot(fig)
        if ref is not None:
            st.caption(metric_line(ref, eq))
    h = hs.histogram(img)
    cdf = np.cumsum(h)
    nz = np.nonzero(h)[0]
    st.markdown("**Mapping table** (gray levels present in the image)")
    st.dataframe([{"r_k": int(k), "n_k": int(h[k]), "sum n_j": int(cdf[k]),
                   "(L-1)/MN * sum": round(255 * cdf[k] / img.size, 3), "s_k": int(lut[k])} for k in nz],
                 height=260)

# =========================================================================== 4 spatial
with tabs[3]:
    st.subheader("Spatial filtering (from scratch)")
    a0, a1, a2 = st.columns(3)
    ftype = a0.selectbox("Filter", ["mean", "weighted average 3x3", "gaussian", "median", "min", "max",
                                    "laplacian (raw)", "laplacian sharpening", "sobel magnitude"])
    size = a1.slider("Kernel size", 3, 31, 3, step=2, key="sp_size")
    pmode = a2.selectbox("Border handling", list(sp.PAD_MODES), index=1, key="sp_pad")
    sig = st.slider("Gaussian sigma (0 = from size)", 0.0, 8.0, 0.0, 0.1, key="sp_sig") if ftype == "gaussian" else None
    amt = st.slider("sharpening amount c", 0.0, 3.0, 1.0, 0.1, key="sp_amt") if ftype == "laplacian sharpening" else None
    if ftype == "mean":
        out = sp.mean_filter(img, size, pmode)
    elif ftype == "weighted average 3x3":
        out = sp.correlate2d(img, sp.weighted_average_kernel(), pmode)
    elif ftype == "gaussian":
        out = sp.gaussian_filter(img, size, sig or None, pmode)
    elif ftype in ("median", "min", "max"):
        out = sp.order_statistic_filter(img, size, pmode, ftype)
    elif ftype == "laplacian (raw)":
        out = scale_to_range(sp.laplacian(img, "4", pmode))
    elif ftype == "laplacian sharpening":
        out = sp.laplacian_sharpen(img, amt, "4", pmode)
    else:
        out = scale_to_range(sp.sobel_magnitude(img, pmode))
    a, b = st.columns(2)
    with a:
        show(img, "input")
    with b:
        show(out, f"{ftype}" + ("" if ftype.startswith(("lap", "sob", "weig")) else f" {size}x{size}") + f", {pmode} padding")
        if ref is not None:
            st.caption(metric_line(ref, to_uint8(out)))
    if ftype in ("gaussian", "mean"):
        k = sp.gaussian_kernel(size, sig or None) if ftype == "gaussian" else sp.mean_kernel(size)
        if size <= 7:
            st.markdown("**Mask w(s,t)**")
            st.dataframe(np.round(k, 4))

# =========================================================================== 5 frequency
with tabs[4]:
    st.subheader("Frequency-domain filtering (FFT)")
    b0, b1, b2, b3, b4 = st.columns(5)
    band = b0.radio("Type", ["low-pass", "high-pass", "high-freq. emphasis"])
    kind = b1.selectbox("Filter", list(fq.FILTER_TYPES), index=2, key="fq_kind")
    d0 = b2.slider("Cutoff D0", 1, 250, 30, key="fq_d0")
    order_n = b3.slider("Butterworth order n", 1, 10, 2)
    padm = b4.selectbox("Padding", ["reflect", "zero", "none"],
                        help="none = the 6 steps of the slides (wrap-around possible)")
    if band == "low-pass":
        g, H, F = fq.apply_filter(img, fq.lowpass, d0, padm, kind=kind, order=order_n)
        disp = g
    elif band == "high-pass":
        g, H, F = fq.apply_filter(img, fq.highpass, d0, padm, kind=kind, order=order_n)
        disp = scale_to_range(g)
    else:
        bb = st.slider("b (boost of high frequencies)", 0.0, 3.0, 1.0, 0.1)
        g, H, F = fq.apply_filter(img, fq.high_frequency_emphasis, d0, padm, a=1.0, b=bb, kind=kind, order=order_n)
        disp = g
    cols = st.columns(4)
    with cols[0]:
        show(scale_to_range(np.log1p(np.abs(F))), "centred spectrum log(1+|F|)")
    with cols[1]:
        show(scale_to_range(H), "H(u,v)")
    with cols[2]:
        show(scale_to_range(np.log1p(np.abs(F * H))), "filtered spectrum |F H|")
    with cols[3]:
        show(disp, "result (high-pass scaled for display)" if band == "high-pass" else "result")
        if ref is not None and band != "high-pass":
            st.caption(metric_line(ref, to_uint8(disp)))
    row = st.slider("Profile row (to see ringing)", 0, img.shape[0] - 1, img.shape[0] // 2)
    fig, ax = plt.subplots(figsize=(10, 2.5))
    ax.plot(img[row], "k", lw=0.8, label="input")
    ax.plot(np.clip(disp[row], 0, 255), "r", lw=0.8, label="result")
    ax.legend()
    st.pyplot(fig)

# =========================================================================== 6 neighbourhood
with tabs[5]:
    st.subheader("Neighbourhood inspector (manual traces)")
    c1, c2, c3 = st.columns(3)
    x = c1.number_input("row x", 0, img.shape[0] - 1, img.shape[0] // 2)
    y = c2.number_input("column y", 0, img.shape[1] - 1, img.shape[1] // 2)
    n = c3.selectbox("size", [3, 5], index=0)
    nb = pr.neighborhood(img, int(x), int(y), n).astype(int)
    st.markdown(f"**{n}x{n} neighbourhood of f({x},{y}) = {img[int(x), int(y)]}**")
    st.dataframe(nb)
    vals = sorted(nb.ravel().tolist())
    st.markdown(f"- sorted: `{vals}`\n- **median = {np.median(vals):.0f}**,  **mean = {np.mean(vals):.2f}**,"
                f"  min = {min(vals)},  max = {max(vals)}")
    if n == 3 and nb.shape == (3, 3):
        lap = int(nb[0, 1] + nb[2, 1] + nb[1, 0] + nb[1, 2] - 4 * nb[1, 1])
        st.markdown(f"- Laplacian (4-neighbour) = {nb[0, 1]} + {nb[2, 1]} + {nb[1, 0]} + {nb[1, 2]} - 4x{nb[1, 1]} = **{lap}**"
                    f"  ->  sharpened g = f - lap = **{int(nb[1, 1]) - lap}**")
        gx = int((nb[2] - nb[0]) @ np.array([1, 2, 1]))
        gy = int((nb[:, 2] - nb[:, 0]) @ np.array([1, 2, 1]))
        st.markdown(f"- Sobel: Gx = {gx}, Gy = {gy}, |Gx|+|Gy| = **{abs(gx) + abs(gy)}**")
    st.markdown(f"- N4 coordinates: `{pr.n4(int(x), int(y))}`\n- N8 coordinates: `{pr.n8(int(x), int(y))}`")

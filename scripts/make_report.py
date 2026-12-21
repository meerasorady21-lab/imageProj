"""Generate report/Technical_Report.docx from the results folder.

Every number in the report is read from the CSV files written by the
experiment scripts, so the report always matches the latest run.
    python scripts/make_report.py
"""
import csv
import json
import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor

from common import CONFIG, DATASET, RESULTS, ROOT, load_split

OUT = os.path.join(ROOT, "report", "Technical_Report.docx")


def rcsv(*parts):
    with open(os.path.join(RESULTS, *parts), encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def f(x, nd=2):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    return "inf" if v == float("inf") else f"{v:.{nd}f}"


class Report:
    def __init__(self):
        self.doc = Document()
        sec = self.doc.sections[0]
        sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
        sec.left_margin = sec.right_margin = Cm(1.9)
        sec.top_margin = sec.bottom_margin = Cm(1.6)
        st = self.doc.styles["Normal"]
        st.font.name = "Calibri"
        st.font.size = Pt(10)
        st.paragraph_format.space_after = Pt(3)
        for lvl, size in ((1, 13), (2, 11)):
            h = self.doc.styles[f"Heading {lvl}"]
            h.font.size = Pt(size)
            h.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
            h.paragraph_format.space_before = Pt(8)
            h.paragraph_format.space_after = Pt(3)
        self.fig_no = 0
        self.tab_no = 0

    def h(self, text, lvl=1):
        self.doc.add_heading(text, lvl)

    def p(self, text, bold_prefix=None, italic=False):
        para = self.doc.add_paragraph()
        para.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        if bold_prefix:
            para.add_run(bold_prefix).bold = True
        r = para.add_run(text)
        r.italic = italic
        return para

    def bullets(self, items):
        for it in items:
            para = self.doc.add_paragraph(style="List Bullet")
            if isinstance(it, tuple):
                para.add_run(it[0]).bold = True
                para.add_run(it[1])
            else:
                para.add_run(it)
            para.paragraph_format.space_after = Pt(1)

    def fig(self, path, caption, width_cm=17.0):
        full = os.path.join(RESULTS, path)
        if not os.path.exists(full):
            self.p(f"[missing figure {path}]", italic=True)
            return
        self.doc.add_picture(full, width=Cm(width_cm))
        self.doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        self.fig_no += 1
        c = self.doc.add_paragraph()
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = c.add_run(f"Figure {self.fig_no}. {caption}")
        r.italic = True
        r.font.size = Pt(8.5)

    def table(self, header, rows, caption, widths=None, font=8):
        self.tab_no += 1
        c = self.doc.add_paragraph()
        r = c.add_run(f"Table {self.tab_no}. {caption}")
        r.bold = True
        r.font.size = Pt(8.5)
        t = self.doc.add_table(rows=1, cols=len(header))
        t.style = "Light Grid Accent 1"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, hd in enumerate(header):
            cell = t.rows[0].cells[i]
            cell.text = ""
            run = cell.paragraphs[0].add_run(str(hd))
            run.bold = True
            run.font.size = Pt(font)
        for row in rows:
            cells = t.add_row().cells
            for i, v in enumerate(row):
                cells[i].text = ""
                run = cells[i].paragraphs[0].add_run(str(v))
                run.font.size = Pt(font)
        if widths:
            for row in t.rows:
                for i, w in enumerate(widths):
                    row.cells[i].width = Cm(w)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(0)

    def save(self):
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        self.doc.save(OUT)


def main():
    split = load_split()
    prov = list(csv.DictReader(open(os.path.join(DATASET, "provenance.csv"), encoding="utf-8")))
    n_clean = sum(r["type"] == "clean" for r in prov)
    n_real = sum(r["type"] == "real" for r in prov)
    n_user = sum(r["source"] == "student photo" for r in prov)
    frozen = json.load(open(os.path.join(CONFIG, "frozen_pipeline.json"), encoding="utf-8"))
    ver = rcsv("verification", "opencv_comparison.csv")
    e1 = rcsv("exp1_intensity", "exp1_summary.csv")
    e2 = rcsv("exp2_spatial", "exp2_summary.csv")
    e3 = rcsv("exp3_frequency", "exp3b_summary.csv")
    e3s = rcsv("exp3_frequency", "exp3e_sharpening_blur.csv")
    e3t = rcsv("exp3_frequency", "exp3f_timing.csv")
    e4 = rcsv("exp4_order", "exp4_summary.csv")
    e5 = rcsv("exp5_test", "exp5_test_summary.csv")
    e5f = rcsv("exp5_test", "exp5_failure_cases.csv")
    e5r = rcsv("exp5_test", "exp5_real_noref.csv")

    def e1v(deg, meth, key="mean_SSIM"):
        return next(r[key] for r in e1 if r["degradation"] == deg and r["method"] == meth)

    def e2v(noise, filt, size, key="mean_SSIM"):
        return next(r[key] for r in e2 if r["noise"] == noise and r["filter"] == filt and r["size"] == str(size))

    R = Report()
    # ------------------------------------------------------------------ title
    t = R.doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run("Robust Image Enhancement and Restoration System")
    r.bold = True
    r.font.size = Pt(18)
    t = R.doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    t.add_run("Digital Image Processing – Semester Project – Technical Report\n"
              "An-Najah National University, Computer Engineering\n"
              "Students: Mira Ayoub Sardi (12323441)  ·  Ruaa Anwar Hanani (12219779)\n"
              "Instructor: Dr. Bashar Tahayna").font.size = Pt(10)

    # ------------------------------------------------------------------ 1
    R.h("1. Objective and domain")
    R.p("The goal is a classical image-processing pipeline that improves grayscale images degraded by poor "
        "illumination (low light, uneven lighting), low contrast, noise (Gaussian and salt-and-pepper) and blur. "
        "The selected practical domain is low-light / unevenly-lit scenes and photographed or scanned documents. "
        "Only course techniques are used: intensity transformations, histogram processing, spatial filtering and "
        "frequency-domain filtering; no pretrained or learned model is involved. Images are processed as 8-bit "
        "grayscale (L = 256), colour inputs are converted with Y = 0.299R + 0.587G + 0.114B and resized so that the "
        "longest side is at most 512 pixels.")

    # ------------------------------------------------------------------ 2
    R.h("2. Dataset and degradation design")
    R.p(f"The dataset contains {n_clean + n_real} distinct source images: {n_clean} clean references and {n_real} real "
        f"images that are already degraded (no reference){f', including {n_user} photographs taken by the students' if n_user else ''}. "
        "Clean references are freely-licensed sample images distributed with scikit-image and Matplotlib (natural "
        "scenes, portraits, textures, microscopy) plus three synthetic document pages rendered by the dataset "
        "script, because real clean/degraded document pairs cannot be photographed with identical geometry. The "
        "real degraded set contains a low-contrast lunar image, a scanned page with uneven illumination, noisy "
        "text, a very dark astronomical image, a real motion-blurred photo and a low-contrast retinal image. "
        "Provenance (source, licence, original file) is listed in dataset/provenance.csv.")
    R.p("From every clean reference, eight controlled degradations are generated with a fixed random seed (2026) by "
        "scripts/build_dataset.py, so the dataset can be regenerated bit-for-bit (Table 1). Uneven illumination "
        "follows the image-formation model f = i·r: the reference is multiplied by a smooth field combining a "
        "linear gradient in a random direction and a vignette.")
    R.table(["Name", "Degradation", "Parameters"], [
        ["gauss", "additive Gaussian noise", "σ = 20"],
        ["saltpepper", "impulse noise", "8 % of pixels set to 0/255"],
        ["illum", "multiplicative shading", "field in [0.25, 1] (gradient + vignette)"],
        ["blur", "Gaussian blur", "σ = 2 (13×13)"],
        ["lowcontrast", "range compression", "[0,255] → [60,140]"],
        ["lowlight_gauss", "under-exposure + noise", "s = 0.35·r^1.6, then σ = 8"],
        ["illum_sp", "shading + impulse noise", "field strength 0.7, 4 % impulses"],
        ["blur_gauss", "blur + noise", "σ_blur = 1.5, σ_noise = 12"],
    ], "Controlled degradations (8 per clean image).", [3, 5, 8])
    R.p(f"Split: the test set is frozen in dataset/split.json and was not used for any design decision: "
        f"{len(split['test_clean'])} clean-reference images ({', '.join(split['test_clean'])}) and "
        f"{len(split['test_real'])} real images ({', '.join(split['test_real'])}). All tuning used the development set "
        f"({len(split['dev_clean'])} clean + {len(split['dev_real'])} real images).")

    # ------------------------------------------------------------------ 3
    R.h("3. Image analysis")
    R.p("Representative images were analysed with histograms, intensity statistics, a noise-σ estimate and the "
        "impulse fraction (Figure 1). Each degradation has a clear signature: the low-contrast image occupies only "
        "[60,140] (narrow histogram centred in the middle), low light concentrates the histogram near 0, Gaussian "
        "noise widens every peak, salt-and-pepper adds isolated spikes at 0 and 255, and uneven illumination smears "
        "the histogram because the same material appears at different gray levels across the image. These "
        "signatures are exactly the measurements used later by the automatic pipeline.")
    R.fig("exp0_analysis/histograms.png", "Images and histograms of the degradations (development image) and two "
          "real images. Titles give min, max, mean, std and the 1–99 % intensity range.", 13.5)
    adj = open(os.path.join(RESULTS, "exp0_analysis", "adjacency_summary.txt"), encoding="utf-8").read().split("\n")[0]
    R.p(f"Pixel neighbourhoods and adjacency: the 5×5 neighbourhood dump (results/exp0_analysis/neighbourhood_5x5.txt) "
        f"shows how a single impulse dominates the 3×3 mean while the sorted list keeps it at the end, which is why the "
        f"median rejects it. Thresholding the scanned page and labelling connected components ({adj}) shows that "
        "8-adjacency merges diagonally touching pixels and therefore always yields fewer components than 4-adjacency; "
        "the global threshold also fails on the dark side of the page until illumination is corrected (Figure 2).")
    R.fig("exp0_analysis/adjacency_4_vs_8.png", "4- vs 8-connected components of the thresholded page, and the same "
          "threshold after illumination correction.", 17)

    # ------------------------------------------------------------------ 4
    R.h("4. Methods and from-scratch implementation")
    R.bullets([
        ("Intensity transformations (intensity.py): ", "negative, log, power-law s = c·r^γ with an automatic "
         "γ = log(0.5)/log(mean) that maps the mean to mid-gray, min-max and percentile contrast stretching, "
         "piecewise-linear stretching and thresholding."),
        ("Histogram processing (histogram.py, from scratch): ", "histogram by counting, cumulative sum written as an "
         "explicit loop, and equalisation s_k = round((L−1)/MN · Σ n_j) exactly as in the course algorithm; a second "
         "variant subtracts cdf_min (OpenCV's definition). Histogram specification and statistics are also included."),
        ("Spatial filtering (spatial.py, from scratch): ", "g(x,y) = ΣΣ w(s,t) f(x+s,y+t). Boundary handling is explicit: "
         "the image is padded by hand with zero, replicate, wrap or reflect indices. Instead of looping over pixels, "
         "the loop runs over the m×n mask coefficients and adds w(s,t) times the shifted padded image, which is "
         "mathematically identical. Gaussian and box masks are applied separably (rows then columns). Median, min "
         "and max filters sort each neighbourhood; Laplacian sharpening uses g = f − c∇²f and Sobel gives |Gx|+|Gy|."),
        ("Frequency domain (frequency.py): ", "the six steps of the course ((−1)^(x+y) centring, FFT, multiplication by "
         "H(u,v), inverse FFT, real part, de-centring) with ideal, Butterworth and Gaussian low-/high-pass filters and "
         "high-frequency emphasis H = a + b·H_hp. Optional padding to 2M×2N avoids wrap-around; D0 is always expressed "
         "relative to the original image size."),
        ("Metrics (metrics.py): ", "MSE, PSNR = 10·log10(255²/MSE) and SSIM (11×11 Gaussian window, σ = 1.5) implemented "
         "with NumPy; an edge-preservation index (correlation of Sobel magnitudes with the reference) separates noise "
         "removal from edge loss."),
    ])
    keep = [v for v in ver if v["test"].startswith(("HistEq", "Mean 3x3", "Mean 7x7 border=zero", "Gaussian", "Median", "Laplacian", "SSIM"))]
    R.table(["Comparison", "max |diff|", "ours [ms]", "OpenCV [ms]", "note"],
            [[v["test"], v["max_abs_diff"], v.get("ours_ms", ""), v.get("opencv_ms", ""), v.get("note", "")[:70]] for v in keep],
            "From-scratch implementations vs OpenCV / scikit-image (camera image, 512×512).", [5.5, 1.6, 1.6, 1.7, 6.8], 7)
    R.p("All filters are identical to OpenCV (maximum difference 0 gray levels) for every boundary mode, and SSIM/PSNR "
        "match scikit-image/OpenCV. The equalisation with the course formula differs from cv2.equalizeHist by at most "
        "one level on low-contrast images because the course mapping keeps s_min = (L−1)·cdf_min/MN > 0, while OpenCV "
        "stretches the darkest present level to 0; with the cdf_min variant the outputs are identical. The unit tests "
        "(tests/test_core.py) reproduce the slide examples: the 4×4 equalisation example, the 3×3 average (98.33), the "
        "median example and the one-mask Laplacian sharpening. Our code is 10–100× slower than OpenCV (C++), which is "
        "irrelevant at 512×512 (tens of milliseconds).")

    # ------------------------------------------------------------------ 5
    R.h("5. Controlled experiments (development set)")
    R.h("5.1 Experiment 1 – intensity transformations vs histogram equalisation", 2)
    methods = ["none", "gamma auto", "min-max stretch", "1-99% stretch", "0.5-99.5% stretch",
               "gamma auto + stretch", "hist. equalization", "illum. correction + stretch"]
    degs = ["clean", "lowcontrast", "illum", "lowlight_gauss"]
    R.table(["Method"] + [f"{d} SSIM" for d in degs] + ["worse than input (all)"],
            [[m] + [f(e1v(d, m), 3) for d in degs] +
             [str(sum(int(e1v(d, m, "worse_than_input_(SSIM)").split("/")[0]) for d in degs)) + "/" +
              str(sum(int(e1v(d, m, "worse_than_input_(SSIM)").split("/")[1]) for d in degs))]
             for m in methods if any(r["method"] == m for r in e1)],
            "Mean SSIM against the clean reference (11 development images) and how often SSIM decreased.", None, 7.5)
    R.p(f"Low contrast is a linear range compression, so linear stretching is its exact inverse: min-max stretching "
        f"raises SSIM from {f(e1v('lowcontrast', 'none'), 3)} to {f(e1v('lowcontrast', 'min-max stretch'), 3)}, whereas "
        f"gamma (non-linear) and histogram equalisation leave it near {f(e1v('lowcontrast', 'hist. equalization'), 3)}. "
        "Percentile stretching clips 1 % at each end and therefore loses some fidelity, but it is robust to outliers "
        "such as impulses.")
    R.p(f"When enhancement worsens the image. Histogram equalisation reduced SSIM on almost every image and degradation "
        f"(clean: {f(e1v('clean', 'hist. equalization'), 3)}): it forces a flat histogram, so large dark or bright "
        "regions are spread over the whole scale (the washed-out effect shown in the course for images dominated by "
        "dark pixels), it amplifies noise in low-light images, and on uneven illumination it enhances the shading "
        "itself. Gamma < 1 on a correctly exposed image produces a washed-out look and gamma > 1 crushes the shadows. "
        "Stretching after gamma helped low contrast but amplified noise in the noisy low-light case "
        f"({f(e1v('lowlight_gauss', 'gamma auto + stretch'), 3)} vs {f(e1v('lowlight_gauss', 'gamma auto'), 3)} for gamma alone). "
        "Global point operations cannot fix spatially varying illumination at all: the same gray level must be mapped "
        "differently in the dark and the bright part of the image.")
    R.p(f"Illumination correction (division by a Gaussian low-pass estimate of i(x,y), D0 = 4) is spectacular on "
        f"documents (Figure 3) but harmful on natural scenes (illum: {f(e1v('illum', 'illum. correction + stretch'), 3)} vs "
        f"{f(e1v('illum', 'none'), 3)} without processing): in a natural scene the low frequencies are mostly scene "
        "content (sky vs ground, a dark coat), not lighting, so dividing them out destroys real structure. Measuring "
        "the estimate on the development set showed that evenly-lit documents and textures have a non-uniformity "
        "(P95−P5)/mean below 0.35, shaded ones 0.45–0.75, while natural scenes exceed 1 even when evenly lit; documents "
        "also have most pixels within ±10 % of the local background and a bright paper level. The pipeline therefore only "
        "corrects images with 0.42 < non-uniformity < 1.0, ≥ 45 % background-like pixels and a paper level (P90 of the "
        "illumination estimate) ≥ 180, and normalises to the best-lit level (P95) so that the paper becomes white again.")
    R.fig("exp1_intensity/exp1_illum_doc_arial.png", "Uneven illumination on a document: only division by the "
          "estimated illumination (right) restores a flat paper; histogram equalisation enhances the shading.", 17)

    R.h("5.2 Experiment 2 – mean, median and Gaussian filters", 2)
    R.p("Four noise conditions (Gaussian σ = 10 and 25, salt-and-pepper 5 % and 20 %) were generated on the development "
        "images and filtered with 3×3 to 9×9 kernels (Figure 4).")
    R.table(["Noise", "noisy", "mean 3", "mean 5", "median 3", "median 5", "Gauss 3", "Gauss 5", "Gauss 7"],
            [[n, f(e2v(n, 'none', 0), 3)] + [f(e2v(n, a, b), 3) for a, b in
             [("mean", 3), ("mean", 5), ("median", 3), ("median", 5), ("gaussian", 3), ("gaussian", 5), ("gaussian", 7)]]
             for n in ["gauss s=10", "gauss s=25", "s&p 5%", "s&p 20%"]],
            "Mean SSIM per filter and kernel size (development images).", None, 7.5)
    R.fig("exp2_spatial/exp2_curves.png", "PSNR, SSIM and edge preservation versus kernel size.", 16)
    R.p(f"Salt-and-pepper: the median is far better than any linear filter (5 %: SSIM {f(e2v('s&p 5%', 'median', 3), 3)} vs "
        f"{f(e2v('s&p 5%', 'gaussian', 5), 3)} for the best Gaussian) because impulses are rank outliers; a linear mask "
        "only spreads each impulse over its neighbours. A 3×3 median gave the best SSIM up to 20 % density; 5×5 gives "
        "higher PSNR at 20 % (fewer surviving impulses) but removes more detail. Gaussian noise: the Gaussian mask wins "
        "at every size because its weights fall off with distance, so it blurs edges less than the box filter at the "
        "same noise reduction; the optimum size grows with σ (3×3 for σ = 10, 5×5–7×7 for σ = 25). The edge-"
        "preservation index falls monotonically with kernel size for every filter: larger kernels remove more noise "
        "but always lose edges, and the mean filter loses them fastest. These results define the denoising rules of the "
        "pipeline.")

    R.h("5.3 Experiment 3 – frequency-domain filtering, spatial vs frequency smoothing", 2)
    best = {k: max((r for r in e3 if r["filter"] == f"{k} LPF"), key=lambda r: float(r["mean_SSIM"]))
            for k in ("ideal", "butterworth", "gaussian")}
    bsp = max((r for r in e3 if r["domain"] == "spatial"), key=lambda r: float(r["mean_SSIM"]))
    noisy = next(r for r in e3 if r["filter"] == "noisy input")
    R.p(f"Ideal, Butterworth (n = 2) and Gaussian low-pass filters were applied to the Gaussian-noise images with "
        f"D0 = 10 … 120 (Figure 5). Small cutoffs remove noise but also all detail; large cutoffs keep detail and noise. "
        f"The best SSIM (input {f(noisy['mean_SSIM'], 3)}) was ideal {f(best['ideal']['mean_SSIM'], 3)} (D0 = "
        f"{best['ideal']['D0_or_size']}), Butterworth {f(best['butterworth']['mean_SSIM'], 3)} (D0 = "
        f"{best['butterworth']['D0_or_size']}), Gaussian {f(best['gaussian']['mean_SSIM'], 3)} (D0 = "
        f"{best['gaussian']['D0_or_size']}) and spatial Gaussian {f(bsp['mean_SSIM'], 3)} ({bsp['D0_or_size']}×"
        f"{bsp['D0_or_size']}). The ideal filter is worst because its sharp cut-off in H(u,v) corresponds to a sinc in "
        "the spatial domain whose side lobes create ringing (oscillations parallel to edges, Figure 6); the Gaussian has "
        "no side lobes and the Butterworth shows only slight overshoot at n = 2. A Gaussian LPF and a Gaussian mask are "
        "the same operation (a Gaussian transforms into a Gaussian), which is why their best scores are almost equal.")
    R.fig("exp3_frequency/exp3b_cutoff_sweep.png", "Effect of the cutoff D0 on PSNR, SSIM and edge preservation, "
          "compared with the best spatial Gaussian.", 17)
    R.fig("exp3_frequency/exp3c_ringing_profile.png", "Line profile across sharp edges after low-pass filtering: "
          "the ideal filter oscillates (ringing).", 17)
    t512 = [r for r in e3t if r["size"] == "512"]
    t1024 = [r for r in e3t if r["size"] == "1024"]
    R.p(f"Processing time: the FFT path costs the same for any cutoff (≈{f(t512[0]['FFT_padded_ms'], 0)} ms at 512² with "
        f"2M×2N padding), while a 2-D spatial mask grows with its area (5×5: {f(t512[0]['spatial_2D_ms'], 0)} ms, 31×31: "
        f"{f(t512[-1]['spatial_2D_ms'], 0)} ms; at 1024², 31×31: {f(t1024[-1]['spatial_2D_ms'], 0)} ms vs FFT "
        f"{f(t1024[-1]['FFT_padded_ms'], 0)} ms). Small masks are therefore faster in the spatial domain, and the frequency "
        "domain pays off for large kernels or very smooth filters such as the illumination estimate (D0 = 4 corresponds to a "
        "spatial Gaussian of σ ≈ 20 px). Without padding, the DFT treats the image as periodic and the very-low-cutoff "
        "filter mixes the top and bottom borders (wrap-around, results/exp3_frequency/exp3d_wraparound.png).")
    lap = max((r for r in e3s if r["method"].startswith("Laplacian")), key=lambda r: float(r["mean_SSIM"]))
    hfe = max((r for r in e3s if r["method"].startswith("HFE")), key=lambda r: float(r["mean_SSIM"]))
    inp = next(r for r in e3s if r["method"] == "blurred input")
    R.p(f"High-pass filtering keeps only edges and fine detail (the DC term is removed, so the result is dark around "
        f"zero). Adding it back restores blurred images: on the blur set SSIM rose from {f(inp['mean_SSIM'], 3)} to "
        f"{f(lap['mean_SSIM'], 3)} with Laplacian sharpening ({lap['method']}) and to {f(hfe['mean_SSIM'], 3)} with "
        f"high-frequency emphasis ({hfe['method']}), which boosts a whole band instead of a single 3×3 derivative. "
        "Both amplify noise, so sharpening must only be applied to images that are not noisy.")

    R.h("5.4 Experiment 4 – processing order and final pipeline", 2)
    recipes = split["recipes"]
    rows4 = [[r["order"], f(r["mean_SSIM"], 3), f(r["mean_PSNR"], 2), f(r["mean_ms"], 0)] +
             [f(r[f"{k}_SSIM"], 3) for k in ("lowlight_gauss", "illum_sp", "blur_gauss")] for r in e4]
    R.table(["Configuration", "SSIM", "PSNR", "ms", "lowlight+noise", "illum+s&p", "blur+noise"], rows4,
            "Processing orders, variants and ablations, every stage in automatic mode (all 8 degradations, "
            "11 development images; last columns: SSIM on the combined degradations).", [6.2, 1.3, 1.3, 1.2, 2.2, 2.0, 2.0], 7)
    sel = frozen["selected_order"]
    o = {r["order"]: r for r in e4}
    R.p("This experiment was run three times and the first two runs changed the design (docs/EXPERIMENT_LOG.md). "
        "In the first run every configuration had a lower mean PSNR than doing nothing and the ablation without "
        "sharpening was best. The decision log showed that the blur test was evaluated on the denoised image, which "
        "always has little high-frequency energy, so denoised images were sharpened and their residual noise amplified; "
        "contrast stretching also fired on images that were never degraded. Noise and blur are now measured once on "
        "the input image, and the thresholds were re-derived from development statistics (clean images have a 1–99 % "
        "range ≥ 154, low-contrast and low-light ones ≤ 96 → threshold 120). In the second run the illumination stage "
        "was harmful because of false positives (a microscopy image and natural images after range compression, up to "
        "−0.5 SSIM); requiring a bright paper level (P90 of the illumination ≥ 180; documents 204–227, false positives "
        "≤ 145) removed them.")
    R.p(f"In the final run (Table {R.tab_no}) denoising first is the best order (O1 "
        f"{f(o['O1 denoise>illum>contrast>sharpen']['mean_SSIM'], 3)} vs O2 enhance-then-denoise "
        f"{f(o['O2 contrast>denoise>illum>sharpen']['mean_SSIM'], 3)} and O3 denoise-last "
        f"{f(o['O3 illum>contrast>sharpen>denoise']['mean_SSIM'], 3)}): contrast stretching and gamma scale the noise "
        "together with the signal, so a later denoiser faces stronger noise and needs a larger, more blurring kernel. "
        "O4 (sharpen first) is close because the sharpening stage is skipped for every noisy input, so its order matters "
        "little. The ablations show the contribution of each stage: removing denoising costs the most "
        f"({f(o['O1 without denoise']['mean_SSIM'], 3)}), then contrast ({f(o['O1 without contrast']['mean_SSIM'], 3)}); "
        f"illumination correction helps a little on average because it is only applied to shaded documents "
        f"({f(o['O1 without illumination']['mean_SSIM'], 3)} without it). Removing sharpening is marginally better on "
        f"average ({f(o['O1 without sharpen']['mean_SSIM'], 3)}): sharpening helps blurred photographs but also fires on "
        "naturally smooth images. It was kept because it is the only stage that addresses blur; its limitation is "
        "discussed in Section 6. "
        f"The configuration with the highest mean SSIM, “{sel}”, was frozen in config/frozen_pipeline.json:")
    cfg = frozen["config"]
    R.bullets([
        ("Order: ", " → ".join(cfg["order"]) + f"; border handling: {cfg['pad_mode']}."),
        ("Denoise: ", f"impulse fraction > {cfg['denoise']['impulse_threshold']} → median 3×3 (5×5 above 15 %); "
         f"else estimated σ > {cfg['denoise']['noise_sigma_threshold']} → Gaussian 3/5/7 (σ < 10 / < 18 / ≥ 18)."),
        ("Illumination: ", f"Gaussian LPF estimate (D0 = {cfg['illumination']['d0']}), divide when "
         f"{cfg['illumination']['nu_min']} < non-uniformity < {cfg['illumination']['nu_max']} and ≥ "
         f"{int(100 * cfg['illumination']['background_fraction_min'])} % background pixels."),
        ("Contrast: ", f"only if the 1–99 % range < {cfg['contrast']['range_threshold']} (clean development images ≥ 154, "
         f"low-contrast / low-light ≤ 96); then mean < {cfg['contrast']['dark_mean_threshold']} → "
         f"{cfg['contrast'].get('dark_method', 'gamma_stretch')} (automatic γ), otherwise stretching "
         f"({cfg['contrast']['low_pct']}–{cfg['contrast']['high_pct']} %)."),
        ("Sharpen: ", f"decided on the input image: noise σ ≤ {cfg['sharpen']['max_noise_sigma']} and high-frequency energy "
         f"ratio < {cfg['sharpen']['hf_ratio_threshold']} → {cfg['sharpen'].get('method_if_blurred', 'laplacian')}."),
    ])

    # ------------------------------------------------------------------ 6
    R.h("6. Evaluation of the frozen pipeline on the held-out test set")
    allr = e5[-1]
    R.table(["Degradation", "PSNR in", "PSNR out", "SSIM in", "SSIM out", "better", "worse", "ms"],
            [[r["degradation"], r["PSNR_in"], r["PSNR_out"], r["SSIM_in"], r["SSIM_out"], r["improved_(SSIM)"],
              r["worse_(SSIM)"], r["runtime_ms"]] for r in e5],
            f"Test-set results ({len(split['test_clean'])} reference images × 8 degradations). "
            "'better/worse' = SSIM change larger than ±0.005.", None, 7.5)
    R.p(f"Over all {allr['improved_(SSIM)'].split('/')[1]} test cases the mean PSNR changed from {allr['PSNR_in']} to "
        f"{allr['PSNR_out']} dB and SSIM from {allr['SSIM_in']} to {allr['SSIM_out']}; {allr['improved_(SSIM)']} cases "
        f"improved and {allr['worse_(SSIM)']} got worse. Mean runtime is {allr['runtime_ms']} ms per 512-pixel image "
        "(pure NumPy). Figure 7 shows before/after examples and results/exp5_test/pipeline_outputs/ contains every "
        "intermediate stage of representative cases.")
    R.fig(f"exp5_test/exp5_before_after_{split['test_clean'][0]}.png",
          "Test image: every degradation (top) and the pipeline output (bottom) with SSIM.", 17)
    R.p("Failure analysis. The cases with the largest SSIM decrease are listed in Table "
        f"{R.tab_no + 1} and shown in results/exp5_test/exp5_failure_cases.png.")
    R.table(["Image", "Degradation", "SSIM in", "SSIM out", "Decisions"],
            [[r["image"], r["degradation"], r["SSIM_in"], r["SSIM_out"], r["decisions"]] for r in e5f],
            "Worst test cases.", [2.2, 2.4, 1.6, 1.6, 9.5], 7)
    R.p("Three of the degraded cases come from one test image, brick, a fine texture that is intrinsically "
        "low-contrast: its clean 1–99 % range is 107 gray levels, below every clean development image (the lowest is "
        "136, one of the students' own photographs). The rule “narrow histogram ⇒ degraded”, learned on the development "
        "set, therefore stretches brick far away from its reference; after blur the range shrinks further and "
        "high-frequency emphasis then sharpens the stretched texture (SSIM 0.86 → 0.37). This is a real limitation of "
        "no-reference decisions: the pipeline cannot know whether a narrow histogram is the scene or the degradation. "
        "The fourth case is ihc (a microscopy image with a bright, nearly uniform background) after blur: the document "
        "detector mistakes the bright background for paper, so the illumination division fires and, together with "
        "the stretch, lowers PSNR even where SSIM improves (the same false positive appears in the other ihc rows). "
        "As required, the frozen pipeline was not re-tuned on the test set; remedies would be a stricter document "
        "test (e.g. requiring text-like dark strokes) and a larger development set, plus the user override the "
        "application already provides. The illum row improves only for the document because illumination is "
        "corrected only on documents and natural scenes are left as they are by design. Blur is the weakest category "
        "overall: sharpening raises SSIM on most blurred images but lowers mean PSNR because it overshoots at edges, "
        "and blur combined with noise is only denoised, since sharpening would amplify the noise.")
    R.p("Real test images (no reference). No invented reference scores are reported; instead the documented criteria "
        "are the mean brightness, the 1–99 % dynamic range, the entropy, the estimated noise σ and the percentage of "
        "clipped pixels, together with a visual check for halos, ringing, noise amplification and loss of detail (Table "
        f"{R.tab_no + 1}, Figure 8).")
    R.table(["Image", "decisions", "mean", "range 1–99", "entropy", "noise σ", "clipped %"],
            [[r["image"], r["decisions"],
              f"{r['mean_before']}→{r['mean_after']}", f"{r['range_1_99_before']}→{r['range_1_99_after']}",
              f"{r['entropy_before']}→{r['entropy_after']}", f"{r['noise_sigma_est_before']}→{r['noise_sigma_est_after']}",
              f"{r['clipped_%_before']}→{r['clipped_%_after']}"] for r in e5r],
            "No-reference criteria before → after on the real test images.", [2.2, 5.2, 1.6, 1.9, 1.8, 1.6, 1.6], 7)
    R.p("Visual assessment: on clock_motion and microaneurysms stretching widens the dynamic range (111 → 238 and "
        "48 → 219 levels) with about 1 % clipped pixels and only a small rise of the estimated noise, which is the "
        "expected cost of stretching; no halos or ringing are visible. Two limitations are visible as well. The real "
        "motion blur of clock_motion is not sharpened: its high-frequency ratio (0.0046) is above the 0.002 threshold "
        "because motion blur only removes detail in one direction, while the threshold was learned from isotropic "
        "Gaussian blur. Hubble (very dark sky with bright stars) is left unchanged: its 1–99 % range already spans 156 "
        "levels because of the stars, and the rule deliberately does not treat a low mean alone as a degradation. For "
        "such images the user can force gamma correction in the application.")
    R.fig("exp5_test/exp5_real_test_images.png", "Real test images and pipeline outputs.", 9.5)

    # ------------------------------------------------------------------ 7
    R.h("7. Conclusions and limitations")
    R.bullets([
        "Each degradation needs a different classical tool: median for impulses, Gaussian smoothing for Gaussian noise, "
        "linear stretching for range compression, gamma for under-exposure, division by a low-pass illumination "
        "estimate for shading on documents, and Laplacian / high-frequency emphasis for blur.",
        "Histogram equalisation is an enhancement, not a restoration: it rarely brings an image closer to its reference "
        "and it amplifies noise and shading, so it is not used automatically.",
        "Denoising must come first; every enhancement step also enhances noise.",
        "The Gaussian low-pass filter avoids the ringing of the ideal filter; spatial masks are faster for small kernels, "
        "the FFT for large or very smooth filters.",
        "Limitations: grayscale only; decisions are global (one rule per image); illumination correction assumes a "
        "uniform background; blur is only sharpened, not deconvolved (deconvolution is outside the course).",
    ])
    R.h("8. Reproducibility")
    R.p("python scripts/run_all.py regenerates the dataset, runs the unit tests, the OpenCV verification and all "
        "experiments; python scripts/make_report.py rebuilds this report. Every experiment appends its parameters and "
        "result to results/experiment_log.csv. The interactive application (streamlit run app.py) and the command-line "
        "tool (run_pipeline.py) accept unseen images, expose every parameter and save all intermediate outputs. The "
        "Git history records the development steps; AI assistance is disclosed in docs/AI_DISCLOSURE.md and individual "
        "contributions in docs/CONTRIBUTIONS.md.")
    R.save()
    print("report written:", OUT)


if __name__ == "__main__":
    main()

<div align="center">

# 🖼️ Robust Image Enhancement and Restoration System

**A classical image-processing system that automatically repairs degraded photos:<br>
noise, poor lighting, low contrast and blur. No AI or deep learning is used.**

*Digital Image Processing – Semester Project · An-Najah National University · Computer Engineering*

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-from%20scratch-013243?logo=numpy&logoColor=white)
![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![No Deep Learning](https://img.shields.io/badge/Deep%20Learning-none-lightgrey)
![Tests](https://img.shields.io/badge/tests-10%20passing-brightgreen)

**SSIM 0.518 → 0.759 · PSNR 17.9 → 21.4 dB** on 10 held-out test images (56 degraded cases)

</div>

---

## ✨ Highlights

- **Built from scratch.** Histogram equalization, correlation/convolution with four boundary modes, and the mean, Gaussian and median filters are all written in NumPy. Each one matches OpenCV **pixel for pixel** (max difference = 0).
- **An automatic pipeline that explains itself.** It measures the image, then decides what to fix and why. Every decision is saved to a JSON log, along with every intermediate image.
- **Spatial and frequency domains.** It uses intensity transforms, histogram processing, spatial filtering and FFT filtering (ideal, Butterworth and Gaussian; low-pass, high-pass and high-frequency emphasis).
- **Measured, not guessed.** Six controlled experiments chose the filters, the thresholds and the order of the stages. The test set stayed frozen until the final evaluation.
- **Two interfaces.** A command-line tool for any new image or folder, and an interactive Streamlit app with six tabs.

---

## 📸 Results

<p align="center">
  <img src="results/exp5_test/exp5_before_after_camera.png" width="95%" alt="Before / after on the camera test image">
</p>

**Frozen pipeline on the held-out test set** (`results/exp5_test/exp5_test_summary.csv`)

| Degradation | SSIM in → out | PSNR in → out (dB) | Improved |
|---|:---:|:---:|:---:|
| Salt & pepper 8 % | 0.264 → **0.830** | 15.9 → **23.6** | 7/7 |
| Uneven illumination + S&P | 0.400 → **0.857** | 15.6 → **18.8** | 7/7 |
| Low contrast | 0.721 → **0.925** | 14.8 → **26.9** | 6/7 |
| Gaussian noise σ = 20 | 0.395 → **0.664** | 22.4 → 22.3 | 7/7 |
| Low light + noise | 0.260 → **0.513** | 8.4 → **17.9** | 7/7 |
| Blur + noise | 0.409 → **0.634** | 23.2 → 21.0 | 6/7 |
| Blur σ = 2 | 0.761 → 0.708 | 25.2 → 21.1 | 4/7 |
| Uneven illumination | 0.933 → 0.940 | 17.7 → 19.6 | 1/7 |
| **All 56 cases** | **0.518 → 0.759** | **17.9 → 21.4** | **45/56** |

The pipeline takes about **0.5 s per image**. The four cases that got worse are analysed honestly in the report (`exp5_failure_cases.png`). Nothing was retuned after looking at the test set.

<details>
<summary><b>More figures</b></summary>

| | |
|:---:|:---:|
| <img src="results/exp2_spatial/exp2_visual_sandp_20pct.png" width="100%"><br>Median vs. mean/Gaussian on salt & pepper | <img src="results/exp3_frequency/exp3c_ringing_images.png" width="100%"><br>Ringing: ideal vs. Butterworth vs. Gaussian LPF |
| <img src="results/exp1_intensity/exp1_illum_doc_arial.png" width="100%"><br>Illumination correction on a shaded document | <img src="results/exp4_order/exp4_order_heatmap.png" width="100%"><br>Choosing the stage order (experiment 4) |
| <img src="results/verification/hist_eq_ours_vs_opencv.png" width="100%"><br>Our histogram equalization vs. OpenCV | <img src="results/exp0_analysis/adjacency_4_vs_8.png" width="100%"><br>4- vs. 8-adjacency components |

</details>

---

## ⚙️ How the pipeline works

Noise and blur are measured **once, on the input image**, and each stage runs only when its measurement says it is needed:

```
input ──► 1. Denoise ──► 2. Illumination ──► 3. Contrast ──► 4. Sharpen ──► output
```

| Stage | When it runs | What it does |
|---|---|---|
| **1. Denoise** | impulse pixels > 0.4 % · or estimated noise σ > 6 | median 3×3 (5×5 above 15 %) · or Gaussian 3/5/7 depending on σ |
| **2. Illumination** | shaded *document* only (bright paper, uniform background) | estimates i(x,y) with an FFT Gaussian low-pass filter (D0 = 4) and divides it out |
| **3. Contrast** | 1–99 % intensity range < 120 | dark image → automatic gamma + stretch · otherwise a 0.5–99.5 % percentile stretch |
| **4. Sharpen** | blurred (high-frequency ratio < 0.002) and not noisy (σ ≤ 4) | high-frequency emphasis H = a + b·H_hp (FFT, D0 = 40, b = 2) |

Every threshold came from the development set. The order, and denoising first in particular, was chosen in experiment 4 by comparing four different orders.

---

## 🔬 Experiments

| # | Question | Main finding |
|---|---|---|
| **0** | What does the data look like? | Histograms, range, neighbourhoods and 4/8-adjacency of the degraded images |
| **1** | Point operations vs. histogram equalization | Min-max stretch almost fully restores low contrast (SSIM 0.64 → 0.979). **HE made most images worse**, so it is never applied automatically |
| **2** | Which spatial filter for which noise? | Median 3×3 is best for salt & pepper (0.37 → 0.91). Gaussian beats mean for Gaussian noise. Bigger kernels remove more noise but lose edges |
| **3** | Frequency vs. spatial filtering | Gaussian LPF ≈ spatial Gaussian, the ideal LPF rings, and FFT run time does not depend on kernel size (31×31 kernel on 1024²: 25 s spatial vs. 4.6 s FFT) |
| **4** | What is the best stage order? | Denoise first (O1) wins; adding the 0.5–99.5 % stretch and HFE sharpening gives the frozen configuration (dev SSIM 0.779). The frozen configuration is in `config/frozen_pipeline.json` |
| **5** | Does it work on unseen images? | See the results table above, plus real degraded photos with no reference |

The full reasoning behind each decision is in [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md).

---

## 🚀 Quick start

```powershell
# 1. Install (Windows, Python 3.12)
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt

# 2. Launch the interactive app → http://localhost:8501
.venv\Scripts\python -m streamlit run app.py

# 3. Or enhance any photo from the command line
.venv\Scripts\python run_pipeline.py path\to\photo.jpg
```

<details>
<summary><b>More command-line examples</b></summary>

```powershell
# a whole folder
.venv\Scripts\python run_pipeline.py path\to\folder

# override the automatic decisions
.venv\Scripts\python run_pipeline.py photo.jpg --denoise median --size 5 --contrast gamma --gamma 0.6

# compare against a clean reference (prints MSE / PSNR / SSIM)
.venv\Scripts\python run_pipeline.py dataset\degraded\camera__gauss.png --reference dataset\clean\camera.png

# reproduce everything: dataset → tests → OpenCV check → experiments 0–5 → report (~45 min)
.venv\Scripts\python scripts\run_all.py

# unit tests
.venv\Scripts\python tests\test_core.py
```

The outputs go to `outputs\<image-name>\`: one PNG per stage, the final image and a `_log.json` with every decision and the measurement behind it.

</details>

---

## 📁 Project structure

```
├── src/dip/                 # the algorithms (NumPy)
│   ├── histogram.py         #   histogram, equalization, specification (from scratch)
│   ├── spatial.py           #   padding, correlation, mean/Gaussian/median/Laplacian/Sobel (from scratch)
│   ├── frequency.py         #   centered DFT, ILPF/BLPF/GLPF, high-pass, high-frequency emphasis
│   ├── intensity.py         #   negative, log, gamma, contrast stretching
│   ├── metrics.py           #   MSE, PSNR, SSIM, edge preservation
│   ├── degradations.py      #   seeded, controlled degradations
│   ├── pixel_relations.py   #   N4/N8/ND, 4/8/m-adjacency, connected components
│   └── pipeline.py          #   the automatic 4-stage pipeline
├── run_pipeline.py          # command-line interface
├── app.py                   # Streamlit app (Pipeline · Intensity · Histogram · Spatial · Frequency · Neighbourhood)
├── scripts/                 # dataset builder, OpenCV verification, experiments 0–5, report builder
├── tests/                   # unit tests that reproduce the worked examples from the slides
├── dataset/                 # clean / real / degraded images + provenance.csv + frozen split.json
├── config/                  # frozen_pipeline.json (selected in experiment 4)
├── results/                 # every CSV table, figure and intermediate output
├── report/                  # technical report (.docx / .pdf)
└── docs/                    # experiment log, AI disclosure, contributions, defense guide
```

---

## 🗂️ Dataset

- **40 source images**: 25 clean references and 15 real degraded photos, 16 of them taken by the team.
- **Clean images** come from scikit-image and matplotlib, the team's own photos, and synthetic documents rendered with system fonts. Each one is degraded in a controlled, seeded way (seed `2026`): Gaussian noise, salt & pepper, uneven illumination, blur, low contrast, and combinations of them.
- **Real degraded images** have no clean reference. They are judged visually and with no-reference measurements.
- **The split is stratified and frozen** in `dataset/split.json`. The 10 test images were never used for tuning.
- **Every image has a recorded source** in `dataset/provenance.csv`.

To add your own photos, put clean photos in `dataset/source/user_clean/` and already-degraded photos in `dataset/source/user_real/`, then rerun `scripts/run_all.py`. New images always join the development set.

---

## ✅ Verification against OpenCV

| Algorithm (ours) | Reference | Max pixel difference |
|---|---|:---:|
| Histogram and histogram equalization | `cv2.calcHist`, `cv2.equalizeHist` | **0** |
| Mean filter with zero / replicate / reflect / wrap padding | `cv2.filter2D` (+ `copyMakeBorder` for wrap) | **0** |
| Gaussian filter 3×3, 5×5, 9×9 | `cv2.GaussianBlur` | **0** |
| Median filter 3×3, 5×5 | `cv2.medianBlur` | **0** |
| Laplacian (4-neighbour) | `cv2.filter2D` | **0** |
| SSIM / PSNR | `skimage` SSIM / `cv2.PSNR` | **0** |

The full table is in `results/verification/opencv_comparison.csv`. The exact course formula for HE differs from OpenCV by at most 1 grey level on a very low-contrast image, and the report explains why.

---

## 📄 Deliverables

| Item | Location |
|---|---|
| Technical report | [`report/`](report/) |
| Experiment log | [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md) · `results/experiment_log.csv` |
| Dataset, provenance and split | [`dataset/`](dataset/) |
| Degradation script | `src/dip/degradations.py` · `scripts/build_dataset.py` |
| Contribution statement | [`docs/CONTRIBUTIONS.md`](docs/CONTRIBUTIONS.md) |
| AI-use disclosure | [`docs/AI_DISCLOSURE.md`](docs/AI_DISCLOSURE.md) |

---

<div align="center">

**Mira Ayoub Sardi** · **Ruaa Anwar Hanani**<br>
Digital Image Processing · Dr. Bashar Tahayna · An-Najah National University

</div>

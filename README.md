# Generative Prompt Age Estimation (CAP6415 course competition)

Predict the age that was written into the text prompt of an open-source image generator, from the generated portrait alone.

**Approach in one line:** detect the face, describe each image with seven frozen pretrained vision models (full image + face close-up, final, middle and late layers), and regress `sqrt(age)` with an average of kernel ridge regression and support vector regression, then apply an isotonic calibration that undoes part of the models' pull toward middle ages.

**Cross-validated RMSE: 4.13 ± 0.08** (5-fold × 4 repeats on the 424 training images). Constant-prediction baseline: 29.5.
Because the features were selected using these same images, that number is optimistic; an honest **nested holdout test** (§3) puts the selection procedure at **4.47** on unseen images, against 4.85 for the simpler v1 procedure.

**Final submission (December 8):** predictions for all 96 test images (48 public + 48 private) in [`submission_FINAL.csv`](submission_FINAL.csv); public leaderboard 5.47; private score to be added after the competition closes. Details in §3, "Final submission".

Author: Naga Sricharan Pattamatta · Florida Atlantic University · CAP6415, Fall 2026

---

## 1. Task and data

| | |
|---|---|
| Input | 640×640 RGB portraits made by a text-to-image model |
| Target | the age used in the prompt (not the apparent age) |
| Metric | RMSE (lower is better) |
| Training set | 424 labelled images |
| Test set | 96 images: 48 released for the public leaderboard, 48 released 24 h before the deadline (private leaderboard, used for grading) |

### What the data exploration showed
- **Ages come from a fixed set of 26 values** between 4 and 103 (4, 7, 10, 14, 17, 20, 25, 28, 34, 37, 43, 46, 51, 55, 58, 61, 64, 69, 72, 77, 82, 85, 90, 93, 97, 103), with 13–19 images each.
- **The generator over-ages middle ages.** Prompts of 43 or 51 years often produce faces that look 60–75. An off-the-shelf "apparent age" estimator would therefore be biased. The mapping image → prompt age has to be learned from the training data.
- **Older ages are hardest.** Faces prompted as 72, 82, 90 or 103 all look very old, so most of the remaining error is in the 65+ range (see §4).
- **Train and test come from the same distribution.** A classifier trained to tell training images from public-test images scores AUC 0.497 (0.5 = chance), and test images are as similar to training images as training images are to each other (median nearest-neighbour cosine 0.893 vs 0.899).
- Every image shows one centred face; OpenCV finds a face in 467/472 images.

## 2. Method

```mermaid
flowchart LR
    A[Portrait 640x640] --> B[Face detection<br/>OpenCV Haar cascade]
    A --> C[Full image]
    B --> D[Tight face crop]
    C --> E[Frozen backbones<br/>SigLIP 2 So400m + giant, SigLIP,<br/>DINOv2-g, DINOv2-L, OpenCLIP-H, PE-L]
    D --> E
    E --> F[10 weighted embeddings<br/>final, middle and late layers<br/>original + mirrored, averaged,<br/>L2-normalised, concatenated]
    F --> G[Kernel ridge on sqrt age]
    F --> H[SVR on sqrt age]
    G --> I[Square back, average]
    H --> I
    I --> K[Isotonic calibration<br/>50% blend]
    K --> J[submission.csv]
```

**1. Face crop.** OpenCV's frontal-face Haar cascade finds the largest face. (OpenCV 5.1 removed this detector; if the notebook finds a newer OpenCV, it automatically runs the identical detector with OpenCV 4 in a separate process. Both paths were checked to give the same 472/472 boxes.) A square box of 1.2× the face size (shifted slightly up) gives a close-up with more skin texture than the downscaled full image. If no face is found, an upper-centre crop is used.

**2. Frozen features.** No network is fine-tuned. Each image (and its mirror image, as test-time augmentation) goes through pretrained models; the two embeddings are L2-normalised and averaged. Besides each model's final embedding, some sets use **inner layers**: the mean of all tokens at 1/2 and 3/4 of the network depth ("mid"), or at one late block (block 22 of 24 for PE-L). These keep finer texture such as wrinkles. This follows the Perception Encoder paper's finding that the best visual features are often not at the network's output; a layer-by-layer scan (`experiments/exp10.py`) showed PE-L's late blocks (20–22) are the strongest single features in this project.

| Feature set | Model | Input | Dim | Weight | License |
|---|---|---|---|---|---|
| `siglip2_so400m_face_mid` | SigLIP 2 So400m/16, middle layers 13 + 20 | face, 512 px | 2304 | 1 | Apache-2.0 |
| `siglip2_g` | SigLIP 2 giant-opt/16 | full, 384 px | 1536 | 1 | Apache-2.0 |
| `siglip_so400m`, `siglip_so400m_face` | SigLIP So400m/14 | full / face, 384 px | 1152 | 1 | Apache-2.0 |
| `dinov2_g_face` | DINOv2 ViT-g/14 (CLS + mean patch token) | face, 448 px | 3072 | 1 | Apache-2.0 |
| `dinov2_l` | DINOv2 ViT-L/14 (CLS + mean patch token) | full, 448 px | 2048 | 1 | Apache-2.0 |
| `clip_h14_laion` | OpenCLIP ViT-H/14, LAION-2B | full, 224 px | 1024 | 1 | MIT |
| `pe_l` | Meta Perception Encoder PE-Core-L/14 (via timm) | full, 336 px | 1024 | 1 | Apache-2.0 |
| `pe_l_face_mid` | PE-Core-L/14, middle blocks 12 + 18 | face, 336 px | 2048 | **4** | Apache-2.0 |
| `pe_l_b22` | PE-Core-L/14, late block 22 | full, 336 px | 1024 | **4** | Apache-2.0 |

These 10 sets and their weights were chosen out of 55 candidate feature sets by **greedy selection** (adding, dropping or up-weighting one set at a time) with repeated cross-validation (`experiments/exp4.py`, `exp8.py`, `exp9.py`, `exp10.py`, `exp11.py`). Each set is unit-normalised and multiplied by √weight, and the concatenation is divided by √(sum of weights) = 4, so every image is one unit-length vector of 16,384 numbers and a set with weight 4 counts four times in the kernel.

**3. Regression.** Two kernel models predict `sqrt(age)`. The square root is used because errors grow with age, and it makes them more uniform. Predictions are squared back and averaged:
- Kernel ridge regression, RBF kernel, α = 0.01, γ = 0.3
- Support vector regression, RBF kernel, C = 10, γ = 0.9, ε = 0.03

**4. Calibration.** Kernel models pull extreme ages toward the middle: in cross-validation, prompts of 85–103 were predicted about 3 years too young. An isotonic regression (a monotone correction curve) is fitted on out-of-fold predictions of the training set and mapped onto new predictions; the final output is half the calibrated and half the raw prediction. Inside cross-validation this curve is fitted on inner folds only, so the reported score stays honest.

Predictions are clipped to [1, 110] and not rounded, since rounding only increases RMSE.

## 3. Results

All numbers are cross-validated RMSE on the training set (stratified 5-fold, repeated 4×). Choices were made on one set of splits (seed 42) and re-checked on a different set (seed 7) to avoid fooling ourselves.

### How each step helped

| Step | CV RMSE |
|---|---|
| Predict the training mean for everyone | 29.5 |
| Zero-shot CLIP text prompts ("a photo of a 40 year old person"), no training | 10.8–14.4 (correlation ≈0.95, but systematically too old) |
| One backbone (DINOv2-L) + ridge regression | 5.56 |
| Four backbones concatenated + ridge | 4.89 |
| + non-linear RBF kernel ridge | 4.68 |
| + predict sqrt(age) | 4.59 |
| + average of kernel ridge and SVR | 4.52 |
| + face close-ups, SigLIP 2 and DINOv2-giant (8 sets, greedy selection) | 4.39 (seed 7) / 4.45 (seed 42) |
| + isotonic calibration of predictions (nested) | 4.34 (seed 7) / 4.40 (seed 42) / 4.40 (seed 123) |
| + SigLIP 2 giant, Perception Encoder and middle-layer features (10 sets) | 4.14 (seed 7) / 4.22 (seed 123) / 4.25 (seed 42) |
| + Perception Encoder late block 22, weighted sets | **4.07 (seed 7) / 4.14 (seed 123) / 4.13 (seed 42)** |

### Final model: error by age group (seed 42 splits)

| Prompt age | Images | RMSE | Mean error (bias) |
|---|---|---|---|
| 0–19 | 77 | 2.08 | +0.49 |
| 20–44 | 97 | 2.83 | −0.19 |
| 45–64 | 99 | 3.89 | −0.02 |
| 65–84 | 70 | 5.31 | +2.05 |
| 85+ | 81 | 5.26 | −2.42 |

The oldest faces remain the hardest: prompts of 72–82 tend to be predicted too old and 90–103 too young, because these faces look very similar.

### Ideas that did not help (kept out of the final model)

| Idea | Result |
|---|---|
| Mirrored images as extra training samples instead of averaging | no change (±0.02) |
| 26-class logistic regression → expected age | worse (5.3–6.1) |
| Zero-shot text-similarity profiles as extra features | no change |
| Predict log(age) | worse (4.80 vs 4.59 for sqrt) |
| Snapping predictions toward the 26 known ages | worse |
| Linear "stretch" calibration of predictions | no change |
| Older-age specialist model blended in for predictions above 50 | worse (4.46–4.57 vs 4.45) |
| Averaging with separate full-image-only and face-only models | no change (4.40 vs 4.39) |
| Transductive pseudo-labelling with the unlabelled test images | no change (4.386 vs 4.392) |
| Target age^p with p = 0.65–1.0, to squash old ages less | worse (4.47–4.58) |
| Weaker regularisation (smaller α, larger C) | worse (4.49–4.53) |
| Stretching only predictions above 75 | mixed: better at 85+, worse overall |
| Fully calibrated predictions (100% isotonic instead of a 50% blend) | worse (4.51) |
| Middle-layer features of DINOv2-giant and of full-image PE / SigLIP 2 | not selected by greedy selection |
| Perception Encoder **giant**, late blocks 40–49 (loaded memory-safely: built on the GPU, weights streamed in) | weaker alone than PE-L's best block (4.80 vs 4.64); no gain when added |
| PE-L blocks at other depths (4–23, face and full) | only block 22 (full image) added value |

### Honest check: nested holdout evaluation
The feature sets and weights were chosen by cross-validation on the same 424 images that the CV score is computed on, so the CV numbers above are optimistic. To measure the real gain, `experiments/exp12.py` hides 25% of the training images, re-runs the **whole selection procedure from scratch** on the other 75% (inner 5-fold CV), and scores it on the hidden 25%. Repeated over 7 random splits:

| Procedure (re-run from scratch on 75%) | Mean holdout RMSE | Wins |
|---|---|---|
| v1-style: greedy over the 11 Step-1/2 sets, no calibration | 4.85 | 1 of 7 |
| v4-style: greedy over all 55 sets with weights, no calibration | 4.52 | |
| **v4-style + isotonic calibration (final procedure)** | **4.47** | **6 of 7** |

The richer procedure is genuinely better on unseen images, by 0.37 on average, but the honest error (4.47, with 25% less training data) is higher than the optimistic CV estimate (4.13). Per-split results: `results/nested_holdout_exp12.csv`.

### How much the leaderboard can vary
Each leaderboard half has only 48 images. Resampling our cross-validation errors shows that a model with a true RMSE of about 4.5 can score anywhere from **about 3.6 to 5.6** on 48 images (90% range). For that reason the public leaderboard was used only as a sanity check, never for tuning.

**Public leaderboard check (v1, before calibration): 5.33.** That is at the high end of the expected range. The sample solution (every age = 45) scores 32.77 on the public half, which means its ages are more spread out than the training set (30.3); only about 1 in 9 random 48-image sets is that extreme. Our predictions on these images are less spread out (30.2), so the model squashed this set toward middle ages more than usual, which matches its known weakness on the oldest faces. The calibration step (§2.4) and all later features were developed afterwards using cross-validation only.

**Public leaderboard check #2 (v4, final model): 5.47**, slightly worse than v1's 5.33 on the same 48 images. In the nested holdout test the v4 procedure lost to the v1 procedure in 1 of 7 splits, so a loss on one small set is unlucky but not surprising; across all splits v4 was clearly better, so it remains the final model.

### Final submission (December 8)
- **How the private test images arrived.** The 48 private test images were not added to the Kaggle data. They came as a separate download (Data tab: "TEST SET - FAU OneDrive link"): `GenerativePromptAgeEstimation-testset.zip`, a folder `test/` with 48 RGB 640×640 JPEGs.
- **Notebook change.** The pipeline originally looked for images only in the `images/` folder of the Kaggle zip, so it would have missed the separate `test/` folder and filled those rows with placeholders. Section 2 of `age_pipeline.ipynb` / `age_pipeline.py` now also scans the upload folder (`/content/age_data` on Colab; override with `AGE_UPLOAD_DIR`) and any folder given in `AGE_EXTRA_IMAGES`. It accepts a repeated file name only if the files are identical, and asks for the test-set zip a second time if test images are still missing. **The model itself is unchanged (v4).**
- **Final run** (Colab, T4 GPU, from raw images): test images available 96 of 96, no placeholder rows; `5-fold CV x4 repeats: RMSE 4.126 +/- 0.082`, identical to the earlier verified run (training data and model unchanged). Settings and library versions are in `results_final/run_info.json`.
- **Faces detected:** 43 of the 48 private images (419 of 424 training images). The other 5 (a cartoon, an extreme close-up, a black-and-white portrait and two portraits with the face high in the frame) use the upper-centre fallback crop, which still contains the face (checked by eye).
- **Submitted file:** [`submission_FINAL.csv`](submission_FINAL.csv) (96 rows; ages 4.4–97.8; private-image mean 49.3, standard deviation 27.1, against 52.1 and 29.5 in training). Public leaderboard: 5.47, the same predictions as check #2 on those 48 images. **Private score: to be added after the competition closes.**

## 4. How to reproduce

### Option A: full pipeline from raw images (GPU, about 40–50 min)
1. Download the competition data from Kaggle (`Download All` on the Data tab).
2. Open `age_pipeline.ipynb` in [Google Colab](https://colab.research.google.com) (File → Upload notebook).
3. Runtime → Change runtime type → **T4 GPU**, then Runtime → **Run all**.
4. When the **Choose Files** button appears, upload the competition zip **and** the released test-set zip (`GenerativePromptAgeEstimation-testset.zip`): select both files in the dialog.
5. At the end the browser downloads `age_pipeline_output.zip` containing `submission.csv`, `cv_report.txt`, `oof_predictions.csv`, `run_info.json` (library versions and settings), `face_boxes.csv`, a face-crop preview and all extracted features.

**Verified:** the final notebook (v4) was run in full from raw images on Google Colab (T4 GPU; Python 3.13.16, torch 2.14.1, transformers 5.22.1, timm 1.0.31, scikit-learn 1.6.1, OpenCV 4.14.0) and printed `5-fold CV x4 repeats: RMSE 4.126 +/- 0.082`, matching the run from the precomputed features in this repository (`4.128 +/- 0.083`) on a different machine. Test predictions agreed within 0.01 years and all 472 face boxes were identical (half-precision GPU arithmetic causes the tiny differences). The final run on December 8 (with the 48 private test images; OpenCV 5.1, so face detection ran through the built-in OpenCV 4 side process) printed the same `4.126 +/- 0.082`.

The same notebook runs on Kaggle (add the competition as input, set GPU and Internet on) or locally (`python age_pipeline.py`, with `AGE_DATA_DIR` pointing at the unzipped data).

### Option B: regression only, from the precomputed features in this repo (CPU, about 30 s)
```bash
pip install numpy pandas scikit-learn pillow opencv-python-headless
AGE_DATA_DIR=/path/to/unzipped/competition/data AGE_FEATURES_DIR=features python age_pipeline.py
```
The features in `features/` come from the final run and cover all 520 images, including the 48 private test images, so this reproduces the final submission exactly (checked: identical `submission.csv`, largest difference 0.000 years). Only the Kaggle CSVs are needed; the images are not read when precomputed features are used.
Expected output: `5-fold CV x4 repeats: RMSE 4.126 +/- 0.082` and `real predictions: 96 | placeholders: 0`.

### Making the final submission (private test images)
The 48 private test images were released as a separate download (see §3, "Final submission"). Start a **fresh** Colab runtime (Runtime → Disconnect and delete runtime) so no old data is reused, run Option A, and upload **both** zips (competition zip + test-set zip) when asked. Features are recomputed for **all** images in one run, so training and test images are processed identically. Check that the output says `test images available: 96` and `placeholders: 0`, upload `submission.csv` on Kaggle, and select it as the only final submission.

## 5. Repository layout

```
age_pipeline.ipynb      end-to-end notebook (Colab / Kaggle)
age_pipeline.py         the same pipeline as a script (notebook is generated from it)
requirements.txt
features/               precomputed embeddings (10 sets) for all 520 images incl. the private test set, face boxes, image index (Option B)
results/                cv_report.txt, oof_predictions.csv from the final model; nested_holdout_exp12.csv
results_final/          the December 8 final run: run_info.json, cv_report.txt, oof_predictions.csv, face-crop preview
submission_FINAL.csv    the submitted final file (all 96 test images)
experiments/            five feature-extraction runs and twelve modelling experiments (see experiments/README.md)
```

## 6. Notes
- Only permissively licensed models and libraries are used (Apache-2.0 / MIT / BSD), as the Kaggle competition rules require.
- Hand labelling or manual inspection of test images was not used.
- Development was assisted by an AI coding assistant (Claude). Experiment design decisions, runs and results were reviewed and run by the author.

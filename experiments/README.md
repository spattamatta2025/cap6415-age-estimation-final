# Experiments

These scripts record how the final model was chosen. They are not needed to reproduce the submission; `age_pipeline.ipynb` does that on its own.

All modelling experiments read the feature files (`*.npz`) and `training.csv` from one folder. The competition's `training.csv` is not included in this repository: copy it next to the features first.

```bash
python experiments/exp4.py path/to/features_folder
```

| Script | Where it ran | What it does | Main finding |
|---|---|---|---|
| `step1_extract_features.py` | Colab T4 GPU | Embeddings from CLIP ViT-L/14-336, SigLIP So400m, DINOv2-L (448 px), OpenCLIP ViT-H/14, for original and mirrored images, plus text embeddings for zero-shot age prompts | Each backbone alone + ridge: 5.6–5.7 RMSE |
| `step2_face_crops_and_more_models.py` | Colab T4 GPU | OpenCV face detection (467/472 found), face-crop embeddings, SigLIP 2 So400m (512 px), DINOv2-giant (448 px) | Adds 7 more feature sets |
| `exp1.py` | CPU | Ridge per backbone, flip handling, concatenation, kernel ridge / SVR, zero-shot, 26-class logistic regression | Concatenation 5.56 → 4.89; RBF kernels → 4.69; zero-shot is well correlated but biased |
| `exp2.py` | CPU | Kernel ridge tuning, sqrt/log targets, zero-shot features, ensembles, error by age, calibration and snapping | sqrt(age) target helps (4.60); errors concentrated at 65+; calibration/snapping do not help |
| `exp3.py` | CPU | sqrt-target KRR and SVR grids, backbone weights, confirmation on new splits | KRR + SVR average: 4.52 |
| `exp4.py` | CPU | All 11 feature sets alone, greedy forward selection, confirmation | 8 selected sets: 4.40 (seed 7) |
| `exp5.py` | CPU | Wider grid, older-age specialist, diverse ensembles, transductive pseudo-labelling (precomputed kernels) | None of the extras helps; final settings chosen here |
| `exp6.py` | CPU | Reducing the squashing of extreme ages: target power, weaker regularisation, top-range stretch, nested isotonic calibration, sqrt/raw blends | Only isotonic calibration helps |
| `exp7.py` | CPU | Confirms isotonic calibration (blend 0.3 / 0.5 / 1.0) on three different split seeds | 50% blend helps on all three seeds (−0.01 to −0.06) |
| `step3_giant_models_and_mid_layers.py` | Colab T4 GPU | SigLIP 2 giant, Perception Encoder PE-Core-L (timm), middle-layer features of DINOv2-giant, SigLIP 2 and PE | Adds 10 more feature sets (PE giant did not fit in free-Colab RAM) |
| `exp8.py` | CPU | Each new set alone, greedy add/drop starting from the 8 chosen sets, confirmation with calibration on seeds 7/123/42 | 10 sets; CV 4.40 → 4.25 (−0.15 to −0.20 on all seeds) |
| `exp9.py` | CPU | Per-set weights (coordinate search) and the test-age-count prior | PE-L face middle layers ×4 helps (−0.03/−0.04); count prior would give ≈ −0.2 but is not used |
| `step4_pe_layers.py` | Colab T4 GPU | PE-L mean token at blocks 4–23, face and full image | Late blocks 20–22 are the strongest single features |
| `exp10.py` | CPU | Each PE-L block alone, greedy add/drop with weights, confirmation | + block 22 (×4), − SigLIP 2 full: CV 4.25 → 4.13 |
| `step5_pe_giant.py` | Colab T4 GPU | PE-Core-G late blocks 40–49, model built on the GPU with weights streamed in (avoids the 15 GB RAM peak) | Loads fine on free Colab |
| `exp11.py` | CPU | PE-giant blocks alone and greedy addition to v4 | No gain: v4 is final |
| `exp12.py` | CPU | Honest nested holdout: hide 25%, re-run the whole selection procedure on 75%, score on the hidden 25% (7 splits) | v4 procedure 4.47 vs v1 procedure 4.85 (v4 wins 6/7); CV numbers are optimistic by ~0.3 |

Protocol: stratified 5-fold cross-validation repeated 4 times. Decisions were made on seed-42 splits and re-checked on seed-7 splits.

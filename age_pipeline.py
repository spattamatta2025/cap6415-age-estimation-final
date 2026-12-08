# %% [markdown]
# # CAP6415 - Generative Prompt Age Estimation: full pipeline
#
# Predicts the age written in the text prompt that was used to generate each portrait.
#
# **Pipeline:** face detection -> frozen features from 7 pretrained vision models (10 weighted feature sets:
# full image + face close-up, final, middle and late layers) -> kernel ridge + SVR on sqrt(age) -> averaged
# -> isotonic calibration -> `submission.csv`.
#
# **How to run**
# - **Google Colab:** Runtime -> Change runtime type -> T4 GPU, then Runtime -> Run all.
#   When the "Choose Files" button appears, upload the competition zip (downloaded from Kaggle) together with
#   the released test-set zip (GenerativePromptAgeEstimation-testset.zip): select both files in the dialog.
# - **Kaggle:** add the competition data as input, set Accelerator = GPU and Internet = On, then Run all.
# - **No GPU?** Set the environment variable `AGE_FEATURES_DIR` to a folder that holds the
#   precomputed `features/*.npz` files from this repository; extraction is then skipped.
#
# Runtime on a T4 GPU: about 40-50 minutes (including downloading ~30 GB of model weights).
# If the Colab session crashes or restarts, run all cells again: finished feature files are reused.

# %%
# ---------- 1. Setup ----------
import os, sys, glob, json, time, zipfile, platform
import numpy as np
import pandas as pd

SEED = 42
np.random.seed(SEED)

try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else ("/content" if IN_COLAB else os.getcwd())
OUT = os.path.join(WORK, "age_pipeline_output")
PRECOMPUTED = os.environ.get("AGE_FEATURES_DIR")          # optional: skip GPU feature extraction
FEAT_DIR = PRECOMPUTED or os.path.join(OUT, "features")
os.makedirs(OUT, exist_ok=True)
os.makedirs(FEAT_DIR, exist_ok=True)

# The feature sets chosen by greedy selection with repeated cross-validation (experiments/exp4, exp8, exp10).
# (name, model id, model family, image view, feature kind, weight)
#   kind "pooled": the model's image embedding; "mid": mean tokens of two middle layers (1/2 and 3/4 depth);
#   "block:N": mean tokens of block N. Weight: how much the set counts in the kernel (exp9/exp10).
FEATURE_SETS = [
    ("siglip2_so400m_face_mid", "google/siglip2-so400m-patch16-512",     "hf-clip", "face", "mid",      1.0),
    ("siglip2_g",               "google/siglip2-giant-opt-patch16-384",  "hf-clip", "full", "pooled",   1.0),
    ("siglip_so400m",           "google/siglip-so400m-patch14-384",      "hf-clip", "full", "pooled",   1.0),
    ("siglip_so400m_face",      "google/siglip-so400m-patch14-384",      "hf-clip", "face", "pooled",   1.0),
    ("clip_h14_laion",          "laion/CLIP-ViT-H-14-laion2B-s32B-b79K", "hf-clip", "full", "pooled",   1.0),
    ("dinov2_g_face",           "facebook/dinov2-giant",                 "dino",    "face", "pooled",   1.0),
    ("dinov2_l",                "facebook/dinov2-large",                 "dino",    "full", "pooled",   1.0),
    ("pe_l",                    "vit_pe_core_large_patch14_336.fb",      "timm",    "full", "pooled",   1.0),
    ("pe_l_face_mid",           "vit_pe_core_large_patch14_336.fb",      "timm",    "face", "mid",      4.0),
    ("pe_l_b22",                "vit_pe_core_large_patch14_336.fb",      "timm",    "full", "block:22", 4.0),
]
# Regressor settings chosen by cross-validation (experiments/exp5.py)
KRR_PARAMS = dict(alpha=0.01, kernel="rbf", gamma=0.3)
SVR_PARAMS = dict(C=10, epsilon=0.03, kernel="rbf", gamma=0.9)
CALIB_WEIGHT = 0.5   # share of the isotonic-calibrated prediction (experiments/exp7.py)
print("Python", platform.python_version(), "| Colab" if IN_COLAB else "", "| output folder:", OUT)

# %%
# ---------- 2. Find (or upload) the competition data and the released test images ----------
UPLOAD_DIR = os.environ.get("AGE_UPLOAD_DIR", "/content/age_data")
IMG_EXT = (".jpg", ".jpeg", ".png")

def find_data_root():
    for base in ["/kaggle/input", "/content", os.getcwd()]:
        if not os.path.isdir(base):
            continue
        for root, dirs, files in os.walk(base):
            if "training.csv" in files and os.path.isdir(os.path.join(root, "images")):
                return root
    return None

def extract_uploads(uploaded, dest):
    for fname in uploaded:
        if fname.lower().endswith(".zip"):
            with zipfile.ZipFile(fname) as zf:
                zf.extractall(dest)

DATA = os.environ.get("AGE_DATA_DIR") or find_data_root()
if DATA is None and IN_COLAB:
    from google.colab import files
    print("Upload BOTH zips (select both in the dialog): the competition zip from Kaggle "
          "and the released test-set zip (GenerativePromptAgeEstimation-testset.zip):")
    extract_uploads(files.upload(), UPLOAD_DIR)
    DATA = find_data_root()
if DATA is None:
    raise FileNotFoundError("Competition data not found (Kaggle: Add Input -> Competitions; Colab: upload the zip).")

train_df = pd.read_csv(os.path.join(DATA, "training.csv"), encoding="utf-8-sig")
test_df = pd.read_csv(os.path.join(DATA, "test.csv"), encoding="utf-8-sig")

def scan_images():
    """Images in the competition's images/ folder plus released test images extracted elsewhere
    (the separate test-set zip unpacks to test/). A repeated file name is allowed only for identical files."""
    roots = [os.path.join(DATA, "images")] + [r for r in (UPLOAD_DIR, os.environ.get("AGE_EXTRA_IMAGES", ""))
                                              if r and os.path.isdir(r)]
    found = {}
    for r in roots:
        for p in sorted(glob.glob(os.path.join(r, "**", "*"), recursive=True)):
            if not p.lower().endswith(IMG_EXT) or os.path.abspath(p).startswith(os.path.abspath(OUT)):
                continue
            n = os.path.basename(p)
            if n in found:
                if os.path.realpath(found[n]) != os.path.realpath(p) and open(found[n], "rb").read() != open(p, "rb").read():
                    raise ValueError(f"Two different images share the file name {n}")
                continue
            found[n] = p
    return sorted(found.values())

paths = scan_images()
n_test_imgs = int(test_df["Image"].isin(set(os.path.basename(p) for p in paths)).sum())
if n_test_imgs < len(test_df) and IN_COLAB:
    from google.colab import files
    print(f"{len(test_df) - n_test_imgs} test images are missing. Upload the test-set zip now "
          "(GenerativePromptAgeEstimation-testset.zip), or cancel to continue with placeholders:")
    try:
        extract_uploads(files.upload(), UPLOAD_DIR)
    except Exception as e:
        print("No extra upload:", e)
    paths = scan_images()
names = [os.path.basename(p) for p in paths]
folders = pd.Series([os.path.basename(os.path.dirname(p)) for p in paths]).value_counts().to_dict()
have = set(names)
n_test_imgs = int(test_df["Image"].isin(have).sum())
print(f"Data: {DATA}\nImages: {len(paths)} {folders}")
print(f"Training rows: {len(train_df)} (all images present: {train_df['Image'].isin(have).all()})")
print(f"Test rows: {len(test_df)} | test images available: {n_test_imgs}")
if n_test_imgs < len(test_df):
    print(f"NOTE: {len(test_df) - n_test_imgs} test images are not released yet; "
          "their rows will be filled with the training mean (fine for a public-leaderboard check only).")

# %%
# ---------- 3. Face detection (OpenCV Haar cascade) ----------
import subprocess
import cv2
from PIL import Image, ImageOps

# The detector code is kept as text so it can also run in a separate process with OpenCV 4
# (OpenCV 5.1+ removed the Haar cascade detector; see detect_faces below).
FACE_CODE = r"""
import os, numpy as np, cv2
CASCADE_FILE = "haarcascade_frontalface_default.xml"

def load_cascade(work):
    local = os.path.join(cv2.data.haarcascades, CASCADE_FILE) if hasattr(cv2, "data") else ""
    if not os.path.exists(local):  # some OpenCV builds do not ship the cascade files: fetch from the OpenCV repo
        import urllib.request
        local = os.path.join(work, CASCADE_FILE)
        if not os.path.exists(local):
            urllib.request.urlretrieve(
                "https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/" + CASCADE_FILE, local)
    c = cv2.CascadeClassifier(local)
    if c.empty():
        raise RuntimeError("face cascade could not be loaded")
    return c

def face_box(path, cascade):
    # Tight square box around the largest detected face; upper-centre crop if no face is found.
    im = cv2.imread(path)
    H, W = im.shape[:2]
    faces = cascade.detectMultiScale(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY),
                                     scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        side = int(0.7 * min(W, H))
        x0, y0 = (W - side) // 2, int(0.05 * H)
        return x0, y0, x0 + side, y0 + side, 0
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    side = int(1.2 * max(w, h))
    cx, cy = x + w / 2, y + h / 2 - 0.05 * h
    x0 = int(np.clip(cx - side / 2, 0, max(0, W - side)))
    y0 = int(np.clip(cy - side / 2, 0, max(0, H - side)))
    return x0, y0, min(W, x0 + side), min(H, y0 + side), 1

def detect_all(paths, work):
    cascade = load_cascade(work)
    return [tuple(int(v) for v in face_box(p, cascade)) for p in paths]
"""

def detect_faces(paths):
    """Face boxes with this Python's OpenCV if it still has CascadeClassifier (OpenCV 4.x);
    otherwise install OpenCV 4 into a side folder and run the identical code in a separate process."""
    if hasattr(cv2, "CascadeClassifier"):
        ns = {}
        exec(FACE_CODE, ns)
        return ns["detect_all"](paths, WORK)
    print(f"OpenCV {cv2.__version__} has no Haar face detector; running detection with OpenCV 4 in a side process...")
    side = os.path.join(WORK, "opencv4_side")
    if not os.path.isdir(os.path.join(side, "cv2")):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", side,
                        "opencv-python-headless<5"], check=True)
    job = os.path.join(WORK, "face_job.json"); result = os.path.join(WORK, "face_boxes.json")
    with open(job, "w") as fh:
        json.dump({"paths": paths, "work": WORK, "out": result}, fh)
    runner = os.path.join(WORK, "face_runner.py")
    with open(runner, "w") as fh:
        fh.write("import sys, json\nsys.path.insert(0, %r)\n" % side + FACE_CODE +
                 "\nj = json.load(open(%r))\nimport cv2 as _c; print('side-process OpenCV', _c.__version__)\n"
                 "json.dump(detect_all(j['paths'], j['work']), open(j['out'], 'w'))\n" % job)
    subprocess.run([sys.executable, runner], check=True)
    return [tuple(b) for b in json.load(open(result))]

if PRECOMPUTED:
    print("Using precomputed features from", PRECOMPUTED, "- skipping face detection.")
else:
    t0 = time.time()
    boxes = detect_faces(paths)
    print(f"Faces detected in {sum(b[4] for b in boxes)}/{len(paths)} images ({time.time() - t0:.0f}s)")
    pd.DataFrame(boxes, columns=["x0", "y0", "x1", "y1", "detected"]).assign(Image=names) \
      .to_csv(os.path.join(OUT, "face_boxes.csv"), index=False)
    sheet = Image.new("RGB", (8 * 128, 3 * 128), "white")
    for i in range(min(24, len(paths))):
        sheet.paste(Image.open(paths[i]).convert("RGB").crop(boxes[i][:4]).resize((128, 128)),
                    ((i % 8) * 128, (i // 8) * 128))
    sheet.save(os.path.join(OUT, "face_crops_preview.jpg"), quality=85)

# %%
# ---------- 4. Feature extraction with frozen pretrained models ----------
def cached_ok(name):
    f = os.path.join(FEAT_DIR, f"{name}.npz")
    if not os.path.exists(f):
        return False
    z = np.load(f, allow_pickle=False)
    return list(z["names"]) == names   # recompute if the image list changed (e.g. new test images)

def extract_all():
    import torch
    from transformers import AutoProcessor, AutoModel, AutoImageProcessor
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    if device == "cpu":
        raise RuntimeError("No GPU found. In Colab: Runtime -> Change runtime type -> T4 GPU -> Save, then Run all again. "
                           "(To skip extraction without a GPU, set AGE_FEATURES_DIR to the repository's features folder.)")
    BS = 8

    def load_img(i, flip, view):
        im = Image.open(paths[i]).convert("RGB")
        if view == "face":
            im = im.crop(boxes[i][:4])
        return ImageOps.mirror(im) if flip else im

    def pooled(out):
        if torch.is_tensor(out):
            return out
        for key in ("image_embeds", "pooler_output"):
            v = getattr(out, key, None)
            if v is not None:
                return v
        return out[0]

    def load_model(mid, fam):
        """Returns (preprocess(list of PIL) -> tensor, embed(tensor, kind) -> tensor, model)."""
        if fam == "timm":
            try:
                import timm
            except ImportError:
                import subprocess
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm"], check=True)
                import timm
            model = timm.create_model(mid, pretrained=True, num_classes=0).to(device).eval().to(dtype)
            tf = timm.data.create_transform(**timm.data.resolve_model_data_config(model), is_training=False)
            nblk = len(model.blocks); layers = [int(0.5 * nblk), int(0.75 * nblk)]
            prep = lambda ims: torch.stack([tf(im) for im in ims]).to(device, dtype)
            def embed(x, kind):
                if kind == "pooled":
                    return model(x)
                idx = [int(kind.split(":")[1])] if kind.startswith("block:") else layers
                inter = model.forward_intermediates(x, indices=idx, intermediates_only=True)
                return torch.cat([t.float().mean(dim=(2, 3)) if t.ndim == 4 else t.float().mean(1) for t in inter], 1)
            return prep, embed, model
        if fam == "dino":
            try:
                proc = AutoImageProcessor.from_pretrained(mid, size={"shortest_edge": 448},
                                                          crop_size={"height": 448, "width": 448})
            except Exception as e:
                print(f"WARNING: could not set 448px for DINOv2 ({e}); using the default resolution.")
                proc = AutoImageProcessor.from_pretrained(mid)
        else:
            proc = AutoProcessor.from_pretrained(mid)
        model = AutoModel.from_pretrained(mid, torch_dtype=dtype).to(device).eval()
        mdt = next(model.parameters()).dtype
        prep = lambda ims: proc(images=ims, return_tensors="pt")["pixel_values"].to(device, mdt)
        def embed(x, kind):
            if fam == "dino":
                o = model(pixel_values=x)
                return torch.cat([o.pooler_output, o.last_hidden_state[:, 1:].mean(1)], 1)
            if kind == "pooled":
                return pooled(model.get_image_features(pixel_values=x))
            hs = model.vision_model(pixel_values=x, output_hidden_states=True).hidden_states
            L = len(hs) - 1
            return torch.cat([hs[l].mean(1) for l in (L // 2, (3 * L) // 4)], 1)
        return prep, embed, model

    by_model = {}
    for name, mid, fam, view, kind, _w in FEATURE_SETS:
        if not cached_ok(name):
            by_model.setdefault((mid, fam), []).append((name, view, kind))
    for (mid, fam), jobs in by_model.items():
        t0 = time.time()
        print(f"\n=== {mid}: {[j[0] for j in jobs]}", flush=True)
        prep, embed, model = load_model(mid, fam)
        for name, view, kind in jobs:
            feats = {}
            for flip in (False, True):
                chunks = []
                for i in range(0, len(paths), BS):
                    x = prep([load_img(j, flip, view) for j in range(i, min(i + BS, len(paths)))])
                    with torch.inference_mode():
                        chunks.append(embed(x, kind).float().cpu().numpy())
                feats["flip" if flip else "orig"] = np.concatenate(chunks)
            np.savez_compressed(os.path.join(FEAT_DIR, f"{name}.npz"), names=np.array(names),
                                orig=feats["orig"], flip=feats["flip"])
            print(f"   saved {name}.npz {feats['orig'].shape}", flush=True)
        del model, prep, embed
        if device == "cuda":
            torch.cuda.empty_cache()
        print(f"   ({time.time() - t0:.0f}s)", flush=True)

if PRECOMPUTED:
    missing = [n for n, *_ in FEATURE_SETS if not os.path.exists(os.path.join(FEAT_DIR, f"{n}.npz"))]
    if missing:
        raise FileNotFoundError(f"Precomputed features missing: {missing}")
else:
    extract_all()

# %%
# ---------- 5. Build the feature matrix ----------
from sklearn.preprocessing import normalize

def load_set(name):
    z = np.load(os.path.join(FEAT_DIR, f"{name}.npz"), allow_pickle=False)
    pos = {k: i for i, k in enumerate(z["names"])}
    # average the original and mirrored image (test-time augmentation), unit-normalise
    return pos, normalize(normalize(z["orig"]) + normalize(z["flip"]))

blocks, pos = [], None
for name, *_, weight in FEATURE_SETS:
    p, f = load_set(name)
    if pos is None:
        pos = p
    elif p != pos:
        raise ValueError(f"{name}: image order differs from the other feature files")
    blocks.append(np.sqrt(weight) * f)                # a set with weight w counts w times in the kernel
X_all = np.hstack(blocks) / np.sqrt(sum(f[-1] for f in FEATURE_SETS))   # each row has unit length
X_train = X_all[[pos[k] for k in train_df["Image"]]]
y_train = train_df["Age"].values.astype(float)
print("Feature matrix:", X_all.shape, "| training:", X_train.shape)

# %%
# ---------- 6. Model + honest cross-validation estimate ----------
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.isotonic import IsotonicRegression

def fit_base(X, y):
    t = np.sqrt(y)                     # errors grow with age; sqrt evens them out
    return KernelRidge(**KRR_PARAMS).fit(X, t), SVR(**SVR_PARAMS).fit(X, t)

def predict_base(models, X):
    krr, svr = models
    return (np.square(krr.predict(X)) + np.square(svr.predict(X))) / 2

def fit(X, y):
    """Base models + isotonic calibration learned from inner out-of-fold predictions.
    The kernel models pull extreme ages toward the middle (e.g. 103 -> ~95); the calibration
    curve partly undoes that. Half calibrated + half raw prediction worked best in CV."""
    inner = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y.astype(int)):
        inner[b] = predict_base(fit_base(X[a], y[a]), X[b])
    iso = IsotonicRegression(out_of_bounds="clip").fit(inner, y)
    return fit_base(X, y), iso

def predict(model, X):
    base_models, iso = model
    p = predict_base(base_models, X)
    return np.clip((1 - CALIB_WEIGHT) * p + CALIB_WEIGHT * iso.predict(p), 1, 110)

cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=4, random_state=SEED)
oof = np.zeros((4, len(y_train)))
for k, (tri, tei) in enumerate(cv.split(X_train, y_train.astype(int))):
    oof[k // 5, tei] = predict(fit(X_train[tri], y_train[tri]), X_train[tei])
rmse_rep = np.sqrt(((oof - y_train) ** 2).mean(1))
p = oof.mean(0)
lines = [f"5-fold CV x4 repeats: RMSE {rmse_rep.mean():.3f} +/- {rmse_rep.std():.3f}",
         "RMSE by age range:"]
for lo, hi in [(0, 20), (20, 45), (45, 65), (65, 85), (85, 120)]:
    m = (y_train >= lo) & (y_train < hi)
    lines.append(f"  {lo:3d}-{hi:3d}: n={m.sum():3d}  RMSE {np.sqrt(np.mean((p[m] - y_train[m]) ** 2)):.2f}  "
                 f"bias {np.mean(p[m] - y_train[m]):+.2f}")
report = "\n".join(lines)
print(report)
with open(os.path.join(OUT, "cv_report.txt"), "w") as fh:
    fh.write(report + "\n")
pd.DataFrame({"Image": train_df["Image"], "Age": y_train, "oof_pred": p}).to_csv(
    os.path.join(OUT, "oof_predictions.csv"), index=False)

# %%
# ---------- 7. Train on all training images, predict the test set, write submission.csv ----------
final = fit(X_train, y_train)
fill = round(float(y_train.mean()), 2)
ages, n_real = [], 0
for im in test_df["Image"]:
    if im in pos:
        ages.append(round(float(predict(final, X_all[[pos[im]]])[0]), 2))
        n_real += 1
    else:
        ages.append(fill)
sub = pd.DataFrame({"Image": test_df["Image"], "Age": ages})
sub_path = os.path.join(OUT, "submission.csv")
sub.to_csv(sub_path, index=False, encoding="utf-8")

chk = pd.read_csv(sub_path)
assert list(chk.columns) == ["Image", "Age"] and len(chk) == len(test_df) and chk["Age"].notna().all()
print(f"submission.csv written: {len(chk)} rows | real predictions: {n_real} | placeholders: {len(chk) - n_real}")
if n_real < len(chk):
    print("  -> Placeholders present: OK for a public check, NOT for the final private submission.")
print(chk.head())

# %%
# ---------- 8. Record the run (versions, settings, results) and package outputs ----------
def ver(mod):
    try:
        return __import__(mod).__version__
    except Exception:
        return "n/a"

info = dict(seed=SEED, python=platform.python_version(),
            versions={m: ver(m) for m in ["numpy", "pandas", "sklearn", "torch", "transformers", "timm", "cv2", "PIL"]},
            feature_sets={f[0]: f[-1] for f in FEATURE_SETS}, krr=KRR_PARAMS, svr=SVR_PARAMS, calib_weight=CALIB_WEIGHT,
            cv_rmse_mean=float(rmse_rep.mean()), cv_rmse_std=float(rmse_rep.std()),
            n_train=int(len(y_train)), n_test_rows=int(len(test_df)), n_test_predicted=int(n_real),
            precomputed_features=bool(PRECOMPUTED))
with open(os.path.join(OUT, "run_info.json"), "w") as fh:
    json.dump(info, fh, indent=2)
print(json.dumps(info, indent=2))

zip_path = os.path.join(WORK, "age_pipeline_output.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for root, _, files in os.walk(OUT):
        for f in files:
            full = os.path.join(root, f)
            zf.write(full, arcname=os.path.relpath(full, OUT))
print(f"\nDONE. All outputs: {zip_path} ({os.path.getsize(zip_path) / 1e6:.1f} MB)")
if IN_COLAB:
    from google.colab import files
    files.download(zip_path)

# ============================================================
# CAP6415 - Generative Prompt Age Estimation
# STEP 1: Turn every image into feature vectors using pretrained models
#
# Works in Kaggle notebooks AND Google Colab. Paste into ONE cell and run.
#   Kaggle: GPU accelerator ON + Internet ON. Data is attached automatically.
#   Colab:  Runtime -> Change runtime type -> T4 GPU. When a "Choose Files"
#           button appears, pick the competition zip you downloaded from Kaggle.
# Output: age_features.zip (download it when done)
# ============================================================

import os, glob, time, zipfile
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

# ---------- 1. Find the competition data ----------
SEARCH_DIRS = ["/kaggle/input", "/content", os.getcwd()]

def find_data_root():
    for base in SEARCH_DIRS:
        if not os.path.isdir(base):
            continue
        for root, dirs, files in os.walk(base):
            if "training.csv" in files and os.path.isdir(os.path.join(root, "images")):
                return root
    return None

DATA = find_data_root()
if DATA is None and IN_COLAB:
    from google.colab import files
    print("Upload the competition zip you downloaded from Kaggle:")
    uploaded = files.upload()
    for fname in uploaded:
        if fname.lower().endswith(".zip"):
            with zipfile.ZipFile(fname) as zf:
                zf.extractall("/content/age_data")
    DATA = find_data_root()
if DATA is None:
    raise FileNotFoundError(
        "Competition data not found. Kaggle: right sidebar -> Input -> Add Input -> Competitions. "
        "Colab: re-run this cell and upload the competition zip."
    )

WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else "/content"
OUT = os.path.join(WORK, "features")
os.makedirs(OUT, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if device == "cuda" else torch.float32
BS = 16
print("Data folder:", DATA)
print("Device:", device)
if device == "cpu":
    print("WARNING: No GPU found. Turn on the GPU accelerator in notebook settings, then run again.")

# Every image in the dataset (training + validation, and later the private test images)
paths = sorted(
    p for p in glob.glob(os.path.join(DATA, "images", "**", "*"), recursive=True)
    if p.lower().endswith((".jpg", ".jpeg", ".png"))
)
names = [os.path.basename(p) for p in paths]
folders = [os.path.basename(os.path.dirname(p)) for p in paths]
print(len(paths), "images found:", pd.Series(folders).value_counts().to_dict())
pd.DataFrame({"Image": names, "folder": folders}).to_csv(f"{OUT}/image_index.csv", index=False)

train_df = pd.read_csv(os.path.join(DATA, "training.csv"), encoding="utf-8-sig")
train_df.to_csv(f"{OUT}/training.csv", index=False)

# Text prompts for zero-shot "how old does this look" signals
AGES = list(range(1, 111))
TEMPLATES = [
    "a photo of a {a} year old person",
    "a portrait photo of a {a}-year-old",
]

def load_img(p, flip):
    im = Image.open(p).convert("RGB")
    return ImageOps.mirror(im) if flip else im

def as_tensor(out, kind):
    """Works across transformers versions: returns the embedding tensor."""
    if torch.is_tensor(out):
        return out
    for key in (f"{kind}_embeds", "pooler_output"):
        v = getattr(out, key, None)
        if v is not None:
            return v
    return out[0]

def free(model):
    del model
    if device == "cuda":
        torch.cuda.empty_cache()

# ---------- 2. CLIP-style models (image + text embeddings) ----------
from transformers import AutoProcessor, AutoModel, AutoImageProcessor

def run_clip_like(model_id, short):
    t0 = time.time()
    print(f"\n=== {short}: {model_id}")
    proc = AutoProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id, torch_dtype=DTYPE).to(device).eval()
    feats = {}
    for flip in (False, True):
        chunks = []
        for i in range(0, len(paths), BS):
            ims = [load_img(p, flip) for p in paths[i:i + BS]]
            px = proc(images=ims, return_tensors="pt")["pixel_values"].to(device, DTYPE)
            with torch.inference_mode():
                emb = as_tensor(model.get_image_features(pixel_values=px), "image")
            chunks.append(emb.float().cpu().numpy())
        feats["flip" if flip else "orig"] = np.concatenate(chunks)
    text = []
    for tpl in TEMPLATES:
        prompts = [tpl.format(a=a) for a in AGES]
        if "siglip" in model_id:
            tok = proc(text=prompts, padding="max_length", max_length=64,
                       truncation=True, return_tensors="pt")
            tok = {"input_ids": tok["input_ids"].to(device)}
        else:
            tok = proc(text=prompts, padding=True, truncation=True, return_tensors="pt")
            tok = {k: tok[k].to(device) for k in ("input_ids", "attention_mask") if k in tok}
        with torch.inference_mode():
            te = as_tensor(model.get_text_features(**tok), "text")
        text.append(te.float().cpu().numpy())
    np.savez_compressed(f"{OUT}/{short}.npz", names=np.array(names),
                        orig=feats["orig"], flip=feats["flip"],
                        text=np.stack(text), text_ages=np.array(AGES))
    print(f"   saved {short}.npz  image feats {feats['orig'].shape}  ({time.time() - t0:.0f}s)")
    free(model)

# ---------- 3. DINOv2 (image-only, strong on fine detail like wrinkles) ----------
def run_dinov2(model_id, short, res=448):
    t0 = time.time()
    print(f"\n=== {short}: {model_id} at {res}px")
    try:
        proc = AutoImageProcessor.from_pretrained(
            model_id, size={"shortest_edge": res}, crop_size={"height": res, "width": res})
    except Exception:
        proc = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id, torch_dtype=DTYPE).to(device).eval()
    feats = {}
    for flip in (False, True):
        chunks = []
        for i in range(0, len(paths), BS):
            ims = [load_img(p, flip) for p in paths[i:i + BS]]
            px = proc(images=ims, return_tensors="pt")["pixel_values"].to(device, DTYPE)
            with torch.inference_mode():
                out = model(pixel_values=px)
            cls = out.pooler_output
            mean_patch = out.last_hidden_state[:, 1:].mean(dim=1)
            chunks.append(torch.cat([cls, mean_patch], dim=1).float().cpu().numpy())
        feats["flip" if flip else "orig"] = np.concatenate(chunks)
    np.savez_compressed(f"{OUT}/{short}.npz", names=np.array(names),
                        orig=feats["orig"], flip=feats["flip"])
    print(f"   saved {short}.npz  image feats {feats['orig'].shape}  ({time.time() - t0:.0f}s)")
    free(model)

# ---------- 4. Run all models (one failing model will not stop the others) ----------
JOBS = [
    (run_clip_like, "openai/clip-vit-large-patch14-336", "clip_l336"),
    (run_clip_like, "google/siglip-so400m-patch14-384", "siglip_so400m"),
    (run_dinov2,    "facebook/dinov2-large",             "dinov2_l"),
    (run_clip_like, "laion/CLIP-ViT-H-14-laion2B-s32B-b79K", "clip_h14_laion"),
]
done = []
for fn, mid, short in JOBS:
    try:
        fn(mid, short)
        done.append(short)
    except Exception as e:
        print(f"   !! {short} FAILED: {type(e).__name__}: {e}")
print("\nFinished models:", done)

# ---------- 5. Quick sanity check: 5-fold CV RMSE with a simple ridge model ----------
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.preprocessing import normalize

y = train_df["Age"].values.astype(float)
for short in done:
    z = np.load(f"{OUT}/{short}.npz")
    idx = {n: i for i, n in enumerate(z["names"])}
    rows = [idx[n] for n in train_df["Image"]]
    X = normalize((z["orig"][rows] + z["flip"][rows]) / 2)
    pred = cross_val_predict(RidgeCV(alphas=np.logspace(-3, 3, 13)), X, y,
                             cv=KFold(5, shuffle=True, random_state=0))
    print(f"{short:16s} 5-fold CV RMSE = {np.sqrt(np.mean((pred - y) ** 2)):.2f}")

# ---------- 6. Zip everything for download ----------
zip_path = os.path.join(WORK, "age_features.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(os.listdir(OUT)):
        zf.write(os.path.join(OUT, f), arcname=f)
print(f"\nDONE. Created {zip_path} ({os.path.getsize(zip_path) / 1e6:.1f} MB)")
if IN_COLAB:
    from google.colab import files
    files.download(zip_path)  # your browser will download it
else:
    print("Download it from the Output panel (right sidebar).")

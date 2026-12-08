# ============================================================
# CAP6415 - Generative Prompt Age Estimation
# STEP 2: face close-up features + two stronger models
#
# Works in Google Colab (T4 GPU) and Kaggle (GPU + Internet ON).
# Paste into ONE cell and run. In Colab, upload the competition zip
# when the "Choose Files" button appears (skipped if already uploaded
# in this session).
# Output: age_features_step2.zip (downloads automatically in Colab)
# ============================================================

import os, glob, time, zipfile
import numpy as np
import pandas as pd
import torch
import cv2
from PIL import Image, ImageOps, ImageDraw

try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

# ---------- 1. Find (or upload) the competition data ----------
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
    for fname in files.upload():
        if fname.lower().endswith(".zip"):
            with zipfile.ZipFile(fname) as zf:
                zf.extractall("/content/age_data")
    DATA = find_data_root()
if DATA is None:
    raise FileNotFoundError("Competition data not found (Kaggle: Add Input -> Competitions; Colab: upload the zip).")

WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else "/content"
OUT = os.path.join(WORK, "features_step2")
os.makedirs(OUT, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if device == "cuda" else torch.float32
BS = 16
print("Data folder:", DATA, "| Device:", device)

paths = sorted(p for p in glob.glob(os.path.join(DATA, "images", "**", "*"), recursive=True)
               if p.lower().endswith((".jpg", ".jpeg", ".png")))
names = [os.path.basename(p) for p in paths]
print(len(paths), "images found")

# ---------- 2. Face detection (OpenCV Haar cascade, BSD license, no download) ----------
CASCADE_FILE = "haarcascade_frontalface_default.xml"

def load_cascade():
    local = os.path.join(getattr(cv2, "data", None).haarcascades, CASCADE_FILE) if hasattr(cv2, "data") else ""
    if not os.path.exists(local):  # OpenCV 5 no longer ships this file: fetch it from the OpenCV repo
        import urllib.request
        local = os.path.join(WORK, CASCADE_FILE)
        if not os.path.exists(local):
            urllib.request.urlretrieve(
                "https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/" + CASCADE_FILE, local)
    c = cv2.CascadeClassifier(local)
    if c.empty():
        raise RuntimeError("face cascade could not be loaded")
    return c

try:
    cascade = load_cascade()
except Exception as e:
    cascade = None
    print(f"WARNING: face detector unavailable ({e}); using a fixed center crop for every image.")

def face_box(path):
    """Tight square box around the largest face (skin detail); full-image features already cover hair."""
    im = cv2.imread(path)
    H, W = im.shape[:2]
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    faces = [] if cascade is None else cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        side = int(0.7 * min(W, H))  # fallback: upper-center crop
        x0, y0 = (W - side) // 2, int(0.05 * H)
        return x0, y0, x0 + side, y0 + side, 0
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    side = int(1.2 * max(w, h))
    cx, cy = x + w / 2, y + h / 2 - 0.05 * h
    x0 = int(np.clip(cx - side / 2, 0, max(0, W - side)))
    y0 = int(np.clip(cy - side / 2, 0, max(0, H - side)))
    return x0, y0, min(W, x0 + side), min(H, y0 + side), 1

t0 = time.time()
boxes = [face_box(p) for p in paths]
found = sum(b[4] for b in boxes)
print(f"Faces detected in {found}/{len(paths)} images ({time.time() - t0:.0f}s); others use a center crop.")
pd.DataFrame(boxes, columns=["x0", "y0", "x1", "y1", "detected"]).assign(Image=names) \
  .to_csv(f"{OUT}/face_boxes.csv", index=False)

# preview sheet of the first 24 crops, for a visual check
sheet = Image.new("RGB", (8 * 128, 3 * 128), "white")
for i in range(min(24, len(paths))):
    x0, y0, x1, y1, _ = boxes[i]
    sheet.paste(Image.open(paths[i]).convert("RGB").crop((x0, y0, x1, y1)).resize((128, 128)),
                ((i % 8) * 128, (i // 8) * 128))
sheet.save(f"{OUT}/face_crops_preview.jpg", quality=85)

def load_img(i, flip, view):
    im = Image.open(paths[i]).convert("RGB")
    if view == "face":
        im = im.crop(boxes[i][:4])
    return ImageOps.mirror(im) if flip else im

def as_tensor(out, kind):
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

from transformers import AutoProcessor, AutoModel, AutoImageProcessor
AGES = list(range(1, 111))
TEMPLATES = ["a photo of a {a} year old person", "a portrait photo of a {a}-year-old"]

def run_clip_like(model_id, short, view):
    t0 = time.time(); print(f"\n=== {short}: {model_id} [{view}]")
    proc = AutoProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id, torch_dtype=DTYPE).to(device).eval()
    feats = {}
    for flip in (False, True):
        chunks = []
        for i in range(0, len(paths), BS):
            ims = [load_img(j, flip, view) for j in range(i, min(i + BS, len(paths)))]
            px = proc(images=ims, return_tensors="pt")["pixel_values"].to(device, next(model.parameters()).dtype)
            with torch.inference_mode():
                chunks.append(as_tensor(model.get_image_features(pixel_values=px), "image").float().cpu().numpy())
        feats["flip" if flip else "orig"] = np.concatenate(chunks)
    text = []
    for tpl in TEMPLATES:
        prompts = [tpl.format(a=a) for a in AGES]
        if "siglip" in model_id:
            tok = proc(text=prompts, padding="max_length", max_length=64, truncation=True, return_tensors="pt")
            tok = {"input_ids": tok["input_ids"].to(device)}
        else:
            tok = proc(text=prompts, padding=True, truncation=True, return_tensors="pt")
            tok = {k: tok[k].to(device) for k in ("input_ids", "attention_mask") if k in tok}
        with torch.inference_mode():
            text.append(as_tensor(model.get_text_features(**tok), "text").float().cpu().numpy())
    np.savez_compressed(f"{OUT}/{short}.npz", names=np.array(names), orig=feats["orig"], flip=feats["flip"],
                        text=np.stack(text), text_ages=np.array(AGES))
    print(f"   saved {short}.npz {feats['orig'].shape} ({time.time() - t0:.0f}s)")
    free(model)

def run_dinov2(model_id, short, view, res=448):
    t0 = time.time(); print(f"\n=== {short}: {model_id} [{view}] at {res}px")
    try:
        proc = AutoImageProcessor.from_pretrained(model_id, size={"shortest_edge": res},
                                                  crop_size={"height": res, "width": res})
    except Exception:
        proc = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id, torch_dtype=DTYPE).to(device).eval()
    feats = {}
    for flip in (False, True):
        chunks = []
        for i in range(0, len(paths), BS):
            ims = [load_img(j, flip, view) for j in range(i, min(i + BS, len(paths)))]
            px = proc(images=ims, return_tensors="pt")["pixel_values"].to(device, next(model.parameters()).dtype)
            with torch.inference_mode():
                out = model(pixel_values=px)
            chunks.append(torch.cat([out.pooler_output, out.last_hidden_state[:, 1:].mean(1)], 1).float().cpu().numpy())
        feats["flip" if flip else "orig"] = np.concatenate(chunks)
    np.savez_compressed(f"{OUT}/{short}.npz", names=np.array(names), orig=feats["orig"], flip=feats["flip"])
    print(f"   saved {short}.npz {feats['orig'].shape} ({time.time() - t0:.0f}s)")
    free(model)

def run_siglip2(short, view):
    # try the 512px model first; fall back to the 384px one if it is unavailable
    last = None
    for mid in ["google/siglip2-so400m-patch16-512", "google/siglip2-so400m-patch14-384"]:
        try:
            return run_clip_like(mid, short, view)
        except Exception as e:
            last = e; print(f"   {mid} unavailable ({type(e).__name__}), trying next...")
    raise last

# ---------- 3. Run (one failing job will not stop the others) ----------
JOBS = [
    (lambda: run_dinov2("facebook/dinov2-large", "dinov2_l_face", "face")),
    (lambda: run_clip_like("laion/CLIP-ViT-H-14-laion2B-s32B-b79K", "clip_h14_laion_face", "face")),
    (lambda: run_clip_like("google/siglip-so400m-patch14-384", "siglip_so400m_face", "face")),
    (lambda: run_siglip2("siglip2_so400m", "full")),
    (lambda: run_siglip2("siglip2_so400m_face", "face")),
    (lambda: run_dinov2("facebook/dinov2-giant", "dinov2_g", "full")),
    (lambda: run_dinov2("facebook/dinov2-giant", "dinov2_g_face", "face")),
]
for job in JOBS:
    try:
        job()
    except Exception as e:
        print(f"   !! job FAILED: {type(e).__name__}: {e}")

# ---------- 4. Zip for download ----------
zip_path = os.path.join(WORK, "age_features_step2.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(os.listdir(OUT)):
        zf.write(os.path.join(OUT, f), arcname=f)
print(f"\nDONE. Created {zip_path} ({os.path.getsize(zip_path) / 1e6:.1f} MB)")
if IN_COLAB:
    from google.colab import files
    files.download(zip_path)
else:
    print("Download it from the Output panel (right sidebar).")

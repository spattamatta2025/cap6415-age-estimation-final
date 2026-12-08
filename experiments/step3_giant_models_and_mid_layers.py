# ============================================================
# CAP6415 - Generative Prompt Age Estimation
# STEP 3: two giant models + middle-layer features
#   - SigLIP 2 giant (Apache-2.0), full image + face crop
#   - Meta Perception Encoder PE-Core-L/14 336px via timm (Apache-2.0): final + middle layers
#     (the giant PE needs ~15 GB RAM to load and crashes free Colab, so the large one is used)
#   - Middle-layer features from DINOv2-giant and SigLIP 2 So400m (finer texture such as wrinkles)
# Works in Google Colab (T4 GPU) and Kaggle (GPU + Internet ON). Paste into ONE cell and run.
# Output: age_features_step3.zip (downloads automatically in Colab). About 30-40 minutes.
# If the session crashes or restarts, just run the cell again: finished models are skipped.
# ============================================================

import os, sys, glob, time, zipfile, subprocess
import numpy as np
import pandas as pd
import torch
import cv2
from PIL import Image, ImageOps

try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

# ---------- 1. Find (or upload) the competition data ----------
def find_data_root():
    for base in ["/kaggle/input", "/content", os.getcwd()]:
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
    raise FileNotFoundError("Competition data not found.")

WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else "/content"
OUT = os.path.join(WORK, "features_step3")
os.makedirs(OUT, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if device == "cuda" else torch.float32
BS = 8
paths = sorted(p for p in glob.glob(os.path.join(DATA, "images", "**", "*"), recursive=True)
               if p.lower().endswith((".jpg", ".jpeg", ".png")))
names = [os.path.basename(p) for p in paths]
print("Data:", DATA, "| images:", len(paths), "| device:", device)

# ---------- 2. Face boxes (same detector and crop as the final pipeline) ----------
CASCADE_FILE = "haarcascade_frontalface_default.xml"
local = os.path.join(cv2.data.haarcascades, CASCADE_FILE) if hasattr(cv2, "data") else ""
if not os.path.exists(local):
    import urllib.request
    local = os.path.join(WORK, CASCADE_FILE)
    if not os.path.exists(local):
        urllib.request.urlretrieve("https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/" + CASCADE_FILE, local)
cascade = cv2.CascadeClassifier(local)

def face_box(path):
    im = cv2.imread(path); H, W = im.shape[:2]
    faces = cascade.detectMultiScale(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        side = int(0.7 * min(W, H)); x0, y0 = (W - side) // 2, int(0.05 * H)
        return x0, y0, x0 + side, y0 + side
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    side = int(1.2 * max(w, h)); cx, cy = x + w / 2, y + h / 2 - 0.05 * h
    x0 = int(np.clip(cx - side / 2, 0, max(0, W - side))); y0 = int(np.clip(cy - side / 2, 0, max(0, H - side)))
    return x0, y0, min(W, x0 + side), min(H, y0 + side)

boxes = [face_box(p) for p in paths]
print("face boxes ready")

def load_img(i, flip, view):
    im = Image.open(paths[i]).convert("RGB")
    if view == "face":
        im = im.crop(boxes[i])
    return ImageOps.mirror(im) if flip else im

def save(name, orig, flip):
    np.savez_compressed(os.path.join(OUT, f"{name}.npz"), names=np.array(names), orig=orig, flip=flip)
    print(f"   saved {name}.npz {orig.shape}", flush=True)

def run_views(extract, views):
    """extract(list_of_PIL) -> dict name_suffix -> np.array (B, D). Runs both flips for each view."""
    for view in views:
        acc = {}
        for flip in (False, True):
            chunks = {}
            for i in range(0, len(paths), BS):
                out = extract([load_img(j, flip, view) for j in range(i, min(i + BS, len(paths)))])
                for k, v in out.items():
                    chunks.setdefault(k, []).append(v)
            for k, v in chunks.items():
                acc.setdefault(k, {})["flip" if flip else "orig"] = np.concatenate(v)
        for k, d in acc.items():
            yield view, k, d["orig"], d["flip"]

def free(*objs):
    for o in objs:
        del o
    if device == "cuda":
        torch.cuda.empty_cache()

from transformers import AutoProcessor, AutoModel, AutoImageProcessor

# ---------- 3a. SigLIP 2 giant: pooled embedding ----------
def job_siglip2_giant():
    mid = "google/siglip2-giant-opt-patch16-384"; t0 = time.time(); print(f"\n=== {mid}")
    proc = AutoProcessor.from_pretrained(mid)
    model = AutoModel.from_pretrained(mid, torch_dtype=DTYPE).to(device).eval()
    md = next(model.parameters()).dtype
    def ext(ims):
        px = proc(images=ims, return_tensors="pt")["pixel_values"].to(device, md)
        with torch.inference_mode():
            o = model.get_image_features(pixel_values=px)
        if not torch.is_tensor(o):
            o = o.image_embeds if getattr(o, "image_embeds", None) is not None else o.pooler_output
        return {"": o.float().cpu().numpy()}
    for view, k, a, b in run_views(ext, ["full", "face"]):
        save("siglip2_g" + ("_face" if view == "face" else ""), a, b)
    free(model); print(f"   ({time.time() - t0:.0f}s)")

# ---------- 3b. Perception Encoder PE-Core-L/14-336 (timm): final + middle layers ----------
def job_pe_core_g():
    try:
        import timm
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm"], check=True); import timm
    name = "vit_pe_core_large_patch14_336.fb"; t0 = time.time(); print(f"\n=== timm/{name}")
    try:
        model = timm.create_model(name, pretrained=True, num_classes=0)
    except Exception as e:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "timm"], check=True)
        raise RuntimeError(f"timm was too old ({e}). It is now upgraded: Runtime -> Restart session, "
                           "then run this cell again (finished models are skipped).")
    model = model.to(device).eval().to(DTYPE)
    cfg = timm.data.resolve_model_data_config(model)
    tf = timm.data.create_transform(**cfg, is_training=False)
    nblk = len(model.blocks); mids = [int(0.5 * nblk), int(0.75 * nblk)]
    print(f"   {nblk} blocks; middle layers {mids}; input {cfg['input_size']}")
    def ext(ims):
        x = torch.stack([tf(im) for im in ims]).to(device, DTYPE)
        out = {}
        with torch.inference_mode():
            out[""] = model(x).float().cpu().numpy()
            try:
                inter = model.forward_intermediates(x, indices=mids, intermediates_only=True)
                out["_mid"] = torch.cat([t.float().mean(dim=(2, 3)) if t.ndim == 4 else t.float().mean(1)
                                         for t in inter], 1).cpu().numpy()
            except Exception as e:
                if not getattr(ext, "warned", False):
                    print("   middle layers unavailable:", type(e).__name__, e); ext.warned = True
        return out
    for view, k, a, b in run_views(ext, ["full", "face"]):
        save("pe_l" + ("_face" if view == "face" else "") + k, a, b)
    free(model); print(f"   ({time.time() - t0:.0f}s)")

# ---------- 3c. DINOv2-giant middle layers ----------
def job_dinov2_g_mid():
    mid = "facebook/dinov2-giant"; t0 = time.time(); print(f"\n=== {mid} middle layers")
    proc = AutoImageProcessor.from_pretrained(mid, size={"shortest_edge": 448}, crop_size={"height": 448, "width": 448})
    model = AutoModel.from_pretrained(mid, torch_dtype=DTYPE).to(device).eval()
    md = next(model.parameters()).dtype
    def ext(ims):
        px = proc(images=ims, return_tensors="pt")["pixel_values"].to(device, md)
        with torch.inference_mode():
            hs = model(pixel_values=px, output_hidden_states=True).hidden_states   # 41 entries for ViT-g
        L = len(hs) - 1; layers = [L // 2, (3 * L) // 4]
        f = [torch.cat([hs[l][:, 0], hs[l][:, 1:].mean(1)], 1) for l in layers]
        return {"": torch.cat(f, 1).float().cpu().numpy()}
    for view, k, a, b in run_views(ext, ["full", "face"]):
        save("dinov2_g" + ("_face" if view == "face" else "") + "_mid", a, b)
    free(model); print(f"   ({time.time() - t0:.0f}s)")

# ---------- 3d. SigLIP 2 So400m (512px) middle layers ----------
def job_siglip2_so400m_mid():
    mid = "google/siglip2-so400m-patch16-512"; t0 = time.time(); print(f"\n=== {mid} middle layers")
    proc = AutoProcessor.from_pretrained(mid)
    model = AutoModel.from_pretrained(mid, torch_dtype=DTYPE).to(device).eval()
    md = next(model.parameters()).dtype
    vision = model.vision_model
    def ext(ims):
        px = proc(images=ims, return_tensors="pt")["pixel_values"].to(device, md)
        with torch.inference_mode():
            hs = vision(pixel_values=px, output_hidden_states=True).hidden_states
        L = len(hs) - 1; layers = [L // 2, (3 * L) // 4]
        return {"": torch.cat([hs[l].mean(1) for l in layers], 1).float().cpu().numpy()}
    for view, k, a, b in run_views(ext, ["full", "face"]):
        save("siglip2_so400m" + ("_face" if view == "face" else "") + "_mid", a, b)
    free(model); print(f"   ({time.time() - t0:.0f}s)")

EXPECTED = {
    job_siglip2_giant: ["siglip2_g", "siglip2_g_face"],
    job_pe_core_g: ["pe_l", "pe_l_face", "pe_l_mid", "pe_l_face_mid"],
    job_dinov2_g_mid: ["dinov2_g_mid", "dinov2_g_face_mid"],
    job_siglip2_so400m_mid: ["siglip2_so400m_mid", "siglip2_so400m_face_mid"],
}
def done_already(outs):
    for n in outs:
        f = os.path.join(OUT, f"{n}.npz")
        if not os.path.exists(f) or list(np.load(f)["names"]) != names:
            return False
    return True

for job in [job_siglip2_giant, job_dinov2_g_mid, job_siglip2_so400m_mid, job_pe_core_g]:
    if done_already(EXPECTED[job]):
        print(f"skipping {job.__name__} (already done)"); continue
    try:
        job()
    except Exception as e:
        print(f"   !! {job.__name__} FAILED: {type(e).__name__}: {e}")

zip_path = os.path.join(WORK, "age_features_step3.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(os.listdir(OUT)):
        zf.write(os.path.join(OUT, f), arcname=f)
print(f"\nDONE. Created {zip_path} ({os.path.getsize(zip_path) / 1e6:.1f} MB) with:", sorted(os.listdir(OUT)))
if IN_COLAB:
    from google.colab import files
    files.download(zip_path)

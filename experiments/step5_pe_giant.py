# ============================================================
# CAP6415 - Generative Prompt Age Estimation
# STEP 5: Perception Encoder GIANT (PE-Core-G/14-448) late layers, memory-safe loading
#   The normal way of loading this 7.5 GB model needs ~15 GB of RAM and crashes free Colab.
#   Here the model is built directly on the GPU and the weights are streamed in one tensor at a time.
#   Saves the mean token of several late blocks (face crop and full image). About 25-30 minutes.
# Works in Google Colab (T4 GPU) and Kaggle (GPU + Internet ON). Paste into ONE cell and run.
# Output: age_features_step5.zip (downloads automatically in Colab).
# If the session crashes or restarts, just run the cell again: finished models are skipped.
# ============================================================

import os, sys, glob, json, time, zipfile, subprocess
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
OUT = os.path.join(WORK, "features_step5")
os.makedirs(OUT, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if device == "cuda" else torch.float32
if device == "cpu":
    raise RuntimeError("No GPU found. In Colab: Runtime -> Change runtime type -> T4 GPU -> Save, then run this cell again.")
BS = 8
paths = sorted(p for p in glob.glob(os.path.join(DATA, "images", "**", "*"), recursive=True)
               if p.lower().endswith((".jpg", ".jpeg", ".png")))
names = [os.path.basename(p) for p in paths]
print("Data:", DATA, "| images:", len(paths), "| device:", device)

# ---------- 2. Face boxes (same detector and crop as the final pipeline; OpenCV-5 safe) ----------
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

boxes = detect_faces(paths)
print(f"Faces detected in {sum(b[4] for b in boxes)}/{len(paths)} images")

def load_img(i, flip, view):
    im = Image.open(paths[i]).convert("RGB")
    if view == "face":
        im = im.crop(boxes[i][:4])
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

# ---------- 3. PE-Core-G/14-448: build on GPU, stream weights, extract late blocks ----------
try:
    import timm
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm"], check=True); import timm
from huggingface_hub import hf_hub_download
from safetensors import safe_open

name = "vit_pe_core_gigantic_patch14_448.fb"; t0 = time.time(); print(f"\n=== timm/{name} (memory-safe loading)")
weights = hf_hub_download("timm/" + name, "model.safetensors")
print(f"   weights downloaded ({time.time() - t0:.0f}s)")
with torch.device("cuda"):
    model = timm.create_model(name, pretrained=False, num_classes=0)
model = model.to(DTYPE).eval()
sd = model.state_dict(); copied = 0
with safe_open(weights, framework="pt", device="cpu") as f:
    file_keys = set(f.keys())
    for k, v in sd.items():
        if k in file_keys:
            v.copy_(f.get_tensor(k).to(device=v.device, dtype=v.dtype)); copied += 1
missing = [k for k in sd if k not in file_keys]
print(f"   copied {copied}/{len(sd)} weight tensors; missing in file: {len(missing)}")
if missing:
    raise RuntimeError(f"weights do not match the model ({len(missing)} missing, e.g. {missing[:3]})")
cfg = timm.data.resolve_model_data_config(model)
tf = timm.data.create_transform(**cfg, is_training=False)
nblk = len(model.blocks)
BLOCKS = sorted(set([int(0.8 * nblk), int(0.84 * nblk), int(0.88 * nblk), int(0.92 * nblk), nblk - 2, nblk - 1]))
print(f"   {nblk} blocks; saving blocks {BLOCKS}; input {cfg['input_size']}")

def ext(ims):
    x = torch.stack([tf(im) for im in ims]).to(device, DTYPE)
    with torch.inference_mode():
        inter = model.forward_intermediates(x, indices=BLOCKS, intermediates_only=True)
    return {f"_b{b}": (t.float().mean(dim=(2, 3)) if t.ndim == 4 else t.float().mean(1)).cpu().numpy()
            for b, t in zip(BLOCKS, inter)}

for view, k, a, b in run_views(ext, ["face", "full"]):
    save("pe_g" + ("_face" if view == "face" else "") + k, a, b)
print(f"   ({time.time() - t0:.0f}s)")

zip_path = os.path.join(WORK, "age_features_step5.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(os.listdir(OUT)):
        zf.write(os.path.join(OUT, f), arcname=f)
print(f"\nDONE. Created {zip_path} ({os.path.getsize(zip_path) / 1e6:.1f} MB) with {len(os.listdir(OUT))} feature files")
if IN_COLAB:
    from google.colab import files
    files.download(zip_path)

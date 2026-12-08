"""Experiment 12: HONEST evaluation of the model-selection procedures.
For each split: hide 25% of the training images (holdout). On the remaining 75%, re-run the whole selection
procedure from scratch (greedy feature-set search with inner 5-fold CV). Fit on the 75%, score on the hidden 25%.
  A  = "v1 procedure": greedy add-only over the 11 Step-1/2 sets, weight 1, no calibration
  B0 = "v4 procedure without calibration": greedy add/drop over all 55 sets, weights 1/2/4
  B  = "v4 procedure": as B0, plus nested isotonic calibration
Also scored (biased, chosen with all 424 images in view): fixed v1, fixed v2 (v1 + calibration), fixed v4, avg(v1, v4).
Usage: python exp12.py FEATURE_DIR SPLIT_SEED [SPLIT_SEED ...]"""
import sys, glob, os, numpy as np, pandas as pd
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import normalize

FD = sys.argv[1]; SEEDS = [int(s) for s in sys.argv[2:]]
tr = pd.read_csv(f"{FD}/training.csv"); y = tr.Age.values.astype(float); N = len(y)
ORIG11 = ['clip_l336', 'siglip_so400m', 'dinov2_l', 'clip_h14_laion', 'siglip2_so400m', 'dinov2_g',
          'dinov2_l_face', 'clip_h14_laion_face', 'siglip_so400m_face', 'siglip2_so400m_face', 'dinov2_g_face']
ALL = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{FD}/*.npz"))
G = {}
for n in ALL:
    z = np.load(f"{FD}/{n}.npz"); pos = {k: i for i, k in enumerate(z["names"])}; r = [pos[k] for k in tr.Image]
    X = normalize(normalize(z["orig"][r]) + normalize(z["flip"][r])); G[n] = (X @ X.T).astype(np.float64)
print(f"{len(ALL)} candidate feature sets", flush=True)
V1 = {n: 1 for n in ['siglip2_so400m', 'siglip2_so400m_face', 'dinov2_g', 'dinov2_g_face', 'clip_h14_laion',
                     'siglip_so400m', 'siglip_so400m_face', 'dinov2_l']}
V4 = {'siglip2_so400m_face_mid': 1, 'siglip2_g': 1, 'siglip_so400m': 1, 'siglip_so400m_face': 1, 'clip_h14_laion': 1,
      'dinov2_g_face': 1, 'dinov2_l': 1, 'pe_l': 1, 'pe_l_face_mid': 4, 'pe_l_b22': 4}

def D_of(wd, idx_a, idx_b):
    tot = sum(wd.values())
    S = sum(w * G[n][np.ix_(idx_a, idx_b)] for n, w in wd.items()) / tot
    return np.clip(2 - 2 * S, 0, None)
def fit_predict(wd, tri, tei):
    Dtt, Det = D_of(wd, tri, tri), D_of(wd, tei, tri); t = np.sqrt(y[tri])
    a = KernelRidge(alpha=0.01, kernel="precomputed").fit(np.exp(-0.3 * Dtt), t).predict(np.exp(-0.3 * Det))
    b = SVR(C=10, epsilon=0.03, kernel="precomputed").fit(np.exp(-0.9 * Dtt), t).predict(np.exp(-0.9 * Det))
    return np.clip((a**2 + b**2) / 2, 1, 110)
def fit_predict_cal(wd, tri, tei):
    inner = np.zeros(len(tri))
    for a_, b_ in StratifiedKFold(5, shuffle=True, random_state=0).split(tri, y[tri].astype(int)):
        inner[b_] = fit_predict(wd, tri[a_], tri[b_])
    p = fit_predict(wd, tri, tei)
    return np.clip(0.5 * p + 0.5 * IsotonicRegression(out_of_bounds="clip").fit(inner, y[tri]).predict(p), 1, 110)
def inner_cv(wd, sel, folds):
    o = np.zeros(len(sel))
    for a_, b_ in folds:
        o[b_] = fit_predict(wd, sel[a_], sel[b_])
    return np.sqrt(np.mean((o - y[sel]) ** 2))

def greedy(sel, pool, weights, allow_drop, thresh):
    folds = list(StratifiedKFold(5, shuffle=True, random_state=1).split(sel, y[sel].astype(int)))
    w, cur = {}, 99.0
    for step in range(14):
        trials = [(inner_cv({**w, n: wt}, sel, folds), {**w, n: wt}) for n in pool if n not in w for wt in weights]
        if allow_drop and len(w) > 2:
            trials += [(inner_cv({k: v for k, v in w.items() if k != n}, sel, folds), {k: v for k, v in w.items() if k != n}) for n in w]
        m, w2 = min(trials, key=lambda t: t[0])
        if m > cur - thresh:
            break
        cur, w = m, w2
    return w, cur

def rmse(p, idx): return np.sqrt(np.mean((p - y[idx]) ** 2))
rows = []
for seed in SEEDS:
    sel, hold = next(StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=seed).split(np.zeros(N), y.astype(int)))
    wA, cvA = greedy(sel, ORIG11, (1,), False, 0.01)
    wB, cvB = greedy(sel, ALL, (1, 2, 4), True, 0.008)
    pv1, pv4 = fit_predict(V1, sel, hold), fit_predict_cal(V4, sel, hold)
    r = dict(seed=seed,
             A=rmse(fit_predict(wA, sel, hold), hold), B0=rmse(fit_predict(wB, sel, hold), hold),
             B=rmse(fit_predict_cal(wB, sel, hold), hold),
             v1_fixed=rmse(pv1, hold), v2_fixed=rmse(fit_predict_cal(V1, sel, hold), hold), v4_fixed=rmse(pv4, hold),
             avg_v1_v4=rmse((pv1 + pv4) / 2, hold), innerA=cvA, innerB=cvB, nB=len(wB))
    rows.append(r)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    print("   B picked:", wB, flush=True)
pd.DataFrame(rows).to_csv(f"exp12_{'_'.join(map(str, SEEDS))}.csv", index=False)

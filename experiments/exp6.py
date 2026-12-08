"""Experiment 6: reduce squashing of extreme ages (oldest faces). Precomputed kernels on the final 8 sets.
Reports overall RMSE, RMSE on 85+, and an 'extreme-heavy' weighted RMSE (ages <20 or >=85 counted double).
Select on seed 42, confirm on seed 7."""
import sys, numpy as np, pandas as pd
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import normalize

FD = sys.argv[1]
tr = pd.read_csv(f"{FD}/training.csv"); y = tr["Age"].values.astype(float); N = len(y)
SETS = ['siglip2_so400m', 'siglip2_so400m_face', 'dinov2_g', 'dinov2_g_face',
        'clip_h14_laion', 'siglip_so400m', 'siglip_so400m_face', 'dinov2_l']
blocks = []
for n in SETS:
    z = np.load(f"{FD}/{n}.npz", allow_pickle=False); pos = {k: i for i, k in enumerate(z["names"])}
    r = [pos[k] for k in tr["Image"]]
    blocks.append(normalize(normalize(z["orig"][r]) + normalize(z["flip"][r])))
X = np.hstack(blocks) / np.sqrt(len(SETS))
D = np.clip(2 - 2 * X @ X.T, 0, None)

def splits(seed): return list(RepeatedStratifiedKFold(n_splits=5, n_repeats=4, random_state=seed).split(np.zeros(N), y.astype(int)))
S42, S7 = splits(42), splits(7)
W = np.where((y < 20) | (y >= 85), 2.0, 1.0)

def oof(fp, S):
    out = []
    for rep in range(4):
        o = np.zeros(N)
        for tri, tei in S[rep * 5:(rep + 1) * 5]:
            o[tei] = fp(tri, tei)
        out.append(o)
    return np.array(out)
def metrics(P):
    err2 = (P - y) ** 2
    overall = np.sqrt(err2.mean(1)).mean()
    old = np.sqrt(err2[:, y >= 85].mean(1)).mean()
    ext = np.sqrt((err2 * W).sum(1) / W.sum()).mean()
    bias_old = (P[:, y >= 85] - y[y >= 85]).mean()
    return overall, old, ext, bias_old
def show(lbl, P):
    o, od, ex, b = metrics(P)
    print(f"  {lbl:50s} overall {o:.3f} | 85+ {od:.2f} (bias {b:+.2f}) | extreme-heavy {ex:.3f}", flush=True)
    return o, ex

def fwd(t, p): return y[t] ** p
def inv(v, p): return np.clip(v, 1e-6, None) ** (1 / p)
def krr(a, g, p):
    def fp(tri, tei):
        K = np.exp(-g * D); m = KernelRidge(alpha=a, kernel="precomputed").fit(K[np.ix_(tri, tri)], y[tri] ** p)
        return inv(m.predict(K[np.ix_(tei, tri)]), p)
    return fp
def svr(C, g, eps, p):
    def fp(tri, tei):
        K = np.exp(-g * D); m = SVR(C=C, epsilon=eps, kernel="precomputed").fit(K[np.ix_(tri, tri)], y[tri] ** p)
        return inv(m.predict(K[np.ix_(tei, tri)]), p)
    return fp
def ens(kp, sp, p):
    k, s = krr(*kp, p), svr(*sp, p)
    return lambda tri, tei: (k(tri, tei) + s(tri, tei)) / 2

BASE_K, BASE_S = (0.01, 0.3), (10, 0.9, 0.03)
print("== 0. Current final model (sqrt target)")
P0_42 = oof(ens(BASE_K, BASE_S, 0.5), S42); show("final model, seed 42", P0_42)
P0_7 = oof(ens(BASE_K, BASE_S, 0.5), S7); show("final model, seed 7", P0_7)

print("== 1. Target power: age^p (0.5 = sqrt, 1 = raw). Higher p squashes the old range less")
for p in [0.65, 0.8, 1.0]:
    # SVR epsilon must scale with the target: keep it ~equivalent
    eps = 0.03 * (100 ** (p - 0.5))
    best = None
    for a in [0.003, 0.01, 0.03]:
        for g in [0.3, 0.6]:
            for C in [10 * 100 ** (p - 0.5)]:
                P = oof(ens((a, g), (C, 0.9, eps), p), S42)
                o, _, ex, _ = metrics(P)
                if best is None or o < best[0]: best = (o, a, g, C, eps, P)
    show(f"p={p} a={best[1]} g={best[2]} (seed 42)", best[5])
    if p == 1.0: RAW = best

print("== 2. Less shrinkage (smaller ridge alpha, larger SVR C) with sqrt target")
for a, C in [(0.003, 20), (0.001, 40)]:
    show(f"sqrt, KRR a={a}, SVR C={C} (seed 42)", oof(ens((a, 0.3), (C, 0.9, 0.03), 0.5), S42))

print("== 3. Nested calibration of predictions (fit on inner out-of-fold predictions only)")
def calibrated(kind):
    base = ens(BASE_K, BASE_S, 0.5)
    def fp(tri, tei):
        inner = np.zeros(len(tri))
        for a_, b_ in StratifiedKFold(5, shuffle=True, random_state=0).split(tri, y[tri].astype(int)):
            inner[b_] = base(tri[a_], tri[b_])
        pt = base(tri, tei)
        if kind == "isotonic":
            iso = IsotonicRegression(out_of_bounds="clip").fit(inner, y[tri]); cal = iso.predict(pt)
            return 0.5 * pt + 0.5 * cal
        if kind == "top-stretch":   # stretch only the old range, around 75
            m = inner > 75
            k = np.polyfit(inner[m] - 75, y[tri][m] - 75, 1)[0] if m.sum() > 10 else 1.0
            k = np.clip(k, 1.0, 1.6)
            return np.where(pt > 75, 75 + k * (pt - 75), pt)
    return fp
for kind in ["top-stretch", "isotonic"]:
    show(f"{kind} (seed 42)", oof(calibrated(kind), S42))

print("== 4. Blend sqrt-model and raw-model predictions")
for w in [0.3, 0.5]:
    show(f"{1-w:.1f}*sqrt + {w:.1f}*raw (seed 42)", (1 - w) * P0_42 + w * RAW[5])

print("== 5. Confirm the most promising on seed 7")
_, a, g, C, eps, _ = RAW
P_raw7 = oof(ens((a, g), (C, 0.9, eps), 1.0), S7)
show("raw target (seed 7)", P_raw7)
show("0.5*sqrt + 0.5*raw (seed 7)", 0.5 * P0_7 + 0.5 * P_raw7)
show("top-stretch (seed 7)", oof(calibrated("top-stretch"), S7))

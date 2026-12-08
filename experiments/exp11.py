"""Experiment 11: Perception Encoder GIANT late blocks. Each alone, then greedy add (weight 1/2/4) or drop,
starting from v4. Select on seed 42; confirm on seeds 7 and 123 with calibration."""
import sys, numpy as np, pandas as pd
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import normalize
FD = sys.argv[1]
tr = pd.read_csv(f"{FD}/training.csv"); y = tr.Age.values.astype(float); N = len(y)
V4 = {'siglip2_so400m_face_mid': 1, 'siglip2_g': 1, 'siglip_so400m': 1, 'siglip_so400m_face': 1, 'clip_h14_laion': 1,
      'dinov2_g_face': 1, 'dinov2_l': 1, 'pe_l': 1, 'pe_l_face_mid': 4, 'pe_l_b22': 4}
PEG = [f"pe_g_face_b{b}" for b in (40, 42, 44, 46, 48, 49)] + [f"pe_g_b{b}" for b in (40, 42, 44, 46, 48, 49)]
EXTRA = ["pe_l_face_b20", "pe_l_face_b22", "pe_l_b20"]
G = {}
for n in list(V4) + PEG + EXTRA:
    z = np.load(f"{FD}/{n}.npz"); pos = {k: i for i, k in enumerate(z["names"])}; r = [pos[k] for k in tr.Image]
    X = normalize(normalize(z["orig"][r]) + normalize(z["flip"][r])); G[n] = X @ X.T
def D_of(wd): tot = sum(wd.values()); return np.clip(2 - 2 * sum(w * G[n] for n, w in wd.items()) / tot, 0, None)
def splits(s): return list(RepeatedStratifiedKFold(n_splits=5, n_repeats=4, random_state=s).split(np.zeros(N), y.astype(int)))
S = {s: splits(s) for s in (42, 7, 123)}
def oof(fp, Sp):
    out = []
    for rep in range(4):
        o = np.zeros(N)
        for tri, tei in Sp[rep*5:(rep+1)*5]: o[tei] = fp(tri, tei)
        out.append(o)
    return np.array(out)
def rmse(P): return np.sqrt(((P - y) ** 2).mean(1)).mean()
def base(D):
    Kk, Ks = np.exp(-0.3 * D), np.exp(-0.9 * D)
    def fp(tri, tei):
        t = np.sqrt(y[tri])
        a = KernelRidge(alpha=0.01, kernel="precomputed").fit(Kk[np.ix_(tri, tri)], t).predict(Kk[np.ix_(tei, tri)])
        b = SVR(C=10, epsilon=0.03, kernel="precomputed").fit(Ks[np.ix_(tri, tri)], t).predict(Ks[np.ix_(tei, tri)])
        return (a**2 + b**2) / 2
    return fp
def calib(D):
    b = base(D)
    def fp(tri, tei):
        inner = np.zeros(len(tri))
        for a_, b_ in StratifiedKFold(5, shuffle=True, random_state=0).split(tri, y[tri].astype(int)):
            inner[b_] = b(tri[a_], tri[b_])
        p = b(tri, tei)
        return 0.5 * p + 0.5 * IsotonicRegression(out_of_bounds="clip").fit(inner, y[tri]).predict(p)
    return fp
print("== 1. Each PE-giant block alone (seed 42)")
for n in PEG: print(f"  {n:16s} {rmse(oof(base(D_of({n: 1})), S[42])):.3f}", flush=True)
print("== 2. Greedy from v4 (seed 42)")
w = dict(V4); cur = rmse(oof(base(D_of(w)), S[42])); print(f"  start {cur:.3f}")
for step in range(6):
    trials = []
    for n in PEG + EXTRA:
        if n not in w:
            for wt in (1, 2, 4):
                w2 = dict(w); w2[n] = wt; trials.append((rmse(oof(base(D_of(w2)), S[42])), f"+ {n} x{wt}", w2))
    for n in list(w):
        if len(w) > 2:
            w2 = {k: v for k, v in w.items() if k != n}; trials.append((rmse(oof(base(D_of(w2)), S[42])), f"- {n}", w2))
    m, desc, w2 = min(trials, key=lambda t: t[0])
    if m > cur - 0.008: break
    cur, w = m, w2; print(f"  {desc:28s} -> {m:.3f}", flush=True)
print("  final weights:", w)
print("== 3. Confirm with calibration")
for s in (7, 123, 42):
    a, c = rmse(oof(calib(D_of(V4)), S[s])), rmse(oof(calib(D_of(w)), S[s]))
    print(f"  seed {s:3d}: v4 {a:.3f} | new {c:.3f} | change {c-a:+.3f}", flush=True)
print("FINAL", w)

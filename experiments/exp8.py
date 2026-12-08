"""Experiment 8: do the Step-3 features (SigLIP 2 giant, PE-L, middle layers) help?
Uses per-set Gram matrices so any subset's kernel is cheap. Final model = avg(KRR, SVR) on sqrt(age).
Select on seed 42, confirm on seeds 7 and 123 (with and without isotonic calibration)."""
import sys, numpy as np, pandas as pd
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import normalize

FD = sys.argv[1]
tr = pd.read_csv(f"{FD}/training.csv"); y = tr["Age"].values.astype(float); N = len(y)
CURRENT = ['siglip2_so400m', 'siglip2_so400m_face', 'dinov2_g', 'dinov2_g_face',
           'clip_h14_laion', 'siglip_so400m', 'siglip_so400m_face', 'dinov2_l']
OLD_OTHER = ['clip_l336', 'dinov2_l_face', 'clip_h14_laion_face']
NEW = ['siglip2_g', 'siglip2_g_face', 'dinov2_g_mid', 'dinov2_g_face_mid', 'siglip2_so400m_mid',
       'siglip2_so400m_face_mid', 'pe_l', 'pe_l_face', 'pe_l_mid', 'pe_l_face_mid']
ALL = CURRENT + OLD_OTHER + NEW
G = {}
for n in ALL:
    z = np.load(f"{FD}/{n}.npz", allow_pickle=False); pos = {k: i for i, k in enumerate(z["names"])}
    r = [pos[k] for k in tr["Image"]]
    X = normalize(normalize(z["orig"][r]) + normalize(z["flip"][r]))
    G[n] = X @ X.T
def dist(names): return np.clip(2 - 2 * np.mean([G[n] for n in names], axis=0), 0, None)

def splits(seed): return list(RepeatedStratifiedKFold(n_splits=5, n_repeats=4, random_state=seed).split(np.zeros(N), y.astype(int)))
S = {s: splits(s) for s in (42, 7, 123)}
def oof(fp, Sp):
    out = []
    for rep in range(4):
        o = np.zeros(N)
        for tri, tei in Sp[rep * 5:(rep + 1) * 5]:
            o[tei] = fp(tri, tei)
        out.append(o)
    return np.array(out)
def rmse(P): r = np.sqrt(((P - y) ** 2).mean(1)); return r.mean(), r.std()

def base_fp(D, kg=0.3, sg=0.9):
    Kk, Ks = np.exp(-kg * D), np.exp(-sg * D)
    def fp(tri, tei):
        t = np.sqrt(y[tri])
        a = KernelRidge(alpha=0.01, kernel="precomputed").fit(Kk[np.ix_(tri, tri)], t).predict(Kk[np.ix_(tei, tri)])
        b = SVR(C=10, epsilon=0.03, kernel="precomputed").fit(Ks[np.ix_(tri, tri)], t).predict(Ks[np.ix_(tei, tri)])
        return (np.square(a) + np.square(b)) / 2
    return fp
def calib_fp(D, kg=0.3, sg=0.9):
    b = base_fp(D, kg, sg)
    def fp(tri, tei):
        inner = np.zeros(len(tri))
        for a_, b_ in StratifiedKFold(5, shuffle=True, random_state=0).split(tri, y[tri].astype(int)):
            inner[b_] = b(tri[a_], tri[b_])
        p = b(tri, tei)
        return 0.5 * p + 0.5 * IsotonicRegression(out_of_bounds="clip").fit(inner, y[tri]).predict(p)
    return fp

print("== 1. Each new feature set alone (seed 42)")
for n in NEW:
    print(f"  {n:24s} RMSE {rmse(oof(base_fp(dist([n])), S[42]))[0]:.3f}", flush=True)

print("== 2. Greedy: start from the current 8 sets, add (or drop) one set at a time (seed 42)")
chosen = list(CURRENT); cur = rmse(oof(base_fp(dist(chosen)), S[42]))[0]
print(f"  start: {cur:.3f}")
for step in range(6):
    trials = [(rmse(oof(base_fp(dist(chosen + [n])), S[42]))[0], "+", n) for n in ALL if n not in chosen]
    trials += [(rmse(oof(base_fp(dist([c for c in chosen if c != n])), S[42]))[0], "-", n) for n in chosen if len(chosen) > 2]
    m, op, n = min(trials)
    if m > cur - 0.01:
        break
    chosen = chosen + [n] if op == "+" else [c for c in chosen if c != n]
    cur = m; print(f"  {op} {n:24s} -> {m:.3f}", flush=True)
print("  chosen:", chosen)

print("== 3. Kernel width re-check for the new set (seed 42)")
best = (cur, 0.3, 0.9)
for kg in [0.2, 0.3, 0.45]:
    for sg in [0.6, 0.9, 1.2]:
        m = rmse(oof(base_fp(dist(chosen), kg, sg), S[42]))[0]
        if m < best[0] - 0.005: best = (m, kg, sg)
print(f"  best widths: KRR gamma {best[1]}, SVR gamma {best[2]} -> {best[0]:.3f}")

print("== 4. Confirm on fresh splits, with the calibration step (the full final model)")
for seed in (7, 123, 42):
    old = rmse(oof(calib_fp(dist(CURRENT)), S[seed]))
    new = rmse(oof(calib_fp(dist(chosen), best[1], best[2]), S[seed]))
    print(f"  seed {seed:3d}: current v2 {old[0]:.3f} ±{old[1]:.3f}  |  new {new[0]:.3f} ±{new[1]:.3f}  |  change {new[0]-old[0]:+.3f}", flush=True)
print("FINAL_SETS", chosen, "KRR_GAMMA", best[1], "SVR_GAMMA", best[2])

"""Experiment 4: which of the 11 feature sets help? Per-set scores, then greedy forward selection.
Select on seed-42 splits, confirm on seed-7 splits."""
import sys, numpy as np, pandas as pd
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import normalize

FD = sys.argv[1]
tr = pd.read_csv(f"{FD}/training.csv")
y = tr["Age"].values.astype(float)
SETS = ["clip_l336", "siglip_so400m", "dinov2_l", "clip_h14_laion",
        "siglip2_so400m", "dinov2_g",
        "dinov2_l_face", "clip_h14_laion_face", "siglip_so400m_face", "siglip2_so400m_face", "dinov2_g_face"]
F = {}
for n in SETS:
    z = np.load(f"{FD}/{n}.npz", allow_pickle=False)
    idx = {k: i for i, k in enumerate(z["names"])}
    r = [idx[k] for k in tr["Image"]]
    F[n] = normalize(normalize(z["orig"][r]) + normalize(z["flip"][r]))

def splits(seed):
    return list(RepeatedStratifiedKFold(n_splits=5, n_repeats=4, random_state=seed).split(np.zeros(len(y)), y.astype(int)))
S42, S7 = splits(42), splits(7)

def oof(fp, S):
    out = []
    for rep in range(4):
        o = np.zeros(len(y))
        for tri, tei in S[rep * 5:(rep + 1) * 5]:
            o[tei] = fp(tri, tei)
        out.append(o)
    return np.array(out)
def score(P): r = np.sqrt(((P - y) ** 2).mean(1)); return r.mean(), r.std()

def cat(names): return np.hstack([F[n] for n in names]) / np.sqrt(len(names))
def krr_sqrt(X, a, g):
    def fp(tri, tei):
        return np.square(KernelRidge(alpha=a, kernel="rbf", gamma=g).fit(X[tri], np.sqrt(y[tri])).predict(X[tei]))
    return fp
def svr_sqrt(X, C, g, eps=0.05):
    def fp(tri, tei):
        return np.square(SVR(C=C, epsilon=eps, kernel="rbf", gamma=g).fit(X[tri], np.sqrt(y[tri])).predict(X[tei]))
    return fp

GRID = [(a, g) for a in [0.01, 0.02, 0.05] for g in [0.3, 0.6, 1.2]]
def best_krr(X, S):
    return min((score(oof(krr_sqrt(X, a, g), S))[0], a, g) for a, g in GRID)

print("== 1. Each feature set alone (KRR on sqrt(age), small grid)")
single = {}
for n in SETS:
    m, a, g = best_krr(F[n], S42); single[n] = m
    print(f"  {n:22s} RMSE {m:.3f}", flush=True)

print("== 2. Greedy forward selection")
chosen, cur = [], 99.0
remaining = sorted(SETS, key=lambda n: single[n])
while remaining:
    trial = [(best_krr(cat(chosen + [n]), S42), n) for n in remaining]
    (m, a, g), n = min(trial)
    if m > cur - 0.01:
        break
    chosen.append(n); remaining.remove(n); cur = m
    print(f"  + {n:22s} -> RMSE {m:.3f} (a={a}, g={g})", flush=True)
print("chosen:", chosen)

print("== 3. Confirm on fresh splits (seed 7)")
base4 = ["clip_l336", "siglip_so400m", "dinov2_l", "clip_h14_laion"]
for label, names in [("Step-1 four sets", base4), ("greedy selection", chosen), ("all 11 sets", SETS)]:
    m, a, g = best_krr(cat(names), S42)
    Pk = oof(krr_sqrt(cat(names), a, g), S7)
    best_s = min((score(oof(svr_sqrt(cat(names), C, gg), S42))[0], C, gg) for C in [5, 10, 20] for gg in [0.3, 0.6, 1.2])
    Ps = oof(svr_sqrt(cat(names), best_s[1], best_s[2]), S7)
    print(f"  {label:18s} KRR {score(Pk)[0]:.3f}  SVR {score(Ps)[0]:.3f}  avg {score((Pk + Ps) / 2)[0]:.3f} ±{score((Pk + Ps) / 2)[1]:.3f}"
          f"   [KRR a={a} g={g}; SVR C={best_s[1]} g={best_s[2]}]", flush=True)
    if label == "greedy selection":
        np.save("oof_greedy_avg.npy", (Pk + Ps) / 2)
        p = ((Pk + Ps) / 2).mean(0)
        for lo, hi in [(0, 20), (20, 45), (45, 65), (65, 85), (85, 110)]:
            mk = (y >= lo) & (y < hi)
            print(f"      ages {lo:3d}-{hi:3d}: RMSE {np.sqrt(np.mean((p[mk]-y[mk])**2)):.2f}  bias {np.mean(p[mk]-y[mk]):+.2f}")

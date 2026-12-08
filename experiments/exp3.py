"""Experiment 3: sqrt-target models, backbone weights, ensemble; select on seed 42, confirm on seed 7."""
import sys, itertools, numpy as np, pandas as pd
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import normalize

FD = sys.argv[1]
tr = pd.read_csv(f"{FD}/training.csv")
y = tr["Age"].values.astype(float)
NAMES = ["clip_l336", "siglip_so400m", "dinov2_l", "clip_h14_laion"]
F = {}
for n in NAMES:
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
def show(name, P):
    m, s = score(P); print(f"{name:55s} RMSE {m:.3f} ±{s:.3f}", flush=True); return m

def concat(w): return np.hstack([w[i] * F[n] for i, n in enumerate(NAMES)]) / np.sqrt(np.sum(np.square(w)))

def krr_sqrt(X, a, g):
    def fp(tri, tei):
        m = KernelRidge(alpha=a, kernel="rbf", gamma=g).fit(X[tri], np.sqrt(y[tri]))
        return np.square(m.predict(X[tei]))
    return fp
def svr_sqrt(X, C, g, eps):
    def fp(tri, tei):
        return np.square(SVR(C=C, epsilon=eps, kernel="rbf", gamma=g).fit(X[tri], np.sqrt(y[tri])).predict(X[tei]))
    return fp
def krr(X, a, g):
    def fp(tri, tei): return KernelRidge(alpha=a, kernel="rbf", gamma=g).fit(X[tri], y[tri]).predict(X[tei])
    return fp

w0 = np.ones(4); X0 = concat(w0)
print("== 1. sqrt-target KRR grid (equal backbone weights)")
res = []
for a in [0.002, 0.005, 0.01, 0.02]:
    for g in [0.15, 0.2, 0.3, 0.4]:
        res.append((score(oof(krr_sqrt(X0, a, g), S42))[0], a, g))
res.sort(); print("top 3:", [(round(m, 3), a, g) for m, a, g in res[:3]])
_, A, G = res[0]

print("== 2. sqrt-target SVR grid")
rs = []
for C in [3, 10, 30]:
    for g in [0.3, 0.6, 1.0]:
        for eps in [0.05, 0.1]:
            rs.append((score(oof(svr_sqrt(X0, C, g, eps), S42))[0], C, g, eps))
rs.sort(); print("top 3:", [(round(m, 3), C, g, e) for m, C, g, e in rs[:3]])
_, C_, Gs, E_ = rs[0]

print("== 3. backbone weights (coordinate search, KRR sqrt)")
w = w0.copy(); cur = score(oof(krr_sqrt(concat(w), A, G), S42))[0]
for _ in range(2):
    for i in range(4):
        for v in [0.5, 0.75, 1.25, 1.5]:
            w2 = w.copy(); w2[i] = v
            m = score(oof(krr_sqrt(concat(w2), A, G), S42))[0]
            if m < cur - 0.005: cur, w = m, w2
print("weights", dict(zip(NAMES, w)), "seed42 RMSE", round(cur, 3))

print("== 4. Confirm on fresh splits (seed 7)")
Xw = concat(w)
P1 = oof(krr_sqrt(X0, A, G), S7); show(f"KRR sqrt equal weights a={A} g={G}", P1)
P2 = oof(krr_sqrt(Xw, A, G), S7); show("KRR sqrt tuned weights", P2)
P3 = oof(svr_sqrt(X0, C_, Gs, E_), S7); show(f"SVR sqrt C={C_} g={Gs} eps={E_}", P3)
P4 = oof(krr(X0, 0.03, 0.6), S7); show("KRR plain (exp2 best)", P4)
show("avg(KRR sqrt, SVR sqrt)", (P1 + P3) / 2)
show("avg(KRR sqrt tuned-w, SVR sqrt)", (P2 + P3) / 2)
show("avg(KRR sqrt, SVR sqrt, KRR plain)", (P1 + P3 + P4) / 3)
p = ((P1 + P3) / 2).mean(0)
for lo, hi in [(0, 20), (20, 45), (45, 65), (65, 85), (85, 110)]:
    m = (y >= lo) & (y < hi)
    print(f"  ages {lo:3d}-{hi:3d}: RMSE {np.sqrt(np.mean((p[m]-y[m])**2)):.2f}  bias {np.mean(p[m]-y[m]):+.2f}")

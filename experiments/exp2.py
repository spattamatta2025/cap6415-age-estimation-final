"""Experiment 2: tune kernel ridge, add zero-shot features, target transforms, ensembles, error analysis."""
import sys, numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import normalize

FD = sys.argv[1]
tr = pd.read_csv(f"{FD}/training.csv")
y = tr["Age"].values.astype(float)
AGES26 = np.array(sorted(set(y)))
NAMES = ["clip_l336", "siglip_so400m", "dinov2_l", "clip_h14_laion"]
CLIPLIKE = ["clip_l336", "siglip_so400m", "clip_h14_laion"]

F = {}
for n in NAMES:
    z = np.load(f"{FD}/{n}.npz", allow_pickle=False)
    idx = {k: i for i, k in enumerate(z["names"])}
    r = [idx[k] for k in tr["Image"]]
    o, f = normalize(z["orig"][r]), normalize(z["flip"][r])
    d = dict(o=o, f=f, avg=normalize(o + f))
    if "text" in z.files:
        T = z["text"]; T = normalize(T.reshape(-1, T.shape[-1])).reshape(T.shape)
        d["zs"] = np.stack([d["avg"] @ T[t].T for t in range(T.shape[0])]).mean(0)  # (N,110)
    F[n] = d

cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=4, random_state=42)
SPLITS = list(cv.split(np.zeros(len(y)), y.astype(int)))

def oof_preds(fp):
    out = []
    for rep in range(4):
        oof = np.zeros(len(y))
        for tri, tei in SPLITS[rep * 5:(rep + 1) * 5]:
            oof[tei] = fp(tri, tei)
        out.append(oof)
    return np.array(out)  # (4, N)

def score(P):
    r = np.sqrt(((P - y) ** 2).mean(1)); return r.mean(), r.std()

def show(name, P):
    m, s = score(P); print(f"{name:52s} RMSE {m:.3f} ±{s:.3f}", flush=True); return m

Xcat = np.hstack([F[n]["avg"] for n in NAMES]) / 2.0
Xco = np.hstack([F[n]["o"] for n in NAMES]) / 2.0
Xcf = np.hstack([F[n]["f"] for n in NAMES]) / 2.0

def krr(X, a, g, tf=None, Xo=None, Xf=None):
    fwd, inv = {None: (lambda v: v, lambda v: v),
                "sqrt": (np.sqrt, np.square),
                "log": (np.log, np.exp)}[tf]
    def fp(tri, tei):
        if Xo is not None:
            m = KernelRidge(alpha=a, kernel="rbf", gamma=g).fit(
                np.vstack([Xo[tri], Xf[tri]]), fwd(np.concatenate([y[tri], y[tri]])))
            return inv((m.predict(Xo[tei]) + m.predict(Xf[tei])) / 2)
        m = KernelRidge(alpha=a, kernel="rbf", gamma=g).fit(X[tri], fwd(y[tri]))
        return inv(m.predict(X[tei]))
    return fp

print("== 1. Kernel ridge fine grid (concat, avg features)")
best = (9, None)
for g in [0.3, 0.4, 0.5, 0.6, 0.75]:
    for a in [0.01, 0.02, 0.03, 0.05]:
        m, _ = score(oof_preds(krr(Xcat, a, g)))
        if m < best[0]: best = (m, (a, g))
print("best KRR", best)
A, G = best[1]
P_krr = oof_preds(krr(Xcat, A, G)); show(f"KRR a={A} g={G}", P_krr)
P_krr_aug = oof_preds(krr(None, A, G, Xo=Xco, Xf=Xcf)); show("KRR + flip augmentation", P_krr_aug)
for tf in ["sqrt", "log"]:
    bt = (9, None)
    for a in [0.01, 0.03, 0.1]:
        for g in [0.3, 0.5, 0.75]:
            m, _ = score(oof_preds(krr(Xcat, a, g, tf=tf)))
            if m < bt[0]: bt = (m, (a, g))
    print(f"KRR target={tf:5s} best RMSE {bt[0]:.3f} at {bt[1]}")

print("== 2. Add zero-shot similarity profiles as extra features")
ZS = np.hstack([F[n]["zs"] for n in CLIPLIKE])
ZSs = (ZS - ZS.mean(0)) / (ZS.std(0) + 1e-8)
for w in [0.02, 0.05, 0.1]:
    Xz = np.hstack([Xcat, w * ZSs / np.sqrt(ZSs.shape[1])])
    show(f"KRR concat + zero-shot (w={w})", oof_preds(krr(Xz, A, G)))

print("== 3. Ensembles")
def svr(X, C=100, g=1.0, eps=1.0):
    def fp(tri, tei):
        return SVR(C=C, epsilon=eps, kernel="rbf", gamma=g).fit(X[tri], y[tri]).predict(X[tei])
    return fp
def ridge_aug(Xo, Xf, a=0.1):
    def fp(tri, tei):
        m = Ridge(alpha=a).fit(np.vstack([Xo[tri], Xf[tri]]), np.concatenate([y[tri], y[tri]]))
        return (m.predict(Xo[tei]) + m.predict(Xf[tei])) / 2
    return fp
P_svr = oof_preds(svr(Xcat)); show("SVR C=100 g=1", P_svr)
P_rdg = oof_preds(ridge_aug(Xco, Xcf)); show("Ridge-aug concat", P_rdg)
P_per = np.mean([oof_preds(krr(F[n]["avg"] / 1.0, A, G * 4)) for n in NAMES], axis=0)
show("mean of per-backbone KRR", P_per)
show("avg(KRR, SVR)", (P_krr + P_svr) / 2)
show("avg(KRR, SVR, Ridge)", (P_krr + P_svr + P_rdg) / 3)
show("avg(KRR, SVR, per-backbone KRR)", (P_krr + P_svr + P_per) / 3)

print("== 4. Error analysis for KRR (repeat-averaged OOF)")
p = P_krr.mean(0)
slope = np.polyfit(y, p, 1)
print(f"OOF prediction vs truth: slope {slope[0]:.3f}, intercept {slope[1]:.2f} (slope<1 means shrinkage toward the mean)")
for lo, hi in [(0, 20), (20, 45), (45, 65), (65, 85), (85, 110)]:
    m = (y >= lo) & (y < hi)
    print(f"  ages {lo:3d}-{hi:3d}: n={m.sum():3d}  RMSE {np.sqrt(np.mean((p[m]-y[m])**2)):.2f}  bias {np.mean(p[m]-y[m]):+.2f}")

print("== 5. Post-processing (evaluated with nested fits on OOF folds)")
# a) linear stretch to undo shrinkage, fitted on training-fold OOF only
def stretch_eval(P):
    out = np.zeros_like(P)
    for rep in range(4):
        for tri, tei in SPLITS[rep * 5:(rep + 1) * 5]:
            # inner OOF on the training fold to fit the stretch honestly
            inner = np.zeros(len(tri))
            sub = RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=rep).split(tri, y[tri].astype(int))
            for a_, b_ in sub:
                m = KernelRidge(alpha=A, kernel="rbf", gamma=G).fit(Xcat[tri][a_], y[tri][a_])
                inner[b_] = m.predict(Xcat[tri][b_])
            k, c = np.polyfit(inner, y[tri], 1)
            out[rep, tei] = k * P[rep, tei] + c
    return out
P_st = stretch_eval(P_krr); show("KRR + linear stretch (nested)", P_st)
# b) snapping toward the 26 known ages
def snap(P, strength, radius):
    Q = P.copy()
    near = AGES26[np.abs(P[..., None] - AGES26).argmin(-1)]
    close = np.abs(P - near) < radius
    Q[close] = (1 - strength) * P[close] + strength * near[close]
    return Q
for s_ in [0.25, 0.5, 1.0]:
    for rad in [1.0, 2.0]:
        show(f"KRR + snap strength {s_} radius {rad}", snap(P_krr, s_, rad))
np.save("oof_krr.npy", P_krr)

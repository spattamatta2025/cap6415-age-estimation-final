"""Experiment 1: baselines per backbone, flip handling, concatenation, kernels, zero-shot, classification."""
import sys, numpy as np, pandas as pd
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import normalize

FD = sys.argv[1]
tr = pd.read_csv(f"{FD}/training.csv")
y = tr["Age"].values.astype(float)
AGES26 = np.array(sorted(set(y)))
NAMES = ["clip_l336", "siglip_so400m", "dinov2_l", "clip_h14_laion"]

F = {}
for n in NAMES:
    z = np.load(f"{FD}/{n}.npz", allow_pickle=False)
    idx = {k: i for i, k in enumerate(z["names"])}
    r = [idx[k] for k in tr["Image"]]
    o, f = normalize(z["orig"][r]), normalize(z["flip"][r])
    F[n] = dict(o=o, f=f, avg=normalize(o + f),
                text=z["text"] if "text" in z.files else None, ages=z["text_ages"] if "text_ages" in z.files else None)

cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=4, random_state=42)
SPLITS = list(cv.split(np.zeros(len(y)), y.astype(int)))

def cv_rmse(fit_predict):
    """fit_predict(train_idx, test_idx) -> predictions for test_idx. Returns mean RMSE over repeats."""
    rm = []
    for rep in range(4):
        oof = np.zeros(len(y))
        for tri, tei in SPLITS[rep * 5:(rep + 1) * 5]:
            oof[tei] = fit_predict(tri, tei)
        rm.append(np.sqrt(np.mean((oof - y) ** 2)))
    return np.mean(rm), np.std(rm)

def ridge_fp(X, alpha):
    def fp(tri, tei):
        m = Ridge(alpha=alpha).fit(X[tri], y[tri]); return m.predict(X[tei])
    return fp

def ridge_aug_fp(Xo, Xf, alpha):
    def fp(tri, tei):
        m = Ridge(alpha=alpha).fit(np.vstack([Xo[tri], Xf[tri]]), np.concatenate([y[tri], y[tri]]))
        return (m.predict(Xo[tei]) + m.predict(Xf[tei])) / 2
    return fp

ALPHAS = np.logspace(-3, 2, 11)
def scan(name, make):
    best = None
    for a in ALPHAS:
        m, s = cv_rmse(make(a))
        if best is None or m < best[0]: best = (m, s, a)
    print(f"{name:45s} RMSE {best[0]:.3f} ±{best[1]:.3f}  (alpha {best[2]:.3g})", flush=True)
    return best

print("== A. Ridge per backbone (avg of orig+flip features)")
for n in NAMES: scan(f"ridge {n}", lambda a, n=n: ridge_fp(F[n]["avg"], a))
print("== B. Ridge per backbone, flip as augmentation")
for n in NAMES: scan(f"ridge-aug {n}", lambda a, n=n: ridge_aug_fp(F[n]["o"], F[n]["f"], a))

print("== C. Concatenate all backbones")
Xcat = np.hstack([F[n]["avg"] for n in NAMES]) / 2.0
scan("ridge concat4", lambda a: ridge_fp(Xcat, a))
Xco = np.hstack([F[n]["o"] for n in NAMES]) / 2.0; Xcf = np.hstack([F[n]["f"] for n in NAMES]) / 2.0
scan("ridge-aug concat4", lambda a: ridge_aug_fp(Xco, Xcf, a))

print("== D. Kernel methods on concat")
for g in [0.5, 1, 2]:
    best = None
    for a in [1e-3, 1e-2, 3e-2, 1e-1]:
        def fp(tri, tei, a=a, g=g):
            m = KernelRidge(alpha=a, kernel="rbf", gamma=g).fit(Xcat[tri], y[tri]); return m.predict(Xcat[tei])
        r = cv_rmse(fp)
        if best is None or r[0] < best[0]: best = (r[0], r[1], a)
    print(f"{'kernel ridge rbf gamma=' + str(g):45s} RMSE {best[0]:.3f} ±{best[1]:.3f}  (alpha {best[2]:.3g})", flush=True)
for C in [30, 100, 300]:
    def fp(tri, tei, C=C):
        m = SVR(C=C, epsilon=1.0, kernel="rbf", gamma=1.0).fit(Xcat[tri], y[tri]); return m.predict(Xcat[tei])
    r = cv_rmse(fp); print(f"{'SVR rbf C=' + str(C):45s} RMSE {r[0]:.3f} ±{r[1]:.3f}", flush=True)

print("== E. Zero-shot text similarity (no training at all)")
ZS = {}
for n in NAMES:
    if F[n]["text"] is None: continue
    T = normalize(F[n]["text"].reshape(-1, F[n]["text"].shape[-1])).reshape(F[n]["text"].shape)
    sims = np.stack([F[n]["avg"] @ T[t].T for t in range(T.shape[0])]).mean(0)  # (N, 110)
    ZS[n] = sims
    ages = F[n]["ages"].astype(float)
    for temp in [0.01, 0.02]:
        p = np.exp((sims - sims.max(1, keepdims=True)) / temp); p /= p.sum(1, keepdims=True)
        ea = p @ ages
        print(f"zero-shot {n:20s} temp {temp}: RMSE {np.sqrt(np.mean((ea - y) ** 2)):.2f}  corr {np.corrcoef(ea, y)[0,1]:.3f}")

print("== F. 26-class logistic regression -> expected age")
for n in ["dinov2_l", "clip_h14_laion"]:
    for C in [1, 10, 100]:
        def fp(tri, tei, C=C, n=n):
            X = F[n]["avg"]
            m = LogisticRegression(C=C, max_iter=3000).fit(X[tri], y[tri].astype(int))
            return m.predict_proba(X[tei]) @ m.classes_.astype(float)
        r = cv_rmse(fp); print(f"{'logreg ' + n + ' C=' + str(C):45s} RMSE {r[0]:.3f} ±{r[1]:.3f}", flush=True)
np.save("zs_sims.npy", np.concatenate([ZS[k] for k in sorted(ZS)], axis=1))

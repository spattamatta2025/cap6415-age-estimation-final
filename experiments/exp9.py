"""Experiment 9: (a) learned weights per feature set (multiple-kernel weighting); (b) test-age-count prior with v3."""
import sys, numpy as np, pandas as pd
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import normalize
FD = sys.argv[1]
tr = pd.read_csv(f"{FD}/training.csv"); y = tr.Age.values.astype(float); N = len(y)
SETS = ['siglip2_so400m', 'siglip2_so400m_face_mid', 'siglip2_g', 'siglip_so400m', 'siglip_so400m_face',
        'clip_h14_laion', 'dinov2_g_face', 'dinov2_l', 'pe_l', 'pe_l_face_mid']
G = []
for n in SETS:
    z = np.load(f"{FD}/{n}.npz"); pos = {k: i for i, k in enumerate(z["names"])}; r = [pos[k] for k in tr.Image]
    X = normalize(normalize(z["orig"][r]) + normalize(z["flip"][r])); G.append(X @ X.T)
G = np.array(G)
def D_of(w): w = np.asarray(w, float); return np.clip(2 - 2 * np.tensordot(w / w.sum(), G, 1), 0, None)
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

print("== (a) per-set weights, coordinate search on seed 42 (base model, no calibration)")
w = np.ones(len(SETS)); cur = rmse(oof(base(D_of(w)), S[42])); print(f"  equal weights: {cur:.3f}")
for rnd in range(2):
    for i in range(len(SETS)):
        for v in [0.5, 2.0]:
            w2 = w.copy(); w2[i] *= v; m = rmse(oof(base(D_of(w2)), S[42]))
            if m < cur - 0.008: cur, w = m, w2; print(f"  {SETS[i]:24s} x{v} -> {m:.3f}", flush=True)
print("  weights:", dict(zip(SETS, np.round(w, 2))))
for s in (7, 123):
    print(f"  confirm seed {s}: equal {rmse(oof(calib(D_of(np.ones(len(SETS)))), S[s])):.3f} | weighted {rmse(oof(calib(D_of(w)), S[s])):.3f}", flush=True)

print("== (b) test-age-count prior with v3 out-of-fold predictions")
oof3 = pd.read_csv("repo/results/oof_predictions.csv").set_index("Image").loc[tr.Image, "oof_pred"].values
ages = np.array(sorted(set(y))); test_c = 20 - pd.Series(y).value_counts().reindex(ages).values
rng = np.random.default_rng(0); res = {k: [] for k in ["v3", "assign", "blend0.5", "blend0.3"]}; wrong = []
for _ in range(4000):
    i = np.concatenate([rng.choice(np.where(y == a)[0], c, replace=False) for a, c in zip(ages, test_c)])
    yt, pt = y[i], oof3[i]; slots = np.sort(np.repeat(ages, test_c)); order = np.argsort(pt)
    asg = np.empty_like(pt); asg[order] = slots
    res["v3"].append(np.sqrt(np.mean((pt-yt)**2))); res["assign"].append(np.sqrt(np.mean((asg-yt)**2)))
    for lam in (0.5, 0.3): res[f"blend{lam}"].append(np.sqrt(np.mean((lam*asg+(1-lam)*pt-yt)**2)))
    s2 = slots.copy(); j = rng.choice(96, 10, replace=False)
    s2[j] = ages[np.clip(np.searchsorted(ages, s2[j]) + rng.choice([-1, 1], 10), 0, 25)]; a2 = np.empty_like(pt); a2[order] = np.sort(s2)
    wrong.append(np.sqrt(np.mean((0.5*a2+0.5*pt-yt)**2)))
for k, v in res.items(): print(f"  {k:9s} mean RMSE {np.mean(v):.3f}")
print(f"  blend0.5 if 10 assumed counts are wrong: {np.mean(wrong):.3f}")

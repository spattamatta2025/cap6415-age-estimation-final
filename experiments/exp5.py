"""Experiment 5 (precomputed kernels for speed): wider grid, older-age specialist, diverse ensembles,
transductive pseudo-labelling. Select on seed 42, confirm on seed 7."""
import sys, numpy as np, pandas as pd
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import normalize

FD = sys.argv[1]
tr = pd.read_csv(f"{FD}/training.csv"); y = tr["Age"].values.astype(float); N = len(y)
idxdf = pd.read_csv(f"{FD}/image_index.csv")
CHOSEN = ['siglip2_so400m_face', 'dinov2_g', 'clip_h14_laion', 'dinov2_g_face',
          'siglip_so400m', 'siglip2_so400m', 'siglip_so400m_face', 'dinov2_l']
FULL = ["clip_l336", "siglip_so400m", "dinov2_l", "clip_h14_laion", "siglip2_so400m", "dinov2_g"]
FACE = ["dinov2_l_face", "clip_h14_laion_face", "siglip_so400m_face", "siglip2_so400m_face", "dinov2_g_face"]

names_all = np.load(f"{FD}/clip_l336.npz")["names"]
pos = {k: i for i, k in enumerate(names_all)}
tr_rows = np.array([pos[k] for k in tr["Image"]])
val_rows = np.array([pos[k] for k in idxdf.loc[idxdf.folder == "validation", "Image"]])
ALLF = {}
def feat(n):
    if n not in ALLF:
        z = np.load(f"{FD}/{n}.npz", allow_pickle=False)
        assert (z["names"] == names_all).all()
        ALLF[n] = normalize(normalize(z["orig"]) + normalize(z["flip"]))
    return ALLF[n]
def gram(names, rows=None):
    X = np.hstack([feat(n) for n in names]) / np.sqrt(len(names))
    X = X if rows is None else X[rows]
    return np.clip(2 - 2 * X @ X.T, 0, None)  # squared distances (rows have unit norm)

def splits(seed):
    return list(RepeatedStratifiedKFold(n_splits=5, n_repeats=4, random_state=seed).split(np.zeros(N), y.astype(int)))
S42, S7 = splits(42), splits(7)
def oof(fp, S):
    out = []
    for rep in range(4):
        o = np.zeros(N)
        for tri, tei in S[rep * 5:(rep + 1) * 5]:
            o[tei] = fp(tri, tei)
        out.append(o)
    return np.array(out)
def score(P): r = np.sqrt(((P - y) ** 2).mean(1)); return r.mean(), r.std()
def show(lbl, P): m, s = score(P); print(f"  {lbl:58s} RMSE {m:.3f} ±{s:.3f}", flush=True); return m

def krr_fit_pred(D, tri, tei, a, g, t):
    K = np.exp(-g * D)
    m = KernelRidge(alpha=a, kernel="precomputed").fit(K[np.ix_(tri, tri)], t)
    return m.predict(K[np.ix_(tei, tri)])
def svr_fit_pred(D, tri, tei, C, g, eps, t):
    K = np.exp(-g * D)
    m = SVR(C=C, epsilon=eps, kernel="precomputed").fit(K[np.ix_(tri, tri)], t)
    return m.predict(K[np.ix_(tei, tri)])

def krr(D, a, g): return lambda tri, tei: np.square(krr_fit_pred(D, tri, tei, a, g, np.sqrt(y[tri])))
def svr(D, C, g, eps): return lambda tri, tei: np.square(svr_fit_pred(D, tri, tei, C, g, eps, np.sqrt(y[tri])))

def tune(D, label):
    bk = min((score(oof(krr(D, a, g), S42))[0], a, g) for a in [0.003, 0.005, 0.01, 0.02] for g in [0.15, 0.2, 0.3, 0.45])
    bs = min((score(oof(svr(D, C, g, e), S42))[0], C, g, e) for C in [10, 20, 40, 80] for g in [0.3, 0.45, 0.6, 0.9] for e in [0.03, 0.06])
    print(f"  [{label}] KRR best {bk[0]:.3f} a={bk[1]} g={bk[2]} | SVR best {bs[0]:.3f} C={bs[1]} g={bs[2]} eps={bs[3]}", flush=True)
    return bk[1:], bs[1:]

print("== 1. Wider hyperparameter grid on the chosen 8 sets")
Dc = gram(CHOSEN, tr_rows)
(kA, kG), (sC, sG, sE) = tune(Dc, "chosen")
def ens(D, kp, sp):
    return lambda tri, tei: (np.square(krr_fit_pred(D, tri, tei, *kp, np.sqrt(y[tri]))) +
                             np.square(svr_fit_pred(D, tri, tei, *sp, np.sqrt(y[tri])))) / 2
P_base42 = oof(ens(Dc, (kA, kG), (sC, sG, sE)), S42)
P_base7 = oof(ens(Dc, (kA, kG), (sC, sG, sE)), S7)
show("chosen: avg(KRR,SVR) seed42", P_base42); show("chosen: avg(KRR,SVR) seed7 (confirm)", P_base7)

print("== 2. Older-age specialist (trained only on ages >= 45, blended in for older predictions)")
def special(D, kp, sp, lo=45, start=50, width=20, strength=1.0):
    def fp(tri, tei):
        t = np.sqrt(y[tri])
        g = (np.square(krr_fit_pred(D, tri, tei, *kp, t)) + np.square(svr_fit_pred(D, tri, tei, *sp, t))) / 2
        old = tri[y[tri] >= lo]; to = np.sqrt(y[old])
        s = (np.square(krr_fit_pred(D, old, tei, *kp, to)) + np.square(svr_fit_pred(D, old, tei, *sp, to))) / 2
        w = strength * np.clip((g - start) / width, 0, 1)
        return (1 - w) * g + w * s
    return fp
best_sp = (score(P_base42)[0], None)
for lo in [45, 55]:
    for start, width in [(50, 20), (60, 15)]:
        for st in [0.5, 1.0]:
            m = score(oof(special(Dc, (kA, kG), (sC, sG, sE), lo, start, width, st), S42))[0]
            print(f"    lo={lo} start={start} width={width} strength={st}: {m:.3f}", flush=True)
            if m < best_sp[0] - 0.005: best_sp = (m, (lo, start, width, st))
if best_sp[1]:
    show(f"specialist {best_sp[1]} seed7 (confirm)", oof(special(Dc, (kA, kG), (sC, sG, sE), *best_sp[1]), S7))
else:
    print("  specialist did not help on seed 42")

print("== 3. Diverse ensemble: chosen + full-image-only + face-only models (plain average)")
Df, Dface = gram(FULL, tr_rows), gram(FACE, tr_rows)
pf = tune(Df, "full-only"); pface = tune(Dface, "face-only")
for S, lbl in [(S42, "seed42"), (S7, "seed7 (confirm)")]:
    Pc = P_base42 if S is S42 else P_base7
    Pf = oof(ens(Df, *pf), S); Pfa = oof(ens(Dface, *pface), S)
    show(f"full-only {lbl}", Pf); show(f"face-only {lbl}", Pfa)
    show(f"avg(chosen, full, face) {lbl}", (Pc + Pf + Pfa) / 3)
    show(f"0.5 chosen + 0.25 full + 0.25 face {lbl}", 0.5 * Pc + 0.25 * Pf + 0.25 * Pfa)

print("== 4. Transductive pseudo-labelling (held-out fold + 48 public test images get predicted labels)")
rows_all = np.concatenate([tr_rows, val_rows])
Dall = gram(CHOSEN, rows_all); NV = len(val_rows)
def pseudo(kp, sp, weight_rounds=1):
    def fp(tri, tei):
        # step A: normal model -> predictions for held-out fold and public test images
        unl = np.concatenate([tei, N + np.arange(NV)])
        t = np.sqrt(y[tri])
        pa = (np.square(krr_fit_pred(Dall, tri, unl, *kp, t)) + np.square(svr_fit_pred(Dall, tri, unl, *sp, t))) / 2
        # step B: retrain with pseudo-labelled images added
        tri2 = np.concatenate([tri, unl]); t2 = np.sqrt(np.concatenate([y[tri], pa]))
        return (np.square(krr_fit_pred(Dall, tri2, tei, *kp, t2)) + np.square(svr_fit_pred(Dall, tri2, tei, *sp, t2))) / 2
    return fp
for S, lbl in [(S42, "seed42"), (S7, "seed7 (confirm)")]:
    show(f"pseudo-labelling {lbl}", oof(pseudo((kA, kG), (sC, sG, sE)), S))
np.save("best_params.npy", np.array([kA, kG, sC, sG, sE]))

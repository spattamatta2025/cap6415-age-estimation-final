"""Experiment 7: confirm nested isotonic calibration (blend weights 0.3 / 0.5 / 1.0) on seed 7 and a third seed."""
import sys, numpy as np
import os
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "exp6.py")).read().split('BASE_K, BASE_S =')[0])          # reuse data loading and helpers
BASE_K, BASE_S = (0.01, 0.3), (10, 0.9, 0.03)
base = ens(BASE_K, BASE_S, 0.5)
def iso_blend(w):
    def fp(tri, tei):
        inner = np.zeros(len(tri))
        for a_, b_ in StratifiedKFold(5, shuffle=True, random_state=0).split(tri, y[tri].astype(int)):
            inner[b_] = base(tri[a_], tri[b_])
        pt = base(tri, tei)
        cal = IsotonicRegression(out_of_bounds="clip").fit(inner, y[tri]).predict(pt)
        return (1 - w) * pt + w * cal
    return fp
S123 = splits(123)
for S, lbl in [(S42, "seed 42"), (S7, "seed 7"), (S123, "seed 123")]:
    show(f"final model ({lbl})", oof(base, S))
    for w in [0.3, 0.5, 1.0]:
        show(f"isotonic blend w={w} ({lbl})", oof(iso_blend(w), S))

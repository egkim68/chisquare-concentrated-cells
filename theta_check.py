"""Experiment 2 repeated with theta = 1.5 and theta = 3.

Only adjusted residuals with Bonferroni correction and the robust refit are run.

Usage: python3 theta_check.py REPS B OUTCSV [NPROC]
"""
import itertools
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp2_map import ALPHA, adj_resid, make_table, mc_cutoff, robust_stat


def run(args):
    I, J, N, K, theta, mg, reps, B, seed = args
    rng = np.random.default_rng(seed)
    rows = []
    for rep in range(reps):
        n, dev = make_table(I, J, N, K, theta, mg, "scattered", rng)
        if (n.sum(1) == 0).any() or (n.sum(0) == 0).any():
            continue
        z, _ = adj_resid(n)
        zc = stats.norm.ppf(1 - ALPHA / (2 * I * J))
        zr, _ = robust_stat(n)
        out = {"ASR_bonf": np.abs(z) > zc,
               "Robust_mc": np.abs(zr) > mc_cutoff(n, robust_stat, B, rng)}

        linked = (dev.any(1)[:, None] | dev.any(0)[None, :]) & ~dev
        for meth, fl in out.items():
            tp = int((fl & dev).sum())
            fp = int((fl & ~dev).sum())
            fn = int((~fl & dev).sum())
            rows.append(dict(I=I, J=J, N=N, K=K, theta=theta, margins=mg, rep=rep,
                             method=meth, f1=2 * tp / (2 * tp + fp + fn),
                             fp_linked=int((fl & linked).sum())))
    return rows


if __name__ == "__main__":
    reps, B, outp = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    nproc = int(sys.argv[4]) if len(sys.argv) > 4 else 2

    sizes = [(4, 5), (6, 8), (8, 10)]
    grid = list(itertools.product(sizes, [200, 1000, 5000], [1, 3], [1.5, 3.0],
                                  ["equal", "skewed"]))
    tasks = [(I, J, N, K, th, mg, reps, B, 5000 + s)
             for s, ((I, J), N, K, th, mg) in enumerate(grid)]

    with Pool(nproc) as pool:
        res = pool.map(run, tasks, chunksize=1)
    pd.DataFrame([r for rr in res for r in rr]).to_csv(outp, index=False)
    print("saved", outp)

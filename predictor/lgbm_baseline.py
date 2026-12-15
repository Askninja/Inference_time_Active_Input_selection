import argparse
import json
import os
import time

import lightgbm as lgb
import numpy as np

from tokens import build
from train_phenotype import macro


def lab_features(D, t, free_only):
    """[N, F, 3]: last z-value, censor (-1/0/+1), hours since available; NaN where nothing before t."""
    fi, fm = D["feat_index"], D["feat_mask"]
    F = int(fi[fm].max()) + 1
    N = len(D["ptr"]) - 1
    S = D["slots"]
    stay = np.repeat(np.arange(N), np.diff(D["ptr"]))
    keep = D["tok_hour"] < t[stay]
    if free_only:
        keep &= D["tok_free"] == 1
    st, hr, ac, ft = stay[keep], D["tok_hour"][keep], D["tok_action"][keep], D["tok_feats"][keep]
    pres = ft[:, S:2 * S] > 0
    ti, si = np.nonzero(pres)                      # token-major order keeps (stay, hour) sorting
    f = fi[ac[ti], si]
    key = st[ti] * F + f
    last = len(key) - 1 - np.unique(key[::-1], return_index=True)[1]   # last occurrence = latest hour
    out = np.full((N, F, 3), np.nan, np.float32)
    s_, f_, tt, ss = st[ti][last], f[last], ti[last], si[last]
    out[s_, f_, 0] = ft[tt, ss]
    out[s_, f_, 1] = ft[tt, 2 * S + ss] * -1 + ft[tt, 3 * S + ss]
    out[s_, f_, 2] = t[s_] - hr[tt]
    return out


def vitals_last(D, t):
    """Last observed (normalised) vital per feature before t: [N, V]."""
    V = D["vitals"].shape[2] // 2
    x = np.where(D["vitals"][:, :, V:] > 0, D["vitals"][:, :, :V], np.nan)
    hmax = np.ceil(t).astype(int)                  # hours 0..hmax-1 are before t
    hours = np.arange(x.shape[1])[None, :, None]
    x = np.where(hours < hmax[:, None, None], x, np.nan)
    fin = np.isfinite(x)
    idx = x.shape[1] - 1 - np.argmax(fin[:, ::-1], axis=1)
    out = np.take_along_axis(x, idx[:, None], axis=1)[:, 0]
    out[~fin.any(1)] = np.nan
    return out


def design(D, k, free_only, no_ed=False):
    t = D["t_end"][:, k]
    L = lab_features(D, t, free_only).reshape(len(t), -1)
    st = D["static"][:, :2] if no_ed else D["static"]   # static: age, sex, then ED flag + triage + triage mask
    return np.concatenate([L, vitals_last(D, t), st, t[:, None]], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--W", type=int, default=6)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--modes", default="floor,ceiling")
    ap.add_argument("--eval_test", action="store_true", help="also score test (final score only)")
    ap.add_argument("--no_ed", action="store_true", help="drop the ED flag and triage inputs")
    ap.add_argument("--limit", type=int, default=0, help="debug: stays per split")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    D = build(a.v3, W=a.W)
    ks = {"24h": 24 // a.W - 1, "48h": 48 // a.W - 1}
    rows = {s: np.where(D["split"] == s)[0] for s in ["train", "val", "test"]}
    if a.limit:
        rows = {s: r[:a.limit] for s, r in rows.items()}
    Y = D["labels"]
    params = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 50,
              "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
              "num_threads": a.threads, "verbose": -1, "seed": 0}
    res = {}
    splits = ["val", "test"] if a.eval_test else ["val"]
    for mode in a.modes.split(","):
        t0 = time.time()
        X = {h: design(D, k, mode == "floor", a.no_ed) for h, k in ks.items()}
        sel = {s: {h: rows[s][D["valid"][rows[s], k]] for h, k in ks.items()} for s in rows}
        Xs = {s: np.concatenate([X[h][sel[s][h]] for h in ks]) for s in ["train", "val"]}
        Ys = {s: np.concatenate([Y[sel[s][h]] for h in ks]) for s in ["train", "val"]}
        P = {s: {h: np.zeros((len(sel[s][h]), Y.shape[1]), np.float32) for h in ks} for s in splits}
        iters = []
        for j in range(Y.shape[1]):
            dtr = lgb.Dataset(Xs["train"], Ys["train"][:, j], free_raw_data=False)
            dva = lgb.Dataset(Xs["val"], Ys["val"][:, j], reference=dtr)
            m = lgb.train(params, dtr, num_boost_round=2000, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(50, verbose=False)])
            iters.append(m.best_iteration)
            print(f"  {mode} phenotype {j + 1}/{Y.shape[1]}: {m.best_iteration} trees, {time.time() - t0:.0f}s", flush=True)
            for s in P:
                for h in ks:
                    P[s][h][:, j] = m.predict(X[h][sel[s][h]], num_iteration=m.best_iteration)
        res[mode] = {s: {} for s in P}
        for s in P:
            for h in ks:
                auroc, auprc, nl = macro(Y[sel[s][h]], P[s][h])
                res[mode][s][h] = {"macro_auroc": auroc, "macro_auprc": auprc, "n_stays": len(sel[s][h]), "n_labels": nl}
        res[mode]["best_iterations"] = iters
        print(f"{mode}: {X['24h'].shape[1]} features, {time.time() - t0:.0f}s", flush=True)
    if "floor" in res and "ceiling" in res:
        for s in splits:
            res[f"gap_{s}"] = {h: res["ceiling"][s][h]["macro_auroc"] - res["floor"][s][h]["macro_auroc"] for h in ks}
    tag = "_no_ed" if a.no_ed else ""
    json.dump(res, open(os.path.join(a.out, f"lgbm_results{tag}.json"), "w"), indent=2)
    print("\nLightGBM RESULTS (macro over 25 phenotypes)")
    for s in splits:
        for mode in a.modes.split(","):
            for h in ks:
                r = res[mode][s][h]
                print(f"  {s:4s} {mode:7s} {h}: AUROC {r['macro_auroc']:.4f}  AUPRC {r['macro_auprc']:.4f}  (n = {r['n_stays']})")
    for s in splits:
        if f"gap_{s}" in res:
            print(f"  {s} gap (ceiling - floor) AUROC: 24h {res[f'gap_{s}']['24h']:+.4f}, 48h {res[f'gap_{s}']['48h']:+.4f}")


if __name__ == "__main__":
    main()

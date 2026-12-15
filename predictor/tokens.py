import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import load

H = 48


def _gather(V, C, A, fi, fmask, mean, std, free_flag):
    """V/C: [N,48,F] values/censor, A: [N,48,n_act] arrival flags -> token arrays."""
    n, h, a = np.nonzero(A)
    idx = fi[a]                                     # [n_tok, S]
    vals = V[n[:, None], h[:, None], idx]           # [n_tok, S]
    cen = C[n[:, None], h[:, None], idx]
    pres = np.isfinite(vals) & fmask[a]
    z = np.where(pres, (vals - mean[idx]) / std[idx], 0.0).astype(np.float32)
    feats = np.concatenate([z, pres, pres & (cen == -1), pres & (cen == 1)], axis=1).astype(np.float32)
    return {"stay": n.astype(np.int64), "hour": h.astype(np.float32), "action": a.astype(np.int64),
            "free": np.full(len(n), free_flag, np.int64), "feats": feats}


def _task(d, task):
    if task == "phenotypes":
        return {"labels": d["labels"]["phenotypes"].astype(np.float32), "label_names": d["labels"]["phenotype_names"],
                "valid": d["valid"]["phenotypes"]}
    if task == "mortality":
        return {"labels": d["labels"]["mortality"][:, None].astype(np.float32), "label_names": ["in_hospital_mortality"],
                "valid": d["valid"]["mortality"]}
    raise ValueError(task)


def build(v3, W=6, task="phenotypes"):
    v3 = Path(v3)
    cfg = json.loads((v3 / "config/actions.json").read_text())
    feats = json.loads((v3 / "config/features.json").read_text())
    norm = json.loads((v3 / "hourly/normalization.json").read_text())
    actions = list(cfg["actions"])
    lab_act = np.array([actions.index(f["action"]) for f in feats["labs"]])
    S = int(np.bincount(lab_act).max())
    fi = np.zeros((len(actions), S), np.int64)
    fmask = np.zeros((len(actions), S), bool)
    for j in range(len(actions)):
        ids = np.where(lab_act == j)[0]
        fi[j, :len(ids)], fmask[j, :len(ids)] = ids, True
    lm, ls = np.array(norm["labs"]["mean"], np.float32), np.array(norm["labs"]["std"], np.float32)

    LV = np.load(v3 / "hourly/lab_values.npy")
    LC = np.load(v3 / "hourly/lab_censor.npy")
    AR = np.load(v3 / "hourly/arrived.npy")
    N, _, F = LV.shape
    toks = [_gather(LV, LC, AR, fi, fmask, lm, ls, 0)]
    del LV, LC

    fr = pd.read_parquet(v3 / "data/free_lab_arrivals.parquet")
    FL = np.full((N, H, F), np.nan, np.float32)
    FC = np.zeros((N, H, F), np.int8)
    FA = np.zeros((N, H, len(actions)), np.uint8)
    FL[fr.row_id, fr.hour, fr.f] = fr.valuenum
    FC[fr.row_id, fr.hour, fr.f] = fr.censor
    FA[fr.row_id, fr.hour, lab_act[fr.f]] = 1
    toks.append(_gather(FL, FC, FA, fi, fmask, lm, ls, 1))
    del FL, FC, FA

    PV = np.load(v3 / "hourly/prior_values.npy")
    PC = np.load(v3 / "hourly/prior_censor.npy")
    PAge = np.load(v3 / "hourly/prior_age_h.npy")
    pa = np.zeros((N, len(actions)), bool)
    page = np.full((N, len(actions)), np.inf, np.float32)
    for j in range(len(actions)):
        cols = np.where(lab_act == j)[0]
        pa[:, j] = np.isfinite(PV[:, cols]).any(1)
        page[:, j] = np.nanmin(np.where(np.isfinite(PV[:, cols]), PAge[:, cols], np.inf), axis=1)
    n, a = np.nonzero(pa)
    idx = fi[a]
    vals, cen = PV[n[:, None], idx], PC[n[:, None], idx]
    pres = np.isfinite(vals) & fmask[a]
    z = np.where(pres, (vals - lm[idx]) / ls[idx], 0.0)
    toks.append({"stay": n.astype(np.int64), "hour": -page[n, a], "action": a.astype(np.int64),
                 "free": np.ones(len(n), np.int64),
                 "feats": np.concatenate([z, pres, pres & (cen == -1), pres & (cen == 1)], 1).astype(np.float32)})

    T = {k: np.concatenate([t[k] for t in toks]) for k in toks[0]}
    order = np.lexsort((T["hour"], T["stay"]))
    T = {k: v[order] for k, v in T.items()}
    ptr = np.zeros(N + 1, np.int64)
    np.add.at(ptr, T["stay"] + 1, 1)
    ptr = np.cumsum(ptr)

    # vitals (normalised, 0 where missing) + observed mask
    VA = np.load(v3 / "hourly/vitals.npy")
    vm, vs = np.array(norm["vitals"]["mean"], np.float32), np.array(norm["vitals"]["std"], np.float32)
    vobs = np.isfinite(VA)
    vit = np.concatenate([np.where(vobs, (VA - vm) / vs, 0.0), vobs], axis=2).astype(np.float32)

    # static: age, sex, ED flag, triage (normalised) + triage observed mask
    d = load(v3, W=W)
    tri = d["obs"]["triage"]
    tm, ts_ = np.array(norm["triage"]["mean"], np.float32), np.array(norm["triage"]["std"], np.float32)
    tobs = np.isfinite(tri)
    age = (d["obs"]["age"] - norm["age"]["mean"]) / norm["age"]["std"]
    static = np.concatenate([age[:, None], d["obs"]["sex_male"][:, None], d["obs"]["ed_linked"][:, None],
                             np.where(tobs, (tri - tm) / ts_, 0.0), tobs], axis=1).astype(np.float32)

    return {
        "ptr": ptr, "tok_hour": T["hour"], "tok_action": T["action"], "tok_free": T["free"], "tok_feats": T["feats"],
        "vitals": vit, "static": static,
        **_task(d, task), "task": task, "t_end": d["meta"]["t_end"], "split": d["meta"]["split"],
        "death_h": pd.read_parquet(v3 / "data/outcomes.parquet").sort_values("row_id").deathtime_h.to_numpy(np.float32),
        "arrived": np.asarray(d["env"]["arrived"]),  # [N, K, n_act] environment only: for policy costs, never an input
        "actions": actions, "slots": S, "W": W, "feat_index": fi, "feat_mask": fmask,
        "lab_names": [f["name"] if "name" in f else str(i) for i, f in enumerate(feats["labs"])],
    }

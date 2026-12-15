import json
from pathlib import Path

import numpy as np
import pandas as pd

H = 48


def _last_in_window(x, W, companion=None):
    """x: [N, 48, F] with NaN for missing -> [N, K, F], last non-NaN hour per window.
    companion: optional [N, 48, F] array (e.g. censor flags) taken from the same hour; 0 where x is missing."""
    N, _, F = x.shape
    K = H // W
    xr = x.reshape(N, K, W, F)
    fin = np.isfinite(xr)
    rev = np.argmax(fin[:, :, ::-1, :], axis=2)            # offset of the last finite hour from the end
    idx = (W - 1 - rev)[:, :, None, :]
    none = ~fin.any(axis=2)
    out = np.take_along_axis(xr, idx, axis=2)[:, :, 0, :]
    out[none] = np.nan
    if companion is None:
        return out
    c = np.take_along_axis(companion.reshape(N, K, W, F), idx, axis=2)[:, :, 0, :]
    c[none] = 0
    return out, c


def load(root, W=6, mmap=True, sepsis_horizon_h=6):
    if H % W:
        raise ValueError("W must divide 48")
    root = Path(root)
    K = H // W
    mm = "r" if mmap else None
    hz = lambda n: np.load(root / "hourly" / n, mmap_mode=mm)
    cfg = json.loads((root / "config/actions.json").read_text())
    feats = json.loads((root / "config/features.json").read_text())
    costs = json.loads((root / "config/costs.json").read_text())
    co = pd.read_parquet(root / "data/cohort.parquet").sort_values("row_id")
    N = len(co)
    horizon = co.horizon_hours.to_numpy()

    starts = np.arange(K) * W
    t_end = np.broadcast_to(((np.arange(K) + 1) * W).astype(np.float32), (N, K)).copy()
    in_icu = starts[None, :] < horizon[:, None]
    full = horizon[:, None] >= t_end

    # Free inputs
    st = pd.read_parquet(root / "data/free_static.parquet").sort_values("row_id")
    tri_cols = ["temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp", "pain", "acuity"]
    F = len(feats["labs"])
    free = pd.read_parquet(root / "data/free_lab_arrivals.parquet")
    FL = np.full((N, H, F), np.nan, np.float32)
    FC = np.zeros((N, H, F), np.int8)
    FL[free.row_id.values, free.hour.values, free.f.values] = free.valuenum.values
    FC[free.row_id.values, free.hour.values, free.f.values] = free.censor.values
    free_v, free_c = _last_in_window(FL, W, FC)
    obs = {
        "vitals": _last_in_window(np.asarray(hz("vitals.npy")), W),
        "hours_since_admission": t_end,
        "age": st.age.to_numpy(np.float32),
        "sex_male": (st.sex == "M").to_numpy(np.float32),
        "ed_linked": st.ed_linked.to_numpy(bool),
        "triage": st[tri_cols].to_numpy(np.float32),
        "chief_complaint": st.chiefcomplaint.fillna("").tolist(),
        "prior_lab_values": np.asarray(hz("prior_values.npy")),
        "prior_lab_censor": np.asarray(hz("prior_censor.npy")),
        "prior_lab_age_h": np.asarray(hz("prior_age_h.npy")),
        "free_lab_values": free_v,
        "free_lab_censor": free_c,
    }

    # Environment only
    AR = np.asarray(hz("arrived.npy"))
    lab_v, lab_c = _last_in_window(np.asarray(hz("lab_values.npy")), W, np.asarray(hz("lab_censor.npy")))
    env = {
        "lab_values": lab_v,
        "lab_censor": lab_c,
        "arrived": AR.reshape(N, K, W, -1).max(axis=2).astype(bool),
    }

    # Validity and labels
    oc = pd.read_parquet(root / "data/outcomes.parquet").sort_values("row_id")
    death_h = oc.deathtime_h.to_numpy()
    disch_h = oc.hosp_dischtime_h.to_numpy()
    alive = np.isnan(death_h)[:, None] | (death_h[:, None] > t_end)
    not_discharged = disch_h[:, None] > t_end
    base = full & alive & not_discharged
    valid = {"in_icu_alive": in_icu & alive, "mortality": base, "phenotypes": base}

    # Sepsis: label 1 if Sepsis-3 onset falls in (t_end, t_end + sepsis_horizon_h]; valid while the stay is still in
    # the ICU after t_end and onset has not already happened (stays septic before t_end are excluded from then on)
    onset_h = oc.sepsis_onset_h.to_numpy() if "sepsis_onset_h" in oc else np.full(N, np.nan)
    if np.isnan(onset_h).all():
        valid["sepsis"] = np.zeros_like(base)
        sepsis_label = np.zeros(base.shape, np.uint8)
    else:
        past = onset_h[:, None] <= t_end
        valid["sepsis"] = full & (t_end < horizon[:, None]) & ~past
        sepsis_label = ((onset_h[:, None] > t_end) & (onset_h[:, None] <= t_end + sepsis_horizon_h)).astype(np.uint8)

    ph = pd.read_parquet(root / "data/phenotypes.parquet").sort_values("row_id")
    labels = {"mortality": oc.in_hospital_mortality.to_numpy(np.uint8),
              "sepsis": sepsis_label,  # [N, K], per window; use with valid["sepsis"]
              "phenotypes": ph.drop(columns=["row_id", "episode_id"]).to_numpy(np.uint8),
              "phenotype_names": [c for c in ph.columns if c not in ("row_id", "episode_id")]}

    meta = {"W": W, "K": K, "row_id": co.row_id.to_numpy(), "split": co.split.to_numpy(),
            "in_icu": in_icu, "full": full, "t_end": t_end, "actions": list(cfg["actions"]), "lab_features": feats["labs"],
            "lab_feature_action": np.array([list(cfg["actions"]).index(f["action"]) for f in feats["labs"]]),
            "vital_features": feats["vitals"], "triage_features": tri_cols, "costs": costs}
    return {"obs": obs, "env": env, "valid": valid, "labels": labels, "meta": meta}


def normalization(root):
    """Training-only statistics computed at build time (hourly observed cells)."""
    return json.loads((Path(root) / "hourly/normalization.json").read_text())

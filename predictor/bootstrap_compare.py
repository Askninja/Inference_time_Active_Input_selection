import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from analyze_phenotype import predict
from guesser import load_predictor
from pathlib import Path

from policy_eval import TIMINGS, apply_bundles, bundles, vis_requested
from tokens import build
from train_phenotype import Stays, collate


def boot_macro_auc(y, p, w):
    """y [n, J] {0,1}, p [n, J] scores, w [R, n] resample counts -> macro AUROC per resample [R] (ties ignored)."""
    R = w.shape[0]
    out = np.zeros(R)
    used = 0
    for j in range(y.shape[1]):
        o = np.argsort(p[:, j], kind="stable")
        yj = y[o, j] > 0
        wj = w[:, o]
        neg = wj * ~yj
        below = np.cumsum(neg, axis=1) - neg                    # negative weight strictly below each position
        wp, wn = (wj * yj).sum(1), neg.sum(1)
        ok = (wp > 0) & (wn > 0)
        if not ok.all():
            continue
        out += (wj * yj * below).sum(1) / (wp * wn)
        used += 1
    return out / max(used, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--eval_test", action="store_true")
    ap.add_argument("--num_workers", type=int, default=4)
    a = ap.parse_args()
    split = "test" if a.eval_test else "val"
    tag = f"_{a.tag}" if a.tag else ""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    task = json.load(open(os.path.join(a.run, "history.json")))["args"].get("task", "phenotypes")
    D = build(a.v3, W=6, task=task)
    model, args = load_predictor(a.run, D, device)
    acts = D["actions"]
    BUN = bundles(json.loads((Path(a.v3) / "config/costs.json").read_text()), acts)
    A, (N, K) = len(acts), D["arrived"].shape[:2]
    cp = np.load(os.path.join(a.run, f"chooser_{split}{tag}_probs.npz"))
    rows = np.sort(cp["order"])                                      # the stays the chooser was run on
    assert (D["split"][rows] == split).all()
    loader = DataLoader(Stays(D, rows), batch_size=256, shuffle=False, collate_fn=collate, num_workers=a.num_workers)
    PR = json.load(open(os.path.join(a.run, f"policy_{split}.json")))
    CH = json.load(open(os.path.join(a.run, f"chooser_{split}{tag}.json")))
    pos = np.empty(N, np.int64)
    pos[cp["order"]] = np.arange(len(cp["order"]))
    pts = [("lambda0", CH["lambda0"])] + [(f"sweep{i}", x) for i, x in enumerate(CH["sweep"])]
    hs, ks = ["24h", "48h"], [3, 7]
    cache = {}

    def edge_probs(e):
        key = (e["timing"], tuple(e["actions"]))
        if key not in cache:
            wm = np.zeros(K, bool)
            wm[TIMINGS[e["timing"]] if TIMINGS[e["timing"]] is not None else slice(None)] = True
            bits = apply_bundles(np.array([x in e["actions"] for x in acts]), BUN)
            req_all = torch.zeros((N, K, A), dtype=torch.bool)
            req_all[torch.from_numpy(rows)] = torch.from_numpy(wm[:, None] & bits[None, :])
            cache[key] = predict(model, loader, device, ks, vis_requested(req_all.to(device)))
        return cache[key]

    rng = np.random.default_rng(0)
    out = {}
    print(f"[{split}] chooser{tag} vs best fixed rule at <= its cost; paired bootstrap over stays ({a.n_boot} resamples)")
    for i, (h, k) in enumerate(zip(hs, ks)):
        m = D["valid"][rows, k]
        y = D["labels"][rows][m]
        wts = rng.multinomial(m.sum(), np.full(m.sum(), 1 / m.sum()), size=a.n_boot).astype(np.float32)
        out[h] = []
        print(f"\n{h} (n = {int(m.sum())})")
        print(f"  {'lambda':>9s}{'cost $':>8s}{'chooser':>9s}{'edge $':>8s}{'edge':>8s}{'diff':>8s}{'95% CI':>20s}{'P(<=0)':>8s}  edge rule")
        for name, pt in pts:
            c = pt[h]["cost"]
            cand = [e for e in PR[f"frontier_{h}_new"] if e["cost"] <= c + 1e-9]
            if not cand:
                continue
            e = max(cand, key=lambda x: x["auroc"])
            pc = cp[name][pos[rows], i].astype(np.float32)[m]
            pe = edge_probs(e)[m, i]
            d = boot_macro_auc(y, pc, wts) - boot_macro_auc(y, pe, wts)
            full = boot_macro_auc(y, pc, np.ones((1, len(y)))) - boot_macro_auc(y, pe, np.ones((1, len(y))))
            r = {"lambda": pt["lambda"], "cost": c, "chooser_auroc": pt[h]["auroc"], "edge_cost": e["cost"],
                 "edge_auroc": e["auroc"], "edge_rule": f"{e['timing']}:{'+'.join(e['actions']) or 'none'}",
                 "diff": float(full[0]), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                 "p_le0": float((d <= 0).mean())}
            out[h].append(r)
            print(f"  {pt['lambda']:9.2e}{c:8.1f}{pt[h]['auroc']:9.4f}{e['cost']:8.1f}{e['auroc']:8.4f}{r['diff']:+8.4f}"
                  f"   [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]{r['p_le0']:8.3f}  {r['edge_rule']}", flush=True)
    json.dump(out, open(os.path.join(a.run, f"bootstrap_{split}{tag}.json"), "w"), indent=2)


if __name__ == "__main__":
    main()

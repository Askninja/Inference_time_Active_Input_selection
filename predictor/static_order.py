import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

import chooser
from guesser import Guesser, load_predictor
from tokens import build
from train_phenotype import Stays, collate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--n_train", type=int, default=2000)
    ap.add_argument("--n_samples", type=int, default=16)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--max_seq", type=int, default=4096)
    ap.add_argument("--eval_test", action="store_true", help="read test policy results (final score only)")
    a = ap.parse_args()
    split = "test" if a.eval_test else "val"
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    task = json.load(open(os.path.join(a.run, "history.json")))["args"].get("task", "phenotypes")
    D = build(a.v3, W=6, task=task)
    model, args = load_predictor(a.run, D, device)
    acts = D["actions"]
    A = len(acts)
    g = Guesser(A, D["slots"], d=args["d"]).to(device)
    g.load_state_dict(torch.load(os.path.join(a.run, "guesser.pt"), map_location=device))
    g.eval()
    chooser.OPTS["eig"] = "bald"
    C = json.loads((Path(a.v3) / "config/costs.json").read_text())
    price = np.array([C["actions"][x]["total"] for x in acts])
    for a_, deps in [(acts.index(x), [acts.index(y) for y in v]) for x, v in C.get("bundles", {}).items()]:
        price[a_] += price[deps].sum()                  # stand-alone price (e.g. differential = CBC + differential)

    rows = np.random.default_rng(0).choice(np.where(D["split"] == "train")[0], a.n_train, replace=False)
    ds = Stays(D, rows)
    tot, cnt = np.zeros(A), 0
    with torch.no_grad():
        for s in range(0, len(rows), a.batch_size):
            b = {k: v.to(device) for k, v in collate([ds[i] for i in range(s, min(len(rows), s + a.batch_size))]).items()}
            real = b["tok_action"] >= 0
            freem = real & (b["tok_free"] == 1)
            fx = model.embed_fixed(b)
            for k in range(b["t_end"].shape[1]):
                ia = b["valid"][:, k].nonzero()[:, 0]
                if not len(ia):
                    continue
                te = b["t_end"][:, k:k + 1]
                x0 = torch.cat([fx[:, k], model.embed_tokens(b["tok_feats"], b["tok_action"], b["tok_free"],
                                                             b["tok_hour"], te)[:, 0]], 1)[ia]
                pad = torch.cat([torch.zeros(len(ia), 4, dtype=torch.bool, device=device),
                                 ~(freem & (b["tok_hour"] < te))[ia]], 1)
                h = model.encode(x0, pad)
                p = torch.sigmoid(model.head_out(h).float())
                eig = chooser.eig_matrix(model, g, h, pad, x0, te[ia], p, torch.ones(len(ia), A, dtype=torch.bool,
                                                                                     device=device),
                                         a.n_samples, a.max_seq)
                tot += eig.sum(0).cpu().numpy()
                cnt += len(ia)
    mean_eig = tot / cnt
    per_dollar = mean_eig / price
    order = [acts[j] for j in np.argsort(-per_dollar)]

    PR = json.load(open(os.path.join(a.run, f"policy_{split}.json")))
    every = {frozenset(f["actions"]): f for f in PR["fixed"] if f["timing"] == "every"}
    pts = []
    for m in range(A + 1):
        f = every[frozenset(order[:m])]
        pts.append({"m": m, "actions": order[:m], **{h: f[h] for h in ["24h", "48h"]}})
    R = {"split": split, "n_train_stays": int(a.n_train), "n_train_stay_windows": int(cnt),
         "mean_bald_eig": dict(zip(acts, mean_eig.tolist())), "eig_per_dollar": dict(zip(acts, per_dollar.tolist())),
         "order": order, "points": pts}
    json.dump(R, open(os.path.join(a.run, f"static_order_{split}.json"), "w"), indent=2)
    print(f"STATIC ORDERING (ranked on {a.n_train} train stays, {cnt} stay-windows; floor-state BALD EIG / price)")
    print(f"  {'action':14s}{'mean EIG':>10s}{'price $':>9s}{'EIG per $':>11s}")
    for x in order:
        j = acts.index(x)
        print(f"  {x:14s}{mean_eig[j]:10.4f}{price[j]:9.2f}{per_dollar[j]:11.5f}")
    print(f"\n[{split}] request the first m actions in every window")
    print(f"  {'m':>3s}{'24h cost':>10s}{'AUROC':>8s}{'48h cost':>10s}{'AUROC':>8s}  actions")
    for q in pts:
        print(f"  {q['m']:3d}{q['24h']['cost']:10.2f}{q['24h']['auroc']:8.4f}{q['48h']['cost']:10.2f}{q['48h']['auroc']:8.4f}"
              f"  {'+'.join(q['actions']) or '(floor)'}")


if __name__ == "__main__":
    main()

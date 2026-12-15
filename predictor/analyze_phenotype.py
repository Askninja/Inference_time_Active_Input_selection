import argparse
import json
import os

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from model import Predictor
from tokens import build
from train_phenotype import Stays, collate, macro, visibility

ED_COLS = slice(2, 19)  # static: [age, sex, ed_linked, triage x8 (normalised), triage observed x8]


def vis_fn(kind, a=None):
    def f(b):
        ceil = visibility(b, "ceiling", 6)
        ordered = (b["tok_free"] == 0)[:, None, :]
        if kind == "ceiling":
            return ceil
        if kind == "floor":
            return ceil & ~ordered
        this = ordered & torch.isin(b["tok_action"], torch.as_tensor(a, device=b["tok_action"].device))[:, None, :]
        return ceil & ~this if kind == "minus" else ceil & (~ordered | this)
    return f


@torch.no_grad()
def predict(model, loader, device, ks, vis, no_ed=False):
    model.eval()
    P = []
    for b in loader:
        b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
        b["t_end"], b["valid"] = b["t_end"][:, ks], b["valid"][:, ks]   # only the windows scored
        if no_ed:
            b["static"] = b["static"].clone()
            b["static"][:, ED_COLS] = 0
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            P.append(torch.sigmoid(model(b, vis(b)).float()).cpu().numpy())
    return np.concatenate(P)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--eval_test", action="store_true", help="run on test instead of val (final score only)")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="debug: first n stays")
    a = ap.parse_args()
    args = json.load(open(os.path.join(a.run, "history.json")))["args"]
    W = args["W"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    D = build(a.v3, W=W, task=args.get("task", "phenotypes"))
    a.split = "test" if a.eval_test else "val"
    rows = np.where(D["split"] == a.split)[0]
    if a.limit:
        rows = rows[:a.limit]
    loader = DataLoader(Stays(D, rows), batch_size=a.batch_size, shuffle=False, collate_fn=collate,
                        num_workers=a.num_workers, pin_memory=True)
    model = Predictor(len(D["actions"]), D["slots"], D["vitals"].shape[2] // 2, D["static"].shape[1],
                      D["labels"].shape[1], d=args["d"], layers=args["layers"]).to(device)
    model.load_state_dict(torch.load(os.path.join(a.run, "best_model.pt"), map_location=device))

    hs = ["24h", "48h"]
    ks = [24 // W - 1, 48 // W - 1]
    Y, V = D["labels"][rows], D["valid"][rows][:, ks]
    ed = D["static"][rows, 2] > 0
    names, acts = D["label_names"], D["actions"]
    from pathlib import Path
    from policy_eval import bundles
    BUN = bundles(json.loads((Path(a.v3) / "config/costs.json").read_text()), acts)

    def auc(P, extra=None):
        out = {}
        for i, h in enumerate(hs):
            m = V[:, i] if extra is None else V[:, i] & extra
            out[h] = macro(Y[m], P[m, i])[0]
        return out

    preds = {"floor": predict(model, loader, device, ks, vis_fn("floor")),
             "ceiling": predict(model, loader, device, ks, vis_fn("ceiling")),
             "floor_no_ed": predict(model, loader, device, ks, vis_fn("floor"), no_ed=True)}
    R = {"floor": auc(preds["floor"]), "ceiling": auc(preds["ceiling"])}
    print(f"[{a.split}] floor {R['floor']}  ceiling {R['ceiling']}")

    # 1-2. ED
    R["ed"] = {"floor_ed_linked": auc(preds["floor"], ed), "floor_not_linked": auc(preds["floor"], ~ed),
               "ceiling_ed_linked": auc(preds["ceiling"], ed), "ceiling_not_linked": auc(preds["ceiling"], ~ed),
               "floor_no_ed_all": auc(preds["floor_no_ed"]), "floor_no_ed_ed_linked": auc(preds["floor_no_ed"], ed),
               "n_ed_linked": {h: int((V[:, i] & ed).sum()) for i, h in enumerate(hs)},
               "n_not_linked": {h: int((V[:, i] & ~ed).sum()) for i, h in enumerate(hs)}}
    print("\n1-2. ED link (floor macro AUROC)")
    print(f"  {'':34s}" + "".join(f"{h:>9s}" for h in hs))
    for k_, lab in [("floor_ed_linked", "floor, ED-linked stays"), ("floor_not_linked", "floor, not linked"),
                    ("ceiling_ed_linked", "ceiling, ED-linked stays"), ("ceiling_not_linked", "ceiling, not linked")]:
        print(f"  {lab:34s}" + "".join(f"{R['ed'][k_][h]:9.4f}" for h in hs))
    print(f"  {'n ED-linked / not linked':34s}" + "".join(f"{R['ed']['n_ed_linked'][h]:>5d}/{R['ed']['n_not_linked'][h]:<5d}" for h in hs))
    print(f"  {'floor, ED inputs removed (all)':34s}" + "".join(f"{R['ed']['floor_no_ed_all'][h]:9.4f}" for h in hs))
    print(f"  {'  drop vs floor (all)':34s}" + "".join(f"{R['ed']['floor_no_ed_all'][h] - R['floor'][h]:+9.4f}" for h in hs))
    print(f"  {'  drop vs floor (ED-linked)':34s}" + "".join(f"{R['ed']['floor_no_ed_ed_linked'][h] - R['ed']['floor_ed_linked'][h]:+9.4f}" for h in hs))

    # 3. per phenotype
    per = []
    for j, n in enumerate(names):
        r = {"phenotype": n}
        for i, h in enumerate(hs):
            m = V[:, i]
            y = Y[m, j]
            r[f"prev_{h}"] = float(y.mean())
            r[f"floor_{h}"] = roc_auc_score(y, preds["floor"][m, i, j])
            r[f"ceiling_{h}"] = roc_auc_score(y, preds["ceiling"][m, i, j])
            r[f"gap_{h}"] = r[f"ceiling_{h}"] - r[f"floor_{h}"]
        per.append(r)
    per.sort(key=lambda r: -r["gap_24h"])
    R["per_phenotype"] = per
    print("\n3. Per phenotype (sorted by 24h gap)")
    print(f"  {'phenotype':58s}{'prev24':>7s}{'floor24':>8s}{'ceil24':>8s}{'gap24':>8s}{'floor48':>9s}{'ceil48':>8s}{'gap48':>8s}")
    for r in per:
        print(f"  {r['phenotype'][:57]:58s}{100 * r['prev_24h']:6.1f}%{r['floor_24h']:8.3f}{r['ceiling_24h']:8.3f}"
              f"{r['gap_24h']:+8.3f}{r['floor_48h']:9.3f}{r['ceiling_48h']:8.3f}{r['gap_48h']:+8.3f}")

    # 4. value of each test
    R["tests"] = {}
    print("\n4. Value of each test (macro AUROC change)")
    print(f"  {'action':14s}{'ceiling-1 24h':>15s}{'48h':>9s}{'floor+1 24h':>14s}{'48h':>9s}")
    for ai, an in enumerate(acts):
        plus = [ai] + [d for x, deps in BUN if x == ai for d in deps]          # differential brings its CBC
        minus = [ai] + [x for x, deps in BUN if ai in deps]                    # no differential without its CBC
        mi = auc(predict(model, loader, device, ks, vis_fn("minus", minus)))
        pl = auc(predict(model, loader, device, ks, vis_fn("plus", plus)))
        R["tests"][an] = {"ceiling_minus": mi, "floor_plus": pl,
                          "drop": {h: R["ceiling"][h] - mi[h] for h in hs}, "gain": {h: pl[h] - R["floor"][h] for h in hs}}
        print(f"  {an:14s}{-R['tests'][an]['drop']['24h']:+15.4f}{-R['tests'][an]['drop']['48h']:+9.4f}"
              f"{R['tests'][an]['gain']['24h']:+14.4f}{R['tests'][an]['gain']['48h']:+9.4f}", flush=True)
    if D["task"] == "mortality":
        # 5. floor / ceiling AUROC for deaths within 24 h after the prediction time vs later (each vs all survivors)
        dh = D["death_h"][rows]
        R["death_timing"] = {}
        print("\n5. Deaths within 24 h of the prediction time vs later (AUROC against all survivors)")
        print(f"  {'':10s}{'n early':>9s}{'n late':>8s}{'n surv':>8s}{'floor early':>13s}{'floor late':>12s}"
              f"{'ceil early':>12s}{'ceil late':>11s}")
        for i, (h, k) in enumerate(zip(hs, ks)):
            m = V[:, i]
            y = Y[:, 0] > 0
            dt = dh - D["t_end"][rows, k]
            early, late, neg = m & y & (dt <= 24), m & y & (dt > 24), m & ~y
            r = {"n_early": int(early.sum()), "n_late": int(late.sum()), "n_survivors": int(neg.sum())}
            for mode in ["floor", "ceiling"]:
                for nm, pos in [("early", early), ("late", late)]:
                    sel = pos | neg
                    r[f"{mode}_{nm}"] = float(roc_auc_score(pos[sel], preds[mode][sel, i, 0])) if pos.any() else float("nan")
            R["death_timing"][h] = r
            print(f"  {h:10s}{r['n_early']:9d}{r['n_late']:8d}{r['n_survivors']:8d}{r['floor_early']:13.4f}"
                  f"{r['floor_late']:12.4f}{r['ceiling_early']:12.4f}{r['ceiling_late']:11.4f}")
    json.dump(R, open(os.path.join(a.run, f"analysis_{a.split}.json"), "w"), indent=2)


if __name__ == "__main__":
    main()

import argparse
import itertools
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from analyze_phenotype import predict
from model import Predictor
from tokens import build
from train_phenotype import Stays, collate, macro, visibility

BLUE, ORANGE, AQUA, GREY, LIGHT, DARK, INK = "#257de0", "#f47230", "#00b894", "#b3b3b3", "#dcdcdc", "#666666", "#191919"
TIMINGS = {"every": None, "first": [0], "every12h": [0, 2, 4, 6], "every24h": [0, 4]}  # window indices for W = 6


def bundles(C, acts):
    """[(action index, [indices it also requests])] from costs.json 'bundles' (e.g. differential -> cbc)."""
    return [(acts.index(a), [acts.index(x) for x in deps]) for a, deps in C.get("bundles", {}).items()]


def apply_bundles(req, B):
    """req bool [..., A] (numpy or torch): a requested action also requests its bundled actions (same window)."""
    for a, deps in B:
        for d in deps:
            req[..., d] |= req[..., a]
    return req


def vis_requested(req_all):
    """req_all: torch bool [N_all, K, A] requests per stay (global row), window and action -> visibility function."""
    def f(b):
        ceil = visibility(b, "ceiling", 6)
        ordered = b["tok_free"] == 0
        W = 48 // req_all.shape[1]
        w = (b["tok_hour"].clamp(0, 47) // W).long()
        req = req_all[b["row"]]                                                       # [B, K, A]
        got = req[torch.arange(len(w), device=w.device)[:, None], w, b["tok_action"].clamp(min=0)]
        return ceil & (~ordered | got)[:, None, :]
    return f


def cost(req, ar, n_win, price, pen, draw):
    """req, ar: bool [n, K, A] -> cost per stay over windows < n_win."""
    req, ar = req[:, :n_win], ar[:, :n_win]
    got = req & ar
    return (got * price).sum((1, 2)) + (req & ~ar).sum((1, 2)) * pen + got.any(2).sum(1) * draw


def frontier(c, y):
    """Upper-left edge: indices sorted by cost whose AUROC beats every cheaper point."""
    best, out = -1.0, []
    for i in sorted(range(len(c)), key=lambda i: (c[i], -y[i])):
        if y[i] > best:
            best = y[i]
            out.append(i)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--eval_test", action="store_true", help="score test instead of val (final score only)")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="debug: first n stays")
    ap.add_argument("--replot", action="store_true", help="only redraw the plot from the saved policy_<split>.json")
    a = ap.parse_args()
    split = "test" if a.eval_test else "val"
    if a.replot:
        R = json.load(open(os.path.join(a.run, f"policy_{split}.json")))
        return plot_all(R, ["24h", "48h"], a.run, split)
    args = json.load(open(os.path.join(a.run, "history.json")))["args"]
    W = args["W"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    D = build(a.v3, W=W, task=args.get("task", "phenotypes"))
    acts = D["actions"]
    A = len(acts)
    C = json.loads((Path(a.v3) / "config/costs.json").read_text())
    price = np.array([C["actions"][x]["total"] for x in acts])
    pen, draw = C["failed_request_penalty"]["cost"], C["blood_draw"]["cost"]
    BUN = bundles(C, acts)

    rows = np.where(D["split"] == split)[0]
    if a.limit:
        rows = rows[:a.limit]
    loader = DataLoader(Stays(D, rows), batch_size=a.batch_size, shuffle=False, collate_fn=collate,
                        num_workers=a.num_workers, pin_memory=True)
    model = Predictor(A, D["slots"], D["vitals"].shape[2] // 2, D["static"].shape[1], D["labels"].shape[1],
                      d=args["d"], layers=args["layers"]).to(device)
    model.load_state_dict(torch.load(os.path.join(a.run, "best_model.pt"), map_location=device))

    hs = ["24h", "48h"]
    ks = [24 // W - 1, 48 // W - 1]
    nw = {h: k + 1 for h, k in zip(hs, ks)}
    Y, V = D["labels"][rows], D["valid"][rows][:, ks]
    N, K = D["arrived"].shape[:2]
    AR = D["arrived"][rows].astype(bool)

    def run(req_rows):
        """req_rows: bool [len(rows), K, A] -> {h: {cost, auroc, auprc}}."""
        req_rows = apply_bundles(req_rows.copy(), BUN)
        req_all = torch.zeros((N, K, A), dtype=torch.bool)
        req_all[torch.from_numpy(rows)] = torch.from_numpy(req_rows)
        P = predict(model, loader, device, ks, vis_requested(req_all.to(device)))
        out = {}
        for i, h in enumerate(hs):
            m = V[:, i]
            auroc, auprc, _ = macro(Y[m], P[m, i])
            out[h] = {"cost": float(cost(req_rows[m], AR[m], nw[h], price, pen, draw).mean()),
                      "auroc": auroc, "auprc": auprc, "n_stays": int(m.sum())}
        return out

    R = {"split": split, "task": D["task"], "prices": dict(zip(acts, price.tolist())), "penalty": pen, "blood_draw": draw}
    assert W == 6, "timing rules are defined for W = 6"
    R["fixed"] = []
    for tname, wins in TIMINGS.items():
        wmask = np.zeros(K, bool)
        wmask[wins if wins is not None else slice(None)] = True
        for bits in itertools.product([0, 1], repeat=A):
            S = [acts[j] for j in range(A) if bits[j]]
            if not S and R["fixed"]:          # the empty set is the same policy under every timing
                R["fixed"].append({**R["fixed"][0], "timing": tname})
                continue
            req = np.broadcast_to(wmask[:, None] & np.array(bits, bool)[None, :], (len(rows), K, A)).copy()
            R["fixed"].append({"actions": S, "timing": tname, **run(req)})
            print(f"  fixed {len(R['fixed']):3d}/{128 * len(TIMINGS)} {tname} {'+'.join(S) or '(none)'}", flush=True)
    R["doctor"] = run(AR.copy())
    R["random"] = []
    for p in np.round(np.arange(0.1, 1.0, 0.1), 1):
        per = []
        for seed in range(a.seeds):
            rng = np.random.default_rng(seed)
            per.append(run(rng.random((len(rows), K, A)) < p))
        R["random"].append({"p": float(p), "seeds": per,
                            **{h: {m: float(np.mean([x[h][m] for x in per])) for m in ["cost", "auroc", "auprc"]} |
                               {f"{m}_sd": float(np.std([x[h][m] for x in per])) for m in ["auroc", "auprc"]} for h in hs}})
        print(f"  random p={p}", flush=True)

    print(f"\n[{split}] {len(rows)} stays; prices {R['prices']}, failed {pen}, blood draw {draw} per window")
    for h in hs:
        for name, F in [("every window (old edge)", [f for f in R["fixed"] if f["timing"] == "every"]),
                        ("all 4 timing rules (new edge)", R["fixed"])]:
            c, y = [f[h]["cost"] for f in F], [f[h]["auroc"] for f in F]
            edge = frontier(c, y)
            R[f"frontier_{h}_{'old' if 'old' in name else 'new'}"] = [{"actions": F[i]["actions"], "timing": F[i]["timing"],
                                                                         **F[i][h]} for i in edge]
            print(f"\n{h} (n = {F[0][h]['n_stays']}): cost-AUROC edge, {name}")
            print(f"  {'cost $':>8s} {'AUROC':>7s} {'AUPRC':>7s}  {'timing':9s} actions")
            for i in edge:
                print(f"  {c[i]:8.2f} {y[i]:7.4f} {F[i][h]['auprc']:7.4f}  {F[i]['timing']:9s} "
                      f"{'+'.join(F[i]['actions']) or '(none: floor)'}")
        d = R["doctor"][h]
        print(f"  copy-the-doctor: cost {d['cost']:.2f}, AUROC {d['auroc']:.4f}, AUPRC {d['auprc']:.4f}")
        print("  random: " + "; ".join(f"p={r['p']}: ${r[h]['cost']:.0f} AUROC {r[h]['auroc']:.4f}" for r in R["random"]))
    json.dump(R, open(os.path.join(a.run, f"policy_{split}.json"), "w"), indent=2)
    plot_all(R, hs, a.run, split)


TIMING_STYLE = {"every": ("every window", BLUE), "first": ("first window only", ORANGE),
                "every12h": ("every 12 h", AQUA), "every24h": ("every 24 h", "#f2a600")}


def chooser(run, split):
    """All chooser results in the run dir: {file tag: results}."""
    import glob
    out = {}
    for p in sorted(glob.glob(os.path.join(run, f"chooser_{split}*.json"))):
        t = os.path.basename(p)[len(f"chooser_{split}"):-5].lstrip("_")
        out[t or "v1"] = json.load(open(p))
    return out or None


def plot_all(R, hs, run, split):
    CH = chooser(run, split) or {}
    main_ch = {t: c for t, c in CH.items() if not t.startswith("oneshot")}
    plot_simple(R, hs, os.path.join(run, f"policy_{split}_simple.png"), CH)
    plot(R, hs, os.path.join(run, f"policy_{split}_timing.png"), main_ch or None)
    so = os.path.join(run, f"static_order_{split}.json")
    if "bald" in CH and (os.path.exists(so) or any(t.startswith("oneshot") for t in CH)):
        plot_baselines(R, hs, os.path.join(run, f"policy_{split}_baselines.png"), CH,
                       json.load(open(so)) if os.path.exists(so) else None)


def plot_baselines(R, hs, path, CH, SO=None):
    """Our method vs the cheap baselines; AUROC in %."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig, axes = plt.subplots(1, len(hs), figsize=(13, 5.4), constrained_layout=True)
    one = [("oneshot6_keep", "EIG-Cost one-shot at 6 h, set kept", "#008a17", "-"),
           ("oneshot6_once", "EIG-Cost one-shot at 6 h, once", "#008a17", ":"),
           ("oneshot12_keep", "EIG-Cost one-shot at 12 h, set kept", "#f47230", "-"),
           ("oneshot12_once", "EIG-Cost one-shot at 12 h, once", "#f47230", ":")]
    for ax, h in zip(axes, hs):
        fl, d = R["fixed"][0][h], R["doctor"][h]
        line = lambda xs, ys, **kw: ax.plot(xs, 100 * np.asarray(ys), **kw)
        rc = [fl["cost"]] + [r[h]["cost"] for r in R["random"]]
        line(rc, [fl["auroc"]] + [r[h]["auroc"] for r in R["random"]], color="#6a4ce2", lw=1.8, marker="o", ms=3,
             label="random (p = 0 .. 0.9)")
        F = [f for f in R["fixed"] if f["timing"] == "every"]
        c, y = np.array([f[h]["cost"] for f in F]), np.array([f[h]["auroc"] for f in F])
        e = frontier(c, y)
        line(c[e], y[e], color="#666666", lw=1.8, ls="--", label="static subset: best fixed set every window (128)")
        ca, ya = np.array([f[h]["cost"] for f in R["fixed"]]), np.array([f[h]["auroc"] for f in R["fixed"]])
        e = frontier(ca, ya)
        line(ca[e], ya[e], color=INK, lw=1.8, label="best fixed rule: set x timing (512)")
        if SO is not None:
            line([q[h]["cost"] for q in SO["points"]], [q[h]["auroc"] for q in SO["points"]], color="#257de0", lw=1.8,
                 marker="s", ms=4, label="static ordering (global order by EIG/$)")
        for t, lab, col, ls in one:
            if t in CH:
                pts = sorted([CH[t]["lambda0"]] + CH[t]["sweep"], key=lambda x: x[h]["cost"])
                line([x[h]["cost"] for x in pts], [x[h]["auroc"] for x in pts], color=col, lw=1.8, ls=ls, marker="^",
                     ms=3.5, label=lab)
        pts = sorted([CH["bald"]["lambda0"]] + CH["bald"]["sweep"], key=lambda x: x[h]["cost"])
        line([x[h]["cost"] for x in pts], [x[h]["auroc"] for x in pts], color="#e24d8b", lw=2.6, marker="D", ms=5,
             zorder=6, label="our method (greedy BALD every window)")
        ax.scatter([0], [100 * fl["auroc"]], s=60, color="#666666", zorder=7, label="floor")
        ax.scatter([d["cost"]], [100 * d["auroc"]], marker="*", s=280, color=INK, edgecolor="white", zorder=7,
                   label="copy the doctor")
        ax.yaxis.set_major_formatter(PercentFormatter(decimals=1))
        ax.set_title(f"Prediction at {h} ({R['split']}, n = {fl['n_stays']})", color=INK, fontsize=11, loc="left")
        ax.set_xlabel("mean cost per stay up to prediction time (USD)", color=INK)
        ax.set_ylabel("AUROC, in-hospital mortality" if R.get("task") == "mortality" else "macro AUROC, 25 phenotypes",
                      color=INK)
        ax.grid(color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for s_ in ["top", "right"]:
            ax.spines[s_].set_visible(False)
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(path, dpi=160)
    print(f"plot: {path}")


def plot_simple(R, hs, path, CH=None, method="bald"):
    """Floor, copy-the-doctor, random and the frozen method (chooser tag `method`); AUROC in %."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    ch = (CH or {}).get(method)
    fig, axes = plt.subplots(1, len(hs), figsize=(12, 4.8), constrained_layout=True)
    for ax, h in zip(axes, hs):
        fl = R["fixed"][0][h]                                  # empty set = floor
        d = R["doctor"][h]
        rc = [fl["cost"]] + [r[h]["cost"] for r in R["random"]]
        ry = 100 * np.array([fl["auroc"]] + [r[h]["auroc"] for r in R["random"]])
        rs = 100 * np.array([0.0] + [r[h]["auroc_sd"] for r in R["random"]])
        ax.plot(rc, ry, color="#6a4ce2", lw=2, marker="o", ms=4, zorder=2, label="random (p = 0 .. 0.9, mean of 3 seeds)")
        ax.fill_between(rc, ry - rs, ry + rs, color="#6a4ce2", alpha=0.2, lw=0, zorder=2)
        if ch is not None:
            pts = sorted([ch["lambda0"]] + ch["sweep"], key=lambda x: x[h]["cost"])
            ax.plot([x[h]["cost"] for x in pts], [100 * x[h]["auroc"] for x in pts], color="#e24d8b", lw=2.4, marker="D",
                    ms=5, zorder=4, label="our method (greedy BALD, λ sweep)")
        ax.scatter([0], [100 * fl["auroc"]], marker="o", s=70, color="#666666", edgecolor="white", linewidth=1.5, zorder=5,
                   label="floor (free inputs only)")
        ax.scatter([d["cost"]], [100 * d["auroc"]], marker="*", s=300, color=INK, edgecolor="white", linewidth=1.5,
                   zorder=5, label="copy the doctor")
        ax.annotate("floor", (0, 100 * fl["auroc"]), xytext=(8, -12), textcoords="offset points", color=INK, fontsize=9)
        ax.annotate("doctor", (d["cost"], 100 * d["auroc"]), xytext=(-14, -16), textcoords="offset points", color=INK,
                    fontsize=9)
        ax.yaxis.set_major_formatter(PercentFormatter(decimals=1))
        ax.set_title(f"Prediction at {h} ({R['split']}, n = {fl['n_stays']})", color=INK, fontsize=11, loc="left")
        ax.set_xlabel("mean cost per stay up to prediction time (USD)", color=INK)
        ax.set_ylabel("AUROC, in-hospital mortality" if R.get("task") == "mortality" else "macro AUROC, 25 phenotypes",
                      color=INK)
        ax.grid(color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for s_ in ["top", "right"]:
            ax.spines[s_].set_visible(False)
    axes[1].legend(frameon=False, fontsize=9, loc="lower right")
    fig.savefig(path, dpi=160)
    print(f"plot: {path}")


def plot(R, hs, path, CH=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(hs), figsize=(13, 5.2), constrained_layout=True)
    for ax, h in zip(axes, hs):
        A_ = R["fixed"]
        F = [f for f in A_ if f["timing"] == "every"]
        c, y = np.array([f[h]["cost"] for f in F]), np.array([f[h]["auroc"] for f in F])
        ca, ya = np.array([f[h]["cost"] for f in A_]), np.array([f[h]["auroc"] for f in A_])
        edge, edge_all = frontier(c, y), frontier(ca, ya)
        for t, (lab, col) in TIMING_STYLE.items():
            T = [f for f in A_ if f["timing"] == t and f["actions"]]
            ax.scatter([f[h]["cost"] for f in T], [f[h]["auroc"] for f in T], s=14, color=col, alpha=0.45, lw=0,
                       zorder=1, label=f"fixed set, {lab} ({len(T)})")
        ax.plot(c[edge], y[edge], color="#666666", lw=2, ls="--", zorder=3, label="old edge: every window only")
        ax.plot(ca[edge_all], ya[edge_all], color=INK, lw=2.2, marker="o", ms=3.5, zorder=4,
                label="new edge: all 4 timings (512 rules)")
        # p = 0 (request nothing) is the floor: start the random curve there
        rc = [c[0]] + [r[h]["cost"] for r in R["random"]]
        ry = np.array([y[0]] + [r[h]["auroc"] for r in R["random"]])
        rs = np.array([0.0] + [r[h]["auroc_sd"] for r in R["random"]])
        ax.plot(rc, ry, color="#6a4ce2", lw=2, marker="o", ms=4, zorder=2, label="random p = 0 .. 0.9 (mean of seeds)")
        ax.fill_between(rc, ry - rs, ry + rs, color="#6a4ce2", alpha=0.2, lw=0, zorder=2)
        for ci, (t, ch) in enumerate((CH or {}).items()):
            pts = sorted([ch["lambda0"]] + ch["sweep"], key=lambda x: x[h]["cost"])
            lab = f"chooser {t}: EIG {ch.get('eig', 'plain')}, weight {ch.get('weight', 'none')}"
            ax.plot([x[h]["cost"] for x in pts], [x[h]["auroc"] for x in pts], color=["#e24d8b", "#d28e05", "#008a17"][ci % 3],
                    lw=2.2, marker="D", ms=4, zorder=6, label=lab)
        d = R["doctor"][h]
        ax.scatter([d["cost"]], [d["auroc"]], marker="*", s=300, color=INK, edgecolor="white", linewidth=1.5,
                   zorder=5, label="copy the doctor")
        ax.annotate("doctor", (d["cost"], d["auroc"]), xytext=(-14, -16), textcoords="offset points", color=INK, fontsize=9)
        ax.annotate("floor", (c[0], y[0]), xytext=(6, -12), textcoords="offset points", color=INK, fontsize=9)
        ax.set_title(f"Prediction at {h} ({R['split']}, n = {F[0][h]['n_stays']})", color=INK, fontsize=11, loc="left")
        ax.set_xlabel("mean cost per stay up to prediction time (USD)", color=INK)
        ax.set_ylabel("AUROC, in-hospital mortality" if R.get("task") == "mortality" else "macro AUROC, 25 phenotypes",
                      color=INK)
        ax.grid(color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for s_ in ["top", "right"]:
            ax.spines[s_].set_visible(False)
    axes[1].legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.savefig(path, dpi=160)
    print(f"\nplot: {path}")


if __name__ == "__main__":
    main()

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from model import Predictor
from tokens import build


class Stays(Dataset):
    def __init__(self, D, rows):
        self.D, self.rows = D, rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r, D = self.rows[i], self.D
        s, e = D["ptr"][r], D["ptr"][r + 1]
        return {"row": r, "tok_hour": D["tok_hour"][s:e], "tok_action": D["tok_action"][s:e],
                "tok_free": D["tok_free"][s:e], "tok_feats": D["tok_feats"][s:e], "vitals": D["vitals"][r],
                "static": D["static"][r], "labels": D["labels"][r], "valid": D["valid"][r], "t_end": D["t_end"][r]}


def collate(items):
    T = max(1, max(len(x["tok_hour"]) for x in items))
    B = len(items)
    F = items[0]["tok_feats"].shape[1]  # slices keep the feature dimension even when empty
    out = {"tok_hour": np.full((B, T), 1e4, np.float32), "tok_action": np.full((B, T), -1, np.int64),
           "tok_free": np.full((B, T), -1, np.int64), "tok_feats": np.zeros((B, T, F), np.float32)}
    for i, x in enumerate(items):
        n = len(x["tok_hour"])
        out["tok_hour"][i, :n], out["tok_action"][i, :n] = x["tok_hour"], x["tok_action"]
        out["tok_free"][i, :n], out["tok_feats"][i, :n] = x["tok_free"], x["tok_feats"]
    for k in ["vitals", "static", "labels", "valid", "t_end"]:
        out[k] = np.stack([x[k] for x in items])
    out["row"] = np.array([x["row"] for x in items])
    return {k: torch.from_numpy(v) for k, v in out.items()}


N_SCHEMES = 6


def hide_mixed(b, W, scheme=None):
    """[B, T] bool: ordered result tokens hidden under a per-stay random scheme (see module docstring)."""
    real, ordered = b["tok_action"] >= 0, b["tok_free"] == 0
    B, T = real.shape
    dev = real.device
    n_act, n_win = int(b["tok_action"].max().clamp(min=0)) + 1, int(48 // W) + 1
    if scheme is None:
        scheme = torch.randint(0, N_SCHEMES, (B,), device=dev)
    a = b["tok_action"].clamp(min=0)
    w = (b["tok_hour"].clamp(0, 47) // W).long()
    ar = torch.arange(B, device=dev)[:, None]
    per_tok = torch.rand(B, T, device=dev) < 0.5
    per_act = (torch.rand(B, n_act, device=dev) < 0.5)[ar, a]
    per_win = (torch.rand(B, n_win, device=dev) < 0.5)[ar, w]
    after_first = b["tok_hour"] >= W
    s = scheme[:, None]
    hid = torch.where(s == 0, per_tok, torch.where(s == 1, per_act, torch.where(s == 2, per_win, torch.where(
        s == 3, after_first, s == 5))))
    return ordered & real & hid


def visibility(b, mode, W, p_hide=0.5, p_hide_all=0.2, hiding="block"):
    """[B, K, T] bool: result token present at each prediction time under the given mode."""
    real = b["tok_action"] >= 0
    avail = real[:, None, :] & (b["tok_hour"][:, None, :] < b["t_end"][:, :, None])
    ordered = b["tok_free"] == 0
    if mode == "ceiling":
        return avail
    if mode == "floor":
        return avail & ~ordered[:, None, :]
    if hiding == "mixed":
        return avail & ~hide_mixed(b, W)[:, None, :]
    B, T = real.shape
    n_act, n_win = int(b["tok_action"].max().clamp(min=0)) + 1, int(48 // W) + 1
    hide = torch.rand(B, n_act, n_win, device=real.device) < p_hide
    hide |= (torch.rand(B, 1, 1, device=real.device) < p_hide_all)
    w = (b["tok_hour"].clamp(0, 47) // W).long()
    tok_hidden = ordered & hide[torch.arange(B, device=real.device)[:, None], b["tok_action"].clamp(min=0), w]
    return avail & ~tok_hidden[:, None, :]


def macro(y, p):
    ok = [j for j in range(y.shape[1]) if 0 < y[:, j].sum() < len(y)]
    return (float(np.mean([roc_auc_score(y[:, j], p[:, j]) for j in ok])),
            float(np.mean([average_precision_score(y[:, j], p[:, j]) for j in ok])), len(ok))


@torch.no_grad()
def predict(model, loader, device, mode, W):
    model.eval()
    P, Y, V = [], [], []
    for b in loader:
        b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logit = model(b, visibility(b, mode, W))
        P.append(torch.sigmoid(logit.float()).cpu().numpy())
        Y.append(b["labels"].cpu().numpy())
        V.append(b["valid"].cpu().numpy())
    return np.concatenate(P), np.concatenate(Y), np.concatenate(V)


def score(P, Y, V, W):
    res = {}
    for hrs in (24, 48):
        k = hrs // W - 1
        m = V[:, k]
        auroc, auprc, nl = macro(Y[m], P[m, k])
        res[f"{hrs}h"] = {"macro_auroc": auroc, "macro_auprc": auprc, "n_stays": int(m.sum()), "n_labels": nl}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", choices=["phenotypes", "mortality"], default="phenotypes")
    ap.add_argument("--W", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--hiding", choices=["mixed", "block"], default="mixed")
    ap.add_argument("--p_hide", type=float, default=0.5)
    ap.add_argument("--p_hide_all", type=float, default=0.2)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="debug: stays per split")
    ap.add_argument("--eval_test", action="store_true", help="also score test at the end (final score only)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.time()
    D = build(a.v3, W=a.W, task=a.task)
    print(f"device {device}; inputs built in {time.time() - t0:.0f}s; {len(D['tok_hour'])} result tokens", flush=True)
    rows = {s: np.where(D["split"] == s)[0] for s in ["train", "val", "test"]}
    if a.limit:
        rows = {s: r[:a.limit] for s, r in rows.items()}
    mk = lambda s, sh: DataLoader(Stays(D, rows[s]), batch_size=a.batch_size, shuffle=sh, collate_fn=collate,
                                  num_workers=a.num_workers, pin_memory=True, persistent_workers=a.num_workers > 0)
    loaders = {"train": mk("train", True), "val": mk("val", False), "test": mk("test", False)}

    model = Predictor(len(D["actions"]), D["slots"], D["vitals"].shape[2] // 2, D["static"].shape[1],
                      D["labels"].shape[1], d=a.d, layers=a.layers).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_par / 1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(loaders["train"]),
                                                pct_start=0.05)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    best, bad, hist = -1.0, 0, []
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, tot, cnt = time.time(), 0.0, 0.0
        for b in loaders["train"]:
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            vis = visibility(b, "train", a.W, a.p_hide, a.p_hide_all, a.hiding)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logit = model(b, vis)
            m = b["valid"].float()[..., None]
            loss = (bce(logit.float(), b["labels"][:, None].expand_as(logit)) * m).sum() / (m.sum() * logit.shape[2]).clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * m.sum().item()
            cnt += m.sum().item()
        val = {mode: score(*predict(model, loaders["val"], device, mode, a.W), a.W) for mode in ["floor", "ceiling"]}
        sel = float(np.mean([val[m_][h]["macro_auroc"] for m_ in val for h in val[m_]]))
        hist.append({"epoch": ep, "train_loss": tot / max(cnt, 1), "val": val, "select": sel, "sec": time.time() - t0})
        print(f"epoch {ep} loss {tot / max(cnt, 1):.4f} | val AUROC floor 24h {val['floor']['24h']['macro_auroc']:.4f} "
              f"48h {val['floor']['48h']['macro_auroc']:.4f} | ceiling 24h {val['ceiling']['24h']['macro_auroc']:.4f} "
              f"48h {val['ceiling']['48h']['macro_auroc']:.4f} | {time.time() - t0:.0f}s", flush=True)
        json.dump({"args": vars(a), "history": hist}, open(os.path.join(a.out, "history.json"), "w"), indent=2)
        if sel > best:
            best, bad = sel, 0
            torch.save(model.state_dict(), os.path.join(a.out, "best_model.pt"))
        else:
            bad += 1
            if bad >= a.patience:
                print("early stopping", flush=True)
                break

    model.load_state_dict(torch.load(os.path.join(a.out, "best_model.pt"), map_location=device))
    res = {}
    splits = ["val", "test"] if a.eval_test else ["val"]
    for s in splits:
        res[s] = {}
        for mode in ["floor", "ceiling"]:
            P, Y, V = predict(model, loaders[s], device, mode, a.W)
            res[s][mode] = score(P, Y, V, a.W)
            np.savez_compressed(os.path.join(a.out, f"pred_{s}_{mode}.npz"), prob=P, valid=V, row=rows[s])
    for s in splits:
        res[f"gap_{s}"] = {h: res[s]["ceiling"][h]["macro_auroc"] - res[s]["floor"][h]["macro_auroc"] for h in ["24h", "48h"]}
    res["parameters"] = n_par
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=2)
    print(f"\nRESULTS ({a.task}; macro over {D['labels'].shape[1]} label(s))")
    for s in splits:
        for mode in ["floor", "ceiling"]:
            for h in ["24h", "48h"]:
                r = res[s][mode][h]
                print(f"  {s:4s} {mode:7s} {h}: AUROC {r['macro_auroc']:.4f}  AUPRC {r['macro_auprc']:.4f}  (n = {r['n_stays']})")
    for s in splits:
        print(f"  {s} gap (ceiling - floor) AUROC: 24h {res[f'gap_{s}']['24h']:+.4f}, 48h {res[f'gap_{s}']['48h']:+.4f}")


if __name__ == "__main__":
    main()

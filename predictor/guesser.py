import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from torch.utils.data import DataLoader

from model import Predictor
from tokens import build
from train_phenotype import Stays, collate, hide_mixed

Z90 = 1.6448536


class Guesser(nn.Module):
    def __init__(self, n_actions, slots, d=192, heads=4, hidden=256):
        super().__init__()
        self.A, self.S = n_actions, slots
        self.query = nn.Parameter(torch.randn(n_actions, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.norm_q, self.norm_kv = nn.LayerNorm(d), nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(2 * d, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.out_w = nn.Parameter(torch.randn(n_actions, hidden, slots * 6) / math.sqrt(hidden))
        self.out_b = nn.Parameter(torch.zeros(n_actions, slots * 6))

    def forward(self, h, pad):
        """h [N, L, d] encoder states (position 0 = CLS), pad [N, L] -> dict of [N, A, S] (censor: [N, A, S, 3])."""
        N = h.shape[0]
        kv = self.norm_kv(h)
        q = self.norm_q(self.query)[None].expand(N, -1, -1)
        z, _ = self.attn(q, kv, kv, key_padding_mask=pad, need_weights=False)               # [N, A, d]
        z = self.mlp(torch.cat([z, h[:, :1].expand(-1, self.A, -1)], dim=-1))
        o = (torch.einsum("nah,aho->nao", z, self.out_w) + self.out_b).reshape(N, self.A, self.S, 6)
        return {"present": o[..., 0], "mu": o[..., 1], "logvar": o[..., 2].clamp(-5, 5), "censor": o[..., 3:]}

    @torch.no_grad()
    def sample(self, out, n):
        """out: forward() output restricted to [P, S, ...] (one action per row) -> token feats [P, n, 4S]."""
        P, S = out["mu"].shape
        pres = torch.rand(P, n, S, device=out["mu"].device) < torch.sigmoid(out["present"])[:, None]
        z = out["mu"][:, None] + torch.randn(P, n, S, device=out["mu"].device) * torch.exp(0.5 * out["logvar"])[:, None]
        gumbel = -torch.log(-torch.log(torch.rand(P, n, S, 3, device=out["mu"].device).clamp(1e-9, 1 - 1e-9)))
        cen = (out["censor"][:, None] + gumbel).argmax(-1) - 1                                # categorical sample
        pf = pres.float()
        return torch.cat([z * pf, pf, pf * (cen == -1), pf * (cen == 1)], dim=-1)


def targets(b, W, K, A):
    """Last ordered token per (stay, window, action): position [B, K, A] (-1 if none)."""
    B, T = b["tok_action"].shape
    ordered = (b["tok_free"] == 0) & (b["tok_action"] >= 0)
    w = (b["tok_hour"].clamp(0, 47) // W).long()
    idx = (torch.arange(B, device=w.device)[:, None] * K + w) * A + b["tok_action"].clamp(min=0)
    pos = torch.arange(T, device=w.device)[None].expand(B, -1)
    out = torch.full((B * K * A,), -1, dtype=torch.long, device=w.device)
    out.scatter_reduce_(0, idx[ordered], pos[ordered], reduce="amax")
    return out.reshape(B, K, A)


def context(model, b, W, p_target):
    """Encoder states for each stay-window under random hiding with targets removed.
    Returns h [B*K, 4+T, d], pad, target position [B, K, A], target mask [B, K, A]."""
    B, T = b["tok_action"].shape
    K, A = b["t_end"].shape[1], model.act_emb.num_embeddings
    pos = targets(b, W, K, A)
    tgt = (pos >= 0) & (torch.rand(B, K, A, device=pos.device) < p_target)
    ordered = (b["tok_free"] == 0) & (b["tok_action"] >= 0)
    w = (b["tok_hour"].clamp(0, 47) // W).long()
    a = b["tok_action"].clamp(min=0)
    tgt_tok = torch.gather(tgt, 2, a[:, None, :].expand(-1, K, -1))                       # [B, K, T]
    in_win = w[:, None, :] == torch.arange(K, device=w.device)[None, :, None]
    hide_t = ordered[:, None, :] & in_win & tgt_tok
    avail = (b["tok_action"] >= 0)[:, None, :] & (b["tok_hour"][:, None, :] < b["t_end"][:, :, None])
    vis = avail & ~hide_mixed(b, W)[:, None, :] & ~hide_t
    with torch.no_grad():
        tok = model.embed_tokens(b["tok_feats"], b["tok_action"], b["tok_free"], b["tok_hour"], b["t_end"])
        x = torch.cat([model.embed_fixed(b), tok], dim=2).reshape(B * K, 4 + T, -1)
        pad = torch.cat([torch.zeros(B, K, 4, dtype=torch.bool, device=x.device), ~vis], dim=2).reshape(B * K, -1)
        h = model.encode(x, pad)
    return h, pad, pos, tgt


def losses(out, b, pos, tgt, fmask):
    """Per-item terms on target (stay, window, action)s. Returns dict of flat tensors + action index per item."""
    B, K, A = tgt.shape
    S = fmask.shape[1]
    bi, ki, ai = torch.nonzero(tgt, as_tuple=True)
    feats = b["tok_feats"][bi, pos[bi, ki, ai]]                                            # [n, 4S]
    z, pres, cb, ca = feats[:, :S], feats[:, S:2 * S] > 0, feats[:, 2 * S:3 * S] > 0, feats[:, 3 * S:] > 0
    o = {k: v.reshape(B, K, A, *v.shape[2:])[bi, ki, ai] for k, v in out.items()}
    slot = fmask[ai]                                                                       # [n, S] real items
    cen_cls = torch.where(cb, 0, torch.where(ca, 2, 1))
    bce = Fn.binary_cross_entropy_with_logits(o["present"], pres.float(), reduction="none")
    nll = 0.5 * (o["logvar"] + (z - o["mu"]) ** 2 / torch.exp(o["logvar"]) + math.log(2 * math.pi))
    ce = Fn.cross_entropy(o["censor"].reshape(-1, 3), cen_cls.reshape(-1), reduction="none").reshape(cen_cls.shape)
    cover = (z - o["mu"]).abs() <= Z90 * torch.exp(0.5 * o["logvar"])
    acc = o["censor"].argmax(-1) == cen_cls
    return {"bce": bce, "nll": nll, "ce": ce, "cover": cover, "acc": acc, "slot": slot, "pres": pres,
            "unc": pres & ~cb & ~ca, "action": ai}


def load_predictor(run, D, device):
    args = json.load(open(os.path.join(run, "history.json")))["args"]
    model = Predictor(len(D["actions"]), D["slots"], D["vitals"].shape[2] // 2, D["static"].shape[1],
                      D["labels"].shape[1], d=args["d"], layers=args["layers"]).to(device)
    model.load_state_dict(torch.load(os.path.join(run, "best_model.pt"), map_location=device))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, args


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--p_target", type=float, default=0.5)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_test", action="store_true", help="report on test instead of val (final score only)")
    ap.add_argument("--limit", type=int, default=0, help="debug: stays per split")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    D = build(a.v3, W=6, task=json.load(open(os.path.join(a.run, "history.json")))["args"].get("task", "phenotypes"))
    model, args = load_predictor(a.run, D, device)
    W, A, S = args["W"], len(D["actions"]), D["slots"]
    fmask = torch.from_numpy(D["feat_mask"]).to(device)
    split = "test" if a.eval_test else "val"
    rows = {s: np.where(D["split"] == s)[0] for s in ["train", split]}
    if a.limit:
        rows = {s: r[:a.limit] for s, r in rows.items()}
    mk = lambda s, sh: DataLoader(Stays(D, rows[s]), batch_size=a.batch_size, shuffle=sh, collate_fn=collate,
                                  num_workers=a.num_workers, pin_memory=True, persistent_workers=a.num_workers > 0)
    loaders = {"train": mk("train", True), split: mk(split, False)}
    g = Guesser(A, S, d=args["d"]).to(device)
    opt = torch.optim.AdamW(g.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(loaders["train"]), pct_start=0.05)
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda")

    def run_eval(s):
        g.eval()
        acc = {k: [] for k in ["bce", "nll", "ce", "cover", "acc", "slot", "pres", "unc", "action"]}
        with torch.no_grad(), torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            torch.manual_seed(1234)  # the same hiding and targets at every evaluation
            for b in loaders[s]:
                b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
                with torch.autocast(**amp):
                    h, pad, pos, tgt = context(model, b, W, a.p_target)
                    out = g(h, pad)
                L = losses({k: v.float() for k, v in out.items()}, b, pos, tgt, fmask)
                for k in acc:
                    acc[k].append(L[k].cpu())
        L = {k: torch.cat(v) for k, v in acc.items()}
        res = {}
        for j, an in enumerate(D["actions"]):
            m = L["action"] == j
            sl, pr, un = L["slot"][m], L["pres"][m] & L["slot"][m], L["unc"][m] & L["slot"][m]
            res[an] = {"n_results": int(m.sum()),
                       "gauss_nll": float(L["nll"][m][pr].mean()), "coverage90": float(L["cover"][m][un].float().mean()),
                       "present_bce": float(L["bce"][m][sl].mean()), "censor_acc": float(L["acc"][m][pr].float().mean())}
        sl, pr = L["slot"], L["pres"] & L["slot"]
        res["all"] = {"gauss_nll": float(L["nll"][pr].mean()), "coverage90": float(L["cover"][L["unc"] & sl].float().mean()),
                      "present_bce": float(L["bce"][sl].mean()), "censor_acc": float(L["acc"][pr].float().mean())}
        res["loss"] = float(L["nll"][pr].mean() + L["bce"][sl].mean() + L["ce"][pr].mean())
        return res

    best, bad = float("inf"), 0
    for ep in range(1, a.epochs + 1):
        g.train()
        t0, tot, n = time.time(), 0.0, 0
        for b in loaders["train"]:
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            with torch.autocast(**amp):
                h, pad, pos, tgt = context(model, b, W, a.p_target)
                out = g(h, pad)
            if not tgt.any():
                continue
            L = losses({k: v.float() for k, v in out.items()}, b, pos, tgt, fmask)
            pr = L["pres"] & L["slot"]
            loss = L["bce"][L["slot"]].mean() + L["nll"][pr].mean() + L["ce"][pr].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(g.parameters(), 1.0)
            opt.step()
            sched.step()
            tot, n = tot + loss.item(), n + 1
        r = run_eval(split)
        print(f"epoch {ep} train loss {tot / max(n, 1):.4f} | {split} loss {r['loss']:.4f} NLL {r['all']['gauss_nll']:.4f} "
              f"cov90 {r['all']['coverage90']:.3f} | {time.time() - t0:.0f}s", flush=True)
        if r["loss"] < best:
            best, bad = r["loss"], 0
            torch.save(g.state_dict(), os.path.join(a.run, "guesser.pt"))
        else:
            bad += 1
            if bad >= a.patience:
                print("early stopping", flush=True)
                break
    g.load_state_dict(torch.load(os.path.join(a.run, "guesser.pt"), map_location=device))
    r = run_eval(split)
    json.dump(r, open(os.path.join(a.run, f"guesser_{split}.json"), "w"), indent=2)
    print(f"\nGUESSER [{split}] (Gaussian NLL in nats per present item, normalised units; coverage of 90% interval "
          f"on present uncensored items)")
    print(f"  {'action':14s}{'results':>9s}{'NLL':>8s}{'cov90':>8s}{'pres BCE':>10s}{'censor acc':>12s}")
    for an in D["actions"] + ["all"]:
        x = r[an]
        print(f"  {an:14s}{x.get('n_results', sum(r[k]['n_results'] for k in D['actions'])):9d}{x['gauss_nll']:8.3f}"
              f"{x['coverage90']:8.3f}{x['present_bce']:10.4f}{x['censor_acc']:12.4f}")


if __name__ == "__main__":
    main()

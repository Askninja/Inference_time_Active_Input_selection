import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from guesser import Guesser, load_predictor
from policy_eval import apply_bundles, bundles
from policy_eval import cost as policy_cost
from tokens import build
from train_phenotype import Stays, collate, macro


OPTS = {"eig": "bald", "w": None, "diag": None, "bundles": []}   # set in main()


def ent(p):
    """Binary entropy per label (nats)."""
    p = p.clamp(1e-6, 1 - 1e-6)
    return -(p * p.log() + (1 - p) * (1 - p).log())


def entropy(p):
    """Weighted sum of the binary entropies over labels (weights OPTS['w'], default 1)."""
    e = ent(p)
    return (e * OPTS["w"]).sum(-1) if OPTS["w"] is not None else e.sum(-1)


@torch.no_grad()
def run_batch(model, g, b, AR, lam, price, pen, draw, W, n_samples, max_seq, oneshot=-1, oneshot_mode="keep"):
    """Greedy chooser on one batch of stays. AR [B, K, A] bool arrivals. Returns per-stay tensors.
    oneshot = d >= 0 (EIG-Cost style): the greedy choice is made only in window d (nothing is requested before it);
    oneshot_mode 'keep' requests the chosen set again in every later window, 'once' requests nothing after window d."""
    B, T = b["tok_action"].shape
    K, A = b["t_end"].shape[1], len(price)
    dev = AR.device
    real = b["tok_action"] >= 0
    ordered, freem = real & (b["tok_free"] == 0), real & (b["tok_free"] == 1)
    act, hour = b["tok_action"], b["tok_hour"]
    w_tok = (hour.clamp(0, 47) // W).long()
    fx = model.embed_fixed(b)
    revealed = torch.zeros(B, T, dtype=torch.bool, device=dev)
    last_res = torch.full((B, A), -1e9, device=dev)
    cost = torch.zeros(B, K, device=dev)
    nreq, nfail, nre = (torch.zeros(B, K, A, device=dev) for _ in range(3))
    probs = torch.zeros(B, K, model.head.out_features, device=dev)
    zero4 = torch.zeros(B, 4, dtype=torch.bool, device=dev)
    for k in range(K):
        te = b["t_end"][:, k:k + 1]
        x0 = torch.cat([fx[:, k], model.embed_tokens(b["tok_feats"], act, b["tok_free"], hour, te)[:, 0]], 1)
        base = real & (hour < te)
        active = b["valid"][:, k].clone()
        reqk = torch.zeros(B, A, dtype=torch.bool, device=dev)
        fee = torch.zeros(B, dtype=torch.bool, device=dev)

        def request(ig, ag):
            nonlocal revealed
            reqk[ig, ag] = True
            nreq[ig, k, ag] += 1
            nre[ig, k, ag] += (k * W - last_res[ig, ag] <= 12).float()
            arr = AR[ig, k, ag]
            si, sa = ig[arr], ag[arr]
            cost[si, k] += price[sa] + draw * (~fee[si]).float()
            fee[si] = True
            tgt = torch.full((B,), -2, dtype=torch.long, device=dev)
            tgt[si] = sa
            revealed |= ordered & (w_tok == k) & (act == tgt[:, None])
            fi, fa = ig[~arr], ag[~arr]
            cost[fi, k] += pen
            nfail[fi, k, fa] += 1

        if oneshot >= 0 and k != oneshot:
            active[:] = False
            if k > oneshot and oneshot_mode == "keep":
                for a_ in range(A):
                    ig = (chosen[:, a_] & b["valid"][:, k]).nonzero()[:, 0]
                    if len(ig):
                        request(ig, torch.full_like(ig, a_))
        while True:
            pad = torch.cat([zero4, ~(base & (freem | revealed))], 1)
            h = model.encode(x0, pad)
            p = torch.sigmoid(model.head_out(h).float())
            probs[:, k] = p
            if lam is None or not active.any():
                break
            ia = active.nonzero()[:, 0]
            go = guesser_step(model, g, h[ia], pad[ia], x0[ia], te[ia], p[ia], ~reqk[ia], fee[ia],
                              lam, price, draw, n_samples, max_seq)
            best_s, best_a = go
            ok = best_s > 0
            active[ia[~ok]] = False
            ig, ag = ia[ok], best_a[ok]
            if len(ig) == 0:
                continue
            for a_, deps in OPTS["bundles"]:          # e.g. differential without a CBC -> CBC + differential
                for d_ in deps:
                    need = (ag == a_) & ~reqk[ig, d_]
                    if need.any():
                        request(ig[need], torch.full_like(ig[need], d_))
            request(ig, ag)
        if k == oneshot:
            chosen = reqk.clone()                 # the one-shot decision (failed requests included)
        rh = torch.where(revealed, hour, torch.full_like(hour, -1e9))
        last_res = torch.maximum(last_res, torch.full((B, A), -1e9, device=dev).scatter_reduce(
            1, act.clamp(min=0), rh, reduce="amax"))
    return {"probs": probs, "cost": cost, "nreq": nreq, "nfail": nfail, "nre": nre}


def guesser_step(model, g, h, pad, x0, te, pn, cand, fee, lam, price, draw, n_samples, max_seq):
    """Scores for the candidate actions of the active stays -> (best score, best action) per stay."""
    eig = eig_matrix(model, g, h, pad, x0, te, pn, cand, n_samples, max_seq)
    pr = price[None, :].expand(cand.shape[0], -1).clone()
    for a_, deps in OPTS["bundles"]:                  # a bundled action not yet requested is paid for too
        for d_ in deps:
            pr[:, a_] += price[d_] * cand[:, d_].float()
    score = eig - lam * (pr + draw * (~fee).float()[:, None])
    return score.max(1)


def eig_matrix(model, g, h, pad, x0, te, pn, cand, n_samples, max_seq):
    """EIG [n, A] of each candidate action (-inf where not a candidate).
    pn [n, J]: current label probabilities. EIG estimator (OPTS['eig']):
      plain: H(now) - mean_s H(after sample s)          (can be <= 0: noise, or guesser/predictor mismatch)
      bald : sum_j [H_j(mean_s p_after) - mean_s H_j(p_after)]  (mutual information under the guesser's
             predictive distribution; >= 0 by concavity of entropy)"""
    n, A = cand.shape
    pi, pa = cand.nonzero(as_tuple=True)
    if len(pi) == 0:                       # every action already requested in this window
        return torch.full((n, A), -float("inf"), device=h.device)
    gout = g(h, pad)
    feats = g.sample({k: v[pi, pa].float() for k, v in gout.items()}, n_samples)           # [P, ns, 4S]
    P = len(pi)
    tes = te[pi]                                                                           # [P, 1]
    emb = model.embed_tokens(feats, pa[:, None].expand(-1, n_samples), torch.zeros_like(feats[..., 0], dtype=torch.long),
                             (tes - 1e-3).expand(-1, n_samples), tes)[:, 0]                 # [P, ns, d]
    Pa = torch.empty(P, n_samples, pn.shape[1], device=h.device)
    step = max(1, max_seq // n_samples)
    for s in range(0, P, step):
        e = slice(s, min(P, s + step))
        q = pi[e]
        L = x0.shape[1]
        x = torch.cat([x0[q][:, None].expand(-1, n_samples, -1, -1), emb[e][:, :, None]], 2).reshape(-1, L + 1, x0.shape[2])
        pd = torch.cat([pad[q][:, None].expand(-1, n_samples, -1),
                        torch.zeros(len(q), n_samples, 1, dtype=torch.bool, device=h.device)], 2).reshape(-1, L + 1)
        Pa[e] = torch.sigmoid(model.head_out(model.encode(x, pd)).float()).reshape(len(q), n_samples, -1)
    Ha = entropy(Pa)                                                                      # [P, ns]
    plain = entropy(pn)[pi] - Ha.mean(1)
    bald = entropy(Pa.mean(1)) - Ha.mean(1)
    if OPTS["diag"] is not None:
        OPTS["diag"].append({"action": pa.cpu(), "plain": plain.cpu(), "bald": bald.cpu(),
                             "se": (Ha.std(1) / n_samples ** 0.5).cpu(),
                             "drift": (Pa.mean(1) - pn[pi]).abs().mean(1).cpu(),      # martingale check: ~0 if coherent
                             "spread": Pa.std(1).mean(1).cpu()})
    eig = torch.full((n, A), -float("inf"), device=h.device)
    eig[pi, pa] = bald if OPTS["eig"] == "bald" else plain
    return eig


def evaluate(model, g, D, rows, lam, price, pen, draw, a, device):
    order = rows[np.argsort(np.diff(D["ptr"])[rows], kind="stable")]
    ds = Stays(D, order)
    out = {k: [] for k in ["probs", "cost", "nreq", "nfail", "nre"]}
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda" and a.amp)
    for s in range(0, len(order), a.batch_size):
        idx = np.arange(s, min(len(order), s + a.batch_size))
        b = {k: v.to(device) for k, v in collate([ds[i] for i in idx]).items()}
        AR = torch.from_numpy(D["arrived"][order[idx]].astype(bool)).to(device)
        with torch.autocast(**amp):
            r = run_batch(model, g, b, AR, lam, price, pen, draw, a.W, a.n_samples, a.max_seq,
                          a.oneshot_window, a.oneshot_mode)
        for k in out:
            out[k].append(r[k].float().cpu().numpy())
    return order, {k: np.concatenate(v) for k, v in out.items()}


def summarise(D, order, r, lam, acts):
    res = {"lambda": lam}
    for h, k in [("24h", 3), ("48h", 7)]:
        m = D["valid"][order, k]
        Y = D["labels"][order][m]
        auroc, auprc, _ = macro(Y, r["probs"][m, k])
        nreq, nfail, nre = (r[x][m, :k + 1] for x in ["nreq", "nfail", "nre"])
        tot = max(nreq.sum(), 1)
        res[h] = {"cost": float(r["cost"][m, :k + 1].sum(1).mean()), "auroc": auroc, "auprc": auprc, "n_stays": int(m.sum()),
                  "requests_per_stay": dict(zip(acts, (nreq.sum((0, 1)) / m.sum()).tolist())),
                  "pct_no_requests": float(100 * (nreq.sum((1, 2)) == 0).mean()),
                  "pct_failed": float(100 * nfail.sum() / tot), "pct_rerequest_12h": float(100 * nre.sum() / tot)}
    return res


def diagnostics(model, g, D, rows, price, pen, draw, a, device, acts, split, tag):
    """lambda = 0 on a subset: distribution of the EIG estimates of every candidate evaluated."""
    rr = np.random.default_rng(0).choice(rows, min(a.diag, len(rows)), replace=False)
    out = {}
    for ns in (16, 64):
        a.n_samples = ns
        OPTS["diag"] = []
        o, r = evaluate(model, g, D, rr, 0.0, price, pen, draw, a, device)
        res = summarise(D, o, r, 0.0, acts)
        dg = {k: torch.cat([x[k] for x in OPTS["diag"]]).numpy() for k in OPTS["diag"][0]}
        OPTS["diag"] = None
        tab = {}
        for j, an in enumerate(acts + ["all"]):
            m = dg["action"] == j if an != "all" else np.ones(len(dg["action"]), bool)
            pl, bd, se = dg["plain"][m], dg["bald"][m], dg["se"][m]
            tab[an] = {"n": int(m.sum()), "plain_le0_pct": float(100 * (pl <= 0).mean()),
                       "plain_within_2se_pct": float(100 * (np.abs(pl) < 2 * se).mean()),
                       "plain_median": float(np.median(pl)), "plain_p10": float(np.percentile(pl, 10)),
                       "bald_le0_pct": float(100 * (bd <= 0).mean()), "bald_median": float(np.median(bd)),
                       "se_median": float(np.median(se)), "drift_mean": float(dg["drift"][m].mean()),
                       "spread_mean": float(dg["spread"][m].mean())}
        out[ns] = {"lambda0": res, "eig": tab}
        print(f"\nDIAGNOSTICS [{split}] lambda = 0 with the plain estimator, {len(rr)} stays, {ns} samples")
        print(f"  spend 24h ${res['24h']['cost']:.1f} AUROC {res['24h']['auroc']:.4f}; "
              f"48h ${res['48h']['cost']:.1f} AUROC {res['48h']['auroc']:.4f}")
        print(f"  {'action':14s}{'n':>7s}{'plain<=0%':>10s}{'|.|<2SE%':>10s}{'plain med':>11s}{'plain p10':>11s}"
              f"{'SE med':>9s}{'bald<=0%':>10s}{'bald med':>10s}{'drift':>8s}{'spread':>8s}")
        for an, x in tab.items():
            print(f"  {an:14s}{x['n']:7d}{x['plain_le0_pct']:10.1f}{x['plain_within_2se_pct']:10.1f}{x['plain_median']:11.4f}"
                  f"{x['plain_p10']:11.4f}{x['se_median']:9.4f}{x['bald_le0_pct']:10.1f}{x['bald_median']:10.4f}"
                  f"{x['drift_mean']:8.4f}{x['spread_mean']:8.4f}")
    print("  drift: mean |E_s p_after - p_now| per label (0 if guesser and predictor agree); spread: mean SD of p_after")
    json.dump(out, open(os.path.join(a.run, f"chooser_diag_{split}{tag}.json"), "w"), indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--n_samples", type=int, default=16)
    ap.add_argument("--n_lambda", type=int, default=12)
    ap.add_argument("--lambdas", default="", help="comma-separated; skips calibration")
    ap.add_argument("--calib_n", type=int, default=400)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--max_seq", type=int, default=4096, help="sequences per encoder call")
    ap.add_argument("--amp", action="store_true", help="bf16 (default fp32: entropy differences are small)")
    ap.add_argument("--eval_test", action="store_true", help="score test instead of val (final score only)")
    ap.add_argument("--limit", type=int, default=0, help="debug: first n stays")
    ap.add_argument("--eig", choices=["bald", "plain"], default="bald")
    ap.add_argument("--weight", choices=["none", "prior_entropy"], default="none",
                    help="prior_entropy: weight label j by 1 / H(train prevalence_j) (normalised to mean 1), so each "
                         "label's gain counts relative to its own uncertainty, closer to macro AUROC")
    ap.add_argument("--tag", default="", help="suffix for output files")
    ap.add_argument("--oneshot_window", type=int, default=-1,
                    help="EIG-Cost baseline: decide only in this window (0 = at 6 h, 1 = at 12 h); -1 = every window")
    ap.add_argument("--oneshot_mode", choices=["keep", "once"], default="keep",
                    help="keep: request the chosen set in every later window; once: no requests after the decision")
    ap.add_argument("--diag", type=int, default=0, help="diagnostics only: lambda = 0 on this many stays, both "
                                                         "estimators recorded, n_samples 16 and 64")
    a = ap.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    D = build(a.v3, W=6, task=json.load(open(os.path.join(a.run, "history.json")))["args"].get("task", "phenotypes"))
    model, args = load_predictor(a.run, D, device)
    a.W = args["W"]
    acts = D["actions"]
    g = Guesser(len(acts), D["slots"], d=args["d"]).to(device)
    g.load_state_dict(torch.load(os.path.join(a.run, "guesser.pt"), map_location=device))
    g.eval()
    C = json.loads((Path(a.v3) / "config/costs.json").read_text())
    price_np = np.array([C["actions"][x]["total"] for x in acts])
    price = torch.tensor(price_np, dtype=torch.float32, device=device)
    pen, draw = C["failed_request_penalty"]["cost"], C["blood_draw"]["cost"]
    OPTS["bundles"] = bundles(C, acts)
    split = "test" if a.eval_test else "val"
    rows = np.where(D["split"] == split)[0]
    if a.limit:
        rows = rows[:a.limit]
    AR = D["arrived"].astype(bool)

    def doctor_cost(rr):
        out = {}
        for h, k in [("24h", 3), ("48h", 7)]:
            m = D["valid"][rr, k]
            out[h] = float(policy_cost(apply_bundles(AR[rr][m].copy(), OPTS["bundles"]), AR[rr][m], k + 1, price_np, pen,
                                       draw).mean())
        return out

    OPTS["eig"] = a.eig
    if a.weight == "prior_entropy":
        prev = torch.tensor(D["labels"][D["split"] == "train"].mean(0), device=device)
        w = 1.0 / ent(prev)
        OPTS["w"] = w / w.mean()
    tag = f"_{a.tag}" if a.tag else ""

    if a.diag:
        return diagnostics(model, g, D, rows, price, pen, draw, a, device, acts, split, tag)

    R = {"split": split, "eig": a.eig, "weight": a.weight, "oneshot_window": a.oneshot_window,
         "oneshot_mode": a.oneshot_mode, "doctor_cost": doctor_cost(rows), "n_samples": a.n_samples}
    saved = {}
    t0 = time.time()
    if a.lambdas:
        lams = [float(x) for x in a.lambdas.split(",")]
    else:
        cal = np.random.default_rng(0).choice(rows, min(a.calib_n, len(rows)), replace=False)
        dc = doctor_cost(cal)["48h"]
        grid = np.logspace(-5, 0, 11)
        spend = []
        for lam in grid:
            o, r = evaluate(model, g, D, cal, float(lam), price, pen, draw, a, device)
            spend.append(summarise(D, o, r, float(lam), acts)["48h"]["cost"])
            print(f"  calibration lambda {lam:.2e}: spend 48h ${spend[-1]:.1f} (doctor ${dc:.1f}) [{time.time() - t0:.0f}s]",
                  flush=True)
        spend = np.array(spend)
        hi = grid[np.argmax(spend <= 0.02 * dc)] if (spend <= 0.02 * dc).any() else grid[-1]
        lo = grid[spend >= dc].max() if (spend >= dc).any() else grid[0]
        lams = np.geomspace(lo, hi, a.n_lambda).tolist()
        R["calibration"] = {"n_stays": len(cal), "doctor_cost_48h": dc, "grid": grid.tolist(), "spend_48h": spend.tolist()}
        print(f"  lambda range {lo:.2e} .. {hi:.2e}", flush=True)

    o, r = evaluate(model, g, D, rows, 0.0, price, pen, draw, a, device)
    R["lambda0"] = summarise(D, o, r, 0.0, acts)
    saved["order"], saved["lambda0"] = o, r["probs"][:, [3, 7]].astype(np.float16)
    print(f"  lambda 0 done [{time.time() - t0:.0f}s]", flush=True)
    R["sweep"] = []
    for lam in lams:
        o, r = evaluate(model, g, D, rows, lam, price, pen, draw, a, device)
        R["sweep"].append(summarise(D, o, r, lam, acts))
        saved[f"sweep{len(R['sweep']) - 1}"] = r["probs"][:, [3, 7]].astype(np.float16)
        print(f"  lambda {lam:.2e}: 24h ${R['sweep'][-1]['24h']['cost']:.1f} AUROC {R['sweep'][-1]['24h']['auroc']:.4f} | "
              f"48h ${R['sweep'][-1]['48h']['cost']:.1f} AUROC {R['sweep'][-1]['48h']['auroc']:.4f} [{time.time() - t0:.0f}s]",
              flush=True)
    json.dump(R, open(os.path.join(a.run, f"chooser_{split}{tag}.json"), "w"), indent=2)
    np.savez_compressed(os.path.join(a.run, f"chooser_{split}{tag}_probs.npz"), **saved)

    print(f"\nCHOOSER [{split}] EIG {a.eig}, weight {a.weight}; doctor cost 24h ${R['doctor_cost']['24h']:.2f}, 48h ${R['doctor_cost']['48h']:.2f}")
    for h in ["24h", "48h"]:
        print(f"\n{h} (n = {R['lambda0'][h]['n_stays']})")
        print(f"  {'lambda':>9s}{'cost $':>9s}{'AUROC':>8s}{'AUPRC':>8s}{'no req%':>9s}{'failed%':>9s}{'re<12h%':>9s}  "
              + "".join(f"{x[:8]:>9s}" for x in acts))
        for x in [R["lambda0"]] + R["sweep"]:
            y = x[h]
            print(f"  {x['lambda']:9.2e}{y['cost']:9.2f}{y['auroc']:8.4f}{y['auprc']:8.4f}{y['pct_no_requests']:9.1f}"
                  f"{y['pct_failed']:9.1f}{y['pct_rerequest_12h']:9.1f}  "
                  + "".join(f"{y['requests_per_stay'][x_]:9.2f}" for x_ in acts))
    print("  (last 7 columns: requests per stay for each action, over the windows up to the scoring time)")


if __name__ == "__main__":
    main()

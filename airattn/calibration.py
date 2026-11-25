# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
"""Analyses of the calibration attention statistics (scripts/collect_attention_stats.py; 300 calibration questions,
exact aggregation, T = S = 0.6). Per round, layer and query head the records hold the server LSE l0, the LSE ln of
every device, the norm `on` of every device output a_n / b_n, and |q|; per question the value RMS (rmsv) and the
largest key norm (rmax) of every KV head.

  identification()     Table I: a server that sees per-device statistics scores every device by its attention share
  scale_statistics()   Sections III-A and VI-D: the largest device LSE against l* = l0 / S, the norm bound, Local
  gain_statistics()    Section IV-B: weighted median of ||o_n|| / v_rms and the excess of eq. (23)
  further_exchange_moves()  Section III-A 4): moves of the reference that the further exchanges need
  gain_prediction()    Fig. 5(b): eq. (23) evaluated on the calibration statistics
"""
import math

import torch


def auc(pos, neg):
    pos, neg = torch.tensor(pos), torch.tensor(neg)
    return ((pos[:, None] > neg[None]).float().mean() + 0.5 * (pos[:, None] == neg[None]).float().mean()).item()


def best_heads(hits, k=16):
    """indices into hits.flatten() of the k (layer, head) pairs with the most hits; pairs with equal counts: lower
    index first"""
    return torch.argsort(-hits.flatten(), stable=True)[:k]


def identification(recs):
    """Table I for one N. A server that sees per-device statistics scores device n by its average share
    softmax_n(ln) of the device mass over the rounds, layers and heads of an answer; the stronger attack uses the 16
    (layer, head) pairs whose shares best pick an evidence-holding device on the even questions and is evaluated on the
    odd ones. Under the sum-only view every device gets the same score, so the top-1 rate is the chance level
    E[|K|] / N and the AUC is 0.5 (Theorem 1(b)). Questions whose evidence lies on no device or on every device are
    skipped."""
    N = recs[0]["ln"].shape[-1]
    hit, rnd, pos, neg, n_used = 0.0, 0.0, [], [], 0
    for r in recs:
        g = set(r["gold_dev"])
        if not g or len(g) == N:
            continue
        sh = torch.softmax(r["ln"].float(), -1)                     # [R, L, H, N] device shares of the device mass
        score = sh.mean((0, 1, 2))                                  # whole answer
        n_used += 1
        hit += float(int(score.argmax()) in g)
        rnd += len(g) / N
        pos += [score[n].item() for n in g]
        neg += [score[n].item() for n in range(N) if n not in g]
    out = {"N": N, "questions": n_used, "top1_all": 100 * hit / n_used, "auc_all": auc(pos, neg),
           "chance": 100 * rnd / n_used}
    use = [r for r in recs if r["gold_dev"] and len(set(r["gold_dev"])) < N]
    feats = [torch.softmax(r["ln"].float(), -1).mean(0) for r in use]          # [L, H, N]
    tr, te = list(range(0, len(use), 2)), list(range(1, len(use), 2))
    L, H = feats[0].shape[:2]
    hits = torch.zeros(L, H)
    for i in tr:
        g = torch.zeros(N, dtype=torch.bool)
        g[list(set(use[i]["gold_dev"]))] = True
        hits += g[feats[i].argmax(-1)].float()
    best = best_heads(hits)                         # pairs with equal counts: lower index first
    th, tp, tn, rnd_te = 0.0, [], [], 0.0
    for i in te:
        sc = feats[i].flatten(0, 1)[best].mean(0)
        gs = set(use[i]["gold_dev"])
        th += float(int(sc.argmax()) in gs)
        tp += [sc[n].item() for n in gs]
        tn += [sc[n].item() for n in range(N) if n not in gs]
        rnd_te += len(gs) / N
    held = [len(set(use[i]["gold_dev"])) for i in te]
    out.update(top1_best16=100 * th / len(te), auc_best16=auc(tp, tn), chance_heldout=100 * rnd_te / len(te),
               heldout=len(te), evidence_devices_heldout=(min(held), max(held)))
    return out


def _wq(x, w, q):
    """weighted quantile q of x with weights w"""
    o = torch.argsort(x)
    c = torch.cumsum(w[o], 0) / w.sum()
    return x[o][torch.searchsorted(c, torch.tensor(q, dtype=c.dtype)).clamp(max=len(x) - 1)].item()


def scale_statistics(recs, S=0.6, T=0.6):
    """Weighted by the merge weight lambda of eq. (4) (blocks with lambda > 0.01): the norm bound minus the largest
    device LSE (median), the largest LSE against l0 (median, share above l0 + 2) and against the relevance level
    l* = l0 / S (5% and 95% quantiles, i.e. 90% of the weight), and the share of decoding rounds in which the
    previous-token predictor of l0 (P2) or of l* (P5) falls more than 4 nats below the current total device LSE."""
    gb, gl, gr, w0, e2, e5, w1 = [], [], [], [], [], [], []
    for r in recs:
        ln, l0, qn = r["ln"].double(), r["l0"].double(), r["qn"].double()
        rmax = r["rmax"].double().repeat_interleave(ln.shape[2] // r["rmax"].shape[1], dim=1)[None]
        lr = torch.logsumexp(ln, -1)
        lam = torch.sigmoid(S * lr - l0)
        cmax = ln.amax(-1)
        gb.append((qn * rmax / (math.sqrt(128) * T) - cmax).flatten())
        gl.append((cmax - l0).flatten())
        gr.append((cmax - l0 / S).flatten())
        w0.append(lam.flatten())
        e2.append((lr[1:] - (l0[1:] + (lr - l0)[:-1])).flatten())
        e5.append((lr[1:] - (l0[1:] / S + (lr - l0 / S)[:-1])).flatten())
        w1.append(lam[1:].flatten())
    gb, gl, gr, w0, e2, e5, w1 = map(torch.cat, (gb, gl, gr, w0, e2, e5, w1))
    m = w0 > 0.01
    share = lambda c, w: 100 * (w * c).sum().item() / w.sum().item()
    return {"bound_gap": _wq(gb[m], w0[m], 0.5), "local_gap": _wq(gl[m], w0[m], 0.5),
            "local_over2": share(gl[m] > 2, w0[m]), "rel_lo": _wq(gr[m], w0[m], 0.05), "rel_hi": _wq(gr[m], w0[m], 0.95),
            "rel_med": _wq(gr[m], w0[m], 0.5), "p2_miss4": share(e2 > 4, w1), "p5_miss4": share(e5 > 4, w1)}


def gain_statistics(recs, S=0.6, D=128):
    """Section IV-B: distribution of x = ||o_n|| / v_rms with every block weighted by its merge weight times its share
    of the denominator sum; the weighted median of x, and the weighted median and mean of the excess of eq. (23) over
    its per-block optimum for gamma = d_h^(1/4) and gamma = 1."""
    eps = lambda u: (1 + u) * (D + 1 / u)
    xs, ws = [], []
    for r in recs:
        on, rv = r["on"].float(), r["rmsv"].float()               # [R, L, H, N], [L, Hkv]
        G = on.shape[2] // rv.shape[1]
        x = on / rv.repeat_interleave(G, dim=1)[None, :, :, None]
        ln, l0 = r["ln"].float(), r["l0"].float()
        w = torch.sigmoid(S * torch.logsumexp(ln, -1) - l0)[..., None] * torch.softmax(ln, -1)
        xs.append(x.flatten())
        ws.append(w.flatten())
    x, w = torch.cat(xs).clamp_min(1e-3), torch.cat(ws)
    order = torch.argsort(x)
    cw = torch.cumsum(w[order], 0) / w.sum()
    at = torch.searchsorted(cw, torch.tensor(0.5))
    out = {"median_x": x[order][at].item(), "sqrt_dh": math.sqrt(D)}
    for gam, name in ((D ** 0.25, "quarter"), (1.0, "one")):
        exc = 10 * torch.log10(eps(gam ** 2 / x ** 2) / eps(torch.tensor(D ** -0.5)))
        out[f"excess_median_{name}"] = exc[order][at].item()
        out[f"excess_mean_{name}"] = (exc * w).sum().item() / w.sum().item()
    return out


def further_exchange_moves(recs, S=0.6, move=40.0):
    """Section III-A 4): replay of the offset code on the recorded statistics, with every device detected and exact
    sums. The reference follows eq. (10): l* = l0 / S in the first round, then l* plus the previous round's gap of the
    total device LSE to l*, floored at zero. A block (round, layer, head) needs a further exchange when a device lies
    above the range (l_n - r >= 28, flag bin) or when the run is empty (every l_n - r < -12) while r > l* (eq. (14)).
    The grant moves r by 40 nats, upward after the flag bin and downward after an empty run, and the offset code is
    repeated; one move suffices when the largest LSE then lies in the moved range, or, after a downward move, when the
    moved reference is at most l*. The statistics hold the last token of every round, so the other suffix tokens of
    the first round are not covered; they are stored in fp16. Returns the counts and the largest and smallest
    l_max - r of the blocks that move up and down."""
    n_blocks = n_up = n_down = multi_up = multi_down = found = bottom = 0
    dmax_up, dmin_down, ref_margin = -float("inf"), float("inf"), float("inf")
    for r in recs:
        ln, l0 = r["ln"].double(), r["l0"].double()                 # [R, L, H, N], [R, L, H]
        lrel = l0 / S
        gap = torch.logsumexp(ln, -1) - lrel                        # delta of eq. (10) with exact sums
        ref = lrel.clone()
        ref[1:] = lrel[1:] + gap[:-1].clamp_min(0.0)
        dmax = (ln - ref[..., None]).amax(-1)                       # largest LSE relative to the reference
        up = dmax >= 28.0
        down = (dmax < -12.0) & (ref > lrel + 1e-4)
        below = down & (dmax < -12.0 - move)                        # the moved range is empty again
        n_blocks += dmax.numel()
        n_up += int(up.sum())
        n_down += int(down.sum())
        multi_up += int((up & (dmax >= 28.0 + move)).sum())
        multi_down += int((below & (ref - move > lrel + 1e-4)).sum())
        found += int((down & ~below).sum())
        bottom += int((below & (ref - move <= lrel + 1e-4)).sum())
        if bool(up.any()):
            dmax_up = max(dmax_up, dmax[up].max().item())
        if bool(down.any()):
            dmin_down = min(dmin_down, dmax[down].min().item())
        if bool(below.any()):
            ref_margin = min(ref_margin, (lrel - (ref - move))[below].min().item())
    return {"blocks": n_blocks, "further_up": n_up, "further_down": n_down, "more_than_one_move_up": multi_up,
            "more_than_one_move_down": multi_down, "down_device_in_moved_range": found,
            "down_bottom_edge_after_move": bottom, "largest_up": dmax_up, "smallest_down": dmin_down,
            "smallest_lstar_minus_moved_reference": ref_margin}


def gain_prediction(recs, gxs=(0.0, 0.125, 0.25, 0.375, 0.5), D=128):
    """Fig. 5(b), analysis: eq. (23) of every block with gamma = d_h^g, weighted by its squared merge weight and output
    energy (the dominant device sets x = ||o|| / v_rms, the energy budget fixes the energy) and normalized per layer by
    the device output energy, in dB relative to gamma = d_h^(1/4)."""
    acc = {g: 0.0 for g in gxs}
    for r in recs:
        ln, on, l0 = r["ln"].double(), r["on"].double(), r["l0"].double()
        rv = r["rmsv"].double()
        rv = rv.repeat_interleave(on.shape[2] // rv.shape[1], dim=1)[None]          # [1, L, H]
        lam = torch.sigmoid(0.6 * torch.logsumexp(ln, -1) - l0)                    # merge weight of the devices
        x = (on.gather(-1, ln.argmax(-1, keepdim=True))[..., 0] / rv).clamp_min(1e-3)
        ref = (lam ** 2 * rv ** 2 * x ** 2).sum(-1, keepdim=True)
        for g in gxs:
            e = lam ** 2 * rv ** 2 * (D + x ** 2 / D ** (2 * g)) * (x ** 2 + D ** (2 * g))
            acc[g] += (e.sum(-1, keepdim=True) / ref).sum().item()
    return {g: 10 * math.log10(acc[g] / acc[0.25]) for g in gxs}

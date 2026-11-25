# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
"""LoRA fine-tuning of the block encoding (Section VI-F) with the masks and positions of inference: the shared prefix,
the device contexts encoded in parallel (each sees the prefix and itself, all at the same positions), then the server
suffix and the answer attending to everything. Plain softmax (T = S = 1), rank 16 on all linear layers, one pass over
the training questions (positions [1100, ...) of the fixed question order of airattn/data.py, at most 3000 per dataset
from HotpotQA and 2WikiMultihopQA and all of MuSiQue), N drawn from {2, 5, 10} per example. One process per GPU
(torchrun), the gradients of the LoRA factors all-reduced by hand. The paper used three GPUs and --max-tokens 4096.

  torchrun --standalone --nproc_per_node 3 scripts/finetune_lora.py --out <runs>/lora_r16 --max-tokens 4096
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from airattn import data as D  # noqa: E402
from airattn.engine import EOS, Engine  # noqa: E402

TARGETS = ("wq", "wk", "wv", "wo", "wg", "wu", "wd")
TRAIN_N = (2, 5, 10)
CAP = {"hotpotqa": 3000, "2wiki": 3000, "musique": 10 ** 9}


def training_rows(data_dir):
    out = []
    for ds in D.DATASETS:
        rows = D.ordered(data_dir, ds)[1100:]
        random.Random(f"{D.SEED}-{ds}-train").shuffle(rows)
        out += rows[:CAP[ds]]
    random.Random(f"{D.SEED}-train").shuffle(out)
    return out


def example(E, row, rng):
    """Token ids, positions, segment ids and the answer span of one training sequence."""
    N = rng.choice(TRAIN_N)
    dev = D.assign(row, N)
    pre, blks, suf = D.segments(row, dev)
    pe, be, se = E.enc(pre), [E.enc(b) for b in blks], E.enc(suf)
    ans = E.enc(row["answers"][0]) + [EOS[0]]
    P, Lb = len(pe), max(len(b) for b in be)
    ids, pos, seg = list(pe), list(range(P)), [-1] * P
    for n, b in enumerate(be):
        ids += b
        pos += list(range(P, P + len(b)))
        seg += [n] * len(b)
    s0 = len(ids)
    tail = se + ans
    ids += tail
    pos += list(range(P + Lb, P + Lb + len(tail)))
    seg += [N] * len(tail)
    return ids, pos, seg, N, (s0 + len(se), len(ids))


def mask_of(seg, N, dev):
    s = torch.tensor(seg, device=dev)
    T = len(seg)
    causal = torch.ones((T, T), dtype=torch.bool, device=dev).tril()
    ok = (s[None, :] == -1) | (s[None, :] == s[:, None]) | (s[:, None] == N)
    return causal & ok


class Lora:
    def __init__(self, m, r, alpha, dev, seed):
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.s = alpha / r
        self.p = []
        for W in m.layers:
            d = {}
            for t in TARGETS:
                out_f, in_f = W[t].shape
                A = (torch.randn((r, in_f), generator=g) / math.sqrt(in_f)).to(dev).requires_grad_(True)
                B = torch.zeros((out_f, r), device=dev, requires_grad=True)
                d[t] = (A, B)
            self.p.append(d)

    def params(self):
        return [x for d in self.p for t in TARGETS for x in d[t]]

    def state(self):
        return {"s": self.s, "p": [{t: (d[t][0].detach().cpu(), d[t][1].detach().cpu()) for t in TARGETS}
                                   for d in self.p]}


def lin(h, W, b, AB, s):
    y = F.linear(h, W, b).float()
    A, B = AB
    return y + (h.float() @ A.t()) @ B.t() * s


def train_forward(m, lora, ids, pos, mask, span):
    T = ids.shape[1]
    x = F.embedding(ids, m.embed).float()

    def layer(x, l):
        W, La = m.layers[l], lora.p[l]
        h = m.rms(x, W["ln1"])
        q = lin(h, W["wq"], W["bq"], La["wq"], lora.s).view(1, T, m.H, m.dh).transpose(1, 2)
        k = lin(h, W["wk"], W["bk"], La["wk"], lora.s).view(1, T, m.Hkv, m.dh).transpose(1, 2)
        v = lin(h, W["wv"], W["bv"], La["wv"], lora.s).view(1, T, m.Hkv, m.dh).transpose(1, 2)
        q, k = m.rope(q, pos), m.rope(k, pos)
        qg = q.reshape(1, m.Hkv, m.G, T, m.dh)
        z = torch.einsum("bkgtd,bksd->bkgts", qg, k) * m.scale
        z = z.masked_fill(~mask, float("-inf"))
        a = torch.einsum("bkgts,bksd->bkgtd", torch.softmax(z, -1), v).reshape(1, m.H, T, m.dh)
        x = x + lin(a.transpose(1, 2).reshape(1, T, m.D).to(m.dtype), W["wo"], None, La["wo"], lora.s)
        h = m.rms(x, W["ln2"])
        g = lin(h, W["wg"], None, La["wg"], lora.s)
        u = lin(h, W["wu"], None, La["wu"], lora.s)
        return x + lin((F.silu(g) * u).to(m.dtype), W["wd"], None, La["wd"], lora.s)

    for l in range(m.L):
        x = checkpoint(layer, x, l, use_reentrant=False)
    a0, a1 = span
    logits = m.logits(x[0, a0 - 1:a1 - 1])
    return F.cross_entropy(logits.float(), ids[0, a0:a1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output directory (lora.pt and meta.json)")
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=3000)
    ap.add_argument("--weights", default=os.environ.get("WEIGHTS", str(ROOT / "weights")))
    ap.add_argument("--data", default=os.environ.get("DATA", str(ROOT / "data")))
    a = ap.parse_args()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    dev = f"cuda:{int(os.environ.get('LOCAL_RANK', rank))}"
    torch.cuda.set_device(dev)
    E = Engine(Path(a.weights) / "Qwen2.5-7B-Instruct", dev)
    m = E.m
    for W in m.layers:
        for t in W:
            W[t].requires_grad_(False)
    lora = Lora(m, a.r, a.alpha, dev, seed=D.SEED)
    opt = torch.optim.AdamW(lora.params(), lr=a.lr, weight_decay=0.0)
    scaler = torch.cuda.amp.GradScaler(init_scale=1024.0)
    rows = training_rows(a.data)
    per = len(rows) // world                                   # equal length per rank keeps the all-reduces aligned
    mine = rows[rank::world][:per]
    steps = math.ceil(len(mine) / a.accum)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * 0.5 * (
        1 + math.cos(math.pi * min(s, steps) / steps)))
    out_dir = Path(a.out)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = {k: v for k, v in vars(a).items() if k not in ("weights", "data")}
        (out_dir / "meta.json").write_text(json.dumps({**meta, "n_train": len(rows), "world": world,
                                                        "targets": TARGETS, "train_N": TRAIN_N}, indent=1))
    rng = random.Random(f"{D.SEED}-ex-{rank}")
    t0, run_loss, n_tok_skip = time.time(), 0.0, 0
    for i, row in enumerate(mine):
        ids, pos, seg, N, span = example(E, row, rng)
        if len(ids) > a.max_tokens:  # rare long MuSiQue sequences
            n_tok_skip += 1
        else:
            it = torch.tensor([ids], device=dev)
            pt = torch.tensor([pos], device=dev)
            loss = train_forward(m, lora, it, pt, mask_of(seg, N, dev), span)
            scaler.scale(loss / a.accum).backward()
            run_loss += loss.item()
        if (i + 1) % a.accum == 0 or i + 1 == len(mine):
            for p in lora.params():
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad)
                p.grad /= world
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
        if rank == 0 and (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(mine)} loss {run_loss / 50:.4f} lr {sched.get_last_lr()[0]:.2e} "
                  f"scale {scaler.get_scale():.0f} {time.time() - t0:.0f}s skipped {n_tok_skip}", flush=True)
            run_loss = 0.0
    if rank == 0:
        torch.save(lora.state(), out_dir / "lora.pt")
        print(f"saved {out_dir / 'lora.pt'}: {len(mine)} examples per rank in {time.time() - t0:.0f}s, "
              f"peak memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB, skipped {n_tok_skip}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
"""Calibration attention statistics (Table I and Sections III-A, IV-B and VI-D): exact block decoding of the 300
calibration questions with T = S = 0.6. Per round (the suffix round, then every decoding step), layer and query head it
records, for the last token of the round, the server LSE l0, the LSE ln of every device (with the APE temperature), the
norm of every device output a_n / b_n and |q|; per question the value RMS and the largest key norm of every KV head.

  python scripts/collect_attention_stats.py --N 5 --gpu 0 --out <runs>/attention_stats_n5.npz
"""
import argparse
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from airattn import data as D  # noqa: E402
from airattn.aggregation import Agg  # noqa: E402
from airattn.engine import Engine  # noqa: E402
from airattn.records import save_attention_stats  # noqa: E402


class Observer(Agg):
    """Exact aggregation that records the statistics of every round (model.Qwen2.attend calls observe)."""

    def __init__(self, L, gen):
        super().__init__([{"mode": "exact"}], L, gen)
        self.rounds = []

    def observe(self, l, qg, ml, Bl, mr, Adev, Bdev):
        if l == 0:
            self.rounds.append({k: [] for k in ("l0", "ln", "on", "qn")})
        r = self.rounds[-1]
        H = qg.shape[1] * qg.shape[2]
        l0 = (torch.log(Bl) + ml)[0].reshape(H, -1)                                      # [H, T]
        ln = (torch.log(Bdev.clamp_min(1e-38)) + mr[..., None])[0].reshape(H, Bl.shape[-1], -1)  # [H, T, N]
        on = (Adev.norm(dim=-1) / Bdev.clamp_min(1e-38))[0].reshape(H, Bl.shape[-1], -1)
        r["l0"].append(l0[:, -1])
        r["ln"].append(ln[:, -1])
        r["on"].append(on[:, -1])
        r["qn"].append(qg.norm(dim=-1)[0].reshape(H, -1)[:, -1])

    def pack(self):
        return {k: torch.stack([torch.stack(r[k]) for r in self.rounds]).half().cpu()   # [R, L, H, ...]
                for k in ("l0", "ln", "on", "qn")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--N", type=int, default=5)
    ap.add_argument("--n", type=int, default=100, help="calibration questions per dataset")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--weights", default=os.environ.get("WEIGHTS", str(ROOT / "weights")))
    ap.add_argument("--data", default=os.environ.get("DATA", str(ROOT / "data")))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    E = Engine(Path(a.weights) / "Qwen2.5-7B-Instruct", f"cuda:{a.gpu}")
    m = E.m
    rows = [r for ds in D.DATASETS for r in D.calibration(a.data, ds, a.n)]
    recs = []
    for i, row in enumerate(rows):
        dev = D.assign(row, a.N)
        pre, blks, suf = D.segments(row, dev)
        pe, be, se = E.enc(pre), [E.enc(b) for b in blks], E.enc(suf)
        pc, rem, start = E.encode_devices(pe, be, 0.6, 0.6)
        obs = Observer(m.L, torch.Generator(device=E.dev).manual_seed(0))
        E.decode_remote(pc, rem, se, start, [{"mode": "exact"}], 32, 0, agg=obs)
        rec = obs.pack()
        rec["rmsv"] = torch.stack([v.pow(2).mean((1, 2)).sqrt() for v in rem.V]).half().cpu()       # [L, Hkv]
        rec["rmax"] = torch.stack([k.norm(dim=-1).amax(-1) for k in rem.K]).half().cpu()           # [L, Hkv]
        rec.update(id=row["id"], dataset=row["dataset"], seglen=[e - s for s, e in rem.segs],
                   gold_dev=[n for n, d in enumerate(dev) if any(row["paragraphs"][j]["gold"] for j in d)])
        recs.append(rec)
        if i % 20 == 0:
            print(f"{i}/{len(rows)} {row['dataset']} rounds {rec['l0'].shape[0]}", flush=True)
    save_attention_stats(a.out, recs)
    print("done", flush=True)


if __name__ == "__main__":
    main()

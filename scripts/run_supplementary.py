# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
"""Further runs of Section VI: one channel per coherence patch (Table IV, last row), answer fusion (Table III), and
Qwen2.5-3B-Instruct (Section VI-C) with T = S selected on the calibration questions.

  python scripts/run_supplementary.py run --run e1t5 --shard 0 --n-shards 2 --gpu 0
  python scripts/run_supplementary.py select                # T = S of Qwen2.5-3B from the run q3cal

Runs (results in <runs>/<run>/shard<i>.jsonl; the run name is part of the random seed of every question):
  e1t5    N = 5, exact aggregation, AirAttn, and AirAttn with one channel per coherence patch (3a_md2@blk)
  e5c_5   N = 5, answer fusion: every device answers from its own context (prompt a with an "unknown" exit, prompt
          b with a best guess) and the server fuses the replies (long or short instruction): e5a, e5a_s, e5b, e5b_s
  q3cal   Qwen2.5-3B on the 300 calibration questions, N = 5, exact aggregation for the 16 (T, S) pairs
  q3t5    Qwen2.5-3B, N = 5, exact aggregation, AirAttn, per-bin detection and secure aggregation, with the (T, S) of
          q3cal (`select` writes it to <runs>/q3cal/selected.json)
  q3t20   the same with N = 20
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from airattn import data as D  # noqa: E402
from airattn.aggregation import Agg  # noqa: E402
from airattn.engine import Engine  # noqa: E402
from airattn.metrics import score  # noqa: E402
from airattn.model import Remote  # noqa: E402
from airattn.records import load_shards  # noqa: E402
from airattn.stats import TS_GRID as TS, select_temperature  # noqa: E402
from run_experiment import BASE, CC, EXACT, rows_of, seed_of  # noqa: E402

M7, M3 = "Qwen2.5-7B-Instruct", "Qwen2.5-3B-Instruct"
E1P = [("exact", EXACT), ("3a_md2", CC["3a_md2"]), ("3a_md2@blk", {**CC["3a_md2"], "blk": True})]
Q3T = [("exact", EXACT), ("3a_md2", CC["3a_md2"]), ("3a_md2@nd", {**CC["3a_md2"], "nd": True})] + [
    (f"3s{b}_md2", BASE[f"3s{b}_md2"]) for b in (3, 4, 5, 6, 8)]

# run name -> (model, N, questions, questions per dataset, trajectories or kind)
RUNSPEC = {
    "e1t5": (M7, 5, "test", 300, E1P),
    "e5c_5": (M7, 5, "test", 300, "fusion"),
    "q3cal": (M3, 5, "cal", 100, "cal"),
    "q3t5": (M3, 5, "test", 300, Q3T),
    "q3t20": (M3, 20, "test", 300, Q3T),
}


def rows(data_dir, N, split, n):
    if split == "cal":
        return [r for ds in D.DATASETS for r in D.calibration(data_dir, ds, n)]
    return rows_of(data_dir, N, n)


def variant_of(model, runs):
    if model == M7:
        return {"temp": 0.6, "scale": 0.6}
    sel = json.loads((Path(runs) / "q3cal" / "selected.json").read_text())
    return {"temp": sel["temp"], "scale": sel["scale"]}


def blk_question(E, row, N, trajs, cname, var):
    """run_experiment.run_question in one batch, with the channel simulator of coherence.AirSimBlk"""
    dev = D.assign(row, N)
    rec = {"id": row["id"], "dataset": row["dataset"], "type": row["type"], "answers": row["answers"], "dev": dev,
           "gold_dev": [n for n, d in enumerate(dev) if any(row["paragraphs"][i]["gold"] for i in d)]}
    t0 = time.time()
    pre, blks, suf = D.segments(row, dev)
    pe, be, se = E.enc(pre), [E.enc(b) for b in blks], E.enc(suf)
    pc, rem, start = E.encode_devices(pe, be, var["temp"], var["scale"])
    rec.update(pred={}, gen_len={}, nmse={}, nonfinite_steps={}, air_diag={})
    names = [n for n, _ in trajs]
    cfgs = [c for _, c in trajs]
    seed = seed_of(cname, row["id"], "a")
    agg = Agg(cfgs, E.m.L, torch.Generator(device=E.dev).manual_seed(seed), coherence=True)
    texts, toks, nmse = E.decode_remote(pc, rem, se, start, cfgs, 32, seed, probe=True, agg=agg)
    rec["pred"].update(zip(names, texts))
    rec["gen_len"].update(zip(names, map(len, toks)))
    rec["nmse"].update(zip(names, nmse))
    rec["nonfinite_steps"].update(zip(names, E.nonfinite))
    if agg.sim is not None:
        aan = [names[i] for i in agg.aa.tolist()]
        for k, v in agg.sim.report().items():
            rec["air_diag"].setdefault(k, {}).update(zip(aan, v))
    rec["n_suffix"], rec["seglen"] = len(se), [len(b) for b in be]
    rec["f1"], rec["em"] = {}, {}
    for k, v in rec["pred"].items():
        rec["f1"][k], rec["em"][k] = score(v, row["answers"])
    rec["sec"] = round(time.time() - t0, 2)
    return rec


SCORE_BUDGET = 1.2e7   # batch x length^2 per prefill: 28 heads x 4 bytes x 1.2e7 = 1.3 GB of fp32 scores


def gen_chunked(E, prompts, cap):
    """E.generate over consecutive chunks whose batch x (longest prompt)^2 stays within SCORE_BUDGET"""
    out, i = [], 0
    while i < len(prompts):
        j, mx = i, 0
        while j < len(prompts):
            m2 = max(mx, len(prompts[j]))
            if j > i and (j - i + 1) * (m2 + cap) ** 2 > SCORE_BUDGET:
                break
            mx, j = m2, j + 1
        out += E.generate(prompts[i:j], cap)[0]
        i = j
    return out


def fusion_question(E, row, N):
    """Answer fusion: N device replies with each of the two device prompts, then four server fusions."""
    dev = D.assign(row, N)
    rec = {"id": row["id"], "dataset": row["dataset"], "type": row["type"], "answers": row["answers"], "dev": dev,
           "gold_dev": [n for n, d in enumerate(dev) if any(row["paragraphs"][i]["gold"] for i in d)]}
    t0 = time.time()
    blks = D.blocks(row, dev)
    outs = gen_chunked(E, [E.enc(D.local_answer(row, b)) for b in blks] + [E.enc(D.local_guess(row, b)) for b in blks],
                       32)
    ra, rb = [" ".join(o.split()) for o in outs[:N]], [" ".join(o.split()) for o in outs[N:]]
    f = gen_chunked(E, [E.enc(D.fuse(row, r, short=sh)) for r in (ra, rb) for sh in (False, True)], 32)
    pred = {"e5a": f[0], "e5a_s": f[1], "e5b": f[2], "e5b_s": f[3]}
    rec.update(pred=pred, replies={"a": ra, "b": rb},
               refused={"a": [D.refused(x) for x in ra], "b": [D.refused(x) for x in rb]}, f1={}, em={})
    for k, v in pred.items():
        rec["f1"][k], rec["em"][k] = score(v, row["answers"])
    rec["sec"] = round(time.time() - t0, 2)
    return rec


@torch.no_grad()
def cal_question(E, row, N):
    """Exact aggregation for every (T, S) of the grid in one batch (one trajectory per pair)."""
    dev = D.assign(row, N)
    rec = {"id": row["id"], "dataset": row["dataset"], "answers": row["answers"], "f1": {}, "em": {}, "pred": {}}
    t0 = time.time()
    pre, blks, suf = D.segments(row, dev)
    pe, be, se = E.enc(pre), [E.enc(b) for b in blks], E.enc(suf)
    pc, rem, start = E.encode_devices(pe, be)
    r2 = Remote(rem.K, rem.V, rem.segs, torch.tensor([t for t, _ in TS], device=E.dev),
                torch.tensor([s for _, s in TS], device=E.dev))
    outs = E.decode_remote(pc, r2, se, start, [{"mode": "exact"}] * len(TS), 32, 0)[0]
    for (t, s), o in zip(TS, outs):
        k = f"g_par_1_{t}_{s}"
        rec["pred"][k] = o
        rec["f1"][k], rec["em"][k] = score(o, row["answers"])
    rec["sec"] = round(time.time() - t0, 2)
    return rec


def cmd_run(a):
    model, N, split, n, kind = RUNSPEC[a.run]
    E = Engine(Path(a.weights) / model, f"cuda:{a.gpu}")
    var = variant_of(model, a.runs) if kind not in ("fusion", "cal") else None
    out_dir = Path(a.runs) / a.run
    out = Path(a.out) if a.out else out_dir / f"shard{a.shard}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(s)["id"] for s in open(out)} if out.exists() else set()
    if not a.out:
        (out_dir / f"meta{a.shard}.json").write_text(json.dumps(
            {"run": a.run, "model": model, "N": N, "split": split, "n": n, "variant": var, "trajs": kind,
             "ts_grid": TS if kind == "cal" else None}, indent=1))
    rs = rows(a.data, N, split, n)
    mine = [r for i, r in enumerate(rs) if i % a.n_shards == a.shard]
    if a.ids:
        keep = set(a.ids.split(","))
        mine = [r for r in rs if r["id"] in keep]
    print(f"{a.run} shard {a.shard}/{a.n_shards}: {len(mine)} questions, {len(done)} done", flush=True)
    with open(out, "a") as f:
        for i, row in enumerate(mine):
            if row["id"] in done:
                continue
            with torch.no_grad():
                rec = (fusion_question(E, row, N) if kind == "fusion" else cal_question(E, row, N) if kind == "cal"
                       else blk_question(E, row, N, kind, a.run, var))
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 0:
                print(f"{i}/{len(mine)} {row['dataset']} {rec['sec']}s", flush=True)
    print("done", flush=True)


def cmd_select(a):
    res = select_temperature(load_shards(Path(a.runs) / "q3cal"))
    (Path(a.runs) / "q3cal" / "selected.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--run", required=True, choices=sorted(RUNSPEC))
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--n-shards", type=int, default=1)
    r.add_argument("--gpu", type=int, default=0)
    r.add_argument("--ids", default="", help="comma-separated question ids: run only these (spot checks)")
    r.add_argument("--out", default="", help="output file instead of <runs>/<run>/shard<i>.jsonl")
    s = sub.add_parser("select")
    for p in (r, s):
        p.add_argument("--weights", default=os.environ.get("WEIGHTS", str(ROOT / "weights")),
                       help="directory that holds Qwen2.5-7B-Instruct and Qwen2.5-3B-Instruct")
        p.add_argument("--data", default=os.environ.get("DATA", str(ROOT / "data")))
        p.add_argument("--runs", default=os.environ.get("RUNS", str(ROOT / "runs")))
    a = ap.parse_args()
    {"run": cmd_run, "select": cmd_select}[a.cmd](a)


if __name__ == "__main__":
    main()

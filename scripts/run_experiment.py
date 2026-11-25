# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
"""The runs behind Tables II to V and Figs. 3 to 5: one configuration on one shard of the test questions, one JSON line
per question in <runs>/<config>/shard<i>.jsonl.

  python scripts/run_experiment.py --config c4t5 --shard 0 --n-shards 3 --gpu 0

A configuration fixes N, the number of test questions per dataset and the trajectory set, i.e. the aggregation
configurations that are decoded for every question. The name of the configuration is part of the random seed of every
question (seed_of), which draws the channels, the estimation errors, the residual phases and the noise, so the names are
those of the runs behind the paper (see the README for what each one holds). All trajectories of a configuration are
decoded in the same batches as in those runs, including the reference trajectories that the paper does not report,
because the random draws of every over-the-air trajectory depend on the batch.
"""
import argparse
import json
import os
import sys
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from airattn import data as D  # noqa: E402
from airattn.engine import Engine  # noqa: E402
from airattn.metrics import score  # noqa: E402

MODEL = "Qwen2.5-7B-Instruct"
NL = 28                                   # layers of Qwen2.5-7B

# channel of the reference trajectory 2r_ref: four server antennas, one device antenna
REF_CHANNEL = {"snr_db": 20, "M": 4, "Lp": 4, "theta": 0.1, "fade": "static", "iq": True, "q8": True}
# channel of the paper (Section VI-A): one server antenna, 20 dB, Lp = 4, sigma_phi = 0.1 rad, static over the answer,
# I/Q packing, 8-bit downlink queries; CHANNEL_MD2 adds two device antennas with maximum-ratio transmission
CHANNEL = {**REF_CHANNEL, "M": 1}
CHANNEL_MD2 = {**CHANNEL, "Md": 2}


def ref_cfg(scheme, **kw):
    return {"mode": "aa", "scheme": scheme, **REF_CHANNEL, **kw}


def one_rx(scheme, **kw):
    return {"mode": "aa", "scheme": scheme, **CHANNEL, **kw}


def md2(scheme, **kw):
    return {"mode": "aa", "scheme": scheme, **CHANNEL_MD2, **kw}


EXACT = {"mode": "exact"}                                 # exact aggregation
EXACT_Q8 = {"mode": "exact", "q8": True}                  # exact aggregation of the statistics of 8-bit queries
CLOSED = {"mode": "exact", "layers": []}                  # no device cache in any layer

# AirAttn (3a) with Md = 2, 4, 1 device antennas, and secure aggregation (3s) with b bits per entry
BASE = {"3a_md2": md2("3a", gth=0.0), "3a_md4": md2("3a", gth=0.0, Md=4), "3a_md1": one_rx("3a", gth=0.0)}
BASE.update({f"3s{b}_md2": md2("3s", bits=b) for b in (3, 4, 5, 6, 8, 10, 12)})
# AirAttn with the scaling coded at the upper edges of the devices' own bins (cons) and channel draws shared by the
# configurations of a question (paired): the protocol of the paper (Section III-B)
CC = {k: {**v, "cons": True, "paired": True} for k, v in BASE.items() if k.startswith("3a")}


def trajectories(name):
    """The trajectory set `name` of a configuration: a list of (trajectory name, aggregation configuration)."""
    c = BASE["3a_md2"]
    last = list(range(NL // 2, NL))
    if name in ("sa", "sa_full"):  # runs v4t*: secure aggregation and the exact sums of its run (Section VI-C)
        base = [("exact", EXACT), ("exact_q8", EXACT_Q8)] + [(k, BASE[k]) for k in ("3a_md2", "3a_md4", "3a_md1")]
        sa = [(f"3s{b}_md2", BASE[f"3s{b}_md2"]) for b in (3, 4, 5, 6, 8, 10, 12)]
        # reference trajectories (not reported): two exchanges with per-device powers, 4-bit digital upload
        refs = [("2r_ref", ref_cfg("2r")), ("dig4_ref", {"mode": "digital", "bits": 4, "q8": True})]
        if name == "sa":
            return base + sa + refs
        return base + sa + refs + [(f"3a_md2@snr{x}", {**c, "snr_db": x}) for x in (10, 30)] + [
            ("3a_md2@Lp1", {**c, "Lp": 1}), ("3a_md2@th0.3", {**c, "theta": 0.3})]
    if name == "sa_n50":
        return [("exact", EXACT)] + [(k, BASE[k]) for k in ("3a_md2", "3a_md1", "3s8_md2", "3s12_md2")]
    if name == "variants":  # N = 5: scale-acquisition baselines, and the variants that the run c5 replaces
        out = [("exact", EXACT), ("exact_q8", EXACT_Q8), ("closed", CLOSED)]
        for md in (1, 2, 4):
            k = f"3a_md{md}"
            out += [(k, BASE[k])] + [(f"{k}@snr{x}", {**BASE[k], "snr_db": x}) for x in (0, 5, 10, 15, 25, 30)]
        out += [(f"3a_md2@Lp{lp}", {**c, "Lp": lp}) for lp in (1, 2, 16, None)]
        out += [(f"3a_md2@th{t}", {**c, "theta": t}) for t in (0.0, 0.05, 0.2, 0.3)]
        out += [("3a_md2@perre", {**c, "perre": True}), ("3a_md2@pam", {**c, "iq": False}),
                ("3a_md2@step", {**c, "fade": "step"})]
        # remote access in the second half of the layers only (not reported)
        out += [("lay_last", {"mode": "exact", "q8": True, "layers": last}), ("3a_md2@last", {**c, "layers": last})]
        # scale acquisition without the anonymous scale exchange (Table III): 1R, Bound, PM, Local
        out += [("1r2", md2("1r", mu=1.0, pif=0.0, levels=2, kd=4.0)), ("bound", md2("bound")), ("pm", md2("pm")),
                ("local_m2", md2("local", mu=2.0))]
        return out
    if name == "relevance":  # 1R and Local referenced at the relevance level l0 / S, headroom grid (Table III)
        return ([("exact", EXACT)]
                + [(f"1r2_rel_m{mu:g}", md2("1r", mu=mu, pif=0.0, levels=2, kd=4.0, rel=True)) for mu in (1.0, 2.0)]
                + [(f"local_rel_m{mu:g}", md2("local", mu=mu, rel=True)) for mu in (2.0, 4.0, 8.0)])
    if name == "closed_book":  # closed book from the question only (Tables III and V), with exact aggregation alongside
        return [("exact", EXACT), ("closed_q", {**CLOSED, "qonly": True})]
    if name in ("gain_base", "gain"):  # denominator gain: ideal estimates and no phase error, the noise alone acts
        ideal = {**(c if name == "gain_base" else CC["3a_md2"]), "Lp": None, "theta": 0.0}
        return ([("exact", EXACT)] + [(f"3a_md2@ideal10_g{g}", {**ideal, "snr_db": 10, "gexp": g})
                                      for g in (0.0, 0.125, 0.25, 0.375, 0.5)]
                + [(f"3a_md2@ideal20_g{g}", {**ideal, "snr_db": 20, "gexp": g}) for g in (0.0, 0.25)])
    if name in ("airattn", "airattn_q8", "airattn_n50"):  # Table II and Fig. 4
        keys = ("3a_md2", "3a_md1") if name == "airattn_n50" else ("3a_md2", "3a_md4", "3a_md1")
        return ([("exact", EXACT)] + ([("exact_q8", EXACT_Q8)] if name == "airattn_q8" else [])
                + [(k, CC[k]) for k in keys])
    if name == "channel_variants":  # Fig. 5(a) and Table IV
        cp = CC["3a_md2"]
        out = [("exact", EXACT), ("exact_q8", EXACT_Q8)]
        for md in (1, 2, 4):
            k = f"3a_md{md}"
            out += [(k, CC[k])] + [(f"{k}@snr{x}", {**CC[k], "snr_db": x}) for x in (0, 5, 10, 15, 25, 30)]
        out += [(f"3a_md2@Lp{lp}", {**cp, "Lp": lp}) for lp in (1, 2, 16, None)]
        out += [(f"3a_md2@th{t}", {**cp, "theta": t}) for t in (0.0, 0.05, 0.2, 0.3)]
        return out + [("3a_md2@perre", {**cp, "perre": True}), ("3a_md2@pam", {**cp, "iq": False}),
                      ("3a_md2@step", {**cp, "fade": "step"})]
    if name == "fine_tuned":  # Table V
        return [("exact", EXACT), ("3a_md2", CC["3a_md2"])]
    if name == "per_bin":  # Table II, per-bin column: per-bin detection against the reading without bin errors
        cp = CC["3a_md2"]
        return [("exact", EXACT), ("3a_md2", cp), ("3a_md2@nd", {**cp, "nd": True}),
                ("3a_md2@snr10", {**cp, "snr_db": 10}), ("3a_md2@nd@snr10", {**cp, "nd": True, "snr_db": 10})]
    if name == "snr":  # Fig. 5(a): exact and the 21 SNR trajectories of channel_variants
        out = [("exact", EXACT)]
        for md in (1, 2, 4):
            k = f"3a_md{md}"
            out += [(k, CC[k])] + [(f"{k}@snr{x}", {**CC[k], "snr_db": x}) for x in (0, 5, 10, 15, 25, 30)]
        return out
    if name == "sa_low_bits":  # secure aggregation at N = 50 with 3 to 8 bits, to select b*
        return [("exact", EXACT)] + [(f"3s{b}_md2", BASE[f"3s{b}_md2"]) for b in (3, 4, 5, 6, 8)]
    if name == "fine_tuned_sa":  # block encoding fine-tuned with LoRA (T = S = 1), same channel (Table V)
        return ([("exact", EXACT), ("exact_q8", EXACT_Q8), ("closed", CLOSED)]
                + [(k, BASE[k]) for k in ("3a_md2", "3a_md1", "3a_md4")]
                + [(f"3s{b}_md2", BASE[f"3s{b}_md2"]) for b in (3, 4, 5, 6, 8)])
    raise ValueError(name)


TF = dict(temp=0.6, scale=0.6)                           # training-free block encoding, T = S = 0.6
FT = dict(temp=1.0, scale=1.0, lora="lora_r16")         # fine-tuned block encoding, T = S = 1
CONFIGS = {
    # first channel draw: secure aggregation and the exact sums of its run
    "v4t2": dict(N=2, n=300, traj="sa", **TF), "v4t5": dict(N=5, n=300, traj="sa_full", **TF),
    "v4t10": dict(N=10, n=300, traj="sa", **TF), "v4t20": dict(N=20, n=300, traj="sa", **TF),
    "v4t50": dict(N=50, n=300, traj="sa_n50", **TF),
    # first channel draw of AirAttn with the protocol of the paper
    "c4t2": dict(N=2, n=300, traj="airattn", **TF), "c4t5": dict(N=5, n=300, traj="airattn_q8", **TF),
    "c4t10": dict(N=10, n=300, traj="airattn", **TF), "c4t20": dict(N=20, n=300, traj="airattn", **TF),
    "c4t50": dict(N=50, n=300, traj="airattn_n50", **TF),
    # second and third channel draws (the seed differs by the configuration name)
    "r1t2": dict(N=2, n=300, traj="airattn", **TF), "r1t5": dict(N=5, n=300, traj="airattn_q8", **TF),
    "r1t10": dict(N=10, n=300, traj="airattn", **TF), "r1t20": dict(N=20, n=300, traj="airattn", **TF),
    "r1t50": dict(N=50, n=300, traj="airattn_n50", **TF),
    "r2t2": dict(N=2, n=300, traj="airattn", **TF), "r2t5": dict(N=5, n=300, traj="airattn_q8", **TF),
    "r2t10": dict(N=10, n=300, traj="airattn", **TF), "r2t20": dict(N=20, n=300, traj="airattn", **TF),
    "r2t50": dict(N=50, n=300, traj="airattn_n50", **TF),
    "s50": dict(N=50, n=300, traj="sa_low_bits", **TF),
    # per-bin detection
    "cn2": dict(N=2, n=300, traj="per_bin", **TF), "cn5": dict(N=5, n=300, traj="per_bin", **TF),
    "cn10": dict(N=10, n=300, traj="per_bin", **TF), "cn20": dict(N=20, n=300, traj="per_bin", **TF),
    "cn50": dict(N=50, n=300, traj="per_bin", **TF),
    # N = 5: scale acquisition, channel variants, SNR (three draws: c5, r1s5, r2s5)
    "x5": dict(N=5, n=300, traj="variants", **TF), "c5": dict(N=5, n=300, traj="channel_variants", **TF),
    "r1s5": dict(N=5, n=300, traj="snr", **TF), "r2s5": dict(N=5, n=300, traj="snr", **TF),
    "x5b": dict(N=5, n=300, traj="relevance", **TF),
    "xq0": dict(N=5, n=300, traj="closed_book", **TF), "xq1": dict(N=5, n=300, traj="closed_book", **FT),
    # denominator gain, 100 questions per dataset
    "xg": dict(N=5, n=100, traj="gain_base", **TF), "cg": dict(N=5, n=100, traj="gain", **TF),
    # fine-tuned block encoding
    "xl2": dict(N=2, n=300, traj="fine_tuned_sa", **FT), "xl5": dict(N=5, n=300, traj="fine_tuned_sa", **FT),
    "xl10": dict(N=10, n=300, traj="fine_tuned_sa", **FT), "xl20": dict(N=20, n=300, traj="fine_tuned_sa", **FT),
    "cl2": dict(N=2, n=300, traj="fine_tuned", **FT), "cl5": dict(N=5, n=300, traj="fine_tuned", **FT),
    "cl10": dict(N=10, n=300, traj="fine_tuned", **FT), "cl20": dict(N=20, n=300, traj="fine_tuned", **FT),
}


def seed_of(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode())


def rows_of(data_dir, N, n):
    """The first n test questions of every dataset, padded with passages of other questions when N exceeds their
    passages."""
    rows = []
    for ds in D.DATASETS:
        sel = D.test_questions(data_dir, ds)[:n]
        if N > D.NPARA[ds]:
            pool = D.load_pool(data_dir, ds)
            sel = [D.pad(r, pool, N) for r in sel]
        rows += sel
    return rows


def run_question(E, row, N, trajs, cname, temp, scale):
    dev = D.assign(row, N)
    rec = {"id": row["id"], "dataset": row["dataset"], "type": row["type"], "answers": row["answers"], "dev": dev,
           "gold_dev": [n for n, d in enumerate(dev) if any(row["paragraphs"][i]["gold"] for i in d)]}
    t0 = time.time()
    pre, blks, suf = D.segments(row, dev)
    pe, be, se = E.enc(pre), [E.enc(b) for b in blks], E.enc(suf)
    pc, rem, start = E.encode_devices(pe, be, temp, scale)
    # two decoding batches: the single-exchange baselines that tend to produce garbage (never stopping before 32
    # tokens) are decoded apart, so they do not hold the others to 32 steps; each batch has its own seed
    slow = lambda c: c.get("mode") == "aa" and c["scheme"] in ("1r", "bound", "pm", "local")
    # closed book from the question only (qonly): the suffix follows the prefix directly, so it does not depend on N
    qo = [t for t in trajs if t[1].get("qonly")]
    trajs = [t for t in trajs if not t[1].get("qonly")]
    rec.update(pred={}, gen_len={}, nmse={}, nonfinite_steps={}, air_diag={})
    for part, group in (("a", [t for t in trajs if not slow(t[1])]), ("b", [t for t in trajs if slow(t[1])]),
                        ("q", qo)):
        if not group:
            continue
        names = [n for n, _ in group]
        texts, toks, nmse = E.decode_remote(pc, rem, se, len(pe) if part == "q" else start, [c for _, c in group],
                                            32, seed_of(cname, row["id"], part), probe=True)
        rec["pred"].update(zip(names, texts))
        rec["gen_len"].update(zip(names, map(len, toks)))
        rec["nmse"].update(zip(names, nmse))
        rec["nonfinite_steps"].update(zip(names, E.nonfinite))
        if E.last_agg.sim is not None:
            aan = [names[i] for i in E.last_agg.aa.tolist()]
            for k, v in E.last_agg.sim.report().items():
                rec["air_diag"].setdefault(k, {}).update(zip(aan, v))
    rec["n_suffix"], rec["seglen"] = len(se), [len(b) for b in be]
    rec["f1"], rec["em"] = {}, {}
    for k, v in rec["pred"].items():
        rec["f1"][k], rec["em"][k] = score(v, row["answers"])
    rec["sec"] = round(time.time() - t0, 2)
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, choices=sorted(CONFIGS))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--weights", default=os.environ.get("WEIGHTS", str(ROOT / "weights")),
                    help="directory that holds Qwen2.5-7B-Instruct")
    ap.add_argument("--data", default=os.environ.get("DATA", str(ROOT / "data")),
                    help="directory of the converted questions (scripts/prepare_data.py)")
    ap.add_argument("--runs", default=os.environ.get("RUNS", str(ROOT / "runs")),
                    help="output root (also holds lora_r16/lora.pt of scripts/finetune_lora.py)")
    ap.add_argument("--ids", default="", help="comma-separated question ids: run only these (spot checks)")
    ap.add_argument("--out", default="", help="output file instead of <runs>/<config>/shard<i>.jsonl")
    a = ap.parse_args()
    cfg = CONFIGS[a.config]
    runs = Path(a.runs)
    trajs = trajectories(cfg["traj"])
    lora = runs / cfg["lora"] / "lora.pt" if cfg.get("lora") else None
    E = Engine(Path(a.weights) / MODEL, f"cuda:{a.gpu}", lora=lora)
    out_dir = runs / a.config
    out = Path(a.out) if a.out else out_dir / f"shard{a.shard}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(s)["id"] for s in open(out)} if out.exists() else set()
    if not a.out:
        (out_dir / "meta.json").write_text(json.dumps({"config": a.config, "cfg": cfg, "model": MODEL,
                                                        "trajs": trajs}, indent=1))
    rows = rows_of(a.data, cfg["N"], cfg["n"])
    mine = [r for i, r in enumerate(rows) if i % a.n_shards == a.shard]
    if a.ids:
        keep = set(a.ids.split(","))
        mine = [r for r in rows if r["id"] in keep]
    print(f"config {a.config} shard {a.shard}/{a.n_shards}: {len(mine)} questions, {len(done)} done, "
          f"{len(trajs)} trajectories", flush=True)
    with open(out, "a") as f:
        for i, row in enumerate(mine):
            if row["id"] in done:
                continue
            rec = run_question(E, row, cfg["N"], trajs, a.config, cfg["temp"], cfg["scale"])
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 0:
                print(f"{i}/{len(mine)} {row['dataset']} {rec['sec']}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()

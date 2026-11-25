# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
"""Shared by paper_numbers.py and figures.py, so that the text, the tables and the figures use the same computations.

The results are read from paper_results/ (RESULTS=<dir> reads another directory: either the layout of paper_results/
or the run directories <runs>/<run id>/shard*.jsonl written by the run scripts, with the attention statistics in
<runs>/attention_stats_n5.npz and <runs>/attention_stats_n10.npz, and the LoRA metadata in <runs>/lora_r16/meta.json).

How the runs combine:
  RERUN  the AirAttn and exact trajectories of a run are replaced by those of the run with the protocol of the paper
         (scaling coded at the devices' own bin edges, channel draws shared by the configurations); the exact sums of
         the base run are kept as "exact_sa" for the bits b* of its secure aggregation
  REAL   Table II, Fig. 4 and Fig. 5(a) average three independent channel draws per question
"""
import json
import math
import os
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from airattn import latency as LAT  # noqa: E402
from airattn.records import load_attention_stats, load_records  # noqa: E402
from airattn.stats import BOOT, DATASETS, SEED, boot2, boot_diff, by_ds, macro, rmean  # noqa: E402,F401

RESULTS = Path(os.environ.get("RESULTS", HERE.parent / "paper_results"))
NS = (2, 5, 10, 20)
SA_BITS = (3, 4, 5, 6, 8, 10, 12)

# run id -> folder of paper_results/
FOLDERS = {
    **{f"v4t{N}": f"secure_aggregation_n{N}" for N in (2, 5, 10, 20, 50)},
    "s50": "secure_aggregation_n50_low_bits",
    **{f"c4t{N}": f"airattn_n{N}_draw1" for N in (2, 5, 10, 20, 50)},
    **{f"r1t{N}": f"airattn_n{N}_draw2" for N in (2, 5, 10, 20, 50)},
    **{f"r2t{N}": f"airattn_n{N}_draw3" for N in (2, 5, 10, 20, 50)},
    **{f"cn{N}": f"per_bin_detection_n{N}" for N in (2, 5, 10, 20, 50)},
    "x5": "scale_acquisition_n5", "x5b": "scale_acquisition_relevance_n5",
    "c5": "channel_variants_n5_draw1", "r1s5": "snr_n5_draw2", "r2s5": "snr_n5_draw3",
    "xq0": "closed_book_training_free", "xq1": "closed_book_fine_tuned",
    "xg": "denominator_gain_base", "cg": "denominator_gain",
    **{f"xl{N}": f"fine_tuned_sa_n{N}" for N in NS},
    **{f"cl{N}": f"fine_tuned_airattn_n{N}" for N in NS},
    "e1t5": "coherence_patch_n5", "e5c_5": "answer_fusion_n5",
    "q3cal": "qwen3b_calibration", "q3t5": "qwen3b_n5", "q3t20": "qwen3b_n20",
}


def _path(run):
    p = RESULTS / FOLDERS.get(run, run)
    return p if (p / "records.jsonl.gz").exists() else RESULTS / run


def have(run):
    p = _path(run)
    return (p / "records.jsonl.gz").exists() or any(p.glob("shard*.jsonl"))


def load(run):
    return load_records(_path(run))


def attention_stats(N):
    for p in (RESULTS / "attention_stats" / f"n{N}.npz", RESULTS / f"attention_stats_n{N}.npz"):
        if p.exists():
            return load_attention_stats(p)
    raise FileNotFoundError(f"attention statistics for N = {N}")


def lora_meta():
    for p in (RESULTS / "lora" / "meta.json", RESULTS / "lora_r16" / "meta.json"):
        if p.exists():
            return json.loads(p.read_text())
    return None


RERUN = {**{f"v4t{N}": f"c4t{N}" for N in (2, 5, 10, 20, 50)}, "x5": "c5", "xg": "cg", **{f"xl{N}": f"cl{N}" for N in NS}}
REAL = {**{f"v4t{N}": [f"r1t{N}", f"r2t{N}"] for N in (2, 5, 10, 20, 50)}, "x5": ["r1s5", "r2s5"]}


def recs_of(name):
    """Records of a run with the trajectories of its rerun (RERUN) in place."""
    recs = load(name)
    new = RERUN.get(name)
    if not new or not have(new):
        return recs
    fresh = {r["id"]: r for r in load(new)}
    if any(r["id"] not in fresh for r in recs):                       # rerun not complete
        return recs
    for r in recs:
        f = fresh[r["id"]]
        keys = set(f["f1"])
        r["f1"]["exact_sa"] = r["f1"]["exact"]
        for fld, val in f.items():
            if fld == "air_diag":
                for met, d in val.items():
                    r["air_diag"].setdefault(met, {}).update({k: v for k, v in d.items() if k in keys})
            elif isinstance(val, dict) and isinstance(r.get(fld), dict):
                r[fld].update({k: v for k, v in val.items() if k in keys})
    return recs


def reals_of(name):
    """Records of the run (with its rerun) and of its further channel draws (REAL), aligned by question id."""
    base = recs_of(name)
    out, ids = [base], [r["id"] for r in base]
    for extra in REAL.get(name, []):
        if not have(extra):
            continue
        recs = {r["id"]: r for r in load(extra)}
        if all(i in recs for i in ids):
            out.append([recs[i] for i in ids])
    return out


def undet_share(recs, k):
    """share of questions with an undetected device in some round (mass-weighted undetected share > 0)"""
    return sum(1 for r in recs if r["air_diag"].get("unseen", {}).get(k, 0) > 1e-9) / len(recs)


def unseen_split(recs, k="3a_md1"):
    """share of questions with an undetected device (%) and their F1 loss to exact aggregation (%)"""
    bad = [r for r in recs if r["air_diag"].get("unseen", {}).get(k, 0) > 1e-9]
    loss = 100 * sum(r["f1"]["exact"] - r["f1"][k] for r in bad) / max(len(bad), 1)
    return 100 * len(bad) / len(recs), loss


def x5_merged():
    """Records of x5 (with the rerun c5) with the relevance-referenced baselines of x5b and the closed book of xq0
    (same 900 questions) merged in by question id (Table III)."""
    recs = recs_of("x5")
    for run, keys in (("x5b", None), ("xq0", ("closed_q",))):
        if have(run):
            extra = {r["id"]: r for r in recs_of(run)}
            for r in recs:
                r["f1"].update({k: v for k, v in extra[r["id"]]["f1"].items() if k != "exact" and (keys is None or k in keys)})
    return recs


def closed_key(g):
    """the closed book from the question only (xq0) once it is merged, else the closed book of x5"""
    return "closed_q" if "closed_q" in g[next(iter(g))][0]["f1"] else "closed"


ONE_R = ("1r2", "1r2_rel_m1", "1r2_rel_m2")                     # Table III: the best of these (x5, x5b)
LOCAL = ("local_m2", "local_rel_m2", "local_rel_m4", "local_rel_m8")


def best_of(g, keys):
    keys = [k for k in keys if k in g[next(iter(g))][0]["f1"]]
    return max(keys, key=lambda k: macro(g, k))


def variant_of(k):
    """reference and headroom of a 1R or Local key, for the note of Table III"""
    ref = "$\\ell^\\star$" if "_rel" in k else "$\\ell_0$"
    mu = k.rsplit("_m", 1)[1] if "_m" in k else "1"
    return f"{ref} with $\\mu={mu}$"


def bstar(g):
    """bits b* of the cheapest secure aggregation within 1% of the exact aggregation of its own run"""
    keys = g["hotpotqa"][0]["f1"]
    ex = "exact_sa" if "exact_sa" in keys else "exact"
    for b in SA_BITS:
        k = f"3s{b}_md2"
        if k in keys and macro(g, ex) - macro(g, k) <= 1.0:
            return b
    return 12


def ovf(recs, k):
    """fraction p_o of the rounds with a further exchange"""
    v = [r["air_diag"]["lev1"][k] for r in recs if r.get("air_diag") and k in r["air_diag"].get("lev1", {})]
    return sum(v) / len(v) if v else 0.0


def summary():
    """Per N: macro F1 (mean over the channel draws), losses to exact aggregation (two-level bootstrap for AirAttn
    with Md = 1, 2, 4), b* of secure aggregation, further-exchange fractions, shares of questions with an undetected
    device, and the AirAttn latency at 100 and 20 MHz."""
    out = {}
    for N in (2, 5, 10, 20, 50):
        name = f"v4t{N}"
        if not have(name):
            continue
        reals = reals_of(name)
        recs = reals[0]
        g = by_ds(recs)
        keys = list(recs[0]["f1"])
        need = {"3a_md1", "3a_md2", "3a_md4"}
        mf = lambda k: rmean(reals, lambda rr: macro(by_ds(rr), k), k)
        s = {"n": len(recs), "R": len(reals), "f1": {k: mf(k) for k in keys}, "loss": {}}
        for k in keys:
            if k == "exact":
                continue
            if k in need:
                s["loss"][k] = boot2(reals, "exact", k)
            elif k.startswith("3s"):                       # secure aggregation against the exact sums of its run
                s["loss"][k] = (macro(g, "exact") - macro(g, k),) * 3
            else:
                s["loss"][k] = (mf("exact") - mf(k),) * 3
        s["bstar"] = bstar(g)
        s["ovf"] = {k: rmean(reals, lambda rr: ovf(rr, k), k) for k in keys}
        s["undet"] = {k: rmean(reals, lambda rr: undet_share(rr, k), k) for k in sorted(need) if k in keys}
        s["sa"] = N in NS
        if N == 50 and have("s50"):                       # secure aggregation at N = 50 in its own run
            r50 = load("s50")
            g50 = by_ds(r50)
            b50 = next((b for b in (3, 4, 5, 6, 8) if macro(g50, "exact") - macro(g50, f"3s{b}_md2") <= 1.0), None)
            s["b50"] = b50
            if b50 is not None:
                s["bstar"], s["sa"] = b50, True
                s["ovf"][f"3s{b50}_md2"] = ovf(r50, f"3s{b50}_md2")
            else:
                s["sa"] = True
        for bw in (20, 100):
            s[f"lat_air_{bw}"] = LAT.airattn_token(bw, s["ovf"]["3a_md2"])
        out[N] = s
    return out


def sa_latency(S):
    """Per N: the per-token latency of SA at 100 and 20 MHz with its upload choice, its further-exchange fraction, and
    the REs per token of SA and AirAttn at 100 MHz (Table II and Fig. 3)."""
    Ns = [N for N in (2, 5, 10, 20, 50) if N in S and S[N]["sa"]]
    out = {}
    for N in Ns:
        o = S[N]["ovf"].get(f"3s{S[N]['bstar']}_md2", S[N]["ovf"]["3a_md2"])
        d = {"ovf_sa": o}
        for bw in (100, 20):
            d[f"lat_{bw}"], d[f"choice_{bw}"] = LAT.sa_token(N, bw, S[N]["bstar"], o)
        d["re_sa"] = LAT.sa_res_per_token(N, S[N]["bstar"], o) / 1e3
        d["re_air"] = LAT.airattn_res_per_token(100, S[N]["ovf"]["3a_md2"]) / 1e3
        out[N] = d
    return out


def ci_fmt(t, bold=False):
    """a loss with its 95% interval (l, lo, hi), as in the tables"""
    l, lo, hi = t
    c = f"{l:+.2f} ({lo:+.2f}, {hi:+.2f})".replace("+", "$+$").replace("-", "$-$")
    return f"\\textbf{{{c}}}" if bold else c


def ci_cell(g, k, bold=False):
    """loss of k to exact aggregation with its paired-bootstrap 95% interval, as in the tables"""
    return ci_fmt(boot_diff(g, "exact", k), bold)


def signed(x):
    return f"{x:+.2f}".replace("+", "$+$").replace("-", "$-$")


def nd_stats():
    """Per N: losses of the reading without bin errors and of the per-bin detection to the exact aggregation of the
    same run at 20 and 10 dB, the paired difference between both readings, and the shares of blocks whose offset moves
    up or down and of rounds whose scaling moves, under the per-bin detection."""
    out = {}
    for N in (2, 5, 10, 20, 50):
        if not have(f"cn{N}"):
            continue
        recs = recs_of(f"cn{N}")
        g = by_ds(recs)
        L = {k: boot_diff(g, "exact", k) for k in ("3a_md2", "3a_md2@nd", "3a_md2@snr10", "3a_md2@nd@snr10")}
        d20, d10 = boot_diff(g, "3a_md2", "3a_md2@nd"), boot_diff(g, "3a_md2@snr10", "3a_md2@nd@snr10")
        up = lambda key, k: sum(r["air_diag"][key][k] for r in recs) / len(recs)
        rates = {key: {k: up(key, k) for k in ("3a_md2@nd", "3a_md2@nd@snr10")}
                 for key in ("nd_up", "nd_down", "nd_eta_up", "nd_eta_down", "nd_eta_empty")}
        lev = {k: up("lev1", k) for k in ("3a_md2", "3a_md2@nd", "3a_md2@snr10", "3a_md2@nd@snr10")}
        out[N] = dict(loss=L, d20=d20, d10=d10, rates=rates, lev1=lev, exact=macro(g, "exact"))
    return out


def gain_measured():
    """Fig. 5(b), measured: layer-mean NMSE (dB) of the merged attention of every trajectory of the gain runs."""
    recs = recs_of("xg")
    keys = [k for k in recs[0]["nmse"] if k != "exact"]
    meas = {}
    for k in keys:
        v = [sum(r["nmse"][k]) / len(r["nmse"][k]) for r in recs]
        meas[k] = 10 * math.log10(sum(v) / len(v))
    return meas


def snr_losses():
    """Fig. 5(a): loss of AirAttn with Md = 1, 2, 4 at N = 5 versus the SNR, with the two-level intervals."""
    reals = reals_of("x5")
    snr = (0, 5, 10, 15, 20, 25, 30)
    out = {"snr": snr, "R": len(reals)}
    for md in (1, 2, 4):
        k = f"3a_md{md}"
        st = [boot2(reals, "exact", k if x == 20 else f"{k}@snr{x}") for x in snr]
        out[md] = [t[0] for t in st]
        out[f"ci{md}"] = st
    return out


def median_den_snr(S):
    """median denominator SNR (dB) of AirAttn over the pooled channel draws, per N"""
    med = {}
    for N in S:
        v = sorted(r["air_diag"]["snr_db"]["3a_md2"] for rr in reals_of(f"v4t{N}") for r in rr)
        med[N] = v[len(v) // 2]
    return med

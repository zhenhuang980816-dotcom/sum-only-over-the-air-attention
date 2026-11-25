# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
"""Every number of the paper with its location, and the rows of Tables I to V as LaTeX, from paper_results/.

  python paper_tools/paper_numbers.py                       # numbers by section, then the table rows
  python paper_tools/paper_numbers.py --json numbers.json --tables tables.tex

Each number is printed as in the paper, with a label, its location and its kind: "result" (measured in the runs),
"analytic" (a closed form of Sections III to V), "selection" (a choice made on the results, e.g. T = S of Qwen2.5-3B)
or "check" (a statement of the text, printed with the values behind it).
"""
import argparse
import json
import math
import sys
from collections import OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_common as P  # noqa: E402
from airattn import analysis as A  # noqa: E402
from airattn import latency as LAT  # noqa: E402
from airattn.calibration import (further_exchange_moves, gain_prediction, gain_statistics, identification,  # noqa: E402
                                 scale_statistics)
from airattn.stats import select_temperature  # noqa: E402

NUM = []
TABLES = OrderedDict()


def put(label, value, where, raw=None, kind="result"):
    NUM.append({"label": label, "value": value, "where": where, "raw": raw, "kind": kind})


def f2(x):
    return f"{x:.2f}"


def f1(x):
    return f"{x:.1f}"


def sig2(x):
    """two significant digits, for the values the text gives as "about"""
    return f"{float(f'{x:.2g}'):g}"


def table_rows(name, rows):
    TABLES[name] = rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", default="", help="also write the numbers and the table rows as JSON")
    ap.add_argument("--tables", default="", help="also write the rows of Tables I to V to this file")
    a = ap.parse_args()

    # ---------------- Table I and the calibration statistics ----------------
    st5, st10 = P.attention_stats(5), P.attention_stats(10)
    i5, i10 = identification(st5), identification(st10)
    table_rows("I", [f"Per-device, all heads & {f1(i5['top1_all'])} & {i5['auc_all']:.3f} & {f1(i10['top1_all'])} & "
                     f"{i10['auc_all']:.3f} \\\\",
                     f"Per-device, 16 best heads & {f1(i5['top1_best16'])} & {i5['auc_best16']:.3f} & "
                     f"{f1(i10['top1_best16'])} & {i10['auc_best16']:.3f} \\\\",
                     f"\\textbf{{Sums only (AirAttn)}} & \\textbf{{{f1(i5['chance'])}}} & \\textbf{{0.500}} & "
                     f"\\textbf{{{f1(i10['chance'])}}} & \\textbf{{0.500}} \\\\"])
    for N, r in ((5, i5), (10, i10)):
        put(f"leak_top1_all_n{N}", f1(r["top1_all"]), "Table I; VI-B" if N == 5 else "Table I", r["top1_all"])
        put(f"leak_auc_all_n{N}", f"{r['auc_all']:.3f}", "Table I", r["auc_all"])
        put(f"leak_top1_best16_n{N}", f1(r["top1_best16"]), "Table I; VI-B" + ("; I-A" if N == 5 else ""),
            r["top1_best16"])
        put(f"leak_auc_best16_n{N}", f"{r['auc_best16']:.3f}", "Table I", r["auc_best16"])
        put(f"chance_heldout_n{N}", f1(r["chance_heldout"]), "Table I note; VI-B" + ("; I-A and footnote 1" if N == 5
                                                                                   else ""), r["chance_heldout"])
        put(f"chance_all_n{N}", f1(r["chance"]), "Table I, AirAttn row (Theorem 1(b))", r["chance"])
        put(f"leak_questions_n{N}", str(r["questions"]), "Table I (questions with evidence on some but not all devices)",
            r["questions"], kind="check")
    put("evidence_devices_heldout_n5", f"{i5['evidence_devices_heldout'][0]} to {i5['evidence_devices_heldout'][1]}",
        "footnote 1 (\"two to four of the five devices\")", None, kind="check")
    put("auc_sum_only", "0.500", "Table I, AirAttn row", 0.5, kind="analytic")

    ss = scale_statistics(st5)
    put("rel_lo", f1(ss["rel_lo"]), "III-A 1)", ss["rel_lo"])
    put("rel_hi", f1(ss["rel_hi"]), "III-A 1)", ss["rel_hi"])
    put("p5_miss4", f1(ss["p5_miss4"]), "VI-D", ss["p5_miss4"])
    put("local_over2", f"{ss['local_over2']:.0f}", "VI-D", ss["local_over2"])
    put("bound_gap", f1(ss["bound_gap"]), "VI-D", ss["bound_gap"])
    gs = gain_statistics(st5)
    put("gain_median_x", f1(gs["median_x"]), "IV-B", gs["median_x"])
    put("sqrt_dh", f1(gs["sqrt_dh"]), "IV-B", gs["sqrt_dh"], kind="analytic")
    put("gain_excess_quarter", f2(gs["excess_median_quarter"]), "IV-B", gs["excess_median_quarter"])
    put("gain_excess_one", f2(gs["excess_median_one"]), "IV-B", gs["excess_median_one"])
    for N, st in ((5, st5), (10, st10)):
        mv = further_exchange_moves(st)
        put(f"further_exchange_moves_n{N}",
            f"{mv['more_than_one_move_up'] + mv['more_than_one_move_down']} of {mv['further_up'] + mv['further_down']}",
            "III-A 4) (\"one move resolves every further exchange\"; last token of every round)", mv, kind="check")

    # ---------------- Table II, Fig. 3 and the numbers of VI-C ----------------
    S = P.summary()
    SA = P.sa_latency(S)
    nd = P.nd_stats()
    rows = []
    for N in (2, 5, 10, 20, 50):
        s = S[N]
        l, lo, hi = s["loss"]["3a_md2"]
        rows.append(" & ".join([f"{N}", f2(s["f1"]["exact"]), f2(s["f1"]["3a_md2"]),
                                f"{l:+.2f} ({lo:+.2f}, {hi:+.2f})".replace("+", "$+$").replace("-", "$-$"),
                                P.signed(nd[N]["loss"]["3a_md2@nd"][0]), f"{s['bstar']}",
                                f2(1e3 * SA[N]["lat_100"]), f"\\textbf{{{f2(1e3 * s['lat_air_100'])}}}",
                                f2(1e3 * SA[N]["lat_20"]), f"\\textbf{{{f2(1e3 * s['lat_air_20'])}}}"]) + " \\\\")
        put(f"exact_n{N}", f2(s["f1"]["exact"]), "Table II" + ("; Table V; VI-F" if N in (5, 20) else
                                                               "; Table V" if N in P.NS else ""), s["f1"]["exact"])
        put(f"airattn_n{N}", f2(s["f1"]["3a_md2"]), "Table II", s["f1"]["3a_md2"])
        for j, w in enumerate(("", "_lo", "_hi")):
            put(f"loss_airattn_n{N}{w}", f"{s['loss']['3a_md2'][j]:+.2f}", "Table II", s["loss"]["3a_md2"][j])
        put(f"loss_perbin_n{N}", f"{nd[N]['loss']['3a_md2@nd'][0]:+.2f}", "Table II", nd[N]["loss"]["3a_md2@nd"][0])
        put(f"bstar_n{N}", f"{s['bstar']}", "Table II", s["bstar"], kind="selection")
        for bw in (100, 20):
            put(f"lat_sa_n{N}_{bw}", f2(1e3 * SA[N][f"lat_{bw}"]), "Table II" + (
                "; abstract; I-B; VI-C; VII" if (N, bw) == (50, 100) else "; I-A" if (N, bw) == (2, 100) else
                "; VI-C" if (N, bw) == (50, 20) else ""), 1e3 * SA[N][f"lat_{bw}"])
            put(f"lat_airattn_n{N}_{bw}", f2(1e3 * s[f"lat_air_{bw}"]), "Table II" + (
                "; abstract; I-B; VI-C; VII" if (N, bw) == (50, 100) else "; VI-C" if (N, bw) == (50, 20) else ""),
                1e3 * s[f"lat_air_{bw}"])
            put(f"sa_upload_n{N}_{bw}", SA[N][f"choice_{bw}"], "Table II (upload of SA with the smallest latency)",
                None, kind="check")
    table_rows("II", rows)
    lmax = max(max(S[N]["loss"]["3a_md2"][0] for N in S), 0)
    put("loss_max_airattn", f2(lmax), "abstract; I-B; VI-C; VII", lmax)
    put("ci_contains_zero", str(all(S[N]["loss"]["3a_md2"][1] <= 0 <= S[N]["loss"]["3a_md2"][2] for N in S)),
        "VI-C (\"every 95% interval containing zero\")", None, kind="check")
    put("draws", ", ".join(f"N={N}: {S[N]['R']}" for N in S), "VI-A (three independent draws)", None, kind="check")
    med = P.median_den_snr(S)
    put("den_snr_min", f1(min(med.values())), "VI-C", min(med.values()))
    put("den_snr_max", f1(max(med.values())), "VI-C", max(med.values()))
    lnd = [nd[N]["loss"]["3a_md2@nd"][0] for N in nd]
    put("loss_perbin_max", f2(max(lnd)), "VI-C", max(lnd))
    for key, lab in (("nd_up", "offset_up_n5"), ("nd_down", "offset_down_n5")):
        v = 100 * nd[5]["rates"][key]["3a_md2@nd"]
        put(lab, f1(v), "VI-C", v)
    po = {N: 100 * S[N]["ovf"]["3a_md2"] for N in S}
    pos = {N: 100 * SA[N]["ovf_sa"] for N in SA}
    put("po_airattn_min", f1(min(po.values())), "V-A; VI-C (Fig. 3)", min(po.values()))
    put("po_airattn_max", f1(max(po.values())), "V-A; VI-C (Fig. 3)", max(po.values()))
    put("po_sa_min", f1(min(pos.values())), "VI-C (Fig. 3)", min(pos.values()))
    put("po_sa_max", f1(max(pos.values())), "VI-C (Fig. 3)", max(pos.values()))
    for bw in (100, 20):
        red = 100 * (1 - S[50][f"lat_air_{bw}"] / SA[50][f"lat_{bw}"])
        put(f"reduction_n50_{bw}", f1(red), "VI-C", red)
        put(f"faster_every_n_{bw}", str(all(S[N][f"lat_air_{bw}"] < SA[N][f"lat_{bw}"] for N in SA)),
            "VI-C (\"faster at every N and both bandwidths\")", None, kind="check")
        g = SA[50][f"lat_{bw}"] / SA[2][f"lat_{bw}"]
        put(f"sa_growth_{bw}", f1(g), "VI-C (Fig. 3(a))", g)
    put("re_airattn", sig2(SA[5]["re_air"]), "VI-C (Fig. 3(b), \"about 320 thousand\")", SA[5]["re_air"])
    dl = LAT.L * LAT.H * (LAT.DH * LAT.QBITS + LAT.RBITS) / LAT.DL_SE      # REs of the queries and references
    put("re_downlink_share", f2(dl / (1e3 * SA[5]["re_air"])), "VI-C (Fig. 3(b), \"about two thirds\")",
        dl / (1e3 * SA[5]["re_air"]), kind="check")
    put("re_sa_n2", sig2(SA[2]["re_sa"]), "VI-C (Fig. 3(b), \"about 340 thousand\")", SA[2]["re_sa"])
    put("re_sa_n50", sig2(SA[50]["re_sa"]), "VI-C (Fig. 3(b), \"about 2500 thousand\")", SA[50]["re_sa"])
    put("uplink_exchanges", str(2 * LAT.L), "I-A (two exchanges per layer)", 2 * LAT.L, kind="analytic")

    # Qwen2.5-3B (VI-C)
    sel = select_temperature(P.load("q3cal"))
    put("qwen3b_T", f"{sel['temp']:g}", "VI-C (T = S selected on the calibration questions)", sel["temp"],
        kind="selection")
    put("qwen3b_S", f"{sel['scale']:g}", "VI-C", sel["scale"], kind="selection")
    for N in (5, 20):
        l3 = P.boot_diff(P.by_ds(P.load(f"q3t{N}")), "exact", "3a_md2")
        put(f"qwen3b_loss_n{N}", f2(l3[0]), "VI-C", l3[0])

    # ---------------- Table III and VI-D ----------------
    g = P.by_ds(P.x5_merged())
    ex = P.macro(g, "exact")
    k1, kl = P.best_of(g, P.ONE_R), P.best_of(g, P.LOCAL)
    H, LP = LAT.H, LAT.LP
    sum_re, scale_re = 65 * H + LP, 65 * H + 160
    # answer fusion: the best of its four prompt pairs, against the same exact aggregation (that of c5) as every row
    fusion = {r["id"]: r for r in P.load("e5c_5")}
    keys = ("e5a", "e5a_s", "e5b", "e5b_s")
    assert set(fusion) == {r["id"] for d in P.DATASETS for r in g[d]}, "question ids differ"
    for d in P.DATASETS:
        for r in g[d]:
            for k in keys:
                r["f1"]["ref_" + k] = fusion[r["id"]]["f1"][k]
    kf = "ref_" + max(keys, key=lambda k: P.macro(g, "ref_" + k))
    out = []
    for name, x, nre, k in (("Closed book", "0", 0, P.closed_key(g)), ("Answer fusion", "0", 0, kf),
                            ("Local", "1", sum_re, kl), ("Bound", "1", sum_re, "bound"), ("PM", "2", sum_re + H, "pm"),
                            ("1R", "1", 2 * 65 * H + H + LP, k1), ("\\textbf{AirAttn}", "2", scale_re + sum_re, "3a_md2")):
        f, t = P.macro(g, k), P.boot_diff(g, "exact", k)
        out.append(" & ".join([name, x, f"{nre}", f"\\textbf{{{f2(f)}}}" if k == "3a_md2" else f2(f),
                               P.ci_fmt(t)]) + " \\\\")
        lab = {"Closed book": "closed", "Answer fusion": "fusion", "Local": "local", "Bound": "bound", "PM": "pm",
               "1R": "one_r"}.get(name, "airattn")
        put(f"scale_f1_{lab}", f2(f), "Table III", f)
        for j, w in enumerate(("", "_lo", "_hi")):
            put(f"scale_loss_{lab}{w}", f"{t[j]:+.2f}", "Table III", t[j])
        put(f"scale_re_{lab}", f"{nre}", "Table III" + ("; VI-D" if lab in ("one_r", "airattn") else ""), nre,
            kind="analytic")
    table_rows("III", out + ["\\midrule", f"Exact & & & {f2(ex)} & \\\\"])
    put("scale_exact", f2(ex), "Table III; Table IV; VI-D", ex)
    put("one_r_variant", P.variant_of(k1), "Table III note", None, kind="selection")
    put("local_variant", P.variant_of(kl), "Table III note", None, kind="selection")
    put("fusion_variant", kf[4:], "VI-A (best prompts of answer fusion)", None, kind="selection")
    put("one_r_loss", f1(ex - P.macro(g, k1)), "I-A; VI-D", ex - P.macro(g, k1))
    put("local_loss", f1(ex - P.macro(g, kl)), "VI-D", ex - P.macro(g, kl))
    for k in ("bound", "pm"):
        put(f"{k}_f1_text", f1(P.macro(g, k)), "VI-D (\"an F1 of 0.0%\")", P.macro(g, k))
    ev = [len(r["gold_dev"]) for r in P.load("c4t5")]
    put("evidence_devices_test_n5", f"{min(ev)} to {max(ev)}", "VI-D (\"two to four devices\")", None, kind="check")

    # ---------------- Table IV and VI-E ----------------
    gr = P.by_ds(P.recs_of("x5"))
    exr = P.macro(gr, "exact")
    spec = [("Default ($L_{\\rm p}=4$, $\\sigma_\\phi=0.1$ rad)", "3a_md2"), None,
            ("$L_{\\rm p}=1$", "3a_md2@Lp1"), ("$L_{\\rm p}=2$", "3a_md2@Lp2"), ("$L_{\\rm p}=16$", "3a_md2@Lp16"),
            ("Ideal estimates", "3a_md2@LpNone"), None,
            ("$\\sigma_\\phi=0$", "3a_md2@th0.0"), ("$\\sigma_\\phi=0.05$ rad", "3a_md2@th0.05"),
            ("$\\sigma_\\phi=0.2$ rad", "3a_md2@th0.2"), ("$\\sigma_\\phi=0.3$ rad", "3a_md2@th0.3"), None,
            ("Phase error per RE", "3a_md2@perre"), ("One real per RE (PAM)", "3a_md2@pam"),
            ("Channel redrawn per token", "3a_md2@step")]
    body, loss_r = [], {}
    for row in spec:
        if row is None:
            body.append("\\midrule")
            continue
        f, t = P.macro(gr, row[1]), P.boot_diff(gr, "exact", row[1])
        body.append(f"{row[0]} & {f2(f)} & {P.ci_fmt(t)} \\\\")
        loss_r[row[1]] = t[0]
        put(f"robust_f1_{row[1]}", f2(f), "Table IV", f)
        for j, w in enumerate(("", "_lo", "_hi")):
            put(f"robust_loss_{row[1]}{w}", f"{t[j]:+.2f}", "Table IV", t[j])
    # one channel per coherence patch: a separate run, against its own exact aggregation (table note)
    ge = P.by_ds(P.load("e1t5"))
    fb, tb = P.macro(ge, "3a_md2@blk"), P.boot_diff(ge, "exact", "3a_md2@blk")
    body.append(f"One channel per coherence patch & {f2(fb)} & {P.ci_fmt(tb)} \\\\")
    loss_r["3a_md2@blk"] = tb[0]
    put("robust_f1_blk", f2(fb), "Table IV", fb)
    for j, w in enumerate(("", "_lo", "_hi")):
        put(f"robust_loss_blk{w}", f"{tb[j]:+.2f}", "Table IV", tb[j])
    put("robust_exact_blk_run", f2(P.macro(ge, "exact")), "Table IV note", P.macro(ge, "exact"))
    table_rows("IV", body + ["\\midrule", f"Exact & {f2(exr)} & \\\\"])
    put("loss_ideal_estimates", f2(loss_r["3a_md2@LpNone"]), "VI-E", loss_r["3a_md2@LpNone"])
    m = max(loss_r[k] for k in ("3a_md2", "3a_md2@th0.0", "3a_md2@th0.05", "3a_md2@th0.2"))
    put("loss_phase_upto_02", f2(m), "VI-E (residual phases up to 0.2 rad)", m)
    m = max(loss_r[k] for k in ("3a_md2@perre", "3a_md2@pam", "3a_md2@step", "3a_md2@blk"))
    put("loss_variants_max", f2(m), "VI-E (per-RE phase, PAM, redrawn channel, coherence patch)", m)
    m = max(loss_r[k] for k in ("3a_md2", "3a_md2@Lp2", "3a_md2@Lp16", "3a_md2@LpNone", "3a_md2@th0.0",
                                "3a_md2@th0.05", "3a_md2@th0.2"))
    put("loss_two_pilots_phase_02", f2(m), "VI-E (at least two pilots, phases up to 0.2 rad)", m)

    # Fig. 4
    for md in (1, 2, 4):
        for N in P.NS:
            put(f"fig4a_loss_md{md}_n{N}", f2(S[N]["loss"][f"3a_md{md}"][0]), "Fig. 4(a)", S[N]["loss"][f"3a_md{md}"][0],
                kind="check")
    m24 = max(S[N]["loss"][k][0] for N in P.NS for k in ("3a_md2", "3a_md4"))
    put("loss_max_md2_md4", f2(m24), "VI-E (\"below 1%\")", m24, kind="check")
    m1 = min(S[N]["loss"]["3a_md1"][0] for N in P.NS)
    put("loss_min_md1", f2(m1), "VI-E (\"above 1%\")", m1, kind="check")
    for N in P.NS:
        for md in (1, 2, 4):
            v = 100 * S[N]["undet"][f"3a_md{md}"]
            put(f"undet_md{md}_n{N}", f1(v) if md == 1 else f2(v), "Fig. 4(b)" + (
                "; VI-E (\"about 6%\")" if (md, N) == (1, 2) else "; VI-E (\"about 45%\")" if (md, N) == (1, 20)
                else ""), v, kind="result" if md == 1 and N in (2, 5, 20) else "check")
    put("undet_md1_n2_about", f"{100 * S[2]['undet']['3a_md1']:.0f}", "VI-E (\"about 6%\")",
        100 * S[2]["undet"]["3a_md1"])
    put("undet_md1_n20_about", sig2(100 * S[20]["undet"]["3a_md1"]), "VI-E (\"about 45%\")",
        100 * S[20]["undet"]["3a_md1"])
    put("undet_md2_max", f2(max(100 * S[N]["undet"]["3a_md2"] for N in P.NS)), "VI-E (\"below 1% up to N=20\")",
        None, kind="check")
    put("undet_md4_all_zero", str(all(S[N]["undet"]["3a_md4"] == 0 for N in P.NS)),
        "VI-E (\"no device is undetected at any N\")", None, kind="check")
    r5, r20 = P.reals_of("v4t5"), P.reals_of("v4t20")
    q5 = P.rmean(r5, lambda rr: P.unseen_split(rr)[0])
    put("unseen_q_md1_n5", f1(q5), "I-A; VI-E", q5)
    for N, rr in ((5, r5), (20, r20)):
        v = P.rmean(rr, lambda x: P.unseen_split(x)[1])
        put(f"unseen_loss_md1_n{N}", f1(v), "VI-E" + ("; I-A" if N == 5 else ""), v)

    # Fig. 5
    snr = P.snr_losses()
    for md in (1, 2, 4):
        for x, v in zip(snr["snr"], snr[md]):
            put(f"fig5a_loss_md{md}_{x}db", f2(v), "Fig. 5(a)" if x >= 10 else "not drawn (below 10 dB)", v,
                kind="check")
    hi15 = max(v for md in (2, 4) for x, v in zip(snr["snr"], snr[md]) if x >= 15)
    put("loss_max_md24_from15db", f2(hi15), "VI-E (\"below 1% from 15 dB on\")", hi15, kind="check")
    meas = P.gain_measured()
    pred = gain_prediction(st5)
    rel = lambda k: meas[f"3a_md2@ideal{k}"] - meas[f"3a_md2@ideal{k.split('_')[0]}_g0.25"]
    put("gain_meas_one", f2(rel("10_g0.0")), "VI-E (Fig. 5(b))", rel("10_g0.0"))
    put("gain_pred_one", f2(pred[0.0]), "VI-E (Fig. 5(b))", pred[0.0])
    for gx in (0.0, 0.125, 0.25, 0.375, 0.5):
        put(f"fig5b_meas_g{gx}", f2(rel(f"10_g{gx}")), "Fig. 5(b)", rel(f"10_g{gx}"), kind="check")
        put(f"fig5b_pred_g{gx}", f2(pred[gx]), "Fig. 5(b)", pred[gx], kind="check")

    # ---------------- Table V and VI-F ----------------
    rows, bdiff, ftl = [], [], []
    for N in P.NS:
        gl = P.by_ds(P.recs_of(f"xl{N}"))
        exk = "exact_sa" if "exact_sa" in gl["hotpotqa"][0]["f1"] else "exact"
        b = next((b for b in (3, 4, 5, 6, 8) if P.macro(gl, exk) - P.macro(gl, f"3s{b}_md2") <= 1.0), 8)
        t = P.boot_diff(gl, "exact", "3a_md2")
        rows.append(" & ".join([f"{N}", f2(S[N]["f1"]["exact"]), f2(P.macro(gl, "exact")), f2(P.macro(gl, "3a_md2")),
                                P.ci_fmt(t), f"{b}"]) + " \\\\")
        put(f"ft_exact_n{N}", f2(P.macro(gl, "exact")), "Table V" + ("; VI-F" if N in (5, 20) else ""),
            P.macro(gl, "exact"))
        put(f"ft_airattn_n{N}", f2(P.macro(gl, "3a_md2")), "Table V", P.macro(gl, "3a_md2"))
        for j, w in enumerate(("", "_lo", "_hi")):
            put(f"ft_loss_n{N}{w}", f"{t[j]:+.2f}", "Table V", t[j])
        put(f"ft_bstar_n{N}", f"{b}", "Table V", b, kind="selection")
        bdiff.append(b - S[N]["bstar"])
        ftl.append(P.macro(gl, "exact") - P.macro(gl, "3a_md2"))
    c0, c1 = (P.macro(P.by_ds(P.recs_of(r)), "closed_q") for r in ("xq0", "xq1"))
    table_rows("V", rows + ["\\midrule", f"Closed book & {f2(c0)} & {f2(c1)} & & & \\\\"])
    put("closed_training_free", f2(c0), "Table III; Table V; VI-F", c0)
    put("closed_fine_tuned", f2(c1), "Table V; VI-F", c1)
    put("ft_loss_max", f2(max(max(ftl), 0)), "VI-F", max(max(ftl), 0))
    put("ft_extra_bits_max", str(max(bdiff)), "VI-F (\"at most one more bit per entry\")", max(bdiff), kind="check")
    lm = P.lora_meta()
    if lm:
        put("lora_train_questions", f"{lm['n_train'] / 1e3:.1f}", "VI-F (thousand training questions)", lm["n_train"])
        put("lora_rank", str(lm["r"]), "VI-F", lm["r"], kind="check")

    # ---------------- closed forms of Sections III to V ----------------
    pf, pm = A.p_false_alarm(), A.p_miss()
    put("p_false_alarm", f"{100 * pf:.0f}", "III-C (p_f, about 5%)", 100 * pf, kind="analytic")
    put("p_miss", f1(100 * pm), "III-C (p_m); VI-C", 100 * pm, kind="analytic")
    put("run_extension", f1(100 * (1 - (1 - pf) ** 2)), "III-C; VI-C", 100 * (1 - (1 - pf) ** 2), kind="analytic")
    put("half_db_amplitude", f"{10 ** (0.5 / 20):.3f}", "III-C; IV-C", 10 ** (0.5 / 20), kind="analytic")
    for md in (2, 1):
        put(f"weak_detected_md{md}", f2(100 * A.p_weak_detected(md)), "III-C", 100 * A.p_weak_detected(md),
            kind="analytic")
    put("lambda_bound_n20", f"{A.lambda_bound(20, 0.6) * 1e3:.1f}", "III-A 3) (x 10^-3)", A.lambda_bound(20, 0.6),
        kind="analytic")
    put("phase_leak_01", f"{100 * math.sin(0.1):.0f}", "IV-A (sin 0.1, %)", 100 * math.sin(0.1), kind="analytic")
    put("db_per_nat", f2(20 * math.log10(math.e)), "IV-B", 20 * math.log10(math.e), kind="analytic")
    for kap, lab in ((math.exp(0.5), "nat"), (10 ** (0.5 / 20), "db")):
        put(f"prop1b_{lab}", f1(100 * A.prop1_ratio_bound(kap)), "IV-C", 100 * A.prop1_ratio_bound(kap),
            kind="analytic")
    put("prop1c_nat", f"{A.prop1_weight_bound(0.6, 0.5):.3f}", "IV-C", A.prop1_weight_bound(0.6, 0.5),
        kind="analytic")
    put("prop1c_db", f"{A.prop1_weight_bound(0.6, math.log(10 ** (0.5 / 20))):.3f}", "IV-C",
        A.prop1_weight_bound(0.6, math.log(10 ** (0.5 / 20))), kind="analytic")
    put("pu_md1_20db", f2(100 * A.p_undetected(1)), "I-B; IV-C; VI-E", 100 * A.p_undetected(1), kind="analytic")
    put("pu_md2_20db", f"{100 * A.p_undetected(2):.3f}", "I-B; IV-C", 100 * A.p_undetected(2), kind="analytic")
    put("pu_md2_10db", f2(100 * A.p_undetected(2, 10.0)), "VI-E", 100 * A.p_undetected(2, 10.0), kind="analytic")
    put("pany_md1_n5", f1(100 * A.p_any_undetected(1, 5)), "IV-C; VI-E", 100 * A.p_any_undetected(1, 5),
        kind="analytic")
    put("pany_md2_n5", f2(100 * A.p_any_undetected(2, 5)), "IV-C", 100 * A.p_any_undetected(2, 5), kind="analytic")

    # ---------------- output ----------------
    for n in NUM:
        raw = n["raw"]
        rs = "" if raw is None or isinstance(raw, dict) else f"  [{raw!r}]"
        print(f"{n['label']:34s} {n['value']:>16s}  {n['kind']:9s} {n['where']}{rs}")
    for name, rows in TABLES.items():
        print(f"\n% Table {name}")
        print("\n".join(rows))
    if a.json:
        Path(a.json).write_text(json.dumps({"numbers": NUM, "tables": TABLES}, indent=1, default=str))
    if a.tables:
        Path(a.tables).write_text("".join(f"% Table {k}\n" + "\n".join(v) + "\n" for k, v in TABLES.items()))


if __name__ == "__main__":
    main()

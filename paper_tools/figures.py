# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
"""Figs. 3 to 5 of the paper as six panels (PDF and 600-dpi EPS) in FIGDIR (default paper_tools/figures/).

  python paper_tools/figures.py            # latency_a, latency_b (Fig. 3), antenna_a, antenna_b (Fig. 4),
                                           # robust_a, robust_b (Fig. 5)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_common as P  # noqa: E402
import paper_style as style  # noqa: E402
from airattn.analysis import p_undetected  # noqa: E402
from airattn.calibration import gain_prediction  # noqa: E402

C = style.COLORS


def fig_latency(S, SA):
    """Fig. 3: (a) per-token latency of AirAttn (eq. (26)) and of SA (eq. (27), the faster of the orthogonal and the
    zero-forcing uploads at a four-antenna server) versus N at 100 and 20 MHz, (b) REs per token at 100 MHz."""
    from matplotlib.lines import Line2D
    Ns = [N for N in (2, 5, 10, 20, 50) if N in SA]
    style.setup()
    fa, a = style.panel()
    for bw, ls in ((100, "-"), (20, "--")):
        a.plot(Ns, [1e3 * SA[N][f"lat_{bw}"] for N in Ns], ls, color=C["sa"], marker="D", mfc="white")
        a.plot(Ns, [1e3 * S[N][f"lat_air_{bw}"] for N in Ns], ls, color=C["ours"], marker="o", mfc=C["ours"])
    style.logx(a, Ns)
    a.set_yscale("log")
    a.set_ylim(5, 1e4)
    a.set_xlabel("Number of devices $N$")
    a.set_ylabel("Per-token latency (ms)")
    hs = [Line2D([], [], color=C["ours"], marker="o", mfc=C["ours"]), Line2D([], [], color=C["sa"], marker="D", mfc="white"),
          Line2D([], [], color="#000000", ls="-"), Line2D([], [], color="#000000", ls="--")]
    a.legend(hs, ["AirAttn", "Secure aggregation", "100 MHz", "20 MHz"], loc="upper left", fontsize=6.5)
    fb, b = style.panel()
    b.plot(Ns, [SA[N]["re_sa"] for N in Ns], "-", color=C["sa"], marker="D", mfc="white", label="Secure aggregation")
    b.plot(Ns, [SA[N]["re_air"] for N in Ns], "-", color=C["ours"], marker="o", mfc=C["ours"], label="AirAttn")
    style.logx(b, Ns)
    b.set_ylim(0, 4000)
    b.set_xlabel("Number of devices $N$")
    b.set_ylabel("REs per token (thousands)")
    b.legend(loc="upper left")
    style.save_panels([fa, fb], "latency", 3.487, 1.55)


def fig_antenna(S):
    """Fig. 4: (a) F1 loss to exact aggregation versus N for Md = 1, 2, 4 with the two-level 95% intervals over three
    channel draws, (b) share of questions with an undetected device, measured and by eq. (25)."""
    from matplotlib.lines import Line2D
    style.setup()
    Ns = [N for N in P.NS if N in S]
    fa, a = style.panel()
    for md, col, mk, dx in ((1, C["md1"], "^", 0.95), (2, C["ours"], "o", 1.0), (4, C["md4"], "s", 1.05)):
        k = f"3a_md{md}"
        y = np.array([S[N]["loss"][k][0] for N in Ns])
        lo = np.array([S[N]["loss"][k][1] for N in Ns])
        hi = np.array([S[N]["loss"][k][2] for N in Ns])
        a.errorbar(np.array(Ns) * dx, y, yerr=[y - lo, hi - y], color=col, marker=mk, mfc=col if md == 2 else "white",
                   ms=3, lw=1.0, capsize=1.5, elinewidth=0.6, label=f"$M_{{\\rm d}}={md}$")
    a.axhline(0, color="#000000", lw=0.5)
    style.logx(a, Ns, (1.7, 23))
    a.set_ylim(None, 4.0)
    a.set_xlabel("Number of devices $N$")
    a.set_ylabel("F1 loss to exact (%)")
    a.legend(loc="upper center", ncol=3, fontsize=6.5, handlelength=0.8, columnspacing=0.4, handletextpad=0.3, borderpad=0.3)
    fb, b = style.panel()
    xs = np.array([2, 3, 5, 7, 10, 14, 20])
    floor = 0.02                                          # every measured share lies above it
    for md, col, mk, txt in ((1, C["md1"], "^", (2.1, 17.0)), (2, C["ours"], "o", (2.6, 0.42))):
        b.plot(xs, [100 * (1 - (1 - p_undetected(md)) ** N) for N in xs], "-", color=col, lw=0.8)
        meas = [100 * S[N]["undet"][f"3a_md{md}"] for N in Ns]
        assert min(meas) >= floor, meas
        b.plot(Ns, [max(m, floor) for m in meas], "none", marker=mk, mec=col, mfc=col if md == 2 else "white", ms=3.2)
        b.text(*txt, f"$M_{{\\rm d}}={md}$", color=col, fontsize=6, ha="left", va="center")
    b.legend([Line2D([], [], color="#000000", lw=0.8), Line2D([], [], color="#000000", ls="none", marker="o",
                                                               mfc="white", ms=3.2)],
             ["Analysis", "Measured"], loc="center right", bbox_to_anchor=(1.0, 0.58), fontsize=6.5)
    style.logx(b, Ns, (1.7, 23))
    b.set_yscale("log")
    b.set_ylim(floor * 0.8, 100)
    b.set_xlabel("Number of devices $N$")
    b.set_ylabel("Questions with an\nundetected device (%)")
    style.save_panels([fa, fb], "antenna", 3.487, 1.55)


def fig_robust(snr, meas, pred):
    """Fig. 5: (a) F1 loss versus the SNR at N = 5 for Md = 1, 2, 4 with the two-level 95% intervals over three channel
    draws (drawn from 10 dB on), (b) injected error (NMSE of the merged attention against exact sums) versus the
    denominator gain at 10 dB with ideal estimates and no phase error, measured on 100 questions per dataset (runs xg
    and cg), against eq. (23) on the calibration statistics."""
    style.setup()
    shown = np.array([x >= 10 for x in snr["snr"]])
    fa, a = style.panel()
    for md, col, mk, dx in ((1, C["md1"], "^", -0.6), (2, C["ours"], "o", 0.0), (4, C["md4"], "s", 0.6)):
        st = snr[f"ci{md}"]
        y = np.array([t[0] for t in st])
        lo, hi = y - np.array([t[1] for t in st]), np.array([t[2] for t in st]) - y
        a.errorbar(np.array(snr["snr"])[shown] + dx, y[shown], yerr=[lo[shown], hi[shown]],
                   color=col, marker=mk, mfc=col if md == 2 else "white", ms=3, lw=1.0, capsize=1.5, elinewidth=0.6,
                   label=f"$M_{{\\rm d}}={md}$")
    a.axhline(0, color="#000000", lw=0.5)
    a.set_xlabel("SNR $\\rho$ (dB)")
    a.set_ylabel("F1 loss to exact (%)")
    a.legend(loc="upper right")
    fb, b = style.panel()
    gx = (0.0, 0.125, 0.25, 0.375, 0.5)
    ym = [meas[f"3a_md2@ideal10_g{x}"] - meas["3a_md2@ideal10_g0.25"] for x in gx]
    b.plot(range(5), [pred[x] for x in gx], "--", color="#000000", lw=0.8, label="Analysis")
    b.plot(range(5), ym, "none", marker="o", mec=C["ours"], mfc=C["ours"], ms=3.2, label="Measured")
    b.set_xticks(range(5))
    b.set_xticklabels(["$1$", "$d_{\\rm h}^{1/8}$", "$d_{\\rm h}^{1/4}$", "$d_{\\rm h}^{3/8}$", "$d_{\\rm h}^{1/2}$"])
    b.set_xlabel("Denominator gain $\\gamma$")
    b.set_ylabel("Error relative to\n$\\gamma=d_{\\rm h}^{1/4}$ (dB)")
    b.set_ylim(-0.6, 5.2)
    b.legend(loc="upper center", fontsize=6.5)
    style.save_panels([fa, fb], "robust", 3.487, 1.55)


def main():
    S = P.summary()
    fig_latency(S, P.sa_latency(S))
    fig_antenna(S)
    fig_robust(P.snr_losses(), P.gain_measured(), gain_prediction(P.attention_stats(5)))
    print(f"figures written to {style.FIG}")


if __name__ == "__main__":
    main()

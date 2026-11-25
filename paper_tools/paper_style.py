# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
"""Matplotlib style of the result figures: panels of a 3.5 in column, Times New Roman at 7 pt, saved as PDF and as
600-dpi EPS (FIGDIR, default paper_tools/figures/)."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIG = os.environ.get("FIGDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures"))
COLORS = {"ours": "#B2182B", "sa": "#2166AC", "exact": "#000000", "closed": "#7F7F7F", "md1": "#B8860B", "md4": "#1B7837"}


def setup():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times"], "mathtext.fontset": "stix",
        "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "legend.fontsize": 6.5, "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5, "axes.linewidth": 0.5, "lines.linewidth": 1.0, "lines.markersize": 3,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
        "grid.linewidth": 0.3, "grid.color": "#D9D9D9", "legend.frameon": True, "legend.handlelength": 1.6,
        "legend.framealpha": 1.0, "legend.edgecolor": "#A6A6A6", "legend.fancybox": False,
        "legend.borderpad": 0.3, "patch.linewidth": 0.4,
        "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.grid": True,
    })


def panel(width=1.7, height=1.5):
    """one panel of a multi-panel figure as its own matplotlib figure; save_panels() sets its final size"""
    fig = plt.figure(figsize=(width, height))
    return fig, fig.add_subplot(111)


def save_panels(figs, name, total, height, gap=0.06, pad=0.02):
    """Save the panels of figure `name` as <name>_a, <name>_b, ... (PDF and 600-dpi EPS) without labels, which LaTeX
    adds with \\subfloat. The panels get one axes size and the same vertical margins, so that their axes line up when
    set side by side at their natural size, and with gaps of `gap` inches they fill `total` inches. Each panel keeps
    the horizontal margins that its own tick and axis labels need."""
    import numpy as np
    for _ in range(3):                                   # the margins settle once the tick labels stop changing
        need = []
        for f in figs:
            f.canvas.draw()
            r = f.canvas.get_renderer()
            tb = f.get_tightbbox(r)
            ab = f.axes[0].get_window_extent(r).transformed(f.dpi_scale_trans.inverted())
            need.append((ab.x0 - tb.x0, tb.x1 - ab.x1, ab.y0 - tb.y0, tb.y1 - ab.y1))
        need = np.maximum(np.array(need), 0.0) + pad
        bottom, top = need[:, 2].max(), need[:, 3].max()
        aw = (total - gap * (len(figs) - 1) - need[:, :2].sum()) / len(figs)
        for f, (left, right, _, _) in zip(figs, need):
            w = left + aw + right
            f.set_size_inches(w, height)
            f.axes[0].set_position([left / w, bottom / height, aw / w, (height - bottom - top) / height])
    os.makedirs(FIG, exist_ok=True)
    for f, tag in zip(figs, "abcdefgh"):
        for ext in ("pdf", "eps"):
            f.savefig(os.path.join(FIG, f"{name}_{tag}.{ext}"))
        plt.close(f)
    return (need[0, 0] + total - need[-1, 1]) / 2


def logx(ax, ticks, lim=None):
    """logarithmic x axis with plain tick labels at the given values, no minor labels, limits around the ticks"""
    from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter, NullLocator
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in ticks]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(*(lim or (min(ticks) * 0.9, max(ticks) * 1.1)))

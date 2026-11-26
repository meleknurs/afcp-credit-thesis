"""Reproduce the data figures of the thesis from the data sets and the aggregated result tables.

Figures 4.1-4.3 and E.1-E.3 (exploratory data analysis) are drawn from the raw data files in data/.
Figures 6.2-6.4 and A.1-A.3 (results) are drawn from the aggregated tables in
thesis_experiments/results/v2/tables/, which aggregate.py writes from the tracked result files.
Figures 5.1 (pipeline) and 6.1 (chapter structure) are diagrams and are not produced here.

Usage (from the repository root):
    python thesis_experiments/v2/figures/make_thesis_figures.py [--out DIR] [--only 4.1,6.2,...]

Default output directory: docs/figures/thesis/. File names: fig_4_1.png, fig_6_2.png, fig_A_1.png, ...
"""
import argparse, os, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.legend
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DATA = os.path.join(ROOT, "data")
TABLES = os.path.join(ROOT, "thesis_experiments", "results", "v2", "tables")

W_EDA = 6.0   # print width of the EDA figures in inches (15.24 cm); they are drawn at final size
W_RES = 6.3   # print width of the full-width result figures in inches (16 cm)
W_ONE = 4.33  # print width of the single-panel result figures (11 cm)
W_MID = 5.0   # print width of Figures A.1 and A.2 (12.7 cm)
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9, "axes.titleweight": "normal", "axes.titlelocation": "left",
    "axes.labelsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 300, "figure.dpi": 100,
})
DARK, MID, LIGHT, GREY = "#555555", "#888888", "#c8c8c8", "#9a9a9a"
NOMINAL = 0.90
BOX = dict(facecolor="white", edgecolor="none", pad=0.6)   # white background behind labels that lines may cross
METHODS = [  # name in the CSVs, legend label, line style
    ("Marginal", "Marginal", dict(color="black", ls="-", marker="o")),
    ("Partial", "Partial", dict(color="#444444", ls="--", marker="s")),
    ("Exhaustive", "Exhaustive", dict(color="#666666", ls=":", marker="^")),
    ("Adaptive", "AFCP", dict(color="#8c8c8c", ls="-.", marker="D")),
]
COV_YLIM = (0.765, 0.96)   # restricted coverage range shared by Figures 6.2, 6.4 and A.3(a, b)


# ----------------------------------------------------------------------------- helpers
def save(fig, out_dir, name):
    # Bar labels that would touch the label of the neighbouring bar are stacked above it. This is decided
    # here, after tight_layout, because the final axes size determines the printed distance between labels.
    for ax in fig.axes:
        for t, prev, y_up in getattr(ax, "_bar_labels", []):
            if prev is not None and _overlap(ax, t, prev):
                if len(ax._bar_labels) == 2:                            # two bars: move the labels apart sideways
                    prev.set_x(prev.get_position()[0] - 0.2); t.set_x(t.get_position()[0] + 0.2)
                else:                                                   # otherwise stack above the neighbour's box
                    fig.canvas.draw(); r = fig.canvas.get_renderer()
                    top = ax.transData.inverted().transform((0, prev.get_window_extent(r).y1))[1]
                    t.set_y(max(y_up, top + 0.012 * ax.get_ylim()[1]))
        labels = getattr(ax, "_bar_labels", [])
        if labels:                                   # keep labels inside the axes horizontally
            fig.canvas.draw(); r = fig.canvas.get_renderer(); axb = ax.get_window_extent(r)
            for t, _, _ in labels:
                b = t.get_window_extent(r)
                m = 8                                # about 2 mm clear of the axis lines and tick labels
                if b.x0 < axb.x0 + m:
                    t.set_x(t.get_position()[0] + (axb.x0 + m - b.x0) / axb.width * np.diff(ax.get_xlim())[0])
                elif b.x1 > axb.x1 - m:
                    t.set_x(t.get_position()[0] - (b.x1 - axb.x1 + m) / axb.width * np.diff(ax.get_xlim())[0])
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    fig.savefig(path, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    print("figure ->", path)


def _overlap(ax, t1, t2):
    """True when the rendered bounding boxes of two texts intersect (after a draw)."""
    fig = ax.figure; fig.canvas.draw()
    r = fig.canvas.get_renderer()
    b1, b2 = t1.get_window_extent(r), t2.get_window_extent(r)
    # touching = the boxes share more than half of their height vertically and are closer than
    # about 2.5 mm horizontally (a small vertical overlap with a gap in between still reads fine)
    overlap_y = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
    vertical = overlap_y > 0.5 * min(b1.height, b2.height)
    horizontal = b1.x0 - 10 < b2.x1 and b2.x0 < b1.x1 + 10
    return vertical and horizontal


def rate_bars(ax, labels, rates, counts, overall, ymax, title=None, step=0.10, tick_fs=None, span=None):
    """Bars of the default rate per group with the group size, dashed line at the overall rate.
    A two-line label that would cross the dashed line is split around the line (percentage above, n below)
    when there is room for one line below it, or lifted above the line; a label that would touch the label of
    the neighbouring bar is stacked above it."""
    x = np.arange(len(labels))
    # Same physical bar width in every panel: a three-category panel (bars 0.65 of the category spacing over a
    # span of three units) is the reference; panels with fewer categories keep that span and gain white space,
    # panels with more categories widen the bars in data units so that the printed width is unchanged.
    span = span or max(len(labels), 3)
    ax.set_xlim((len(labels) - 1) / 2 - span / 2, (len(labels) - 1) / 2 + span / 2)
    ax.bar(x, rates, width=0.65 * span / 3, color=DARK)
    ax.axhline(overall, ls="--", color=GREY, lw=1.2)
    line_h = ymax * 0.055                              # approximate height of one text line
    pad = ymax * 0.015
    prev_text = None
    for xi, r, n in zip(x, rates, counts):
        bottom, top = r + pad, r + pad + 2 * line_h
        if bottom < overall + pad and top > overall - pad and overall - bottom >= line_h + pad:
            # the block would cross the dashed line and there is room for one line below it: split it
            ax.text(xi, overall + pad, f"{r:.1%}", ha="center", va="bottom", fontsize=8)
            prev_text = ax.text(xi, overall - pad, f"n = {n:,}", ha="center", va="top", fontsize=8); continue
        yb = bottom
        if bottom < overall + pad and top > overall - pad:  # crosses the line without room below: lift it
            yb = overall + pad
        t = ax.text(xi, yb, f"{r:.1%}\nn = {n:,}", ha="center", va="bottom", fontsize=8, linespacing=1.3,
                    clip_on=False)
        ax._bar_labels = getattr(ax, "_bar_labels", []) + [(t, prev_text, yb + 2 * line_h + pad)]
        prev_text = t
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=tick_fs)
    ax.set_ylim(0, ymax); ax.set_yticks(np.arange(0, ymax + 1e-9, step)); ax.set_ylabel("Default rate")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    if title: ax.set_title(title)


def rate_line(ax, labels, rates, counts, overall, ymax, title=None, dx=-0.12, dy=0.075, step=0.10, tick_fs=None):
    """Default rate per ordered group as a line with markers. The group size is written above each point,
    starting slightly left of the marker centre; for the last point it is written below the point. A label
    that would sit on the dashed line is lifted above it; if the previous label was lifted too, this one is
    written to the right of its marker instead."""
    x = np.arange(len(labels))
    ax.plot(x, rates, color=DARK, marker="o", ms=6, lw=1.6)
    ax.axhline(overall, ls="--", color=GREY, lw=1.1)
    line_h, pad = ymax * 0.055, ymax * 0.012
    prev_lifted = False
    for i, (xi, r, n) in enumerate(zip(x, rates, counts)):
        if i == len(x) - 1:
            ax.text(xi + 0.08, r - dy * ymax, f"n = {n:,}", ha="right", va="top", fontsize=8); continue
        yb = r + dy * ymax
        lifted = (yb - pad < overall + 0.5 * line_h) and (yb + line_h + pad > overall)
        if lifted:
            yb = overall + pad
        x0 = xi + 0.12 if (lifted and prev_lifted) else xi + dx   # second lifted label starts right of its marker
        ax.text(x0, yb, f"n = {n:,}", ha="left", va="bottom", fontsize=8, bbox=BOX, zorder=5)
        prev_lifted = lifted
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=tick_fs)
    ax.set_ylim(0, ymax); ax.set_yticks(np.arange(0, ymax + 1e-9, step)); ax.set_ylabel("Default rate")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    if title: ax.set_title(title)


def rate_barh(ax, labels, rates, counts, overall, xmax, title=None, step=0.20):
    """Horizontal bars for categories with long names: rate and group size written at the bar end."""
    ypos = np.arange(len(labels))[::-1]
    ax.barh(ypos, rates, height=0.65, color=DARK)
    ax.axvline(overall, ls="--", color=GREY, lw=1.1)
    for yp, r, n in zip(ypos, rates, counts):
        ax.text(r + xmax * 0.015, yp, f"{r:.1%}, n = {n:,}", va="center", ha="left", fontsize=8,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.0), zorder=5)
    ax.set_yticks(ypos); ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlim(0, xmax); ax.set_xticks(np.arange(0, xmax + 1e-9, step)); ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Default rate")
    if title: ax.set_title(title)


def age_hist(ax, age, y, bins, title, lab0="non-default", lab1="default"):
    ax.hist(age[y == 0], bins=bins, density=True, color=LIGHT, label=lab0)
    ax.hist(age[y == 1], bins=bins, density=True, color=DARK, alpha=0.75, label=lab1)
    ax.set_xlabel("Age (years)"); ax.set_ylabel("Density"); ax.set_title(title); ax.legend(fontsize=8)


def grp(y, g):
    t = y.groupby(g, observed=True).agg(["mean", "count"])
    return [str(i) for i in t.index], t["mean"].values, t["count"].values


def table(name):
    return pd.read_csv(os.path.join(TABLES, name + ".csv"))


def series(df, rows, method, col="target"):
    """Values of `col` for `method` in the given rows (in order); rows are the labels in the 'row' column."""
    d = df[df.method == method].set_index("row")
    return np.array([d.loc[r, col] for r in rows])


def coverage_axes(ax, xlabel="Dose ε"):
    ax.axhline(NOMINAL, color="#b0b0b0", lw=1.2, zorder=0)
    ax.set_ylim(*COV_YLIM); ax.set_ylabel("Coverage, women"); ax.set_xlabel(xlabel)


# ----------------------------------------------------------------------------- data loaders
def taiwan():
    tw = pd.read_csv(os.path.join(DATA, "default_credit_card_clients.csv"))
    return tw, tw["default payment next month"].astype(int)


def gmsc():
    df = pd.read_csv(os.path.join(DATA, "cs-training.csv"))
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    delinq = ["NumberOfTime30-59DaysPastDueNotWorse", "NumberOfTime60-89DaysPastDueNotWorse", "NumberOfTimes90DaysLate"]
    df = df[~(df[delinq] >= 96).any(axis=1)].drop_duplicates()
    df = df[df["age"] > 0].reset_index(drop=True)          # same cleaning as thesis_experiments/v2/data.py
    return df, df["SeriousDlqin2yrs"].astype(int)


def sgc():
    df = pd.read_csv(os.path.join(DATA, "SouthGermanCredit.asc"), sep=r"\s+")
    return df, (df["kredit"] == 0).astype(int)              # bad credit = 1


# ----------------------------------------------------------------------------- Chapter 4 and Appendix E
def fig_4_1(out):
    tw, y = taiwan()
    # Panel widths 2:3 (with span 2 for the two-bar panel) give the three wide labels of panel (b) room to sit on
    # their bars instead of being stacked above a neighbour; both panels keep the same bar width.
    fig, ax = plt.subplots(1, 2, figsize=(W_EDA, 2.36), gridspec_kw={"width_ratios": [2, 3]})
    sex = tw.SEX.map({1: "male", 2: "female"})
    l, r, n = grp(y, sex); order = [l.index("female"), l.index("male")]
    rate_bars(ax[0], [l[i] for i in order], r[order], n[order], y.mean(), 0.35, "(a) By sex", span=2)
    age3 = pd.cut(tw.AGE, [0, 35, 55, 200], labels=["≤ 35", "36–55", "> 55"])
    l, r, n = grp(y, age3)
    rate_bars(ax[1], l, r, n, y.mean(), 0.35, "(b) Three-level age groups")
    fig.tight_layout(w_pad=3); save(fig, out, "fig_4_1.png")


def fig_4_2(out):
    gm, y = gmsc()
    fig, ax = plt.subplots(1, 2, figsize=(W_EDA, 2.36))
    dec = pd.cut(gm.age, [0, 29, 39, 49, 59, 69, 200], labels=["< 30", "30–39", "40–49", "50–59", "60–69", "70+"])
    l, r, n = grp(y, dec)
    rate_line(ax[0], l, r, n, y.mean(), 0.16, "(a) By age decade", step=0.05, tick_fs=8)
    age3 = pd.cut(gm.age, [0, 35, 55, 200], labels=["≤ 35", "36–55", "> 55"])
    l, r, n = grp(y, age3)
    rate_bars(ax[1], l, r, n, y.mean(), 0.16, "(b) Primary age groups", step=0.05)
    fig.tight_layout(w_pad=3); save(fig, out, "fig_4_2.png")


def fig_4_3(out):
    sg, y = sgc()
    fig, ax = plt.subplots(1, 2, figsize=(W_EDA, 2.36))
    band = pd.cut(sg.alter, [0, 25, 33, 45, 60, 200], labels=["≤ 25", "26–33", "34–45", "46–60", "> 60"])
    l, r, n = grp(y, band)
    rate_line(ax[0], l, r, n, y.mean(), 0.56, "(a) By age band")
    for xpos, txt, ytxt in [(0.5, "cut-off 25", 0.545), (1.5, "cut-off 33", 0.495)]:   # staggered: the two
        ax[0].axvline(xpos, ls=":", color=GREY, lw=1.2)                                   # labels are wider
        ax[0].text(xpos + 0.05, ytxt, txt, color=GREY, fontsize=8, va="top", ha="left",   # than one category
                   bbox=dict(facecolor="white", edgecolor="none", pad=0.6), zorder=5)
    a25 = pd.cut(sg.alter, [0, 25, 200], labels=["≤ 25", "> 25"]); a33 = pd.cut(sg.alter, [0, 33, 200], labels=["≤ 33", "> 33"])
    l1, r1, n1 = grp(y, a25); l2, r2, n2 = grp(y, a33)
    rate_bars(ax[1], l1 + l2, np.r_[r1, r2], np.r_[n1, n2], y.mean(), 0.56, "(b) The two cut-offs")
    ax[1].axvline(1.5, ls=":", color=GREY, lw=1.2)
    fig.tight_layout(w_pad=3); save(fig, out, "fig_4_3.png")


def fig_E_1(out):
    tw, y = taiwan()
    fig, ax = plt.subplots(2, 2, figsize=(W_EDA, 4.6)); ax = ax.flat
    age_hist(ax[0], tw.AGE, y, np.arange(20, 82, 2), "(a) Age by outcome")
    a25 = pd.cut(tw.AGE, [0, 24, 200], labels=["< 25", "\u2265 25"]); l, r, n = grp(y, a25)
    rate_bars(ax[1], l, r, n, y.mean(), 0.40, "(b) Candidate split at 25", step=0.05)
    edu = tw.EDUCATION.replace({0: 4, 5: 4, 6: 4}).map({1: "graduate school", 2: "university", 3: "high school", 4: "others"})
    l, r, n = grp(y, edu); o = [l.index(k) for k in ["graduate school", "university", "high school", "others"]]
    rate_barh(ax[2], [l[i] for i in o], r[o], n[o], y.mean(), 0.45, "(c) By education", step=0.15)
    mar = tw.MARRIAGE.replace({0: 3}).map({1: "married", 2: "single", 3: "others"})
    l, r, n = grp(y, mar); o = [l.index(k) for k in ["married", "single", "others"]]
    rate_bars(ax[3], [l[i] for i in o], r[o], n[o], y.mean(), 0.40, "(d) By marital status", step=0.05)
    fig.tight_layout(w_pad=3, h_pad=2.5); save(fig, out, "fig_E_1.png")


def fig_E_2(out):
    gm, y = gmsc()
    fig = plt.figure(figsize=(W_EDA, 4.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])
    ax0 = fig.add_subplot(gs[0, :]); ax1 = fig.add_subplot(gs[1, 0]); ax2 = fig.add_subplot(gs[1, 1])
    age_hist(ax0, gm.age, y, np.arange(20, 104, 3), "(a) Age by outcome")
    a25 = pd.cut(gm.age, [0, 24, 200], labels=["< 25", "\u2265 25"]); l, r, n = grp(y, a25)
    rate_bars(ax1, l, r, n, y.mean(), 0.16, "(b) Alternative split at 25", step=0.02)
    a60 = pd.cut(gm.age, [0, 59, 200], labels=["< 60", "\u2265 60"]); l, r, n = grp(y, a60)
    rate_bars(ax2, l, r, n, y.mean(), 0.16, "(c) Alternative split at 60", step=0.02)
    fig.tight_layout(w_pad=3, h_pad=2.5); save(fig, out, "fig_E_2.png")


def fig_E_3(out):
    sg, y = sgc()
    fig, ax = plt.subplots(1, 2, figsize=(W_EDA, 2.5))
    age_hist(ax[0], sg.alter, y, np.arange(18, 78, 3), "(a) Age by outcome")
    for c in (25.5, 33.5):
        ax[0].axvline(c, ls="--", color="black", lw=1.1)
    names = {4: "female single", 2: "female non-single /\nmale single", 1: "male divorced /\nseparated", 3: "male married /\nwidowed"}
    t = y.groupby(sg.famges).agg(["mean", "count"]).loc[[4, 2, 1, 3]]
    rate_barh(ax[1], [names[k] for k in t.index], t["mean"].values, t["count"].values.astype(int), y.mean(), 0.6,
              "(b) By personal status", step=0.20)
    fig.tight_layout(w_pad=2); save(fig, out, "fig_E_3.png")


# ----------------------------------------------------------------------------- Chapter 6 and Appendix A
HIDDEN_ROWS = ["clean", "hidden eps 0.1", "hidden eps 0.2", "hidden eps 0.3", "hidden eps 0.5", "hidden eps 0.7"]
HIDDEN_EPS = [0, 0.1, 0.2, 0.3, 0.5, 0.7]
STIGMA_ROWS = ["stigma eps 0.05", "stigma eps 0.1", "stigma eps 0.2", "stigma eps 0.3", "stigma eps 0.4"]
STIGMA_EPS = [0.05, 0.1, 0.2, 0.3, 0.4]
LC_ROWS = ["label-cond clean", "label-cond hidden eps 0.2", "label-cond hidden eps 0.3",
           "label-cond hidden eps 0.5", "label-cond hidden eps 0.7"]
LC_EPS = [0, 0.2, 0.3, 0.5, 0.7]


def dose_panel(ax, df, rows, eps, clean_df=None, legend=False):
    for key, label, st in METHODS:
        y = series(df, rows, key)
        if clean_df is not None:                       # stigma sweep: ε = 0 comes from the baseline row
            y = np.r_[series(clean_df, ["clean"], key), y]
        ax.plot(([0] if clean_df is not None else []) + list(eps), y, lw=1.6, ms=5, label=label, **st)
    coverage_axes(ax)
    if legend: ax.legend(loc="lower left")


def fig_6_2(out):
    hid, sti = table("table_6_2_hidden_dose"), table("table_6_3_stigma_dose")
    fig, ax = plt.subplots(1, 2, figsize=(W_RES, 2.9))
    dose_panel(ax[0], hid, HIDDEN_ROWS, HIDDEN_EPS, legend=True); ax[0].set_title("(a) Hidden defaults\nDefault to non-default")
    dose_panel(ax[1], sti, STIGMA_ROWS, STIGMA_EPS, clean_df=hid); ax[1].set_title("(b) Stigma\nNon-default to default")
    fig.tight_layout(w_pad=3); save(fig, out, "fig_6_2.png")


def fig_6_3(out):
    ss = table("table_6_7_samplesize")
    sizes = [100, 250, 500, 1000, 6000]
    fig, ax = plt.subplots(figsize=(W_ONE, 3.0))
    for tag, label, st in [("clean", "unmodified data", dict(color=MID, marker="o")),
                           ("hidden 0.5", "hidden defaults, ε = 0.5", dict(color="black", marker="s"))]:
        rows = [f"n={n} {tag} (100 seeds)" for n in sizes]
        m, se = series(ss, rows, "Adaptive", "sel"), series(ss, rows, "Adaptive", "sel_se")
        ax.errorbar(sizes, m, yerr=se, capsize=4, lw=1.8, ms=6, label=label, **st)
    ax.set_xscale("log"); ax.set_xticks(sizes); ax.set_xticklabels([f"{s:,}" for s in sizes]); ax.minorticks_off()
    ax.set_ylim(0, 0.6); ax.set_xlabel("Training = calibration size"); ax.set_ylabel("AFCP selection rate for sex")
    ax.legend(loc="upper left"); fig.tight_layout(); save(fig, out, "fig_6_3.png")


def fig_6_4(out):
    lc = table("table_6_6_regime")
    fig, ax = plt.subplots(figsize=(W_ONE, 3.0))
    dose_panel(ax, lc, LC_ROWS, LC_EPS, legend=True); ax.set_xlabel("Dose ε (hidden defaults)")
    fig.tight_layout(); save(fig, out, "fig_6_4.png")


def fig_A_1(out):
    hid, sti = table("table_6_2_hidden_dose"), table("table_6_3_stigma_dose")
    fig, ax = plt.subplots(figsize=(W_MID, 3.4)); ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    w = 0.025
    ax2.bar(np.array(HIDDEN_EPS[1:]) - w / 2, series(hid, HIDDEN_ROWS[1:], "Adaptive", "sel"), width=w,
            color="#bdbdbd", label="AFCP selects sex, hidden defaults")
    ax2.bar(np.array(STIGMA_EPS[1:]) + w / 2, series(sti, STIGMA_ROWS[1:], "Adaptive", "sel"), width=w,
            color="#bdbdbd", hatch="//", edgecolor="#555555", label="AFCP selects sex, stigma")
    ax.plot(HIDDEN_EPS, series(hid, HIDDEN_ROWS, "Marginal", "size"), color="black", marker="o", lw=1.6, ms=5,
            label="set size, hidden defaults")
    ax.plot([0] + STIGMA_EPS, np.r_[series(hid, ["clean"], "Marginal", "size"), series(sti, STIGMA_ROWS, "Marginal", "size")],
            color="black", ls="--", marker="s", lw=1.6, ms=5, label="set size, stigma")
    ax.set_ylim(1.0, 2.0); ax.set_ylabel("Average set size (Marginal)"); ax.set_xlabel("Dose ε")
    ax2.set_ylim(0, 1.2); ax2.set_ylabel("AFCP selection rate for sex (bars)")
    ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", ncol=1, fontsize=8)   # one column: two columns ran into the right axis
    fig.tight_layout(); save(fig, out, "fig_A_1.png")


def fig_A_2(out):
    ss = table("table_6_7_samplesize")
    sizes = [100, 250, 500, 1000, 2000, 4000, 6000, 8000]
    def rows(tag):
        return [f"n={n} {tag} (100 seeds)" if n in (100, 250, 500, 1000, 6000) else f"n={n} {tag}" for n in sizes]
    fig, ax = plt.subplots(figsize=(W_MID, 3.2))
    for tag, col, mk, name in [("clean", MID, "o", "unmodified data"), ("hidden 0.5", "black", "s", "hidden defaults, ε = 0.5")]:
        ax.plot(sizes, series(ss, rows(tag), "Marginal"), color=col, marker=mk, lw=1.8, ms=5, label=f"{name}, Marginal")
        ax.plot(sizes, series(ss, rows(tag), "Partial"), color=col, marker=mk, mfc="white", ls="--", lw=1.8, ms=5,
                label=f"{name}, Partial")
    ax.axhline(NOMINAL, color="#b0b0b0", lw=1.2, zorder=0)
    ax.set_xscale("log"); ax.set_xticks(sizes); ax.set_xticklabels(sizes, rotation=45); ax.minorticks_off()
    ax.set_ylim(0.80, 0.96); ax.set_xlabel("Training = calibration size"); ax.set_ylabel("Coverage, women")
    ax.legend(loc="lower left", fontsize=8); fig.tight_layout(); save(fig, out, "fig_A_2.png")


def fig_A_3(out):
    hid, lc = table("table_6_2_hidden_dose"), table("table_6_6_regime")
    fig = plt.figure(figsize=(W_RES, 5.2))                                # drawn at the printed width of 16 cm
    gs = fig.add_gridspec(2, 2)
    ax = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    dose_panel(ax[0], hid, HIDDEN_ROWS, HIDDEN_EPS); ax[0].set_title("(a) Marginal regime")
    dose_panel(ax[1], lc, LC_ROWS, LC_EPS); ax[1].set_title("(b) Label-conditional regime")
    for a in ax[:2]:
        a.set_ylim(0.77, 0.93); a.set_xlabel("Dose ε (hidden defaults)")
    ax[1].set_ylabel("")
    ax[2].plot(HIDDEN_EPS, series(hid, HIDDEN_ROWS, "Marginal", "size"), color="black", marker="o", lw=1.6, ms=5, label="marginal regime")
    ax[2].plot(LC_EPS, series(lc, LC_ROWS, "Marginal", "size"), color="black", marker="o", ls="--", lw=1.6, ms=5, label="label-conditional regime")
    ax[2].set_ylim(1.0, 1.9); ax[2].set_ylabel("Average set size, Marginal"); ax[2].set_xlabel("Dose ε (hidden defaults)")
    ax[2].set_title("(c) Average set size under both regimes")
    # bottom-right: shared legends for the method lines of (a, b) and the regime lines of (c)
    ax[3].axis("off")
    h1, l1 = ax[0].get_legend_handles_labels(); h2, l2 = ax[2].get_legend_handles_labels()
    leg1 = ax[3].legend(h1, l1, loc="upper left", bbox_to_anchor=(0.0, 1.0), title="Methods in (a) and (b)", frameon=False)
    ax[3].add_artist(leg1)
    ax[3].legend(h2, l2, loc="upper left", bbox_to_anchor=(0.0, 0.36), title="Regimes in (c)", frameon=False)
    for lg in ax[3].get_children():
        if isinstance(lg, matplotlib.legend.Legend):
            lg.get_title().set_fontsize(9); lg._legend_box.align = "left"
    fig.tight_layout(w_pad=2, h_pad=2.5); save(fig, out, "fig_A_3.png")


FIGURES = {"4.1": fig_4_1, "4.2": fig_4_2, "4.3": fig_4_3, "6.2": fig_6_2, "6.3": fig_6_3, "6.4": fig_6_4,
           "A.1": fig_A_1, "A.2": fig_A_2, "A.3": fig_A_3, "E.1": fig_E_1, "E.2": fig_E_2, "E.3": fig_E_3}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(ROOT, "docs", "figures", "thesis"))
    p.add_argument("--only", default=None, help="comma-separated figure numbers, e.g. 4.1,6.2")
    a = p.parse_args()
    keys = a.only.split(",") if a.only else list(FIGURES)
    for k in keys:
        if k not in FIGURES:
            sys.exit(f"unknown figure {k}; available: {', '.join(FIGURES)}")
        FIGURES[k](a.out)

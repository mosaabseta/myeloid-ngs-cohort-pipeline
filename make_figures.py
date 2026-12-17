#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_figures.py
===============

Journal-ready figures for the AML outcome-ML study, drawn from the tables that
aml_outcome_ml.py writes (out-of-fold predictions, risk scores, SHAP values and
performance summaries). Nothing is refitted here, so the figures always match
the reported numbers.

Default style follows the Frontiers figure guidelines:
  * one figure per file, numbered in order of citation (Figure1.tif ...);
  * width of one column (85 mm) or two columns (180 mm), never longer than a page;
  * 300 dpi at final size, RGB TIFF with LZW compression (PNG copies for Word);
  * smallest text 8 pt at final size, with self-explanatory axis labels and units;
  * data lines at least 2 pt wide, solid lines unbroken;
  * panels labelled (A), (B), (C) in the margin, never over plotted data.

Usage:
  python make_figures.py --results results_os results_cls --out figures_journal
  python make_figures.py --results results_demo --out figures_demo       # synthetic run

Part of myeloid-ngs-cohort-pipeline (https://github.com/mosaabseta/myeloid-ngs-cohort-pipeline).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aml_outcome_ml import CAL, LABELS, ML_CLF, net_benefit  # noqa: E402

__version__ = "1.3.0"

# --------------------------------------------------------------------------- journal specification
MM = 1 / 25.4
WIDTH_2COL, WIDTH_1COL = 180 * MM, 85 * MM
DPI = 300
FS = 8.0            # smallest text, points at final size
FS_PANEL = 10.0     # panel labels
LW_DATA = 2.0       # data lines, points
LW_AXIS = 1.0       # axes, ticks and reference lines (raise to 2.0 if a journal requires it for every line)

# Okabe-Ito colour-blind-safe palette
C_ML, C_BENCH, C_BENCH2, C_OTHER = "#0072B2", "#7F7F7F", "#000000", "#56B4E9"
C_LOW, C_MID, C_HIGH = "#009E73", "#E69F00", "#D55E00"
SURV_COL = {"Penalised Cox": "#0072B2", "Random survival forest": "#D55E00", "Gradient-boosted survival": "#009E73"}
CLF_COL = {"Elastic-net LR": "#0072B2", "Random forest": "#D55E00", "XGBoost": "#009E73"}


def fmt(v, nd=2):
    """Number with a true minus sign."""
    t = f"{v:.{nd}f}"
    if float(t) == 0:
        t = t.lstrip("-")  # no "-0.00"
    return t.replace("-", "\u2212")
SURV_ML = ["Penalised Cox", "Random survival forest", "Gradient-boosted survival"]


def setup_style():
    fams = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Arial", "Liberation Sans", "Helvetica", "DejaVu Sans") if f in fams), "sans-serif")
    plt.rcParams.update({
        "font.family": family, "font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS,
        "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS, "legend.title_fontsize": FS,
        "axes.linewidth": LW_AXIS, "xtick.major.width": LW_AXIS, "ytick.major.width": LW_AXIS,
        "xtick.major.size": 3, "ytick.major.size": 3, "lines.linewidth": LW_DATA, "lines.markersize": 4,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "savefig.dpi": DPI, "figure.dpi": DPI, "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    return family


def panel(ax, letter, x=-0.16, y=1.04):
    """(A)/(B)/(C) label placed in the margin above the axes, outside the plotted area."""
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=FS_PANEL, fontweight="bold", va="bottom", ha="left")


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    png = os.path.join(out, f"{name}.png")
    fig.savefig(png, dpi=DPI)
    from PIL import Image
    im = Image.open(png).convert("RGB")
    im.save(os.path.join(out, f"{name}.tif"), dpi=(DPI, DPI), compression="tiff_lzw")
    plt.close(fig)
    w, h = im.size
    print(f"{name}: {w}x{h} px = {w / DPI * 25.4:.0f} x {h / DPI * 25.4:.0f} mm at {DPI} dpi")


def find(dirs, name):
    for d in dirs:
        for p in (os.path.join(d, "tables", name), os.path.join(d, name)):
            if os.path.exists(p):
                return p
    return None


def short(name):
    return {"ELN 2022 + age + treatment": "ELN 2022 + age + treatment",
            "Gradient-boosted survival": "Gradient-boosted survival"}.get(name, name)


# --------------------------------------------------------------------------- Figure 1: OS discrimination
def fig_os_discrimination(dirs, out, name):
    p = find(dirs, "OS_performance_crossvalidated_all.csv")
    if not p:
        return print("skip", name, "(no OS performance table)")
    perf = pd.read_csv(p, index_col=0)
    best = pd.read_csv(find(dirs, "OS_oof_risk.csv")).best_model.iloc[0] if find(dirs, "OS_oof_risk.csv") else None
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH_2COL, 75 * MM), gridspec_kw={"width_ratios": [1.2, 1]})
    names = list(perf.index)
    yy = np.arange(len(names))[::-1]
    for i, n in zip(yy, names):
        r = perf.loc[n]
        bench = n.startswith("ELN")
        col = ((C_BENCH2 if n == "ELN 2022 + age + treatment" else C_BENCH) if bench else SURV_COL.get(n, C_ML))
        ax[0].errorbar(r.C_pooled_oof, i, xerr=[[r.C_pooled_oof - r.C_low], [r.C_high - r.C_pooled_oof]],
                       fmt="o" if not bench else "s", color=col, ecolor=col, elinewidth=LW_DATA, capsize=2.5,
                       capthick=LW_DATA, ms=5)
        ax[0].text(0.84, i, f"{r.C_pooled_oof:.3f}", va="center", ha="left", fontsize=FS)
    ax[0].set_yticks(yy, [short(n) for n in names])
    ax[0].axvline(0.5, color="#BBBBBB", lw=LW_AXIS)
    ax[0].set(xlim=(0.45, 0.88), xlabel="C-index (pooled out-of-fold, 95% CI)")
    ax[0].text(0.84, len(names) - 0.35, "C-index", fontsize=FS, ha="left", va="bottom")
    panel(ax[0], "A", x=-0.66)
    cols = [c for c in perf.columns if c.startswith("tdAUC_") and c.endswith("_mean")]
    months = [int(c.split("_")[1][:-1]) / 30.44 for c in cols]
    for n in names:
        bench = n.startswith("ELN")
        ax[1].plot(months, perf.loc[n, cols].values.astype(float), marker="s" if bench else "o",
                   ls=(":" if n == "ELN 2022" else "--") if bench else "-",
                   color=(C_BENCH2 if n == "ELN 2022 + age + treatment" else C_BENCH) if bench else SURV_COL.get(n, C_OTHER),
                   label=short(n))
    ax[1].set(xlabel="Time from diagnosis (months)", ylabel="Time-dependent AUC", ylim=(0.5, 0.85),
              xticks=[6, 12, 24], xlim=(3, 27))
    h, l = ax[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=FS, handlelength=2.2, columnspacing=1.4,
               bbox_to_anchor=(0.5, 0.0))
    panel(ax[1], "B")
    fig.set_size_inches(WIDTH_2COL, 84 * MM)
    fig.subplots_adjust(left=0.235, right=0.985, top=0.92, bottom=0.29, wspace=0.42)
    save(fig, out, name)


# --------------------------------------------------------------------------- Figure 2: Kaplan-Meier with numbers at risk
def fig_km(dirs, out, name):
    p = find(dirs, "OS_oof_risk.csv")
    if not p:
        return print("skip", name, "(no OS_oof_risk.csv)")
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import multivariate_logrank_test
    d = pd.read_csv(p)
    best = d.best_model.iloc[0]
    ticks = [0, 12, 24, 36, 48, 60]
    fig = plt.figure(figsize=(WIDTH_2COL, 92 * MM))
    fig.set_size_inches(WIDTH_2COL, 100 * MM)
    gs = fig.add_gridspec(2, 2, height_ratios=[3.2, 1.15], hspace=0.12, wspace=0.48, left=0.13, right=0.985, top=0.94,
                          bottom=0.1)
    specs = [("eln2022", ["Favorable", "Intermediate", "Adverse"], ["Favourable", "Intermediate", "Adverse"], "ELN 2022 risk"),
             ("ml_group", ["Low", "Intermediate", "High"], ["Low", "Intermediate", "High"], f"{best} risk tertile")]
    for j, (col, order, shown, title) in enumerate(specs):
        ax = fig.add_subplot(gs[0, j])
        tab = fig.add_subplot(gs[1, j], sharex=ax)
        dd = d[d[col].isin(order)]
        pv = multivariate_logrank_test(dd["os_months"], dd[col], dd["os_event"]).p_value
        for k, (g, lab_, c) in enumerate(zip(order, shown, [C_LOW, C_MID, C_HIGH])):
            s = dd[dd[col] == g]
            km = KaplanMeierFitter().fit(s["os_months"], s["os_event"])
            sf = km.survival_function_
            ax.step(sf.index, sf.iloc[:, 0], where="post", color=c, lw=LW_DATA, label=f"{lab_} (n = {len(s)})")
            at_risk = [int((s["os_months"] >= t).sum()) for t in ticks]
            for t, nr in zip(ticks, at_risk):
                tab.text(t, 2 - k, str(nr), ha="center", va="center", fontsize=FS, color=c)
        ax.set(xlim=(-1, 61), ylim=(0, 1.02), ylabel="Overall survival (probability)", xticks=ticks)
        ax.tick_params(labelbottom=False)
        pv_txt = f"{pv:.1e}".replace("e-0", " × 10^-").replace("e-", " × 10^-")
        base, exp = pv_txt.split(" × 10^-") if "×" in pv_txt else (pv_txt, None)
        ptxt = f"log-rank p = {base} × 10$^{{\u2212{int(exp)}}}$" if exp else f"log-rank p = {pv:.3f}"
        ax.text(0.98, 0.98, f"{title}\n{ptxt}", transform=ax.transAxes, ha="right", va="top", fontsize=FS)
        tab.set(ylim=(-0.6, 2.6), yticks=[2, 1, 0], yticklabels=shown, xlabel="Time from diagnosis (months)")
        tab.tick_params(axis="y", length=0, pad=14)
        for t, c in zip(tab.get_yticklabels(), [C_LOW, C_MID, C_HIGH]):
            t.set_color(c)
            t.set_fontweight("bold")
        for sp in ("left",):
            tab.spines[sp].set_visible(False)
        tab.text(-0.01, 1.0, "Number at risk", transform=tab.transAxes, fontsize=FS, ha="right", va="bottom",
                 fontweight="bold")
        tab.spines["bottom"].set_visible(True)
        panel(ax, "AB"[j], x=-0.25)
    save(fig, out, name)


# --------------------------------------------------------------------------- Figure 3: permutation importance (one column)
def fig_importance(dirs, out, name, top_n=15):
    p = find(dirs, "OS_permutation_importance.csv")
    if not p:
        return print("skip", name, "(no permutation importance table)")
    imp = pd.read_csv(p).head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(WIDTH_1COL, 95 * MM))
    labels = [LABELS.get(f, f).replace("Secondary / therapy-related", "Secondary/therapy-related") for f in imp.feature]
    ax.barh(labels, imp.dC_mean, xerr=imp.dC_sd, color=C_ML, height=0.65,
            error_kw={"elinewidth": LW_AXIS, "capsize": 1.5, "ecolor": "#333333"})
    ax.axvline(0, color="#333333", lw=LW_AXIS)
    ax.set_xlabel("Decrease in C-index when permuted\n(mean ± SD across folds)")
    for t in ax.get_yticklabels():
        if any(g in t.get_text() for g in ("NPM1", "FLT3")):
            t.set_fontstyle("italic")
    fig.tight_layout()
    save(fig, out, name)


# --------------------------------------------------------------------------- Figures 4-5: ROC, calibration, decision curve
def fig_classifier(dirs, out, name, tag):
    p = find(dirs, f"{tag}_oof_predictions.csv")
    q = find(dirs, f"{tag}_performance_crossvalidated.csv")
    if not p or not q:
        return print("skip", name, f"(no {tag} predictions)")
    o = pd.read_csv(p)
    perf = pd.read_csv(q).set_index("model")
    y = o["y"].values
    ref = "ELN 2022 + age"
    cal_pool = [m + CAL for m in ML_CLF if m + CAL in o]
    best = perf.loc[cal_pool or [m for m in ML_CLF if m in o], "AUROC"].idxmax()
    roc_models = ["ELN 2022", ref] + [m for m in ML_CLF if m in o]
    fig = plt.figure(figsize=(WIDTH_2COL, 103 * MM))
    gs = fig.add_gridspec(1, 3, wspace=0.42, left=0.09, right=0.985, top=0.93, bottom=0.5)
    ax = [fig.add_subplot(gs[0, i]) for i in range(3)]
    for a in ax:
        a.set_box_aspect(1)
        a.set_anchor("N")
    sty = {"ELN 2022": (C_BENCH, ":"), ref: (C_BENCH2, "--"), **{k: (v, "-") for k, v in CLF_COL.items()}}
    for m in roc_models:
        fpr, tpr, _ = roc_curve(y, o[m])
        r = perf.loc[m]
        c, ls = sty.get(m, (C_OTHER, "-"))
        ax[0].plot(fpr, tpr, color=c, ls=ls, label=f"{m}\n{fmt(r.AUROC)} ({fmt(r.AUROC_low)}–{fmt(r.AUROC_high)})")
    ax[0].plot([0, 1], [0, 1], color="#BBBBBB", lw=LW_AXIS)
    ax[0].set(xlabel="1 − specificity", ylabel="Sensitivity", xlim=(0, 1), ylim=(0, 1.01))
    ax[0].legend(loc="upper left", bbox_to_anchor=(-0.3, -0.22), fontsize=FS, title="AUROC (95% CI)",
                 alignment="left", handlelength=2.2)
    panel(ax[0], "A", x=-0.32)
    lim = max(0.6, float(max(o[best].max(), o[ref].max())) + 0.05)
    lim = min(1.0, np.ceil(lim * 10) / 10)
    for m, c, ls, mk in [(best, CLF_COL.get(best.replace(CAL, ""), C_ML), "-", "o"), (ref, C_BENCH2, "--", "s")]:
        g = pd.DataFrame({"p": o[m], "y": y, "q": pd.qcut(o[m], 8, duplicates="drop")}).groupby("q", observed=True).mean()
        r = perf.loc[m]
        ax[1].plot(g.p, g.y, color=c, ls=ls, marker=mk, ms=4,
                   label=f"{m}\nintercept {fmt(r.cal_intercept)}, slope {fmt(r.cal_slope)}")
    ax[1].plot([0, 1], [0, 1], color="#BBBBBB", lw=LW_AXIS)
    ax[1].set(xlim=(0, lim), ylim=(0, lim), xlabel="Predicted risk", ylabel="Observed proportion")
    ax[1].legend(loc="upper left", bbox_to_anchor=(-0.3, -0.22), fontsize=FS, title="Calibration (octiles)",
                 alignment="left", handlelength=2.2)
    panel(ax[1], "B", x=-0.32)
    th = np.linspace(0.01, min(0.8, lim), 80)
    ax[2].plot(th, net_benefit(y, o[best].values, th), color=CLF_COL.get(best.replace(CAL, ""), C_ML), label=best)
    ax[2].plot(th, net_benefit(y, o[ref].values, th), color=C_BENCH2, ls="--", label=ref)
    ax[2].plot(th, net_benefit(y, np.ones_like(y, float), th), color="#9E9E9E", ls=":", label="Treat all")
    ax[2].axhline(0, color="#333333", lw=LW_AXIS, label="Treat none")
    ax[2].set(ylim=(-0.05, round(y.mean() + 0.06, 2)), xlim=(0, th[-1]), xlabel="Threshold probability",
              ylabel="Net benefit")
    ax[2].legend(loc="upper left", bbox_to_anchor=(-0.3, -0.22), fontsize=FS, title="Decision curve",
                 alignment="left", handlelength=2.2)
    panel(ax[2], "C", x=-0.32)
    save(fig, out, name)


# --------------------------------------------------------------------------- Figure 6: SHAP beeswarm
def fig_shap(dirs, out, name, tag, top_n=15, seed=0):
    p = find(dirs, f"{tag}_SHAP_values.csv")
    f = find(dirs, f"{tag}_SHAP_feature_values.csv")
    if not p or not f:
        return print("skip", name, f"(no {tag} SHAP values)")
    sv, X = pd.read_csv(p), pd.read_csv(f)
    order = sv.abs().mean().sort_values(ascending=False).index[:top_n][::-1]
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=(WIDTH_2COL, 105 * MM))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("shap_br", ["#008AFB", "#8A3FD1", "#FF0052"])  # no grey midpoint
    for i, feat in enumerate(order):
        s = sv[feat].values
        x = X[feat].values.astype(float)
        ok = ~np.isnan(s)
        s, x = s[ok], x[ok]
        # beeswarm-style vertical spread: jitter proportional to local density of SHAP values
        bins = np.round(s / (np.ptp(s) / 60 + 1e-12))
        _, inv, cnt = np.unique(bins, return_inverse=True, return_counts=True)
        spread = np.minimum(cnt[inv] / max(cnt.max(), 1), 1.0) * 0.38
        yj = i + rng.uniform(-1, 1, len(s)) * spread
        lo, hi = np.nanpercentile(x, 5), np.nanpercentile(x, 95)
        col = np.full((len(s), 4), np.array([0.7, 0.7, 0.7, 1.0]))  # grey = missing value
        has = ~np.isnan(x)
        if hi > lo:
            col[has] = cmap(np.clip((x[has] - lo) / (hi - lo), 0, 1))
        else:
            col[has] = cmap(np.where(x[has] > lo, 1.0, 0.0))
        ax.scatter(s, yj, c=col, s=6, linewidths=0, rasterized=True)
    labels = [LABELS.get(c, c) for c in order]
    ax.set_yticks(range(len(order)), labels)
    for t in ax.get_yticklabels():
        if any(g in t.get_text() for g in ("NPM1", "FLT3")):
            t.set_fontstyle("italic")
    ax.axvline(0, color="#333333", lw=LW_AXIS)
    ax.set_xlabel("SHAP value (impact on log-odds of the predicted outcome)")
    ax.set_ylim(-0.7, len(order) - 0.3)
    sm = plt.cm.ScalarMappable(cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.02, ticks=[0, 1])
    cb.ax.set_yticklabels(["Low", "High"])
    cb.set_label("Predictor value (grey: missing)")
    cb.outline.set_linewidth(LW_AXIS)
    fig.tight_layout()
    save(fig, out, name)


FIGURES = [
    ("Figure1", fig_os_discrimination, {}),
    ("Figure2", fig_km, {}),
    ("Figure3", fig_importance, {}),
    ("Figure4", fig_classifier, {"tag": "CR"}),
    ("Figure5", fig_classifier, {"tag": "D60"}),
    ("Figure6", fig_shap, {"tag": "D60"}),
]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", nargs="+", required=True, help="results folder(s) written by aml_outcome_ml.py")
    ap.add_argument("--out", default="figures_journal")
    a = ap.parse_args(argv)
    fam = setup_style()
    print(f"make_figures {__version__} | font: {fam}")
    for name, fn, kw in FIGURES:
        fn(a.results, a.out, name, **kw)


if __name__ == "__main__":
    main()

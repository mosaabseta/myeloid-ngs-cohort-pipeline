#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
aml_outcome_ml.py
=================

Machine-learning prediction of outcomes in adult AML from routinely available
clinical, cytogenetic and molecular data, benchmarked against ELN 2022.

Input : the de-identified analysis dataset written by clean_aml_database.py
        (aml_analysis_dataset.csv), optionally joined with a gene-level mutation
        matrix from myeloid_ngs_cohort_pipeline.py (--mutation-matrix, keyed by
        patient_id) once VCF sample IDs are linked to patients.

Tasks (all predictors are measured at diagnosis; nothing after the start of
treatment is used except the treatment intensity chosen at diagnosis):
  OS   overall survival             survival ML: penalised Cox, random survival
                                    forest, gradient-boosted survival
  CR   complete remission after     classifiers: elastic-net logistic regression,
       intensive induction          random forest, XGBoost
  D60  death within 60 days         same classifiers

Benchmarks: ELN 2022 alone, ELN 2022 + age.
Validation: repeated stratified nested cross-validation (out-of-fold only) and a
temporal split (diagnosed <= --split-year for training, later for testing).
Recalibration: each ML classifier is also reported after Platt (or isotonic) recalibration fitted
inside the outer training fold (--calibrate, default sigmoid).
Reported: AUROC/AUPRC/Brier with bootstrap CIs, calibration intercept and slope,
decision curves, paired bootstrap differences vs benchmark, Harrell and Uno
C-index, time-dependent AUC, integrated Brier score, SHAP and permutation
importance, ML risk groups vs ELN 2022, reclassification, NGS-subset analysis.

Usage:
  python aml_outcome_ml.py --data clean_out/aml_analysis_dataset.csv --out results_ml
  python aml_outcome_ml.py --demo --out results_ml_demo     # synthetic data, no patients

Part of myeloid-ngs-cohort-pipeline (https://github.com/mosaabseta/myeloid-ngs-cohort-pipeline).
Research use only.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import warnings
from datetime import datetime

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.base import BaseEstimator, ClassifierMixin  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve  # noqa: E402
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

__version__ = "1.3.0"
warnings.filterwarnings("ignore")
log = logging.getLogger("aml_ml")

try:
    import xgboost as xgb
except Exception:  # pragma: no cover
    xgb = None
try:
    import shap
except Exception:  # pragma: no cover
    shap = None
try:
    from sksurv.ensemble import GradientBoostingSurvivalAnalysis, RandomSurvivalForest
    from sksurv.linear_model import CoxnetSurvivalAnalysis, CoxPHSurvivalAnalysis
    from sksurv.metrics import (concordance_index_censored, concordance_index_ipcw, cumulative_dynamic_auc,
                                integrated_brier_score)
    from sksurv.util import Surv
    HAS_SKSURV = True
except Exception:  # pragma: no cover
    HAS_SKSURV = False
try:
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import multivariate_logrank_test
    HAS_LIFELINES = True
except Exception:  # pragma: no cover
    HAS_LIFELINES = False

# --------------------------------------------------------------------------- features
CLINICAL = ["age", "male", "kuwaiti", "hb_g_l", "plt", "wbc", "pb_blasts", "bm_blasts", "ldh", "albumin",
            "creatinine", "bilirubin", "urate", "cci", "infection_at_dx", "secondary_or_therapy_related"]
GENETIC = ["cbf", "complex_karyotype", "monosomal_5_7_17p", "normal_karyotype", "npm1", "flt3"]
ELN = ["eln_favorable", "eln_adverse", "eln_missing"]
TREATMENT = ["tx_intensive", "tx_low_intensity"]
LABELS = {
    "age": "Age", "male": "Male sex", "kuwaiti": "Kuwaiti national", "hb_g_l": "Haemoglobin", "plt": "Platelets",
    "wbc": "WBC", "pb_blasts": "Blood blasts %", "bm_blasts": "Marrow blasts %", "ldh": "LDH", "albumin": "Albumin",
    "creatinine": "Creatinine", "bilirubin": "Bilirubin", "urate": "Urate", "cci": "Charlson index",
    "infection_at_dx": "Infection at diagnosis", "secondary_or_therapy_related": "Secondary / therapy-related",
    "cbf": "Core-binding factor", "complex_karyotype": "Complex karyotype", "monosomal_5_7_17p": "-5/-7/17p",
    "normal_karyotype": "Normal karyotype", "npm1": "NPM1 mutated", "flt3": "FLT3 mutated",
    "eln_favorable": "ELN 2022 favourable", "eln_adverse": "ELN 2022 adverse", "eln_missing": "ELN 2022 unknown",
    "tx_intensive": "Intensive induction", "tx_low_intensity": "Low-intensity therapy",
}
ML_CLF = ["Elastic-net LR", "Random forest", "XGBoost"]
CAL = " + Platt"  # suffix of recalibrated models
MODEL_ORDER = ["ELN 2022", "ELN 2022 + age"] + ML_CLF + [m + CAL for m in ML_CLF]
SURV_ORDER = ["ELN 2022", "ELN 2022 + age", "ELN 2022 + age + treatment", "Penalised Cox", "Random survival forest", "Gradient-boosted survival"]
C_BENCH, C_ML, C_GREY = "#9e9e9e", "#1f5fa8", "#5f5f5f"


def lab(c):
    return LABELS.get(c, c.replace("mut_", "").upper() if c.startswith("mut_") else c)


# --------------------------------------------------------------------------- data
def load_cohort(path: str, mutation_matrix: str | None = None) -> tuple[pd.DataFrame, dict]:
    a = pd.read_csv(path)
    flow = {"database_records": int(len(a))}
    a = a[a["record_incomplete"] == 0]
    flow["complete_records"] = int(len(a))
    flow["excluded_not_aml_or_flagged"] = int(a["exclude_reason"].notna().sum())
    a = a[a["exclude_reason"].isna()]
    flow["excluded_apl"] = int((a["apl"] == 1).sum())
    a = a[a["apl"] == 0]
    flow["excluded_under_18"] = int((a["age"] < 18).sum())
    a = a[a["age"] >= 18]
    nos = a["os_days"].isna() | a["os_event"].isna()
    flow["excluded_no_survival_data"] = int(nos.sum())
    a = a[~nos].copy()
    flow["analysis_cohort"] = int(len(a))
    e = a["eln2022"]
    a["eln_favorable"] = (e == "Favorable").astype(float)
    a["eln_adverse"] = (e == "Adverse").astype(float)
    a["eln_missing"] = e.isna().astype(float)
    a["tx_intensive"] = (a["intensity"] == "Intensive").astype(float)
    a["tx_low_intensity"] = (a["intensity"] == "Low intensity").astype(float)
    if mutation_matrix:
        m = pd.read_csv(mutation_matrix)
        key = "patient_id" if "patient_id" in m else m.columns[0]
        m = m.rename(columns={key: "patient_id"})
        m.columns = ["patient_id"] + [f"vcf_{c}" for c in m.columns[1:]]
        a = a.merge(m, on="patient_id", how="left")
        flow["linked_to_vcf"] = int(a.filter(like="vcf_").notna().any(axis=1).sum())
    return a, flow


def feature_sets(task: str):
    base = CLINICAL + GENETIC + ELN
    full = base + (TREATMENT if task in ("OS", "D60") else [])
    fs = {"ELN 2022": ELN, "ELN 2022 + age": ELN + ["age"], "full": full}
    if task == "OS":
        fs["ELN 2022 + age + treatment"] = ELN + ["age"] + TREATMENT
    return fs


# --------------------------------------------------------------------------- metrics
def boot_ci(y, p, fn, n=2000, seed=0, strat=True):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    vals = []
    for _ in range(n):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))] if strat else rng.integers(0, len(y), len(y))
        try:
            vals.append(fn(y[idx], p[idx]))
        except ValueError:
            continue
    return np.percentile(vals, [2.5, 97.5])


def paired_delta_auc(y, p_new, p_ref, n=2000, seed=1):
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    d = []
    for _ in range(n):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        d.append(roc_auc_score(y[idx], p_new[idx]) - roc_auc_score(y[idx], p_ref[idx]))
    d = np.array(d)
    return float(np.mean(d)), np.percentile(d, [2.5, 97.5]), float(2 * min((d <= 0).mean(), (d >= 0).mean()))


def calibration_int_slope(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p)).reshape(-1, 1)
    slope = LogisticRegression(C=1e6).fit(lp, y).coef_[0, 0]
    # calibration-in-the-large: intercept a in logit(P(y=1)) = a + logit(p), fitted by Newton-Raphson
    off, yv, a = lp.ravel(), np.asarray(y, float), 0.0
    for _ in range(50):
        mu = 1 / (1 + np.exp(-(a + off)))
        step = np.sum(yv - mu) / max(np.sum(mu * (1 - mu)), 1e-9)
        a += step
        if abs(step) < 1e-8:
            break
    return float(a), float(slope)


def net_benefit(y, p, thresholds):
    y = np.asarray(y)
    n = len(y)
    out = []
    for t in thresholds:
        pred = p >= t
        tp = np.sum(pred & (y == 1))
        fp = np.sum(pred & (y == 0))
        out.append(tp / n - fp / n * t / (1 - t))
    return np.array(out)


# --------------------------------------------------------------------------- classification
class RecalibratedClassifier(BaseEstimator, ClassifierMixin):
    """Tune and fit the base model on the training data, then recalibrate it.

    The tuned configuration (best hyperparameters) is refitted in an internal stratified 3-fold split of the
    training data to obtain held-out predictions; a logistic map on the logit of those predictions (Platt
    scaling) or an isotonic map is fitted to them and applied to the final model's predictions. Everything
    happens inside the outer training fold, so the outer test fold is never used.
    """

    def __init__(self, estimator=None, method="sigmoid", seed=0):
        self.estimator, self.method, self.seed = estimator, method, seed

    def fit(self, X, y):
        y = np.asarray(y)
        self.model_ = clone(self.estimator).fit(X, y)
        tuned = getattr(self.model_, "best_estimator_", self.model_)
        held = np.zeros(len(y))
        for tr, te in StratifiedKFold(3, shuffle=True, random_state=self.seed).split(X, y):
            held[te] = clone(tuned).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
        if self.method == "isotonic":
            self.map_ = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(held, y)
        else:
            self.map_ = LogisticRegression(C=1e6).fit(_logit(held).reshape(-1, 1), y)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = self.model_.predict_proba(X)[:, 1]
        q = self.map_.predict(p) if self.method == "isotonic" else self.map_.predict_proba(_logit(p).reshape(-1, 1))[:, 1]
        return np.c_[1 - q, q]


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def clf_models(seed, pos_weight, calibrate="sigmoid"):
    imp = ("imp", SimpleImputer(strategy="median", add_indicator=True))
    m = {
        "ELN 2022": Pipeline([imp, ("sc", StandardScaler()), ("clf", LogisticRegression(C=1e4, max_iter=5000))]),
        "ELN 2022 + age": Pipeline([imp, ("sc", StandardScaler()), ("clf", LogisticRegression(C=1e4, max_iter=5000))]),
        "Elastic-net LR": GridSearchCV(
            Pipeline([imp, ("sc", StandardScaler()),
                      ("clf", LogisticRegression(solver="saga", l1_ratio=0.5, max_iter=10000))]),
            {"clf__C": [0.02, 0.05, 0.1, 0.3, 1.0]}, cv=StratifiedKFold(3, shuffle=True, random_state=seed),
            scoring="roc_auc"),
        "Random forest": GridSearchCV(
            Pipeline([imp, ("clf", RandomForestClassifier(n_estimators=400, random_state=seed, n_jobs=-1))]),
            {"clf__min_samples_leaf": [5, 15], "clf__max_features": ["sqrt", 0.5]},
            cv=StratifiedKFold(3, shuffle=True, random_state=seed), scoring="roc_auc"),
    }
    if xgb is not None:
        m["XGBoost"] = GridSearchCV(
            xgb.XGBClassifier(n_estimators=200, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                              eval_metric="logloss", random_state=seed, n_jobs=1),
            {"max_depth": [2, 3], "min_child_weight": [1, 5]},
            cv=StratifiedKFold(3, shuffle=True, random_state=seed), scoring="roc_auc")
    if calibrate and calibrate != "none":
        for k in [k for k in ML_CLF if k in m]:
            m[k + CAL] = RecalibratedClassifier(m[k], method=calibrate, seed=seed)
    return m


def run_classification(df, task, outcome, cfg, dirs, feature_override=None, tag=None):
    fs = feature_sets(task)
    if feature_override is not None:
        fs["full"] = feature_override
    tag = tag or task
    d = df[df[outcome].notna()].copy()
    if task == "CR":
        d = d[d["tx_intensive"] == 1]
    y = d[outcome].astype(int).values
    if task == "CR":  # model the clinically relevant event: failure to achieve CR
        y = 1 - y
    ev_name = {"CR": "induction failure", "D60": "death within 60 days"}[task]
    log.info("[%s] n=%d, events (%s)=%d", task, len(y), ev_name, int(y.sum()))
    models = clf_models(cfg.seed, (len(y) - y.sum()) / max(y.sum(), 1), cfg.calibrate)
    rskf = RepeatedStratifiedKFold(n_splits=cfg.folds, n_repeats=cfg.repeats, random_state=cfg.seed)
    splits = list(rskf.split(d, y))
    oof = {k: np.zeros((cfg.repeats, len(y))) for k in models}
    shap_vals = np.full((len(y), len(fs["full"])), np.nan)
    for name, est in models.items():
        cols = fs.get(name, fs["full"])
        X = d[cols]
        for si, (tr, te) in enumerate(splits):
            r = si // cfg.folds
            m = clone(est).fit(X.iloc[tr], y[tr])
            oof[name][r, te] = m.predict_proba(X.iloc[te])[:, 1]
            if name == "XGBoost" and r == 0 and shap is not None:
                best = m.best_estimator_
                sv = shap.TreeExplainer(best).shap_values(X.iloc[te])
                shap_vals[te] = sv
        log.info("[%s] %s done", tag, name)
    p_mean = {k: v.mean(0) for k, v in oof.items()}
    # plotting data for make_figures.py (out-of-fold predictions averaged over repeats)
    pd.DataFrame({"patient_id": d["patient_id"].values if "patient_id" in d else np.arange(len(y)), "y": y,
                  **{k: v for k, v in p_mean.items()}}).to_csv(
        os.path.join(dirs["tables"], f"{tag}_oof_predictions.csv"), index=False)
    ref = "ELN 2022 + age"
    rows = []
    for name in models:
        p = p_mean[name]
        aucs = [roc_auc_score(y, oof[name][r]) for r in range(cfg.repeats)]
        ci = boot_ci(y, p, roc_auc_score, n=cfg.boot)
        inter, slope = calibration_int_slope(y, p)
        row = {"task": task, "model": name, "n": len(y), "events": int(y.sum()),
               "features": len(fs.get(name, fs["full"])),
               "AUROC": roc_auc_score(y, p), "AUROC_low": ci[0], "AUROC_high": ci[1],
               "AUROC_repeat_sd": float(np.std(aucs)), "AUPRC": average_precision_score(y, p),
               "prevalence": y.mean(), "Brier": brier_score_loss(y, p),
               "cal_intercept": inter, "cal_slope": slope}
        if name != ref:
            dm, dci, dp = paired_delta_auc(y, p, p_mean[ref], n=cfg.boot)
            row.update({"dAUROC_vs_ELN_age": dm, "dAUROC_low": dci[0], "dAUROC_high": dci[1], "dAUROC_p": dp})
        rows.append(row)
    perf = pd.DataFrame(rows)
    perf.to_csv(os.path.join(dirs["tables"], f"{tag}_performance_crossvalidated.csv"), index=False)

    # temporal validation
    trn = d["dx_year"] <= cfg.split_year
    tst = ~trn
    temporal = []
    if tst.sum() >= 30 and y[tst.values].sum() >= 8 and y[trn.values].sum() >= 10:
        for name, est in models.items():
            cols = fs.get(name, fs["full"])
            m = clone(est).fit(d.loc[trn, cols], y[trn.values])
            p = m.predict_proba(d.loc[tst, cols])[:, 1]
            ci = boot_ci(y[tst.values], p, roc_auc_score, n=cfg.boot)
            temporal.append({"task": task, "model": name, "n_train": int(trn.sum()), "n_test": int(tst.sum()),
                             "events_test": int(y[tst.values].sum()), "AUROC_test": roc_auc_score(y[tst.values], p),
                             "AUROC_low": ci[0], "AUROC_high": ci[1], "Brier_test": brier_score_loss(y[tst.values], p)})
        pd.DataFrame(temporal).to_csv(os.path.join(dirs["tables"], f"{tag}_temporal_validation.csv"), index=False)

    # figures: ROC, calibration, decision curve
    pool = [m + CAL for m in ML_CLF if m + CAL in models] or [m for m in ML_CLF if m in models]
    best = perf[perf.model.isin(pool)].sort_values("AUROC").iloc[-1]["model"]
    calibration_comparison(y, p_mean, perf, tag, ev_name, dirs)
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
    for name in models:
        fpr, tpr, _ = roc_curve(y, p_mean[name])
        r = perf.set_index("model").loc[name]
        bench = name.startswith("ELN")
        ax[0].plot(fpr, tpr, lw=2.2 if name == best else 1.3, ls="--" if bench else "-",
                   color=C_BENCH if bench else (C_ML if name == best else C_GREY), alpha=1 if name == best or bench else 0.6,
                   label=f"{name}: {r.AUROC:.2f} ({r.AUROC_low:.2f}–{r.AUROC_high:.2f})")
    ax[0].plot([0, 1], [0, 1], ":", color="#cccccc")
    ax[0].set(xlabel="1 − specificity", ylabel="Sensitivity", title="A  Discrimination (out-of-fold)")
    ax[0].legend(fontsize=7.5, loc="lower right", frameon=False)
    for name, col, ls in [(best, C_ML, "-"), (ref, C_BENCH, "--")]:
        p = p_mean[name]
        q = pd.qcut(p, 8, duplicates="drop")
        g = pd.DataFrame({"p": p, "y": y, "q": q}).groupby("q", observed=True).mean()
        ax[1].plot(g.p, g.y, marker="o", color=col, ls=ls, label=name)
    ax[1].plot([0, 1], [0, 1], ":", color="#cccccc")
    lim = max(0.6, float(max(p_mean[best].max(), p_mean[ref].max())) + 0.05)
    ax[1].set(xlim=(0, lim), ylim=(0, lim), xlabel="Predicted risk", ylabel="Observed proportion",
              title="B  Calibration (octiles)")
    ax[1].legend(fontsize=8, frameon=False)
    th = np.linspace(0.02, min(0.8, lim), 60)
    ax[2].plot(th, net_benefit(y, p_mean[best], th), color=C_ML, lw=2, label=best)
    ax[2].plot(th, net_benefit(y, p_mean[ref], th), color=C_BENCH, ls="--", label=ref)
    ax[2].plot(th, net_benefit(y, np.ones_like(y, float), th), color="#d0d0d0", label="Treat all")
    ax[2].axhline(0, color="#999999", lw=0.8, label="Treat none")
    ax[2].set(ylim=(-0.05, y.mean() + 0.05), xlabel="Threshold probability", ylabel="Net benefit",
              title="C  Decision curve")
    ax[2].legend(fontsize=8, frameon=False)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Prediction of {ev_name} (n = {len(y)}, {int(y.sum())} events; {cfg.repeats}×{cfg.folds}-fold nested CV)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(dirs["figures"], f"{tag}_ROC_calibration_DCA.png"), dpi=300)
    plt.close(fig)

    # SHAP
    shap_out = None
    if shap is not None and "XGBoost" in models and not np.isnan(shap_vals).all():
        Xf = d[fs["full"]]
        imp = pd.DataFrame({"feature": fs["full"], "mean_abs_shap": np.nanmean(np.abs(shap_vals), 0)}) \
            .sort_values("mean_abs_shap", ascending=False)
        imp["label"] = imp.feature.map(lab)
        imp.to_csv(os.path.join(dirs["tables"], f"{tag}_SHAP_importance.csv"), index=False)
        pd.DataFrame(shap_vals, columns=fs["full"]).to_csv(os.path.join(dirs["tables"], f"{tag}_SHAP_values.csv"), index=False)
        Xf.reset_index(drop=True).to_csv(os.path.join(dirs["tables"], f"{tag}_SHAP_feature_values.csv"), index=False)
        shap_out = imp
        plt.figure(figsize=(7, 5.5))
        shap.summary_plot(shap_vals, Xf.rename(columns=lab), show=False, max_display=15, plot_size=None)
        plt.title(f"SHAP values, XGBoost, {ev_name} (out-of-fold)", fontsize=10)
        plt.tight_layout()
        plt.savefig(os.path.join(dirs["figures"], f"{tag}_SHAP_beeswarm.png"), dpi=300)
        plt.close()
    return {"performance": perf, "temporal": pd.DataFrame(temporal), "best": best, "shap": shap_out,
            "n": len(y), "events": int(y.sum()), "event_name": ev_name}


def calibration_comparison(y, p_mean, perf, tag, ev_name, dirs):
    """Grouped calibration of each ML model before and after recalibration."""
    names = [m for m in ML_CLF if m in p_mean and m + CAL in p_mean]
    if not names:
        return
    pf = perf.set_index("model")
    fig, ax = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4), sharey=True)
    ax = np.atleast_1d(ax)
    lim = min(1.0, max(0.6, float(max(p_mean[k].max() for k in p_mean)) + 0.05))
    for a, n in zip(ax, names):
        for name, col, ls in [(n, C_GREY, "--"), (n + CAL, C_ML, "-")]:
            p = p_mean[name]
            g = pd.DataFrame({"p": p, "y": y, "q": pd.qcut(p, 8, duplicates="drop")}).groupby("q", observed=True).mean()
            r = pf.loc[name]
            a.plot(g.p, g.y, marker="o", color=col, ls=ls,
                   label=f"{'Platt-recalibrated' if name.endswith(CAL) else 'Uncalibrated'}: "
                         f"int {r.cal_intercept:.2f}, slope {r.cal_slope:.2f}")
        a.plot([0, 1], [0, 1], ":", color="#cccccc")
        a.set(xlim=(0, lim), ylim=(0, lim), title=n, xlabel="Predicted risk")
        a.legend(fontsize=7.5, frameon=False, loc="upper left")
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("Observed proportion")
    fig.suptitle(f"Calibration before and after recalibration, {ev_name} (octiles, out-of-fold)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(dirs["figures"], f"{tag}_calibration_comparison.png"), dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------- survival
def surv_models(seed):
    imp = ("imp", SimpleImputer(strategy="median", add_indicator=True))
    return {
        "ELN 2022": Pipeline([imp, ("sc", StandardScaler()), ("m", CoxPHSurvivalAnalysis(alpha=0.01))]),
        "ELN 2022 + age": Pipeline([imp, ("sc", StandardScaler()), ("m", CoxPHSurvivalAnalysis(alpha=0.01))]),
        "ELN 2022 + age + treatment": Pipeline([imp, ("sc", StandardScaler()), ("m", CoxPHSurvivalAnalysis(alpha=0.01))]),
        "Penalised Cox": GridSearchCV(
            Pipeline([imp, ("sc", StandardScaler()),
                      ("m", CoxnetSurvivalAnalysis(l1_ratio=0.5, fit_baseline_model=True, max_iter=100000))]),
            {"m__alphas": [[a] for a in (0.005, 0.01, 0.02, 0.05, 0.1)]}, cv=StratifiedKFold(3, shuffle=True,
                                                                                         random_state=seed)),
        "Random survival forest": GridSearchCV(
            Pipeline([imp, ("m", RandomSurvivalForest(n_estimators=300, max_features="sqrt", random_state=seed,
                                                      n_jobs=-1))]),
            {"m__min_samples_leaf": [8, 20]}, cv=StratifiedKFold(3, shuffle=True, random_state=seed)),
        "Gradient-boosted survival": GridSearchCV(
            Pipeline([imp, ("m", GradientBoostingSurvivalAnalysis(n_estimators=200, learning_rate=0.05,
                                                                  subsample=0.8, random_state=seed))]),
            {"m__max_depth": [1, 2]}, cv=StratifiedKFold(3, shuffle=True, random_state=seed)),
    }


class _StratSurvCV:
    """StratifiedKFold on the event indicator for structured survival arrays."""

    def __init__(self, k, seed):
        self.k, self.seed = k, seed

    def split(self, X, y, groups=None):
        return StratifiedKFold(self.k, shuffle=True, random_state=self.seed).split(X, y["event"])

    def get_n_splits(self, *a, **k):
        return self.k


def _fix_inner_cv(est, seed):
    if isinstance(est, GridSearchCV):
        est.cv = _StratSurvCV(3, seed)
    return est


def _surv_eval(y_tr, y_te, risk, sf_fun, times):
    out = {"C_harrell": concordance_index_censored(y_te["event"], y_te["time"], risk)[0]}
    tau = float(np.percentile(y_te["time"], 90))
    try:
        out["C_uno"] = concordance_index_ipcw(y_tr, y_te, risk, tau=tau)[0]
    except Exception:
        out["C_uno"] = np.nan
    t_ok = [t for t in times if y_te["time"].min() < t < y_te["time"].max() and t < y_tr["time"].max()]
    for t in times:
        out[f"tdAUC_{int(t)}d"] = np.nan
    if t_ok:
        try:
            aucs, _ = cumulative_dynamic_auc(y_tr, y_te, risk, t_ok)
            for t, a in zip(t_ok, aucs):
                out[f"tdAUC_{int(t)}d"] = a
        except Exception:
            pass
    out["IBS"] = np.nan
    if sf_fun is not None:
        grid = np.linspace(max(30, y_te["time"].min() + 1), min(730, y_te["time"].max() - 1, y_tr["time"].max() - 1), 25)
        if len(grid) > 2 and grid[-1] > grid[0]:
            try:
                sf = np.vstack([f(grid) for f in sf_fun])
                out["IBS"] = integrated_brier_score(y_tr, y_te, sf, grid)
            except Exception:
                pass
    return out


def run_survival(df, cfg, dirs, label="all", feature_override=None):
    fs = feature_sets("OS")
    d = df.copy()
    d["os_days"] = d["os_days"].clip(lower=0.5)
    y = Surv.from_arrays(event=d["os_event"].astype(bool).values, time=d["os_days"].values)
    models = surv_models(cfg.seed)
    if feature_override is not None:
        fs = feature_override
        models = {k: v for k, v in models.items() if k in fs}
    times = [180, 365, 730]
    rows, oof = [], {k: np.zeros((cfg.surv_repeats, len(d))) for k in models}
    for r in range(cfg.surv_repeats):
        skf = StratifiedKFold(cfg.folds, shuffle=True, random_state=cfg.seed + r)
        for f, (tr, te) in enumerate(skf.split(d, y["event"])):
            for name, est in models.items():
                cols = fs.get(name, fs["full"])
                m = _fix_inner_cv(clone(est), cfg.seed).fit(d.iloc[tr][cols], y[tr])
                risk = m.predict(d.iloc[te][cols])
                oof[name][r, te] = risk
                try:
                    sff = getattr(m, "best_estimator_", m).predict_survival_function(d.iloc[te][cols])
                except Exception:
                    sff = None
                res = _surv_eval(y[tr], y[te], risk, sff, times)
                res.update({"model": name, "repeat": r, "fold": f})
                rows.append(res)
        log.info("[OS:%s] repeat %d done", label, r + 1)
    folds = pd.DataFrame(rows)
    agg = folds.groupby("model").agg(["mean", "std"]).drop(columns=["repeat", "fold"], level=0)
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reindex([m for m in SURV_ORDER if m in agg.index])
    # pooled OOF C-index with bootstrap CI, and paired difference vs ELN + age
    risk_mean = {k: v.mean(0) for k, v in oof.items()}
    rng = np.random.default_rng(cfg.seed)
    ref = "ELN 2022 + age"
    extra = []
    for name, rk in risk_mean.items():
        c = concordance_index_censored(y["event"], y["time"], rk)[0]
        bs, dd = [], []
        for _ in range(cfg.boot // 4):
            idx = rng.integers(0, len(d), len(d))
            ci = concordance_index_censored(y["event"][idx], y["time"][idx], rk[idx])[0]
            bs.append(ci)
            if ref in risk_mean and name != ref:
                dd.append(ci - concordance_index_censored(y["event"][idx], y["time"][idx], risk_mean[ref][idx])[0])
        e = {"model": name, "C_pooled_oof": c, "C_low": np.percentile(bs, 2.5), "C_high": np.percentile(bs, 97.5)}
        ref2 = "ELN 2022 + age + treatment"
        if ref2 in risk_mean and name not in (ref2,) and not name.startswith("ELN"):
            d2 = []
            for _ in range(cfg.boot // 4):
                idx = rng.integers(0, len(d), len(d))
                d2.append(concordance_index_censored(y["event"][idx], y["time"][idx], rk[idx])[0]
                          - concordance_index_censored(y["event"][idx], y["time"][idx], risk_mean[ref2][idx])[0])
            e.update({"dC_vs_ELN_age_tx": np.mean(d2), "dCtx_low": np.percentile(d2, 2.5),
                      "dCtx_high": np.percentile(d2, 97.5),
                      "dCtx_p": float(2 * min(np.mean(np.array(d2) <= 0), np.mean(np.array(d2) >= 0)))})
        if dd:
            e.update({"dC_vs_ELN_age": np.mean(dd), "dC_low": np.percentile(dd, 2.5), "dC_high": np.percentile(dd, 97.5),
                      "dC_p": float(2 * min(np.mean(np.array(dd) <= 0), np.mean(np.array(dd) >= 0)))})
        extra.append(e)
    agg = agg.join(pd.DataFrame(extra).set_index("model"))
    agg.insert(0, "n", len(d))
    agg.insert(1, "events", int(y["event"].sum()))
    agg.to_csv(os.path.join(dirs["tables"], f"OS_performance_crossvalidated_{label}.csv"))
    folds.to_csv(os.path.join(dirs["tables"], f"OS_fold_metrics_{label}.csv"), index=False)
    return {"performance": agg, "oof": risk_mean, "y": y, "d": d, "fs": fs, "models": models}


def survival_temporal(df, cfg, dirs):
    fs = feature_sets("OS")
    d = df.copy()
    d["os_days"] = d["os_days"].clip(lower=0.5)
    trn, tst = d["dx_year"] <= cfg.split_year, d["dx_year"] > cfg.split_year
    yt = Surv.from_arrays(d.loc[trn, "os_event"].astype(bool), d.loc[trn, "os_days"])
    ys = Surv.from_arrays(d.loc[tst, "os_event"].astype(bool), d.loc[tst, "os_days"])
    rows = []
    for name, est in surv_models(cfg.seed).items():
        cols = fs.get(name, fs["full"])
        m = _fix_inner_cv(clone(est), cfg.seed).fit(d.loc[trn, cols], yt)
        risk = m.predict(d.loc[tst, cols])
        try:
            sff = getattr(m, "best_estimator_", m).predict_survival_function(d.loc[tst, cols])
        except Exception:
            sff = None
        res = _surv_eval(yt, ys, risk, sff, [180, 365, 730])
        res.update({"model": name, "n_train": int(trn.sum()), "n_test": int(tst.sum()),
                    "events_test": int(ys["event"].sum())})
        rows.append(res)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(dirs["tables"], "OS_temporal_validation.csv"), index=False)
    return t


def survival_figures(S, cfg, dirs, best):
    d, y, risk = S["d"], S["y"], S["oof"]
    perf = S["performance"]
    # C-index comparison + td-AUC
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    names = list(perf.index)
    yy = np.arange(len(names))[::-1]
    for i, n in zip(yy, names):
        r = perf.loc[n]
        bench = n.startswith("ELN")
        col = C_BENCH if bench else (C_ML if n == best else C_GREY)
        ax[0].errorbar(r.C_pooled_oof, i, xerr=[[r.C_pooled_oof - r.C_low], [r.C_high - r.C_pooled_oof]],
                       fmt="o", color=col, capsize=3, ms=7 if n == best else 5)
        ax[0].text(r.C_high + 0.005, i, f"{r.C_pooled_oof:.3f}", va="center", fontsize=8)
    ax[0].set_yticks(yy, names)
    ax[0].axvline(0.5, color="#cccccc", ls=":")
    ax[0].set(xlabel="C-index (pooled out-of-fold, 95% bootstrap CI)", title="A  Discrimination for overall survival")
    for n in names:
        cols = [c for c in perf.columns if c.startswith("tdAUC_") and c.endswith("_mean")]
        ts = [int(c.split("_")[1][:-1]) / 30.4 for c in cols]
        bench = n.startswith("ELN")
        ax[1].plot(ts, perf.loc[n, cols].values, marker="o", ls="--" if bench else "-",
                   color=C_BENCH if bench else (C_ML if n == best else C_GREY),
                   lw=2.2 if n == best else 1.2, label=n)
    ax[1].set(xlabel="Months from diagnosis", ylabel="Time-dependent AUC", title="B  Time-dependent AUC (mean over folds)",
              ylim=(0.5, 0.9))
    ax[1].legend(fontsize=7.5, frameon=False)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(dirs["figures"], "OS_discrimination.png"), dpi=300)
    plt.close(fig)

    # risk groups
    rk = risk[best]
    q = np.quantile(rk, [1 / 3, 2 / 3])
    grp = np.where(rk <= q[0], "Low", np.where(rk <= q[1], "Intermediate", "High"))
    d = d.assign(ml_group=grp, os_months=d["os_days"] / 30.44)
    res = {}
    if HAS_LIFELINES:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
        for a, col, order, title in [(ax[0], "eln2022", ["Favorable", "Intermediate", "Adverse"], "A  ELN 2022"),
                                     (ax[1], "ml_group", ["Low", "Intermediate", "High"], f"B  {best} risk group")]:
            dd = d[d[col].isin(order)]
            p = multivariate_logrank_test(dd["os_months"], dd[col], dd["os_event"]).p_value
            med = {}
            for g, c in zip(order, ["#4c9a6a", "#7d7d7d", "#c0392b"]):
                s = dd[dd[col] == g]
                k = KaplanMeierFitter().fit(s["os_months"], s["os_event"], label=f"{g} (n={len(s)})")
                k.plot_survival_function(ax=a, ci_show=False, color=c, lw=2)
                med[g] = k.median_survival_time_
            a.set(title=f"{title}   log-rank p = {p:.1e}", xlabel="Months from diagnosis", xlim=(0, 60),
                  ylabel="Overall survival")
            a.legend(fontsize=8, frameon=False)
            a.spines[["top", "right"]].set_visible(False)
            res[col] = {"logrank_p": p, "median_months": med}
        fig.tight_layout()
        fig.savefig(os.path.join(dirs["figures"], "OS_KM_ELN_vs_ML_groups.png"), dpi=300)
        plt.close(fig)
    recl = pd.crosstab(d["eln2022"].fillna("Unknown"), d["ml_group"]).reindex(
        index=["Favorable", "Intermediate", "Adverse", "Unknown"], columns=["Low", "Intermediate", "High"]).fillna(0).astype(int)
    recl.to_csv(os.path.join(dirs["tables"], "OS_reclassification_ELN_vs_ML.csv"))
    # 2-year survival by group
    surv2 = {}
    if HAS_LIFELINES:
        for col in ["eln2022", "ml_group"]:
            for g, s in d.groupby(col):
                k = KaplanMeierFitter().fit(s["os_months"], s["os_event"])
                surv2[f"{col}:{g}"] = float(k.predict(24))
    res["os_24m"] = surv2
    d[["patient_id", "ml_group"]].to_csv(os.path.join(dirs["tables"], "OS_ML_risk_group_assignments.csv"), index=False)
    # plotting data for make_figures.py
    d[["patient_id", "os_months", "os_event", "eln2022", "ml_group"]].assign(
        **{f"risk::{k}": v for k, v in risk.items()}).assign(best_model=best).to_csv(
        os.path.join(dirs["tables"], "OS_oof_risk.csv"), index=False)
    return res, recl


def survival_importance(S, cfg, dirs, best):
    d, y, fs = S["d"], S["y"], S["fs"]
    cols = fs["full"]
    est = S["models"][best]
    imps = []
    skf = StratifiedKFold(cfg.folds, shuffle=True, random_state=cfg.seed)
    for tr, te in skf.split(d, y["event"]):
        m = _fix_inner_cv(clone(est), cfg.seed).fit(d.iloc[tr][cols], y[tr])
        pi = permutation_importance(m, d.iloc[te][cols], y[te], n_repeats=cfg.perm_repeats, random_state=cfg.seed, n_jobs=1)
        imps.append(pi.importances_mean)
    imp = pd.DataFrame({"feature": cols, "dC_mean": np.mean(imps, 0), "dC_sd": np.std(imps, 0)}) \
        .sort_values("dC_mean", ascending=False)
    imp["label"] = imp.feature.map(lab)
    imp.to_csv(os.path.join(dirs["tables"], "OS_permutation_importance.csv"), index=False)
    top = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.barh(top.label, top.dC_mean, xerr=top.dC_sd, color=C_ML, alpha=0.85, ecolor="#888888")
    ax.axvline(0, color="#999999", lw=0.8)
    ax.set(xlabel="Drop in C-index when the feature is permuted", title=f"Feature importance, {best} (out-of-fold)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(dirs["figures"], "OS_permutation_importance.png"), dpi=300)
    plt.close(fig)
    return imp


def ngs_subset(df, cfg, dirs):
    d = df[df["ngs_done"] == 1].copy()
    genes = [c for c in d.columns if c.startswith("mut_") and d[c].sum() >= max(5, 0.05 * len(d))]
    if len(d) < 60 or d["os_event"].sum() < 20 or not genes:
        return None, genes
    base = CLINICAL + GENETIC + ELN + TREATMENT
    fs = {"ELN 2022 + age": ELN + ["age"], "Penalised Cox": base, "Random survival forest": base}
    a = run_survival(d, cfg, dirs, label="ngs_clinical", feature_override={**fs, "full": base})["performance"]
    fs2 = {"ELN 2022 + age": ELN + ["age"], "Penalised Cox": base + genes, "Random survival forest": base + genes}
    b = run_survival(d, cfg, dirs, label="ngs_with_genes", feature_override={**fs2, "full": base + genes})["performance"]
    out = pd.concat({"clinical + ELN": a, "clinical + ELN + gene panel": b})
    out.to_csv(os.path.join(dirs["tables"], "OS_NGS_subset_gene_panel_added_value.csv"))
    return out, genes


# --------------------------------------------------------------------------- descriptive
def table1(df, dirs):
    groups = {"Overall": df, "Intensive induction": df[df["tx_intensive"] == 1],
              "Non-intensive or not recorded": df[df["tx_intensive"] == 0]}
    rows = []

    def med(s):
        s = s.dropna()
        return f"{s.median():.1f} ({s.quantile(.25):.1f}–{s.quantile(.75):.1f})" if len(s) else "—"

    def pct(s, v=1):
        s = s.dropna()
        return f"{int((s == v).sum())} ({100 * (s == v).mean():.0f}%)" if len(s) else "—"

    spec = [("Patients, n", None, None), ("Age, years", "age", "med"), ("Male", "male", "pct"),
            ("Kuwaiti national", "kuwaiti", "pct"), ("WBC, ×10⁹/L", "wbc", "med"), ("Haemoglobin, g/L", "hb_g_l", "med"),
            ("Platelets, ×10⁹/L", "plt", "med"), ("Marrow blasts, %", "bm_blasts", "med"), ("LDH, U/L", "ldh", "med"),
            ("Albumin, g/L", "albumin", "med"), ("Secondary / therapy-related", "secondary_or_therapy_related", "pct"),
            ("ELN 2022 favourable", "eln2022", "Favorable"), ("ELN 2022 intermediate", "eln2022", "Intermediate"),
            ("ELN 2022 adverse", "eln2022", "Adverse"), ("ELN 2022 unknown", "eln_missing", "pct"),
            ("NPM1 mutated", "npm1", "pct"), ("FLT3 mutated", "flt3", "pct"), ("NGS panel performed", "ngs_done", "pct"),
            ("Allogeneic transplant (any time)", "allo_hsct", "pct"), ("Deaths", "os_event", "pct")]
    for name, col, kind in spec:
        row = {"Characteristic": name}
        for g, s in groups.items():
            if col is None:
                row[g] = str(len(s))
            elif kind == "med":
                row[g] = med(s[col])
            elif kind == "pct":
                row[g] = pct(s[col])
            else:
                row[g] = pct(s[col], kind)
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(dirs["tables"], "Table1_baseline_characteristics.csv"), index=False)
    miss = (df[CLINICAL + GENETIC + ["eln2022"]].isna().mean() * 100).round(1).rename("missing_%")
    miss.index = [lab(c) for c in miss.index]
    miss.sort_values(ascending=False).to_csv(os.path.join(dirs["tables"], "Missing_data_by_predictor.csv"))
    return t, miss


# --------------------------------------------------------------------------- demo data
def synthetic(n=380, seed=7):
    rng = np.random.default_rng(seed)
    age = np.clip(rng.normal(50, 15, n), 18, 88)
    eln = rng.choice(["Favorable", "Intermediate", "Adverse", None], n, p=[.3, .3, .25, .15])
    wbc = np.exp(rng.normal(2.6, 1.1, n))
    alb = rng.normal(35, 6, n)
    inten = np.where(age > 70, rng.choice(["Low intensity", "No treatment"], n), "Intensive")
    lp = 0.035 * (age - 50) + np.select([eln == "Adverse", eln == "Favorable"], [0.8, -0.7], 0) + 0.25 * np.log(wbc) \
        - 0.04 * (alb - 35) + np.where(inten == "Intensive", -0.5, 0.4)
    t = rng.exponential(700 / np.exp(lp))
    c = rng.uniform(60, 2500, n)
    df = pd.DataFrame({
        "patient_id": [f"DEMO{i:04d}" for i in range(n)], "record_incomplete": 0, "exclude_reason": np.nan, "apl": 0,
        "dx_year": rng.integers(2014, 2024, n), "age": age, "male": rng.integers(0, 2, n), "kuwaiti": rng.integers(0, 2, n),
        "hb_g_l": rng.normal(85, 20, n), "plt": np.exp(rng.normal(3.8, 0.9, n)), "wbc": wbc,
        "pb_blasts": rng.uniform(0, 95, n), "bm_blasts": rng.uniform(20, 95, n), "ldh": np.exp(rng.normal(6.0, .6, n)),
        "albumin": alb, "creatinine": rng.normal(75, 20, n), "bilirubin": rng.normal(12, 5, n), "urate": rng.normal(330, 90, n),
        "cci": rng.poisson(0.6, n), "infection_at_dx": rng.integers(0, 2, n),
        "secondary_or_therapy_related": rng.binomial(1, .15, n), "cbf": (eln == "Favorable") * rng.binomial(1, .4, n),
        "complex_karyotype": (eln == "Adverse") * rng.binomial(1, .3, n), "monosomal_5_7_17p": rng.binomial(1, .05, n),
        "normal_karyotype": rng.binomial(1, .5, n), "npm1": rng.binomial(1, .25, n).astype(float),
        "flt3": rng.binomial(1, .22, n).astype(float), "eln2022": eln, "intensity": inten, "ngs_done": rng.binomial(1, .45, n),
        "allo_hsct": rng.binomial(1, .15, n), "os_days": np.minimum(t, c), "os_event": (t <= c).astype(float),
    })
    for g in ["dnmt3a", "tet2", "idh1", "idh2", "tp53", "runx1", "asxl1", "nras"]:
        df[f"mut_{g}"] = np.where(df.ngs_done == 1, rng.binomial(1, .12, n), np.nan)
    p_cr = 1 / (1 + np.exp(-(1.6 - 0.03 * (age - 50) - np.select([eln == "Adverse"], [1.3], 0))))
    df["cr_induction"] = np.where(inten == "Intensive", rng.binomial(1, p_cr), np.nan)
    df["death_60d"] = ((df.os_event == 1) & (df.os_days <= 60)).astype(float)
    return df


# --------------------------------------------------------------------------- report
def write_summary(cfg, dirs, flow, T1, results):
    path = os.path.join(dirs["root"], "results_summary.json")
    js = {"generated": datetime.now().isoformat(timespec="minutes"), "version": __version__, "config": vars(cfg),
          "flow": flow}
    for k, v in results.items():
        if isinstance(v, pd.DataFrame):
            js[k] = json.loads(v.reset_index().to_json(orient="records"))
        else:
            js[k] = v
    with open(path, "w") as fh:
        json.dump(js, fh, indent=1, default=str)
    md = [f"# AML outcome ML results\n\nGenerated {js['generated']} · aml_outcome_ml.py {__version__}\n",
          "## Cohort flow\n", pd.Series(flow).to_frame("n").to_markdown(), "\n## Table 1\n", T1.to_markdown(index=False)]
    for k in ["OS_performance", "OS_sensitivity_no_treatment", "OS_sensitivity_intensive_only", "OS_temporal", "CR_performance", "CR_temporal", "D60_performance", "D60_temporal", "D60_no_treatment_performance", "D60_no_treatment_temporal",
              "OS_reclassification", "NGS_subset"]:
        if k in results and isinstance(results[k], pd.DataFrame) and len(results[k]):
            md += [f"\n## {k}\n", results[k].round(3).to_markdown()]
    with open(os.path.join(dirs["root"], "RESULTS.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")


# --------------------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser(description="ML outcome prediction in AML vs ELN 2022 (research use).")
    p.add_argument("--data", help="aml_analysis_dataset.csv from clean_aml_database.py")
    p.add_argument("--mutation-matrix", default=None, help="optional gene matrix keyed by patient_id")
    p.add_argument("--out", default="results_ml")
    p.add_argument("--demo", action="store_true")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--repeats", type=int, default=10, help="CV repeats for classification")
    p.add_argument("--surv-repeats", type=int, default=5, help="CV repeats for survival")
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--perm-repeats", type=int, default=10)
    p.add_argument("--split-year", type=int, default=2019)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip", default="", help="comma list of tasks to skip: OS,CR,D60,D60NOTX,NGS")
    p.add_argument("--calibrate", default="sigmoid", choices=["sigmoid", "isotonic", "none"],
                   help="add recalibrated copies of the ML classifiers (nested in the outer training folds)")
    cfg = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    if not HAS_SKSURV:
        raise SystemExit("scikit-survival is required: pip install scikit-survival")
    dirs = {"root": cfg.out, "tables": os.path.join(cfg.out, "tables"), "figures": os.path.join(cfg.out, "figures")}
    for v in dirs.values():
        os.makedirs(v, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "font.family": "DejaVu Sans"})
    if cfg.demo:
        tmp = os.path.join(cfg.out, "demo_dataset.csv")
        synthetic().to_csv(tmp, index=False)
        cfg.data = tmp
    df, flow = load_cohort(cfg.data, cfg.mutation_matrix)
    skip = {s.strip().upper() for s in cfg.skip.split(",") if s.strip()}
    log.info("Analysis cohort: %d patients, %d deaths", len(df), int(df.os_event.sum()))
    T1, miss = table1(df, dirs)
    results = {"missing": miss.to_frame()}
    if "OS" not in skip:
        S = run_survival(df, cfg, dirs, "all")
        perf = S["performance"]
        best = perf.drop(index=[i for i in perf.index if i.startswith("ELN")]).C_pooled_oof.idxmax()
        km, recl = survival_figures(S, cfg, dirs, best)
        imp = survival_importance(S, cfg, dirs, best)
        temporal = survival_temporal(df, cfg, dirs)
        no_tx = CLINICAL + GENETIC + ELN
        sens = {"ELN 2022 + age": ELN + ["age"], "Penalised Cox": no_tx, "Random survival forest": no_tx,
                "Gradient-boosted survival": no_tx, "full": no_tx}
        results["OS_sensitivity_no_treatment"] = run_survival(df, cfg, dirs, "no_treatment", sens)["performance"]
        intens = df[df["tx_intensive"] == 1]
        sens2 = {"ELN 2022": ELN, "ELN 2022 + age": ELN + ["age"], "Penalised Cox": no_tx,
                 "Random survival forest": no_tx, "Gradient-boosted survival": no_tx, "full": no_tx}
        results["OS_sensitivity_intensive_only"] = run_survival(intens, cfg, dirs, "intensive_only", sens2)["performance"]
        results.update({"OS_performance": perf, "OS_best_model": best, "OS_KM": km, "OS_reclassification": recl,
                        "OS_importance": imp.set_index("feature"), "OS_temporal": temporal.set_index("model")})
    for task, outcome in [("CR", "cr_induction"), ("D60", "death_60d")]:
        if task in skip:
            continue
        R = run_classification(df, task, outcome, cfg, dirs)
        results.update({f"{task}_performance": R["performance"].set_index("model"),
                        f"{task}_temporal": R["temporal"].set_index("model") if len(R["temporal"]) else R["temporal"],
                        f"{task}_best_model": R["best"], f"{task}_n": R["n"], f"{task}_events": R["events"]})
        if R["shap"] is not None:
            results[f"{task}_shap"] = R["shap"].set_index("feature")
    if "D60NOTX" not in skip and "D60" not in skip:
        R = run_classification(df, "D60", "death_60d", cfg, dirs, feature_override=CLINICAL + GENETIC + ELN,
                               tag="sensitivity_no_treatment_D60")
        results.update({"D60_no_treatment_performance": R["performance"].set_index("model"),
                        "D60_no_treatment_temporal": R["temporal"].set_index("model") if len(R["temporal"]) else R["temporal"]})
    if "NGS" not in skip:
        ng, genes = ngs_subset(df, cfg, dirs)
        if ng is not None:
            results["NGS_subset"] = ng
            results["NGS_genes"] = genes
    write_summary(cfg, dirs, flow, T1, results)
    log.info("DONE -> %s", os.path.abspath(cfg.out))


if __name__ == "__main__":
    main()

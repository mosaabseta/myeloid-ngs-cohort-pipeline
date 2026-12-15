#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
myeloid_ngs_cohort_pipeline.py
==============================

Research-grade, end-to-end analysis of Ion Torrent VCFs (Torrent Variant Caller /
Ion Reporter exports, e.g. Oncomine Myeloid Research panel, hg19) for a single
sample or a whole cohort, with optional clinical integration.

It merges and supersedes the three earlier drafts
  * parse_vcf / process_cohort                   (per-sample parsing, burden plot)
  * extract_cohort_matrix / run_visual_ml_pipeline (VAF matrix, UMAP, XGBoost+SHAP)
  * pymaftools oncoplot                          (replaced by a native oncoplot)
and adds the following analyses:

  1.  Robust TVC/Ion Reporter parsing: multi-allelic records, FAO/FDP-based VAF,
      FUNC=[{...}] annotation blocks, snpEff ANN / VEP CSQ fallback, .vcf.gz.
  2.  Allele-level QC: FILTER, flow depth, alt reads, VAF, GQ, strand bias (STB),
      homopolymer indel artefacts (HRUN) -- Ion Torrent-specific failure modes.
  3.  Tumour-only germline / polymorphism triage: ClinVar, population AF, rsID +
      VAF window, cohort-recurrence filter; germline-predisposition review flag.
  4.  Heuristic oncogenicity tiering (hotspots, TSG truncation, ClinVar P/LP,
      Oncomine class, NPM1 exon-12 frameshift, FLT3-ITD/TKD, CEBPA bZIP).
  5.  ELN 2022 genetic risk (molecular component, + cytogenetics if supplied).
  6.  Oncoplot, lollipop plots, per-gene VAF (clonality) plots, filtering funnel.
  7.  Pairwise co-occurrence / mutual exclusivity (Fisher, Haldane OR, BH-FDR).
  8.  Clonal hierarchy: sex-aware CCF approximation, within-patient VAF ordering,
      Bradley-Terry ranking of mutation timing with bootstrap CIs.
  9.  Gene x clinical-variable association testing with FDR control.
  10. Survival: Kaplan-Meier (ELN, genes, clusters), univariable Cox per gene
      (FDR), EPV-constrained multivariable Cox, Schoenfeld PH test, C-index.
  11. Unsupervised genomic subgroups: Jaccard hierarchical clustering
      (silhouette-selected k), UMAP + HDBSCAN, cluster enrichment testing.
  12. Supervised ML without leakage: repeated stratified CV, nested tuning,
      elastic-net LR / random forest / XGBoost, bootstrap AUROC CIs,
      label-permutation test, coefficient stability, out-of-fold SHAP.
  13. MAF export (for R maftools), auto-generated REPORT.md with methods text.

Author : Mosaab Agrof (https://github.com/mosaabseta)
Version: 1.1.0
License: MIT
Repo   : https://github.com/mosaabseta/myeloid-ngs-cohort-pipeline

Usage
-----
  # 1) Run on synthetic data first to check the environment end-to-end:
  python myeloid_ngs_cohort_pipeline.py --demo

  # 2) Real cohort (clinical CSV must contain a Sample_ID column):
  python myeloid_ngs_cohort_pipeline.py --vcf-dir ./vcf_files \
      --clinical clinical_data.csv --out results

  # Sample IDs are taken from the VCF sample column (e.g. PT001_DNA) by default.
  # To take them from filenames instead and trim a suffix:
  #   --id-source filename --id-regex "^(PT\\d+_DNA)"

Expected clinical columns (all optional except Sample_ID; rename via CLI flags):
  Sample_ID, Age, Sex, Blast_pct, Cytogenetic_risk (favorable/intermediate/adverse),
  OS_months, OS_event (1=death), Treatment_Response (binary, e.g. CR / no CR)

Requirements
------------
  required : numpy pandas scipy scikit-learn matplotlib seaborn
  optional : lifelines (survival), umap-learn + hdbscan (UMAP/HDBSCAN),
             xgboost (gradient boosting), shap (explainability)
  pip install numpy pandas scipy scikit-learn matplotlib seaborn \
              lifelines umap-learn hdbscan xgboost shap

DISCLAIMER: research use only. Tiering and ELN assignment are heuristic
approximations and are not a substitute for a validated clinical interpretation.
"""
from __future__ import annotations

__version__ = "1.1.0"

import argparse
import ast
import glob
import gzip
import itertools
import json
import logging
import os
import platform
import re
import sys
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
import seaborn as sns  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.cluster.hierarchy import fcluster, linkage  # noqa: E402
from scipy.spatial.distance import pdist, squareform  # noqa: E402

import sklearn  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import (  # noqa: E402
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    permutation_test_score,
)
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402


# --------------------------------------------------------------------------- #
# Optional dependencies (the pipeline degrades gracefully without them)
# --------------------------------------------------------------------------- #
def _optional(module_name):
    try:
        return __import__(module_name)
    except Exception:
        return None


umap = _optional("umap")
hdbscan = _optional("hdbscan")
xgb = _optional("xgboost")
shap = _optional("shap")
try:
    from lifelines import CoxPHFitter, KaplanMeierFitter
    from lifelines.statistics import multivariate_logrank_test, proportional_hazard_test

    HAS_LIFELINES = True
except Exception:
    HAS_LIFELINES = False

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
pd.options.mode.chained_assignment = None

log = logging.getLogger("myeloid_ngs")


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    vcf_dir: str = "./vcf_files"
    clinical: Optional[str] = None
    out: str = "results"
    id_source: str = "header"  # "header" (VCF sample column) or "filename"
    id_regex: Optional[str] = None

    # allele-level QC
    require_pass: bool = True
    min_depth: int = 500  # flow-corrected depth (FDP), falls back to DP
    min_alt_reads: int = 10  # FAO, falls back to AO
    min_vaf: float = 0.02
    min_gq: float = 0.0  # TVC GQ is conservative at low VAF; 0 disables
    max_strand_bias: float = 0.95  # TVC STB
    hrun_min_len: int = 6  # homopolymer length flagged for indels ...
    hrun_max_vaf: float = 0.10  # ... when VAF below this

    # germline / polymorphism triage (tumour-only)
    max_pop_af: float = 0.01
    germline_vaf_low: Tuple[float, float] = (0.40, 0.60)
    germline_vaf_high: float = 0.90
    recurrence_frac: float = 0.05
    recurrence_min_samples: int = 3
    drivers_only: bool = False

    # analysis parameters
    min_gene_freq: int = 3
    tp53_min_vaf: float = 0.10
    clonal_tie_delta: float = 0.10  # on the CCF-like (copy-adjusted) scale
    min_bt_comparisons: int = 5
    exclude_low_coverage: bool = False

    # clinical column names
    time_col: str = "OS_months"
    event_col: str = "OS_event"
    target_col: str = "Treatment_Response"
    age_col: str = "Age"
    sex_col: str = "Sex"
    blast_col: str = "Blast_pct"
    cyto_col: str = "Cytogenetic_risk"
    ml_covariates: Tuple[str, ...] = ()

    # resampling
    n_folds: int = 5
    n_repeats: int = 5
    n_permutations: int = 200
    n_bootstrap: int = 1000
    seed: int = 42
    run_ml: bool = True
    run_umap: bool = True


# --------------------------------------------------------------------------- #
# Biological knowledge base (myeloid)
# --------------------------------------------------------------------------- #
MR_GENES = {"ASXL1", "BCOR", "EZH2", "RUNX1", "SF3B1", "SRSF2", "STAG2", "U2AF1", "ZRSR2"}
X_LINKED = {"BCOR", "BCORL1", "STAG2", "ZRSR2", "PHF6", "KDM6A", "SMC1A", "ATRX"}
TSG = {
    "TP53", "RUNX1", "ASXL1", "TET2", "DNMT3A", "EZH2", "BCOR", "BCORL1", "STAG2",
    "ZRSR2", "WT1", "CUX1", "PHF6", "NF1", "KDM6A", "SH2B3", "ETV6", "RAD21",
    "SMC1A", "SMC3", "ATRX", "PRPF8", "CEBPA", "IKZF1", "DDX41",
}
GERMLINE_PREDISPOSITION = {"DDX41", "RUNX1", "CEBPA", "GATA2", "TP53", "ETV6", "ANKRD26", "SAMD9", "SAMD9L"}
HOTSPOTS: Dict[str, set] = {
    "DNMT3A": {882},
    "IDH1": {132},
    "IDH2": {140, 172},
    "NRAS": {12, 13, 61},
    "KRAS": {12, 13, 61, 146},
    "HRAS": {12, 13, 61},
    "FLT3": {835, 836},
    "KIT": {816, 822, 419, 820},
    "JAK2": {617},
    "SF3B1": {622, 625, 662, 666, 700},
    "SRSF2": {95},
    "U2AF1": {34, 157},
    "PTPN11": {61, 72, 76, 503},
    "CSF3R": {615, 618},
    "MPL": {515},
    "SETBP1": {858, 868, 869, 870, 871},
    "CBL": set(range(366, 421)),
    "GATA2": set(range(317, 399)),
}
PROTEIN_LENGTH = {
    "NPM1": 294, "FLT3": 993, "DNMT3A": 912, "IDH1": 414, "IDH2": 452, "TET2": 2002,
    "ASXL1": 1541, "RUNX1": 480, "TP53": 393, "NRAS": 189, "KRAS": 189, "CEBPA": 358,
    "WT1": 517, "SRSF2": 221, "SF3B1": 1304, "U2AF1": 240, "JAK2": 1132, "KIT": 976,
    "PTPN11": 597, "BCOR": 1755, "STAG2": 1231, "EZH2": 751, "ZRSR2": 482, "CBL": 906,
    "CSF3R": 836, "MPL": 635, "CALR": 417, "SETBP1": 1596, "GATA2": 480, "PHF6": 365,
    "ETV6": 452, "IKZF1": 519, "NF1": 2839, "ZRSR2_": 482,
}
NONSYN = {
    "Missense_Mutation", "Nonsense_Mutation", "Frame_Shift_Ins", "Frame_Shift_Del",
    "In_Frame_Ins", "In_Frame_Del", "Splice_Site", "Nonstop_Mutation", "Translation_Start_Site",
}
TRUNCATING = {"Nonsense_Mutation", "Frame_Shift_Ins", "Frame_Shift_Del", "Splice_Site"}
CLASS_COLORS = {
    "Missense_Mutation": "#1f78b4",
    "Nonsense_Mutation": "#e31a1c",
    "Frame_Shift_Ins": "#6a3d9a",
    "Frame_Shift_Del": "#b15928",
    "In_Frame_Ins": "#ff7f00",
    "In_Frame_Del": "#fdbf6f",
    "Splice_Site": "#33a02c",
    "Nonstop_Mutation": "#fb9a99",
    "Translation_Start_Site": "#a6cee3",
    "Multi_Hit": "#000000",
}
AA3 = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E",
    "Gly": "G", "His": "H", "Ile": "I", "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F",
    "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V", "Ter": "*",
    "Sec": "U", "Xaa": "X",
}
POSITIVE_TOKENS = {"1", "yes", "y", "true", "cr", "responder", "response", "positive", "high", "event"}
ELN_ORDER = ["Favorable", "Intermediate", "Adverse"]
ELN_COLORS = {"Favorable": "#1b9e77", "Intermediate": "#7570b3", "Adverse": "#d95f02"}


# --------------------------------------------------------------------------- #
# Small utilities
# --------------------------------------------------------------------------- #
def _mkdirs(out: str) -> Dict[str, str]:
    d = {"root": out, "tables": os.path.join(out, "tables"), "figures": os.path.join(out, "figures")}
    for p in d.values():
        os.makedirs(p, exist_ok=True)
    return d


def _to_float(x) -> Optional[float]:
    if x is None or x is True:
        return None
    try:
        s = str(x).strip()
        if s in ("", ".", "NA", "nan", "None"):
            return None
        return float(s)
    except (TypeError, ValueError):
        return None


def _first(*vals):
    for v in vals:
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            return v
    return None


def _split_list(val, n: int) -> List[Optional[str]]:
    if val is None or val is True:
        return [None] * n
    parts = str(val).split(",")
    if len(parts) == n:
        return parts
    if len(parts) == 1:
        return parts * n
    return (parts + [None] * n)[:n]


def bh_fdr(pvals) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (NaN-safe)."""
    p = np.asarray(pvals, dtype=float)
    q = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    if ok.sum() == 0:
        return q
    pv = p[ok]
    n = len(pv)
    order = np.argsort(pv)
    ranked = pv[order] * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    res = np.empty(n)
    res[order] = np.minimum(adj, 1.0)
    q[ok] = res
    return q


def _savefig(fig, path: str, dpi: int = 300):
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    log.info("  figure -> %s", path)


def _save_table(df: pd.DataFrame, path: str, index: bool = False):
    df.to_csv(path, index=index)
    log.info("  table  -> %s", path)


def _open_text(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def _file_stem(path: str) -> str:
    b = os.path.basename(path)
    for ext in (".gz", ".vcf"):
        if b.endswith(ext):
            b = b[: -len(ext)]
    return b


def _apply_id_regex(s: str, id_regex: Optional[str]) -> str:
    if not id_regex:
        return s
    m = re.search(id_regex, s)
    if not m:
        return s
    return m.group(1) if m.groups() else m.group(0)


# --------------------------------------------------------------------------- #
# INFO / annotation parsing
# --------------------------------------------------------------------------- #
def _extract_bracketed(info: str, key: str) -> Tuple[Optional[str], str]:
    """Pull a KEY=[...] value (which may contain ',' ':' '=' and quotes) out of INFO."""
    m = re.search(r"(?:^|;)" + re.escape(key) + r"=", info)
    if not m:
        return None, info
    start = m.start() + (1 if info[m.start()] == ";" else 0)
    vstart = m.end()
    if vstart >= len(info) or info[vstart] not in "[{":
        return None, info
    depth, quote, i = 0, None, vstart
    while i < len(info):
        c = info[i]
        if quote:
            if c == quote:
                quote = None
        elif c in "'\"":
            quote = c
        elif c in "[{":
            depth += 1
        elif c in "]}":
            depth -= 1
            if depth == 0:
                break
        i += 1
    value = info[vstart : i + 1]
    rest = (info[:start] + info[i + 1 :]).strip(";").replace(";;", ";")
    return value, rest


def parse_info(info: str) -> Dict[str, object]:
    out: Dict[str, object] = {}
    if not info or info == ".":
        return out
    func_raw, rest = _extract_bracketed(info, "FUNC")
    if func_raw:
        out["FUNC"] = func_raw
    for item in rest.split(";"):
        if not item:
            continue
        k, sep, v = item.partition("=")
        out[k] = v if sep else True
    return out


def parse_func(raw) -> List[Dict[str, str]]:
    """Parse Ion Reporter FUNC=[{'gene':'DNMT3A',...}, {...}] into a list of dicts."""
    if not raw or raw is True:
        return []
    try:
        obj = ast.literal_eval(str(raw))
        if isinstance(obj, dict):
            obj = [obj]
        return [{str(k): str(v) for k, v in d.items()} for d in obj if isinstance(d, dict)]
    except Exception:
        out = []
        for chunk in re.split(r"\}\s*,\s*\{", str(raw)):
            d = dict(re.findall(r"['\"]([^'\"]+)['\"]\s*:\s*['\"]?([^,'\"\}\]]*)['\"]?", chunk))
            if d:
                out.append(d)
        return out


def _parse_ann(raw, alt: str) -> Dict[str, str]:
    """snpEff ANN: Allele|Annotation|Impact|Gene_Name|Gene_ID|Feature_Type|Feature_ID|Biotype|Rank|HGVS.c|HGVS.p"""
    if not raw or raw is True:
        return {}
    entries = [e.split("|") for e in str(raw).split(",")]
    pick = next((e for e in entries if e and e[0] == alt), entries[0] if entries else None)
    if not pick or len(pick) < 11:
        return {}
    return {
        "gene": pick[3], "function": pick[1], "location": pick[1], "transcript": pick[6],
        "exon": pick[8].split("/")[0], "coding": pick[9], "protein": pick[10],
    }


def _parse_csq(raw, fields: Optional[List[str]], alt: str) -> Dict[str, str]:
    if not raw or raw is True or not fields:
        return {}
    entries = [dict(zip(fields, e.split("|"))) for e in str(raw).split(",")]
    pick = next((e for e in entries if e.get("Allele") == alt), entries[0] if entries else None)
    if not pick:
        return {}
    prot = pick.get("HGVSp", "")
    prot = prot.split(":")[-1] if prot else ""
    return {
        "gene": pick.get("SYMBOL", ""), "function": pick.get("Consequence", ""),
        "location": pick.get("Consequence", ""), "transcript": pick.get("Feature", ""),
        "exon": str(pick.get("EXON", "")).split("/")[0], "coding": str(pick.get("HGVSc", "")).split(":")[-1],
        "protein": prot, "CLNSIG": pick.get("CLIN_SIG", ""),
        "gnomAD_AF": pick.get("gnomAD_AF", pick.get("gnomADe_AF", "")),
    }


_POP_KEY_RE = re.compile(r"(gnomad|exac|1000g|g1000|kg_af|maf|5000exomes|esp|popmax|popfreq|topmed)", re.I)


def _population_af(*dicts) -> Optional[float]:
    vals = []
    for d in dicts:
        for k, v in d.items():
            if k.upper() in ("AF", "FAO", "FDP", "FUNC") or v is True:
                continue
            if _POP_KEY_RE.search(k):
                for num in re.findall(r"(?<![\w.])(\d*\.?\d+(?:[eE]-?\d+)?)", str(v)):
                    try:
                        f = float(num)
                    except ValueError:
                        continue
                    if 0.0 <= f <= 1.0:
                        vals.append(f)
    return max(vals) if vals else None


def _select_func_entry(entries: List[Dict[str, str]], ref: str, alt: str) -> Dict[str, str]:
    if not entries:
        return {}
    for e in entries:
        if e.get("origAlt") == alt and e.get("origRef", ref) == ref:
            return e
    for e in entries:
        if e.get("origAlt") == alt or e.get("normalizedAlt") == alt:
            return e
    return entries[0]


def _clean_token(x) -> str:
    return re.sub(r"[\[\]'\" ]", "", str(x or ""))


def normalize_consequence(function, location, ref: str, alt: str) -> str:
    """Map TVC/Ion Reporter, snpEff and VEP consequence vocabularies to MAF classes."""
    f = _clean_token(function).lower()
    loc = _clean_token(location).lower()
    text = f + "," + loc
    has = lambda *toks: any(t in text for t in toks)  # noqa: E731
    diff = len(alt) - len(ref)
    if has("splicesite", "splice_acceptor", "splice_donor", "splice_site"):
        return "Splice_Site"
    if has("nonsense", "stop_gained", "stopgain"):
        return "Nonsense_Mutation"
    if has("nonframeshiftinsertion", "inframe_insertion"):
        return "In_Frame_Ins"
    if has("nonframeshiftdeletion", "inframe_deletion"):
        return "In_Frame_Del"
    if has("nonframeshiftblocksubstitution", "nonframeshift"):
        return "In_Frame_Ins" if diff > 0 else "In_Frame_Del"
    if has("frameshiftinsertion"):
        return "Frame_Shift_Ins"
    if has("frameshiftdeletion", "frameshiftblocksubstitution"):
        return "Frame_Shift_Del"
    if has("frameshift"):
        return "Frame_Shift_Ins" if diff > 0 else "Frame_Shift_Del"
    if has("stoploss", "stop_lost"):
        return "Nonstop_Mutation"
    if has("startloss", "start_lost", "startlost"):
        return "Translation_Start_Site"
    if has("missense", "nonsynonymous", "protein_altering"):
        return "Missense_Mutation"
    if has("synonymous", "refallele", "stop_retained"):
        return "Silent"
    if has("utr_3", "3_prime_utr", "utr3"):
        return "3'UTR"
    if has("utr_5", "5_prime_utr", "utr5"):
        return "5'UTR"
    if has("intronic", "intron"):
        return "Intron"
    if has("upstream", "downstream", "intergenic"):
        return "Flank"
    if has("exonic", "coding"):
        if diff != 0:
            if diff % 3 != 0:
                return "Frame_Shift_Ins" if diff > 0 else "Frame_Shift_Del"
            return "In_Frame_Ins" if diff > 0 else "In_Frame_Del"
    return "Unknown"


def variant_type(ref: str, alt: str) -> str:
    if len(ref) == len(alt) == 1:
        return "SNP"
    if len(ref) == len(alt):
        return "DNP" if len(ref) == 2 else "ONP"
    if len(alt) > len(ref):
        return "INS"
    if len(alt) < len(ref):
        return "DEL"
    return "COMPLEX"


_PROT_RE = re.compile(r"p\.\(?(?:[A-Z][a-z]{2}|[A-Z\*])(\d+)")


def protein_position(p) -> float:
    if not isinstance(p, str):
        return np.nan
    m = _PROT_RE.search(p)
    return float(m.group(1)) if m else np.nan


def hgvsp_short(p) -> str:
    if not isinstance(p, str) or "p." not in p:
        return ""
    s = p[p.index("p.") :].replace("(", "").replace(")", "")
    for k, v in AA3.items():
        s = s.replace(k, v)
    return s


def normalize_clnsig(x) -> str:
    s = _clean_token(x).lower()
    if not s or s in ("nan", "none", "."):
        return ""
    if "conflicting" in s:
        return "conflicting"
    if "pathogenic" in s and "benign" not in s:
        return "pathogenic"
    if "benign" in s and "pathogenic" not in s:
        return "benign"
    if "uncertain" in s or "vus" in s:
        return "vus"
    return "other"


# --------------------------------------------------------------------------- #
# VCF parsing
# --------------------------------------------------------------------------- #
def _parse_vcf_full(path: str, id_source: str = "header", id_regex: Optional[str] = None):
    """Return (list_of_called_allele_dicts, coverage_stats_dict, sample_id)."""
    sample_hdr, csq_fields = None, None
    calls, depths = [], []
    n_records = n_pass = 0
    with _open_text(path) as fh:
        for line in fh:
            if line.startswith("##"):
                if line.startswith("##INFO=<ID=CSQ"):
                    m = re.search(r"Format: ([^\">]+)", line)
                    if m:
                        csq_fields = m.group(1).strip().split("|")
                continue
            if line.startswith("#CHROM"):
                cols = line.rstrip("\n").split("\t")
                if len(cols) > 9:
                    sample_hdr = cols[9]
                continue
            if not line.strip():
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 8:
                continue
            n_records += 1
            chrom, pos, vid, ref, alt_s, qual, filt, info_s = f[:8]
            fmt = dict(zip(f[8].split(":"), f[9].split(":"))) if len(f) > 9 else {}
            info = parse_info(info_s)
            alts = alt_s.split(",")
            n = len(alts)

            fdp = _first(_to_float(fmt.get("FDP")), _to_float(info.get("FDP")))
            dp = _first(_to_float(fmt.get("DP")), _to_float(info.get("DP")))
            depth = _first(fdp, dp)
            if depth is not None:
                depths.append(depth)
            if filt in ("PASS", "."):
                n_pass += 1

            gt = fmt.get("GT", "./.")
            alleles = {int(a) for a in re.split(r"[/|]", gt) if a.isdigit()}
            called = sorted(a for a in alleles if a > 0)
            if not called:
                continue  # 0/0 hotspot rows and no-calls contribute only to coverage

            gq = _to_float(fmt.get("GQ"))
            af_l = _split_list(fmt.get("AF", info.get("AF")), n)
            fao_l = _split_list(fmt.get("FAO", info.get("FAO")), n)
            ao_l = _split_list(fmt.get("AO", info.get("AO")), n)
            fsaf_l = _split_list(fmt.get("FSAF", info.get("FSAF")), n)
            fsar_l = _split_list(fmt.get("FSAR", info.get("FSAR")), n)
            stb_l = _split_list(info.get("STB"), n)
            hrun_l = _split_list(info.get("HRUN"), n)
            func_entries = parse_func(info.get("FUNC"))
            ids = [t for t in re.split(r"[;,]", vid) if t and t != "."]
            rsid = next((t for t in ids if t.lower().startswith("rs")), "")
            cosmic = next((t for t in ids if t.upper().startswith("COSM") or t.upper().startswith("COSV")), "")
            if not cosmic:
                cosmic = next((str(v) for k, v in info.items() if "cosmic" in k.lower() and v is not True), "")

            for i in called:
                if i > n:
                    continue
                alt = alts[i - 1]
                if alt in ("*", "<NON_REF>", "."):
                    continue
                fao = _to_float(fao_l[i - 1])
                ao = _to_float(ao_l[i - 1])
                af_rep = _to_float(af_l[i - 1])
                alt_reads = _first(fao, ao)
                if fao is not None and fdp:
                    vaf = fao / fdp
                elif af_rep is not None:
                    vaf = af_rep
                elif ao is not None and dp:
                    vaf = ao / dp
                else:
                    vaf = None

                stb = _to_float(stb_l[i - 1])
                if stb is None:
                    a, b = _to_float(fsaf_l[i - 1]), _to_float(fsar_l[i - 1])
                    if a is not None and b is not None and (a + b) > 0:
                        stb = max(a, b) / (a + b)

                ann = _select_func_entry(func_entries, ref, alt)
                if not ann:
                    ann = _parse_ann(info.get("ANN"), alt) or _parse_csq(info.get("CSQ"), csq_fields, alt)
                gene = ann.get("gene") or str(
                    _first(info.get("GENE"), info.get("GENE_NAME"), info.get("Gene"), info.get("SYMBOL")) or ""
                )
                gene = _clean_token(gene).split(",")[0] or "Unknown"
                clnsig = next((v for k, v in ann.items() if k.upper().startswith("CLNSIG")), None)
                if clnsig is None:
                    clnsig = next((str(v) for k, v in info.items() if k.upper().startswith("CLNSIG")), "")
                if not rsid:
                    rsid = next((v for k, v in ann.items()
                                 if (k.lower() in ("dbsnp", "rsid") or k.upper().startswith("CLNID"))
                                 and str(v).lower().startswith("rs")), "")

                calls.append(
                    {
                        "source_file": os.path.basename(path),
                        "CHROM": chrom, "POS": int(pos), "ID": vid, "REF": ref, "ALT": alt,
                        "QUAL": _to_float(qual), "FILTER": filt, "GT": gt, "GQ": gq,
                        "depth": depth, "FDP": fdp, "DP": dp, "alt_reads": alt_reads,
                        "VAF": vaf, "AF_reported": af_rep, "strand_bias": stb,
                        "HRUN": _to_float(hrun_l[i - 1]), "panel_hotspot": "HS" in info,
                        "gene": gene,
                        "function": _clean_token(ann.get("function", "")),
                        "location": _clean_token(ann.get("location", "")),
                        "protein": ann.get("protein", ""), "coding": ann.get("coding", ""),
                        "transcript": ann.get("transcript", ""), "exon": ann.get("exon", ""),
                        "clnsig": _clean_token(clnsig),
                        "oncomine_variant_class": _clean_token(ann.get("oncomineVariantClass", "")),
                        "oncomine_gene_class": _clean_token(ann.get("oncomineGeneClass", "")),
                        "rsid": rsid, "cosmic_id": cosmic,
                        "pop_af": _population_af({k: v for k, v in info.items() if k != "FUNC"}, ann),
                        "variant_key": f"{chrom}:{pos}:{ref}>{alt}",
                    }
                )

    base = sample_hdr if (id_source == "header" and sample_hdr) else _file_stem(path)
    sample_id = _apply_id_regex(base, id_regex)
    for c in calls:
        c["Sample_ID"] = sample_id
    dep = np.array(depths, dtype=float) if depths else np.array([np.nan])
    cov = {
        "Sample_ID": sample_id,
        "source_file": os.path.basename(path),
        "n_records": n_records,
        "n_records_PASS": n_pass,
        "median_depth": float(np.nanmedian(dep)) if depths else np.nan,
        "p10_depth": float(np.nanpercentile(dep, 10)) if depths else np.nan,
        "n_called_alleles_raw": len(calls),
    }
    return calls, cov, sample_id


def parse_vcf(file_path: str, id_source: str = "header", id_regex: Optional[str] = None) -> pd.DataFrame:
    """
    [Original function, rewritten] Parse one VCF and return all *called* alleles
    (GT contains a non-reference allele) with depth/VAF/annotation columns.
    Multi-allelic records are split; VAF = FAO/FDP where available.
    """
    calls, _, _ = _parse_vcf_full(file_path, id_source, id_regex)
    return pd.DataFrame(calls)


# --------------------------------------------------------------------------- #
# Annotation, QC and classification
# --------------------------------------------------------------------------- #
def _oncogenic_evidence(r) -> str:
    ev = []
    g, cls, pp = r.gene, r.Variant_Classification, r.protein_pos
    if cls not in NONSYN:
        return ""
    if r.clinvar == "pathogenic":
        ev.append("ClinVar_P/LP")
    ovc = str(r.oncomine_variant_class).lower()
    if ovc in ("hotspot", "deleterious"):
        ev.append(f"Oncomine_{ovc}")
    if g in HOTSPOTS and not pd.isna(pp) and int(pp) in HOTSPOTS[g]:
        ev.append("known_hotspot")
    if g == "NPM1" and cls in ("Frame_Shift_Ins", "Frame_Shift_Del") and (pd.isna(pp) or pp >= 280):
        ev.append("NPM1_exon12_frameshift")
    if r.flt3_itd:
        ev.append("FLT3-ITD")
    if g == "TP53" and cls in ("Missense_Mutation", "In_Frame_Del", "In_Frame_Ins") and not pd.isna(pp) and 94 <= pp <= 312:
        ev.append("TP53_DBD")
    if g in TSG and cls in TRUNCATING:
        ev.append("TSG_truncating")
    if g == "CALR" and cls in ("Frame_Shift_Ins", "Frame_Shift_Del") and (pd.isna(pp) or pp >= 350):
        ev.append("CALR_exon9_frameshift")
    if r.cebpa_bzip:
        ev.append("CEBPA_bZIP_inframe")
    if r.panel_hotspot and not ev:
        ev.append("panel_hotspot_allele")
    return ";".join(dict.fromkeys(ev))


KNOWN_POLYMORPHISMS = [
    ("TP53", r"Pro72Arg|P72R"),        # rs1042522
    ("TP53", r"Arg72Pro"),
    ("TET2", r"Ile1762Val|Pro363Leu|Leu1721Trp|His1778Arg|Pro29Arg"),
    ("SH2B3", r"Trp262Arg"),           # rs3184504
    ("ASXL1", r"Leu815Pro"),
    ("KIT", r"Met541Leu"),
    ("NOTCH1", r"Asp1698Asp"),
]

STRONG_EVIDENCE = ("ClinVar_P/LP", "Oncomine_hotspot", "known_hotspot", "NPM1_exon12_frameshift",
                   "FLT3-ITD", "CEBPA_bZIP_inframe", "CALR_exon9_frameshift", "TP53_DBD")


def _strong(ev) -> bool:
    """Curated / database evidence. Heuristic-only evidence (TSG truncation, panel hotspot
    flag, Oncomine 'deleterious') can be overridden by ClinVar benign or cohort recurrence."""
    return any(t in str(ev) for t in STRONG_EVIDENCE)


def annotate_and_classify(calls: pd.DataFrame, cfg: Config, n_samples: int) -> pd.DataFrame:
    """Add consequence classes, QC reasons, germline triage, oncogenicity tier."""
    if calls.empty:
        return calls
    df = calls.copy()
    df["Variant_Classification"] = [
        normalize_consequence(f, l, r, a) for f, l, r, a in zip(df["function"], df["location"], df["REF"], df["ALT"])
    ]
    df["Variant_Type"] = [variant_type(r, a) for r, a in zip(df["REF"], df["ALT"])]
    df["protein_pos"] = pd.to_numeric(df["protein"].map(protein_position), errors="coerce")
    df["HGVSp_Short"] = df["protein"].map(hgvsp_short)
    df["clinvar"] = df["clnsig"].map(normalize_clnsig)
    ins_len = df["ALT"].str.len() - df["REF"].str.len()
    is_flt3 = df["gene"].eq("FLT3")
    df["flt3_itd"] = is_flt3 & (ins_len >= 3) & (ins_len % 3 == 0) & (
        df["protein_pos"].isna() | df["protein_pos"].between(560, 650)
    )
    df["flt3_tkd"] = is_flt3 & df["protein_pos"].isin([835, 836]) & df["Variant_Classification"].isin(
        ["Missense_Mutation", "In_Frame_Del", "In_Frame_Ins"]
    )
    df["cebpa_bzip"] = (
        df["gene"].eq("CEBPA")
        & df["Variant_Classification"].isin(["In_Frame_Ins", "In_Frame_Del", "Missense_Mutation"])
        & df["protein_pos"].between(278, 345)
    )
    df["feature"] = df["gene"]
    df.loc[is_flt3, "feature"] = "FLT3-other"
    df.loc[df["flt3_itd"], "feature"] = "FLT3-ITD"
    df.loc[df["flt3_tkd"], "feature"] = "FLT3-TKD"
    df["oncogenic_evidence"] = [_oncogenic_evidence(r) for r in df.itertuples(index=False)]
    # common polymorphisms that annotators often write as multi-codon changes, so ClinVar labels miss them
    known = pd.Series(False, index=df.index)
    for g, pat in KNOWN_POLYMORPHISMS:
        known |= df["gene"].eq(g) & df["protein"].astype(str).str.contains(pat, regex=True)
    df.loc[known, "clinvar"] = "benign"
    df.loc[known, "oncogenic_evidence"] = ""

    # ---- allele-level QC -------------------------------------------------
    reasons = []
    for r in df.itertuples(index=False):
        rs = []
        if cfg.require_pass and str(r.FILTER) not in ("PASS", "."):
            rs.append(f"FILTER:{r.FILTER}")
        if r.depth is None or pd.isna(r.depth) or r.depth < cfg.min_depth:
            rs.append("low_depth")
        if r.alt_reads is not None and not pd.isna(r.alt_reads) and r.alt_reads < cfg.min_alt_reads:
            rs.append("low_alt_reads")
        if r.VAF is None or pd.isna(r.VAF) or r.VAF < cfg.min_vaf:
            rs.append("low_VAF")
        if cfg.min_gq > 0 and r.GQ is not None and not pd.isna(r.GQ) and r.GQ < cfg.min_gq:
            rs.append("low_GQ")
        if r.strand_bias is not None and not pd.isna(r.strand_bias) and r.strand_bias > cfg.max_strand_bias:
            rs.append("strand_bias")
        if (
            r.Variant_Type in ("INS", "DEL")
            and r.HRUN is not None
            and not pd.isna(r.HRUN)
            and r.HRUN >= cfg.hrun_min_len
            and (r.VAF is None or pd.isna(r.VAF) or r.VAF < cfg.hrun_max_vaf)
        ):
            rs.append("homopolymer_indel")
        reasons.append(";".join(rs))
    df["qc_reason"] = reasons

    # ---- germline / somatic triage -----------------------------------------
    lo, hi = cfg.germline_vaf_low
    in_window = df["VAF"].between(lo, hi) | (df["VAF"] >= cfg.germline_vaf_high)
    classes = []
    for r, win in zip(df.itertuples(index=False), in_window):
        ev = r.oncogenic_evidence
        pop = r.pop_af if (r.pop_af is not None and not pd.isna(r.pop_af)) else None
        if r.qc_reason:
            classes.append("QC_fail")
        elif r.Variant_Classification not in NONSYN:
            classes.append("non_coding_or_silent")
        elif not _strong(ev) and (r.clinvar == "benign" or (pop is not None and pop >= cfg.max_pop_af)):
            classes.append("benign_polymorphism")
        elif not _strong(ev) and win and (bool(r.rsid) or (pop is not None and pop > 0)):
            classes.append("possible_germline")
        elif ev:
            classes.append("somatic_driver")
        else:
            classes.append("somatic_VUS")
    df["final_class"] = classes

    # cohort recurrence: same allele in many patients without oncogenic evidence
    qc_ok = df[df["qc_reason"] == ""]
    rec_n = qc_ok.groupby("variant_key")["Sample_ID"].nunique()
    rec_frac = rec_n / max(n_samples, 1)
    weak = ~df["oncogenic_evidence"].map(_strong)
    m = (
        (df["final_class"].isin(["somatic_VUS", "possible_germline"]) | (df["final_class"].eq("somatic_driver") & weak))
        & df["variant_key"].map(rec_frac).fillna(0).ge(cfg.recurrence_frac)
        & df["variant_key"].map(rec_n).fillna(0).ge(cfg.recurrence_min_samples)
    )
    df.loc[m, "final_class"] = "recurrent_polymorphism_or_artifact"
    df["cohort_recurrence_n"] = df["variant_key"].map(rec_n).fillna(0).astype(int)

    tier_map = {
        "somatic_driver": "Tier I/II (heuristic)",
        "somatic_VUS": "Tier III (VUS)",
        "benign_polymorphism": "Tier IV (benign)",
        "possible_germline": "Germline? (review)",
        "recurrent_polymorphism_or_artifact": "Tier IV (recurrent)",
    }
    df["tier"] = df["final_class"].map(tier_map).fillna("")
    df["germline_predisposition_review"] = (
        df["gene"].isin(GERMLINE_PREDISPOSITION)
        & df["final_class"].isin(["somatic_driver", "somatic_VUS"])
        & in_window
    )
    analysed = ["somatic_driver"] if cfg.drivers_only else ["somatic_driver", "somatic_VUS"]
    df["in_analysis_set"] = df["final_class"].isin(analysed)
    return df


# --------------------------------------------------------------------------- #
# Cohort processing
# --------------------------------------------------------------------------- #
def load_clinical(path: Optional[str]) -> Optional[pd.DataFrame]:
    if not path:
        return None
    if not os.path.exists(path):
        log.warning("Clinical file not found: %s (continuing without clinical data)", path)
        return None
    df = pd.read_csv(path) if not path.endswith((".xlsx", ".xls")) else pd.read_excel(path)
    if "Sample_ID" not in df.columns:
        cand = [c for c in df.columns if re.sub(r"[^a-z]", "", c.lower()) in ("sampleid", "sample", "id", "patientid")]
        df = df.rename(columns={(cand[0] if cand else df.columns[0]): "Sample_ID"})
        log.warning("No 'Sample_ID' column; using '%s'", cand[0] if cand else "first column")
    df["Sample_ID"] = df["Sample_ID"].astype(str).str.strip()
    return df


def process_cohort(vcf_directory: str, clinical_csv_path: Optional[str] = None,
                   cfg: Optional[Config] = None, make_outputs: bool = True) -> Dict[str, object]:
    """
    [Original function, extended] Parse every VCF in a directory, classify alleles,
    compute sample QC and burden, merge clinical data, write tables/figures.
    """
    cfg = cfg or Config(vcf_dir=vcf_directory)
    dirs = _mkdirs(cfg.out) if make_outputs else None
    files = sorted(
        glob.glob(os.path.join(vcf_directory, "*.vcf")) + glob.glob(os.path.join(vcf_directory, "*.vcf.gz"))
    )
    if not files:
        raise FileNotFoundError(f"No .vcf / .vcf.gz files in {vcf_directory}")
    log.info("Found %d VCF files. Parsing ...", len(files))

    all_calls, cov_rows = [], []
    for f in files:
        try:
            calls, cov, _ = _parse_vcf_full(f, cfg.id_source, cfg.id_regex)
            all_calls.extend(calls)
            cov_rows.append(cov)
        except Exception as e:  # keep going on a corrupt file
            log.error("Failed to parse %s: %s", f, e)
    coverage = pd.DataFrame(cov_rows)
    dup = coverage["Sample_ID"][coverage["Sample_ID"].duplicated()].unique()
    if len(dup):
        log.warning("Duplicate sample IDs (%s) - later files will be merged under the same ID; "
                    "use --id-regex / --id-source to disambiguate.", ", ".join(map(str, dup[:10])))
    samples = list(dict.fromkeys(coverage["Sample_ID"]))
    calls = pd.DataFrame(all_calls)
    if calls.empty:
        raise RuntimeError("No called (non-0/0) alleles found in any VCF.")
    calls = annotate_and_classify(calls, cfg, n_samples=len(samples))
    if (calls["gene"] == "Unknown").mean() > 0.5:
        log.warning(">50%% of calls lack gene annotation (no FUNC/ANN/CSQ). Annotate with VEP/snpEff first.")

    # ---- sample-level QC and burden ---------------------------------------
    coverage["low_coverage_flag"] = coverage["median_depth"] < cfg.min_depth
    ana = calls[calls["in_analysis_set"]]
    summ = coverage.set_index("Sample_ID")
    summ["n_qc_pass"] = calls[calls["qc_reason"] == ""].groupby("Sample_ID").size()
    summ["n_somatic_candidates"] = ana.groupby("Sample_ID").size()
    summ["n_drivers"] = calls[calls["final_class"] == "somatic_driver"].groupby("Sample_ID").size()
    summ["n_genes_mutated"] = ana.groupby("Sample_ID")["gene"].nunique()
    summ["mean_VAF_somatic"] = ana.groupby("Sample_ID")["VAF"].mean()
    summ["max_VAF_somatic"] = ana.groupby("Sample_ID")["VAF"].max()
    for c in ("n_qc_pass", "n_somatic_candidates", "n_drivers", "n_genes_mutated"):
        summ[c] = summ[c].fillna(0).astype(int)
    sample_summary = summ.reset_index()

    if cfg.exclude_low_coverage:
        bad = set(sample_summary.loc[sample_summary["low_coverage_flag"], "Sample_ID"])
        if bad:
            log.warning("Excluding %d low-coverage samples", len(bad))
            samples = [s for s in samples if s not in bad]
            calls = calls[~calls["Sample_ID"].isin(bad)]
            ana = ana[~ana["Sample_ID"].isin(bad)]
            sample_summary = sample_summary[~sample_summary["Sample_ID"].isin(bad)]

    clinical = load_clinical(clinical_csv_path)
    if clinical is not None:
        missing_clin = sorted(set(samples) - set(clinical["Sample_ID"]))
        missing_vcf = sorted(set(clinical["Sample_ID"]) - set(samples))
        log.info("Clinical merge: %d/%d VCF samples matched; %d VCF samples lack clinical rows; "
                 "%d clinical rows lack a VCF.", len(samples) - len(missing_clin), len(samples),
                 len(missing_clin), len(missing_vcf))
        if len(missing_clin) == len(samples):
            log.error("NO sample IDs matched the clinical file. Check --id-source / --id-regex. "
                      "Example VCF IDs: %s | clinical IDs: %s", samples[:3], clinical["Sample_ID"].head(3).tolist())
        sample_summary = sample_summary.merge(clinical, on="Sample_ID", how="left")

    res = {"calls": calls, "analysis_calls": ana.copy(), "samples": samples, "coverage": coverage,
           "sample_summary": sample_summary, "clinical": clinical}

    if make_outputs:
        t, fdir = dirs["tables"], dirs["figures"]
        _save_table(calls, os.path.join(t, "Cohort_All_Variants.csv"))
        _save_table(ana, os.path.join(t, "Cohort_Somatic_Candidates.csv"))
        _save_table(sample_summary, os.path.join(t, "Cohort_Sample_Summary.csv"))
        _save_table(calls[calls["germline_predisposition_review"]],
                    os.path.join(t, "Germline_Predisposition_Review.csv"))
        export_maf(calls[calls["Variant_Classification"].isin(NONSYN) & (calls["qc_reason"] == "")],
                   os.path.join(t, "cohort_nonsynonymous_qcpass.maf"))
        export_maf(ana, os.path.join(t, "cohort_somatic_candidates.maf"))
        _plot_qc_figures(calls, sample_summary, cfg, fdir)
        if clinical is None:
            write_clinical_template(samples, os.path.join(dirs["root"], "clinical_template.csv"), cfg)
    return res


CLINICAL_TEMPLATE_COLUMNS = [
    ("Age", "years at diagnosis"),
    ("Sex", "M / F"),
    ("Blast_pct", "bone-marrow blast % at diagnosis"),
    ("WBC", "x10^9/L at diagnosis"),
    ("Cytogenetic_risk", "favorable / intermediate / adverse (ELN 2022 karyotype + fusions)"),
    ("Treatment_Response", "CR / No_CR after induction"),
    ("OS_months", "months from diagnosis to death or last follow-up"),
    ("OS_event", "1 = died, 0 = alive at last follow-up"),
]


def write_clinical_template(samples: List[str], path: str, cfg: Config):
    """Stage-1 helper: a clinical sheet pre-filled with the exact Sample_IDs found in the VCFs."""
    names = {"Age": cfg.age_col, "Sex": cfg.sex_col, "Blast_pct": cfg.blast_col,
             "Cytogenetic_risk": cfg.cyto_col, "Treatment_Response": cfg.target_col,
             "OS_months": cfg.time_col, "OS_event": cfg.event_col}
    cols = [names.get(c, c) for c, _ in CLINICAL_TEMPLATE_COLUMNS]
    df = pd.DataFrame({"Sample_ID": samples, **{c: "" for c in cols}})
    df.to_csv(path, index=False)
    guide = os.path.splitext(path)[0] + "_GUIDE.txt"
    with open(guide, "w", encoding="utf-8") as fh:
        fh.write("Fill clinical_template.csv (one row per Sample_ID; do not edit the Sample_ID column).\n"
                 "Leave a cell empty if unknown. Extra columns are allowed and will be tested too.\n\n")
        for (c, desc), name in zip(CLINICAL_TEMPLATE_COLUMNS, cols):
            fh.write(f"  {name:<22} {desc}\n")
        fh.write("\nThen re-run with:  --clinical clinical_template.csv\n")
    log.info("  clinical template -> %s (fill it, then re-run with --clinical)", path)


def export_maf(df: pd.DataFrame, path: str):
    """Minimal MAF (maftools-compatible) export."""
    if df.empty:
        return
    maf = pd.DataFrame({
        "Hugo_Symbol": df["gene"],
        "Chromosome": df["CHROM"].astype(str).str.replace("chr", "", regex=False),
        "Start_Position": df["POS"],
        "End_Position": df["POS"] + df["REF"].str.len() - 1,
        "Reference_Allele": df["REF"],
        "Tumor_Seq_Allele2": df["ALT"],
        "Variant_Classification": df["Variant_Classification"],
        "Variant_Type": df["Variant_Type"],
        "Tumor_Sample_Barcode": df["Sample_ID"],
        "HGVSp_Short": df["HGVSp_Short"],
        "HGVSc": df["coding"],
        "Transcript_ID": df["transcript"],
        "t_depth": df["depth"],
        "t_alt_count": df["alt_reads"],
        "t_vaf": df["VAF"],
        "NCBI_Build": "GRCh37",
    })
    maf.to_csv(path, sep="\t", index=False)
    log.info("  maf    -> %s", path)


def _plot_qc_figures(calls: pd.DataFrame, summary: pd.DataFrame, cfg: Config, fdir: str):
    sns.set_theme(style="whitegrid", context="paper")
    # 1. burden
    fig, ax = plt.subplots(figsize=(5, 5))
    long = summary.melt(id_vars="Sample_ID", value_vars=["n_somatic_candidates", "n_drivers"],
                        var_name="set", value_name="count")
    sns.boxplot(data=long, x="set", y="count", color="#d9d9d9", showfliers=False, ax=ax)
    sns.stripplot(data=long, x="set", y="count", color="black", alpha=0.5, jitter=0.25, size=3, ax=ax)
    ax.set_xticks([0, 1], ["Somatic candidates", "Drivers (Tier I/II)"])
    ax.set_xlabel("")
    ax.set_ylabel("Mutations per sample")
    ax.set_title("Mutational burden across cohort")
    _savefig(fig, os.path.join(fdir, "Cohort_Mutational_Burden.png"))

    # 2. filtering funnel
    order = ["QC_fail", "non_coding_or_silent", "benign_polymorphism", "recurrent_polymorphism_or_artifact",
             "possible_germline", "somatic_VUS", "somatic_driver"]
    cnt = calls["final_class"].value_counts().reindex(order).fillna(0)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(range(len(cnt)), cnt.values, color=["#bdbdbd"] * 5 + ["#9ecae1", "#08519c"])
    ax.set_yticks(range(len(cnt)), cnt.index)
    for i, v in enumerate(cnt.values):
        ax.text(v, i, f" {int(v)}", va="center", fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Called alleles (all samples)")
    ax.set_title("Variant triage funnel")
    _savefig(fig, os.path.join(fdir, "Variant_Triage_Funnel.png"))

    # 3. VAF by class (germline peaks at 0.5 / 1.0 should be depleted from somatic set)
    d = calls[calls["VAF"].notna()]
    fig, ax = plt.subplots(figsize=(7, 4))
    for cls, col in [("benign_polymorphism", "#bdbdbd"), ("possible_germline", "#fdae6b"),
                     ("recurrent_polymorphism_or_artifact", "#969696"), ("somatic_VUS", "#9ecae1"),
                     ("somatic_driver", "#08519c")]:
        v = d.loc[d["final_class"] == cls, "VAF"]
        if len(v):
            ax.hist(v, bins=np.linspace(0, 1, 41), alpha=0.6, label=f"{cls} (n={len(v)})", color=col)
    ax.set_xlabel("VAF (FAO/FDP)")
    ax.set_ylabel("Alleles")
    ax.legend(fontsize=7)
    ax.set_title("VAF distribution by triage class")
    _savefig(fig, os.path.join(fdir, "VAF_Distribution_by_Class.png"))

    # 4. per-sample depth QC
    s = summary.sort_values("median_depth")
    fig, ax = plt.subplots(figsize=(max(6, 0.05 * len(s) + 4), 3.5))
    ax.bar(range(len(s)), s["median_depth"], color=np.where(s["low_coverage_flag"], "#e31a1c", "#4d4d4d"))
    ax.axhline(cfg.min_depth, ls="--", color="#e31a1c", lw=1)
    ax.set_xticks([])
    ax.set_xlabel(f"Samples (n={len(s)}), sorted")
    ax.set_ylabel("Median flow depth (FDP)")
    ax.set_title("Per-sample coverage QC (all panel positions incl. hotspot reference calls)")
    _savefig(fig, os.path.join(fdir, "Sample_Depth_QC.png"))


# --------------------------------------------------------------------------- #
# Matrices
# --------------------------------------------------------------------------- #
def build_mutation_matrices(analysis_calls: pd.DataFrame, samples: List[str], by: str = "feature"):
    """Return (binary, max-VAF, class) Sample x Gene matrices; all samples retained."""
    idx = pd.Index(list(samples), name="Sample_ID")
    if analysis_calls.empty:
        e = pd.DataFrame(index=idx)
        return e, e.copy(), e.copy()
    g = analysis_calls.groupby(["Sample_ID", by])
    binary = g.size().unstack(fill_value=0).gt(0).astype(int).reindex(idx, fill_value=0)
    vaf = g["VAF"].max().unstack(fill_value=0.0).reindex(idx, fill_value=0.0)
    cls = g["Variant_Classification"].agg(lambda x: x.iloc[0] if len(x) == 1 else "Multi_Hit").unstack().reindex(idx)
    order = binary.sum(0).sort_values(ascending=False).index
    return binary[order], vaf[order], cls[order]


def extract_cohort_matrix(vcf_directory: str, cfg: Optional[Config] = None) -> pd.DataFrame:
    """
    [Original function, rewritten] Sample x Gene max-VAF matrix of QC-passing somatic
    candidates. Unlike the draft, samples with zero mutations are kept (as all-zero rows)
    and germline polymorphisms / artefacts are removed before pivoting.
    """
    cfg = cfg or Config(vcf_dir=vcf_directory)
    cohort = process_cohort(vcf_directory, None, cfg, make_outputs=False)
    _, vaf, _ = build_mutation_matrices(cohort["analysis_calls"], cohort["samples"], by="gene")
    return vaf


# --------------------------------------------------------------------------- #
# ELN 2022
# --------------------------------------------------------------------------- #
def _norm_cyto(x) -> Optional[str]:
    s = str(x).strip().lower()
    if s in ("", "nan", "none", "na", "unknown"):
        return None
    if s.startswith("fav") or "cbf" in s:
        return "favorable"
    if s.startswith("adv") or "poor" in s or "complex" in s or s.startswith("high"):
        return "adverse"
    if s.startswith("int"):
        return "intermediate"
    return None


def classify_eln2022(analysis_calls: pd.DataFrame, samples: List[str], clinical: Optional[pd.DataFrame],
                     cfg: Config) -> pd.DataFrame:
    """
    ELN 2022 genetic risk using the molecular lesions detectable by a myeloid panel,
    combined with a cytogenetic risk column when provided. Order of precedence:
      adverse cytogenetics > TP53 (VAF>=10%) > favourable cytogenetics >
      NPM1 without FLT3-ITD > bZIP in-frame CEBPA > MR-gene mutation > intermediate.
    MR genes are not adverse when they co-occur with favourable subtypes (ELN 2022).
    """
    cyto = {}
    if clinical is not None and cfg.cyto_col in clinical.columns:
        cyto = {s: _norm_cyto(v) for s, v in zip(clinical["Sample_ID"], clinical[cfg.cyto_col])}
    groups = {s: d for s, d in analysis_calls.groupby("Sample_ID")}
    empty = analysis_calls.iloc[0:0]
    rows = []
    for s in samples:
        c = groups.get(s, empty)
        npm1 = bool(c["gene"].eq("NPM1").any())
        itd = bool(c["flt3_itd"].any())
        tkd = bool(c["flt3_tkd"].any())
        cebpa = bool(c["cebpa_bzip"].any())
        tp53 = bool((c["gene"].eq("TP53") & (c["VAF"] >= cfg.tp53_min_vaf)).any())
        mr = sorted(set(c["gene"]) & MR_GENES)
        cy = cyto.get(s)
        if cy == "adverse":
            risk, why = "Adverse", "adverse cytogenetics"
        elif tp53:
            risk, why = "Adverse", "TP53 (VAF>=10%)"
        elif cy == "favorable":
            risk, why = "Favorable", "favorable cytogenetics"
        elif npm1 and not itd:
            risk, why = "Favorable", "NPM1 without FLT3-ITD"
        elif cebpa:
            risk, why = "Favorable", "CEBPA bZIP in-frame"
        elif mr:
            risk, why = "Adverse", "MR gene(s): " + ",".join(mr)
        elif npm1 and itd:
            risk, why = "Intermediate", "NPM1 with FLT3-ITD"
        elif itd:
            risk, why = "Intermediate", "FLT3-ITD, NPM1 wild-type"
        else:
            risk, why = "Intermediate", "no ELN-defining lesion detected"
        rows.append({
            "Sample_ID": s, "ELN2022_risk": risk, "ELN2022_basis": why,
            "ELN2022_input": "molecular+cytogenetic" if cy else "molecular-only",
            "NPM1": int(npm1), "FLT3_ITD": int(itd), "FLT3_TKD": int(tkd), "CEBPA_bZIP": int(cebpa),
            "TP53_VAF10": int(tp53), "MR_genes": ",".join(mr),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Visualisation: oncoplot, lollipop, VAF per gene
# --------------------------------------------------------------------------- #
def plot_oncoplot(class_matrix: pd.DataFrame, binary: pd.DataFrame, tracks: Dict[str, pd.Series],
                  out_path: str, top_n: int = 25, title: str = "Oncoplot"):
    """Native oncoplot (replaces pymaftools): memo-sorted, frequency bars, clinical tracks."""
    freq = binary.sum(0).sort_values(ascending=False)
    genes = [g for g in freq.index if freq[g] > 0][:top_n]
    if not genes:
        log.warning("Oncoplot skipped - no mutated genes.")
        return
    B = binary[genes].astype(int)
    order = np.lexsort(B.values.T[::-1])[::-1]
    samples = B.index[order]
    classes = list(CLASS_COLORS.keys())
    cidx = {c: i + 1 for i, c in enumerate(classes)}
    CM = class_matrix.reindex(index=samples, columns=genes)
    M = np.zeros((len(genes), len(samples)))
    for i in range(len(genes)):
        for j in range(len(samples)):
            v = CM.iat[j, i]
            if isinstance(v, str) and v:
                M[i, j] = cidx.get(v, cidx["Multi_Hit"])
    n_s, n_g, n_t = len(samples), len(genes), len(tracks)
    width = max(8.0, min(22.0, 4 + 0.07 * n_s))
    hr = [1.3, 0.3 * n_g] + ([0.3 * n_t] if n_t else [])
    fig = plt.figure(figsize=(width, sum(hr) + 1.8))
    gs = fig.add_gridspec(len(hr), 2, height_ratios=hr, width_ratios=[8, 1.3], hspace=0.06, wspace=0.02)
    ax_top = fig.add_subplot(gs[0, 0])
    ax_main = fig.add_subplot(gs[1, 0])
    ax_right = fig.add_subplot(gs[1, 1])
    cmap = ListedColormap(["#efefef"] + [CLASS_COLORS[c] for c in classes])
    ax_main.imshow(M, aspect="auto", cmap=cmap, vmin=-0.5, vmax=len(classes) + 0.5, interpolation="nearest")
    if n_s <= 250:
        ax_main.set_xticks(np.arange(-0.5, n_s, 1), minor=True)
        ax_main.set_yticks(np.arange(-0.5, n_g, 1), minor=True)
        ax_main.grid(which="minor", color="white", linewidth=0.6)
    ax_main.grid(which="major", visible=False)
    ax_main.set_yticks(range(n_g), genes, fontsize=8, fontstyle="italic")
    ax_main.set_xticks([])
    ax_main.tick_params(which="minor", length=0)

    counts = B.loc[samples].sum(1).values
    ax_top.bar(range(n_s), counts, width=0.9, color="#525252")
    ax_top.set_xlim(-0.5, n_s - 0.5)
    ax_top.set_xticks([])
    ax_top.set_ylabel("Genes\nmutated", fontsize=8)
    ax_top.set_title(f"{title}  (n={n_s} samples; {int((counts > 0).sum())} with >=1 mutation)", fontsize=10)
    ax_top.grid(False)

    pct = B.mean(0).values * 100
    ax_right.barh(range(n_g), pct, color="#525252", height=0.8)
    ax_right.set_ylim(n_g - 0.5, -0.5)
    ax_right.set_yticks([])
    for i, p in enumerate(pct):
        ax_right.text(p, i, f" {p:.0f}%", va="center", fontsize=7)
    ax_right.set_xlabel("% samples", fontsize=8)
    ax_right.grid(False)

    handles = [Patch(color=CLASS_COLORS[c], label=c) for c in classes if (M == cidx[c]).any()]
    if n_t:
        ax_tr = fig.add_subplot(gs[2, 0])
        palette = sns.color_palette("Set2", 8) + sns.color_palette("Pastel1", 9) + sns.color_palette("Dark2", 8)
        T = np.zeros((n_t, n_s), dtype=int)
        colors, k = [], 0
        for ti, (name, ser) in enumerate(tracks.items()):
            vals = ser.reindex(samples).astype(object).where(ser.reindex(samples).notna(), "NA").astype(str)
            cats = sorted(vals.unique(), key=lambda c: (c == "NA", ELN_ORDER.index(c) if c in ELN_ORDER else 9, c))
            for cat in cats:
                risk_col = ELN_COLORS.get(cat.strip().capitalize().replace("Favourable", "Favorable"))
                col = "#ffffff" if cat == "NA" else (risk_col or palette[k % len(palette)])
                colors.append(col)
                T[ti, (vals == cat).values] = len(colors) - 1
                handles.append(Patch(color=col, label=f"{name}: {cat}"))
                if cat != "NA" and not risk_col:
                    k += 1
        ax_tr.imshow(T, aspect="auto", cmap=ListedColormap(colors), vmin=-0.5, vmax=len(colors) - 0.5,
                     interpolation="nearest")
        ax_tr.set_yticks(range(n_t), list(tracks.keys()), fontsize=8)
        ax_tr.set_xticks([])
        ax_tr.grid(False)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, 0.02), ncol=4, fontsize=7, frameon=False)
    _savefig(fig, out_path)


def plot_lollipops(calls: pd.DataFrame, genes: List[str], out_path: str):
    genes = [g for g in genes if calls.loc[calls["gene"] == g, "protein_pos"].notna().any()]
    if not genes:
        return
    fig, axes = plt.subplots(len(genes), 1, figsize=(10, 1.9 * len(genes)), squeeze=False)
    for ax, g in zip(axes[:, 0], genes):
        d = calls[(calls["gene"] == g) & calls["protein_pos"].notna()]
        L = PROTEIN_LENGTH.get(g, int(d["protein_pos"].max() * 1.1))
        ax.add_patch(Rectangle((0, -0.35), L, 0.7, color="#d9d9d9"))
        cnt = d.groupby(["protein_pos", "Variant_Classification"]).size().reset_index(name="n")
        top = 1
        for _, r in cnt.iterrows():
            ax.vlines(r["protein_pos"], 0.35, r["n"] + 0.35, color="#969696", lw=0.8)
            ax.scatter(r["protein_pos"], r["n"] + 0.35, s=25 + 8 * r["n"],
                       color=CLASS_COLORS.get(r["Variant_Classification"], "#000"),
                       edgecolor="black", lw=0.3, zorder=3)
            top = max(top, r["n"])
        lab = d.groupby("protein_pos").agg(n=("Sample_ID", "size"),
                                            label=("HGVSp_Short", lambda x: x.value_counts().index[0]))
        lab = lab[lab["label"].str.len() <= 14]  # long in-frame insertion names overlap; leave them unlabelled
        for pos, r in lab[lab["n"] >= 2].sort_values("n", ascending=False).head(4).iterrows():
            ax.text(pos, r["n"] + 0.35 + 0.15 * top, r["label"].replace("p.", ""), fontsize=7, ha="center")
        ax.set_xlim(0, L * 1.02)
        ax.set_ylim(-0.6, top * 1.45 + 1)
        ax.set_title(f"{g}  (n={d['Sample_ID'].nunique()} patients, {len(d)} mutations)", loc="left",
                     fontsize=9, fontstyle="italic")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylabel("# mut", fontsize=8)
        ax.grid(False)
    axes[-1, 0].set_xlabel("Amino-acid position")
    present = sorted(set(calls.loc[calls["gene"].isin(genes), "Variant_Classification"]) & set(CLASS_COLORS))
    fig.legend(handles=[Patch(color=CLASS_COLORS[c], label=c) for c in present], loc="upper center",
               bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=7, frameon=False)
    fig.tight_layout()
    _savefig(fig, out_path)


def plot_vaf_by_gene(analysis_calls: pd.DataFrame, out_path: str, top_n: int = 15):
    d = analysis_calls[analysis_calls["VAF"].notna()]
    if d.empty:
        return
    top = d["feature"].value_counts().head(top_n).index
    d = d[d["feature"].isin(top)]
    order = d.groupby("feature")["VAF"].median().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(max(6, 0.55 * len(order) + 2), 4.5))
    sns.boxplot(data=d, x="feature", y="VAF", order=order, color="#deebf7", showfliers=False, ax=ax)
    sns.stripplot(data=d, x="feature", y="VAF", order=order, color="#08519c", size=3, alpha=0.6, jitter=0.2, ax=ax)
    ax.axhline(0.5, ls=":", color="grey")
    ax.set_xlabel("")
    ax.set_ylabel("VAF")
    ax.set_title("VAF by gene (ordered by median; high = likely founder/clonal)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontstyle="italic")
    _savefig(fig, out_path)


# --------------------------------------------------------------------------- #
# Co-occurrence / mutual exclusivity
# --------------------------------------------------------------------------- #
def cooccurrence_analysis(binary: pd.DataFrame, cfg: Config, dirs: Dict[str, str]) -> pd.DataFrame:
    genes = [g for g in binary.columns if binary[g].sum() >= cfg.min_gene_freq]
    rows = []
    for a, b in itertools.combinations(genes, 2):
        x, y = binary[a].astype(bool), binary[b].astype(bool)
        n11, n10 = int((x & y).sum()), int((x & ~y).sum())
        n01, n00 = int((~x & y).sum()), int((~x & ~y).sum())
        _, p = stats.fisher_exact([[n11, n10], [n01, n00]])
        orh = ((n11 + 0.5) * (n00 + 0.5)) / ((n10 + 0.5) * (n01 + 0.5))
        rows.append({"gene_A": a, "gene_B": b, "both": n11, "A_only": n10, "B_only": n01, "neither": n00,
                     "log2_OR_haldane": np.log2(orh), "p_fisher": p})
    df = pd.DataFrame(rows)
    if df.empty:
        log.warning("Co-occurrence skipped: <2 genes above frequency threshold.")
        return df
    df["q_BH"] = bh_fdr(df["p_fisher"])
    df["relationship"] = np.where(df["log2_OR_haldane"] > 0, "co-occurrence", "mutual_exclusivity")
    df = df.sort_values("p_fisher")
    _save_table(df, os.path.join(dirs["tables"], "Cooccurrence_Fisher.csv"))

    M = pd.DataFrame(0.0, index=genes, columns=genes)
    A = pd.DataFrame("", index=genes, columns=genes)
    for r in df.itertuples(index=False):
        v = np.sign(r.log2_OR_haldane) * -np.log10(max(r.p_fisher, 1e-300))
        M.loc[r.gene_B, r.gene_A] = M.loc[r.gene_A, r.gene_B] = v
        star = "*" if r.q_BH < 0.10 else ("." if r.p_fisher < 0.05 else "")
        A.loc[r.gene_B, r.gene_A] = A.loc[r.gene_A, r.gene_B] = star
    mask = np.triu(np.ones_like(M, dtype=bool))
    vmax = max(2.0, float(np.nanmax(np.abs(M.values))))
    fig, ax = plt.subplots(figsize=(0.45 * len(genes) + 3, 0.45 * len(genes) + 2))
    sns.heatmap(M, mask=mask, cmap="RdBu_r", center=0, vmin=-vmax, vmax=vmax, annot=A, fmt="",
                annot_kws={"fontsize": 9, "color": "black"}, square=True, linewidths=0.4,
                cbar_kws={"label": "sign(log OR) x -log10(p)", "shrink": 0.6}, ax=ax)
    ax.set_title("Pairwise co-occurrence (red) / mutual exclusivity (blue)\n* q<0.10 (BH), . p<0.05")
    plt.setp(ax.get_xticklabels(), fontstyle="italic", rotation=90)
    plt.setp(ax.get_yticklabels(), fontstyle="italic", rotation=0)
    _savefig(fig, os.path.join(dirs["figures"], "Cooccurrence_Heatmap.png"))
    return df


# --------------------------------------------------------------------------- #
# Clonal hierarchy
# --------------------------------------------------------------------------- #
def _bradley_terry(W: np.ndarray, n_iter: int = 2000, tol: float = 1e-10) -> np.ndarray:
    """MM algorithm (Hunter 2004) with a weak virtual-opponent prior; returns log-strengths."""
    k = W.shape[0]
    N = W + W.T
    wins = W.sum(1) + 0.5
    p = np.ones(k)
    for _ in range(n_iter):
        D = N / (p[:, None] + p[None, :])
        np.fill_diagonal(D, 0.0)
        new = wins / (D.sum(1) + 1.0 / (p + 1.0))
        new /= np.exp(np.mean(np.log(new)))
        if np.max(np.abs(new - p)) < tol:
            p = new
            break
        p = new
    return np.log(p)


def clonal_hierarchy_analysis(analysis_calls: pd.DataFrame, clinical: Optional[pd.DataFrame], cfg: Config,
                              dirs: Dict[str, str]) -> Dict[str, pd.DataFrame]:
    """
    Within-patient ordering of mutations by copy-adjusted VAF (CCF proxy):
      CCF ~= cn_factor * VAF / purity, cn_factor = 1 for X-linked genes in males, else 2
      (heterozygous, copy-neutral assumption), purity ~= blast fraction when available.
    Pairwise 'earlier' calls are aggregated with a Bradley-Terry model.
    """
    d = analysis_calls[analysis_calls["VAF"].notna()].copy()
    if d.empty:
        return {}
    male, purity = {}, {}
    if clinical is not None:
        if cfg.sex_col in clinical.columns:
            male = {s: str(v).strip().lower().startswith("m") for s, v in zip(clinical["Sample_ID"], clinical[cfg.sex_col])}
        if cfg.blast_col in clinical.columns:
            b = pd.to_numeric(clinical[cfg.blast_col], errors="coerce")
            purity = {s: float(np.clip(v / 100.0, 0.2, 1.0)) for s, v in zip(clinical["Sample_ID"], b) if not pd.isna(v)}
    d["cn_factor"] = [1.0 if (g in X_LINKED and male.get(s, False)) else 2.0 for g, s in zip(d["gene"], d["Sample_ID"])]
    d["adj_vaf"] = d["VAF"] * d["cn_factor"]
    d["purity"] = d["Sample_ID"].map(purity).fillna(1.0)
    d["CCF"] = np.clip(d["adj_vaf"] / d["purity"], 0, 1)
    per = d.groupby(["Sample_ID", "feature"]).agg(adj_vaf=("adj_vaf", "max"), CCF=("CCF", "max"),
                                                  VAF=("VAF", "max")).reset_index()
    per["rel_to_dominant"] = per["adj_vaf"] / per.groupby("Sample_ID")["adj_vaf"].transform("max")
    per["clonal_status"] = np.where(per["rel_to_dominant"] >= 0.5, "clonal/dominant", "subclonal")
    _save_table(per, os.path.join(dirs["tables"], "Clonality_per_Mutation.csv"))

    comp = []
    for s, g in per.groupby("Sample_ID"):
        if len(g) < 2:
            continue
        recs = list(zip(g["feature"], g["adj_vaf"]))
        for (ga, va), (gb, vb) in itertools.combinations(recs, 2):
            diff = va - vb
            res = "tie" if abs(diff) <= cfg.clonal_tie_delta else ("A_earlier" if diff > 0 else "B_earlier")
            comp.append({"Sample_ID": s, "gene_A": ga, "gene_B": gb, "adjVAF_A": va, "adjVAF_B": vb, "result": res})
    comp = pd.DataFrame(comp)
    if comp.empty:
        log.warning("Clonal hierarchy skipped: no samples with >=2 mutated genes.")
        return {"per_mutation": per}

    ncomp = pd.concat([comp["gene_A"], comp["gene_B"]]).value_counts()
    genes = sorted(ncomp[ncomp >= cfg.min_bt_comparisons].index)
    gi = {g: i for i, g in enumerate(genes)}

    def win_matrix(c):
        W = np.zeros((len(genes), len(genes)))
        for r in c.itertuples(index=False):
            if r.gene_A not in gi or r.gene_B not in gi:
                continue
            a, b = gi[r.gene_A], gi[r.gene_B]
            if r.result == "A_earlier":
                W[a, b] += 1
            elif r.result == "B_earlier":
                W[b, a] += 1
            else:
                W[a, b] += 0.5
                W[b, a] += 0.5
        return W

    # pairwise binomial tests
    pair_rows = []
    for (a, b), g in comp.groupby(["gene_A", "gene_B"]):
        n_a = int((g["result"] == "A_earlier").sum())
        n_b = int((g["result"] == "B_earlier").sum())
        n_t = int((g["result"] == "tie").sum())
        if n_a + n_b + n_t < 3:
            continue
        p = stats.binomtest(n_a, n_a + n_b, 0.5).pvalue if (n_a + n_b) > 0 else np.nan
        pair_rows.append({"gene_A": a, "gene_B": b, "n_pairs": n_a + n_b + n_t, "A_earlier": n_a,
                          "B_earlier": n_b, "ties": n_t, "p_binomial": p})
    pairs = pd.DataFrame(pair_rows)
    if not pairs.empty:
        pairs["q_BH"] = bh_fdr(pairs["p_binomial"])
        _save_table(pairs.sort_values("p_binomial"), os.path.join(dirs["tables"], "Clonal_Order_Pairwise.csv"))

    out = {"per_mutation": per, "pairwise": pairs}
    if len(genes) < 3:
        log.warning("Bradley-Terry skipped: <3 genes with >=%d comparisons.", cfg.min_bt_comparisons)
        return out
    bt = _bradley_terry(win_matrix(comp))
    rng = np.random.default_rng(cfg.seed)
    samples = comp["Sample_ID"].unique()
    grouped = {s: g for s, g in comp.groupby("Sample_ID")}
    boots = []
    for _ in range(min(cfg.n_bootstrap, 300)):
        bs = rng.choice(samples, size=len(samples), replace=True)
        boots.append(_bradley_terry(win_matrix(pd.concat([grouped[s] for s in bs]))))
    boots = np.array(boots)
    W = win_matrix(comp)
    bt_df = pd.DataFrame({
        "gene": genes, "BT_log_strength": bt,
        "CI_low": np.percentile(boots, 2.5, axis=0), "CI_high": np.percentile(boots, 97.5, axis=0),
        "n_comparisons": [int(ncomp[g]) for g in genes],
        "weighted_wins": W.sum(1), "weighted_losses": W.sum(0),
    }).sort_values("BT_log_strength", ascending=False)
    _save_table(bt_df, os.path.join(dirs["tables"], "Clonal_Order_BradleyTerry.csv"))
    out["bradley_terry"] = bt_df

    fig, ax = plt.subplots(figsize=(6, 0.35 * len(bt_df) + 1.5))
    y = np.arange(len(bt_df))[::-1]
    ax.errorbar(bt_df["BT_log_strength"], y,
                xerr=[bt_df["BT_log_strength"] - bt_df["CI_low"], bt_df["CI_high"] - bt_df["BT_log_strength"]],
                fmt="o", color="#08519c", ecolor="#9ecae1", capsize=3)
    ax.set_yticks(y, [f"{g} (n={n})" for g, n in zip(bt_df["gene"], bt_df["n_comparisons"])], fontsize=8)
    ax.axvline(0, ls=":", color="grey")
    ax.set_xlabel("Bradley-Terry log-strength (higher = earlier / more ancestral)")
    ax.set_title("Inferred order of mutation acquisition\n(copy-adjusted within-patient VAF, 95% bootstrap CI)")
    _savefig(fig, os.path.join(dirs["figures"], "Clonal_Order_BradleyTerry.png"))

    # paired VAF plot for the most frequent pairs
    if not pairs.empty:
        top_pairs = pairs.sort_values("n_pairs", ascending=False).head(6)
        fig, axes = plt.subplots(1, len(top_pairs), figsize=(2.3 * len(top_pairs), 3.2), squeeze=False)
        for ax, r in zip(axes[0], top_pairs.itertuples(index=False)):
            g = comp[(comp["gene_A"] == r.gene_A) & (comp["gene_B"] == r.gene_B)]
            for _, x in g.iterrows():
                ax.plot([0, 1], [x["adjVAF_A"], x["adjVAF_B"]], color="#636363", alpha=0.5, lw=0.8, marker="o", ms=3)
            ax.set_xticks([0, 1], [r.gene_A, r.gene_B], fontstyle="italic", fontsize=8)
            ax.set_xlim(-0.3, 1.3)
            ax.set_title(f"n={r.n_pairs}, p={r.p_binomial:.2g}", fontsize=8)
            ax.set_ylabel("copy-adjusted VAF" if ax is axes[0, 0] else "")
        fig.suptitle("Within-patient VAF pairs", fontsize=10)
        fig.tight_layout()
        _savefig(fig, os.path.join(dirs["figures"], "Clonal_Paired_VAF.png"))
    return out


# --------------------------------------------------------------------------- #
# Clinical association testing
# --------------------------------------------------------------------------- #
def clinical_association_analysis(binary: pd.DataFrame, summary: pd.DataFrame, clinical: Optional[pd.DataFrame],
                                  cfg: Config, dirs: Dict[str, str]) -> pd.DataFrame:
    if clinical is None:
        return pd.DataFrame()
    skip = {"Sample_ID", cfg.time_col, cfg.event_col}
    clin = clinical.drop_duplicates("Sample_ID").set_index("Sample_ID")
    ids = [s for s in binary.index if s in clin.index]
    if len(ids) < 10:
        log.warning("Clinical association skipped: <10 matched samples.")
        return pd.DataFrame()
    Bm = binary.loc[ids]
    genes = [g for g in Bm.columns if cfg.min_gene_freq <= Bm[g].sum() <= len(ids) - cfg.min_gene_freq]
    rows = []
    for col in clin.columns:
        if col in skip:
            continue
        raw = clin.loc[ids, col]
        num = pd.to_numeric(raw, errors="coerce")
        if num.notna().mean() >= 0.8 and num.nunique() > 6:
            kind = "continuous"
        elif 2 <= raw.dropna().nunique() <= 8:
            kind = "categorical"
        else:
            continue
        for g in genes:
            mut = Bm[g].astype(bool)
            if kind == "continuous":
                a, b = num[mut].dropna(), num[~mut].dropna()
                if len(a) < 3 or len(b) < 3:
                    continue
                u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
                rows.append({"gene": g, "variable": col, "type": kind, "test": "Mann-Whitney U",
                             "n_mut": len(a), "n_wt": len(b),
                             "effect": f"median {a.median():.3g} vs {b.median():.3g}",
                             "effect_size": 2 * u / (len(a) * len(b)) - 1, "p": p})
            else:
                ok = raw.notna()
                tab = pd.crosstab(mut[ok], raw[ok].astype(str))
                if tab.shape[0] < 2 or tab.shape[1] < 2:
                    continue
                if tab.shape == (2, 2):
                    orr, p = stats.fisher_exact(tab.values)
                    test, es = "Fisher exact", np.log2(orr) if orr and np.isfinite(orr) and orr > 0 else np.nan
                else:
                    chi2, p, _, _ = stats.chi2_contingency(tab.values)
                    test, es = "Chi-square", np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1)))
                frac = (tab.loc[True] / tab.loc[True].sum()).round(2).to_dict() if True in tab.index else {}
                rows.append({"gene": g, "variable": col, "type": kind, "test": test,
                             "n_mut": int(mut[ok].sum()), "n_wt": int((~mut[ok]).sum()),
                             "effect": f"mutated distribution {frac}", "effect_size": es, "p": p})
    # mutational burden vs clinical variables
    sm = summary.drop_duplicates("Sample_ID").set_index("Sample_ID").loc[ids, "n_somatic_candidates"]
    for col in clin.columns:
        if col in skip:
            continue
        raw = clin.loc[ids, col]
        num = pd.to_numeric(raw, errors="coerce")
        if num.notna().mean() >= 0.8 and num.nunique() > 6:
            ok = num.notna()
            rho, p = stats.spearmanr(sm[ok], num[ok])
            rows.append({"gene": "MUTATION_BURDEN", "variable": col, "type": "continuous", "test": "Spearman",
                         "n_mut": int(ok.sum()), "n_wt": 0, "effect": f"rho={rho:.3f}", "effect_size": rho, "p": p})
        elif 2 <= raw.dropna().nunique() <= 8:
            grp = [sm[raw == lv].values for lv in raw.dropna().unique()]
            grp = [x for x in grp if len(x) >= 3]
            if len(grp) >= 2:
                h, p = stats.kruskal(*grp)
                rows.append({"gene": "MUTATION_BURDEN", "variable": col, "type": "categorical",
                             "test": "Kruskal-Wallis", "n_mut": len(ids), "n_wt": 0, "effect": f"H={h:.2f}",
                             "effect_size": h, "p": p})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["q_BH"] = bh_fdr(df["p"])
    df = df.sort_values("p")
    _save_table(df, os.path.join(dirs["tables"], "Clinical_Associations.csv"))

    top = df.head(25).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.3 * len(top) + 1.5))
    ax.barh(range(len(top)), -np.log10(top["p"].clip(lower=1e-300)),
            color=np.where(top["q_BH"] < 0.1, "#d7301f", "#969696"))
    ax.set_yticks(range(len(top)), [f"{g} ~ {v}" for g, v in zip(top["gene"], top["variable"])], fontsize=8)
    ax.axvline(-np.log10(0.05), ls=":", color="grey")
    ax.set_xlabel("-log10 p (red: q<0.10)")
    ax.set_title("Top genotype-clinical associations")
    _savefig(fig, os.path.join(dirs["figures"], "Clinical_Associations_Top.png"))
    return df


# --------------------------------------------------------------------------- #
# Survival analysis
# --------------------------------------------------------------------------- #
def _km_panel(ax, d: pd.DataFrame, group_col: str, t: str, e: str, order=None, colors=None, title=""):
    kmfs = []
    groups = order or sorted(d[group_col].dropna().unique(), key=str)
    for gname in groups:
        sub = d[d[group_col] == gname]
        if len(sub) < 3:
            continue
        kmf = KaplanMeierFitter()
        kmf.fit(sub[t], sub[e], label=f"{gname} (n={len(sub)}, med={_median_str(sub, t, e)})")
        kmf.plot_survival_function(ax=ax, ci_show=False, show_censors=True,
                                   censor_styles={"ms": 4, "marker": "|"},
                                   color=(colors or {}).get(gname))
        kmfs.append(kmf)
    dd = d[d[group_col].isin(groups)]
    p = np.nan
    if dd[group_col].nunique() >= 2:
        p = multivariate_logrank_test(dd[t], dd[group_col], dd[e]).p_value
    ax.set_title(f"{title}\nlog-rank p = {p:.3g}", fontsize=9)
    ax.set_xlabel(t)
    ax.set_ylabel("Survival probability")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7, loc="lower left")
    return kmfs, p


def _median_str(sub, t, e):
    try:
        kmf = KaplanMeierFitter().fit(sub[t], sub[e])
        m = kmf.median_survival_time_
        return "NR" if not np.isfinite(m) else f"{m:.1f}"
    except Exception:
        return "NA"


def survival_analysis(binary: pd.DataFrame, eln: pd.DataFrame, clinical: Optional[pd.DataFrame],
                      clusters: Optional[pd.Series], cfg: Config, dirs: Dict[str, str]) -> Dict[str, object]:
    res: Dict[str, object] = {}
    if not HAS_LIFELINES:
        log.warning("lifelines not installed - survival analysis skipped (pip install lifelines).")
        return res
    if clinical is None or cfg.time_col not in clinical.columns or cfg.event_col not in clinical.columns:
        log.info("Survival skipped: '%s'/'%s' not in clinical data.", cfg.time_col, cfg.event_col)
        return res
    t, e = cfg.time_col, cfg.event_col
    cols = ["Sample_ID", t, e] + ([cfg.age_col] if cfg.age_col in clinical.columns else [])
    d = clinical[cols].drop_duplicates("Sample_ID").copy()
    d[t] = pd.to_numeric(d[t], errors="coerce")
    d[e] = pd.to_numeric(d[e], errors="coerce")
    d = d.dropna(subset=[t, e])
    d = d[d[t] > 0]
    d[e] = d[e].astype(int)
    d = d.merge(eln[["Sample_ID", "ELN2022_risk"]], on="Sample_ID", how="inner")
    d = d.merge(binary.reset_index(), on="Sample_ID", how="left")
    gcols = list(binary.columns)
    d[gcols] = d[gcols].fillna(0).astype(int)
    n, ev = len(d), int(d[e].sum())
    res.update({"n": n, "events": ev})
    if n < 20 or ev < 10:
        log.warning("Survival skipped: n=%d, events=%d (need >=20 and >=10).", n, ev)
        return res

    # KM by ELN
    fig, ax = plt.subplots(figsize=(6, 5))
    _, p_eln = _km_panel(ax, d, "ELN2022_risk", t, e, order=ELN_ORDER, colors=ELN_COLORS,
                         title="Overall survival by ELN 2022 genetic risk")
    res["logrank_p_ELN"] = p_eln
    _savefig(fig, os.path.join(dirs["figures"], "KM_by_ELN2022.png"))

    # KM per frequent gene
    thr = max(cfg.min_gene_freq, int(0.05 * n))
    freq_genes = [g for g in gcols if thr <= d[g].sum() <= n - thr][:9]
    if freq_genes:
        nc = 3
        nr = int(np.ceil(len(freq_genes) / nc))
        fig, axes = plt.subplots(nr, nc, figsize=(4.2 * nc, 3.6 * nr), squeeze=False)
        for ax, g in zip(axes.ravel(), freq_genes):
            dd = d.assign(_grp=np.where(d[g] == 1, f"{g} mut", "wt"))
            _km_panel(ax, dd, "_grp", t, e, order=[f"{g} mut", "wt"],
                      colors={f"{g} mut": "#d7301f", "wt": "#525252"}, title=g)
        for ax in axes.ravel()[len(freq_genes):]:
            ax.axis("off")
        fig.tight_layout()
        _savefig(fig, os.path.join(dirs["figures"], "KM_by_Gene.png"))

    # univariable Cox per gene
    uni = []
    for g in [x for x in gcols if thr <= d[x].sum() <= n - thr]:
        try:
            cph = CoxPHFitter()
            cph.fit(d[[t, e, g]], duration_col=t, event_col=e)
            s = cph.summary.loc[g]
            uni.append({"gene": g, "n_mut": int(d[g].sum()), "HR": s["exp(coef)"],
                        "HR_low95": s["exp(coef) lower 95%"], "HR_high95": s["exp(coef) upper 95%"], "p": s["p"]})
        except Exception as ex:
            log.debug("Cox failed for %s: %s", g, ex)
    uni = pd.DataFrame(uni)
    if not uni.empty:
        uni["q_BH"] = bh_fdr(uni["p"])
        uni = uni.sort_values("p")
        _save_table(uni, os.path.join(dirs["tables"], "Cox_Univariable_Genes.csv"))
    res["cox_univariable"] = uni

    # multivariable Cox (events-per-variable constrained)
    mv = d[[t, e]].copy()
    dummies = pd.get_dummies(d["ELN2022_risk"], prefix="ELN").astype(int)
    ref = "ELN_Favorable" if "ELN_Favorable" in dummies else dummies.columns[0]
    dummies = dummies.drop(columns=[ref])
    mv = pd.concat([mv, dummies], axis=1)
    if cfg.age_col in d.columns:
        a = pd.to_numeric(d[cfg.age_col], errors="coerce")
        mv["Age_per10y"] = (a.fillna(a.median())) / 10.0
    max_terms = max(1, ev // 10)
    budget = max_terms - (mv.shape[1] - 2)
    if budget > 0 and not uni.empty:
        cand = uni[(uni["q_BH"] < 0.10)]["gene"].tolist()
        cand = [g for g in cand if g not in ("NPM1", "TP53")][:budget]  # already encoded by ELN
        for g in cand:
            mv[g] = d[g]
    mv = mv.loc[:, (mv.nunique() > 1) | mv.columns.isin([t, e])]
    try:
        cph = CoxPHFitter(penalizer=0.01)
        cph.fit(mv, duration_col=t, event_col=e)
        summ = cph.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]].rename(
            columns={"exp(coef)": "HR", "exp(coef) lower 95%": "HR_low95", "exp(coef) upper 95%": "HR_high95"})
        summ["C_index"] = cph.concordance_index_
        _save_table(summ, os.path.join(dirs["tables"], "Cox_Multivariable.csv"), index=True)
        res["cox_multivariable"] = summ
        res["c_index"] = cph.concordance_index_
        try:
            ph = proportional_hazard_test(cph, mv, time_transform="rank").summary
            _save_table(ph, os.path.join(dirs["tables"], "Cox_PH_Assumption_Test.csv"), index=True)
            res["ph_min_p"] = float(ph["p"].min())
        except Exception as ex:
            log.debug("PH test failed: %s", ex)
        fig, ax = plt.subplots(figsize=(6, 0.45 * len(summ) + 1.5))
        yy = np.arange(len(summ))[::-1]
        ax.errorbar(summ["HR"], yy, xerr=[summ["HR"] - summ["HR_low95"], summ["HR_high95"] - summ["HR"]],
                    fmt="s", color="black", ecolor="#636363", capsize=3)
        ax.axvline(1, ls="--", color="grey")
        ax.set_xscale("log")
        ax.set_yticks(yy, [f"{i}  (p={p:.2g})" for i, p in zip(summ.index, summ["p"])], fontsize=8)
        ax.set_xlabel("Hazard ratio (95% CI, log scale)")
        ax.set_title(f"Multivariable Cox model (C-index={cph.concordance_index_:.3f}; ref={ref})")
        _savefig(fig, os.path.join(dirs["figures"], "Cox_Multivariable_Forest.png"))
    except Exception as ex:
        log.error("Multivariable Cox failed: %s", ex)

    if clusters is not None:
        dd = d.merge(clusters.rename("cluster").reset_index(), on="Sample_ID", how="left")
        dd = dd[dd["cluster"].notna()]
        if dd["cluster"].nunique() >= 2:
            fig, ax = plt.subplots(figsize=(6, 5))
            _, p_cl = _km_panel(ax, dd, "cluster", t, e, title="Overall survival by genomic cluster")
            res["logrank_p_clusters"] = p_cl
            _savefig(fig, os.path.join(dirs["figures"], "KM_by_Genomic_Cluster.png"))
    return res


# --------------------------------------------------------------------------- #
# Unsupervised genomic subgroups
# --------------------------------------------------------------------------- #
def run_unsupervised_analysis(binary: pd.DataFrame, eln: Optional[pd.DataFrame], cfg: Config,
                              dirs: Dict[str, str]) -> Optional[pd.Series]:
    genes = [g for g in binary.columns if binary[g].sum() >= 2]
    X = binary[genes]
    mutated = X.sum(1) > 0
    Xm = X[mutated].astype(bool)
    if len(Xm) < 10 or len(genes) < 3:
        log.warning("Unsupervised analysis skipped (n=%d mutated samples, %d genes).", len(Xm), len(genes))
        return None
    D = pdist(Xm.values, metric="jaccard")
    D = np.nan_to_num(D, nan=0.0)
    Z = linkage(D, method="average")
    Dsq = squareform(D)
    best_k, best_s, sil = None, -1.0, []
    for k in range(2, min(8, len(Xm) - 1) + 1):
        lab = fcluster(Z, k, criterion="maxclust")
        if len(np.unique(lab)) < 2:
            continue
        s = silhouette_score(Dsq, lab, metric="precomputed")
        sil.append({"k": k, "silhouette": s})
        if s > best_s:
            best_k, best_s = k, s
    if best_k is None:
        return None
    labels = pd.Series(fcluster(Z, best_k, criterion="maxclust"), index=Xm.index).map(lambda c: f"C{c}")
    _save_table(pd.DataFrame(sil), os.path.join(dirs["tables"], "Clustering_Silhouette.csv"))
    log.info("Hierarchical clustering: k=%d (silhouette=%.3f)", best_k, best_s)

    pal = dict(zip(sorted(labels.unique()), sns.color_palette("tab10", labels.nunique())))
    row_link = linkage(np.nan_to_num(pdist(Xm.T.values, metric="jaccard"), nan=0.0), method="average")
    col_colors = [labels.map(pal)]
    if eln is not None:
        col_colors.append(eln.set_index("Sample_ID")["ELN2022_risk"].reindex(Xm.index).map(ELN_COLORS))
    cg = sns.clustermap(Xm.T.astype(int), row_linkage=row_link, col_linkage=Z, cmap=["#f0f0f0", "#08306b"],
                        col_colors=pd.concat(col_colors, axis=1).T.values.tolist(),
                        xticklabels=False, yticklabels=True, figsize=(12, 0.3 * len(genes) + 3),
                        cbar_pos=None, dendrogram_ratio=(0.08, 0.15))
    cg.ax_heatmap.set_xlabel(f"Samples (n={len(Xm)}); colour bars: cluster" + (", ELN 2022" if eln is not None else ""))
    plt.setp(cg.ax_heatmap.get_yticklabels(), fontstyle="italic", fontsize=8)
    cg.fig.suptitle(f"Jaccard/average-linkage clustering (k={best_k}, silhouette={best_s:.2f})", y=1.02)
    cg.savefig(os.path.join(dirs["figures"], "Genomic_Clustermap.png"), dpi=300, bbox_inches="tight")
    plt.close(cg.fig)

    # UMAP + HDBSCAN (exploratory)
    if cfg.run_umap and umap is not None and len(Xm) >= 15:
        try:
            reducer = umap.UMAP(n_neighbors=min(15, len(Xm) - 1), min_dist=0.1, metric="jaccard",
                                random_state=cfg.seed)
            emb = reducer.fit_transform(Xm.values.astype(float))
            mcs = max(5, len(Xm) // 20)
            if hdbscan is not None:
                hl = hdbscan.HDBSCAN(min_cluster_size=mcs).fit_predict(emb)
            else:
                from sklearn.cluster import HDBSCAN as SKHDBSCAN
                hl = SKHDBSCAN(min_cluster_size=mcs).fit_predict(emb)
            um = pd.DataFrame({"Sample_ID": Xm.index, "UMAP1": emb[:, 0], "UMAP2": emb[:, 1],
                               "HDBSCAN": hl, "hier_cluster": labels.values})
            _save_table(um, os.path.join(dirs["tables"], "UMAP_Embedding.csv"))
            ncols = 3 if eln is not None else 2
            fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 4.5))
            sc = axes[0].scatter(emb[:, 0], emb[:, 1], c=hl, cmap="tab10", s=18, alpha=0.85)
            axes[0].set_title(f"HDBSCAN (min_cluster_size={mcs}; -1 = noise)")
            axes[0].legend(*sc.legend_elements(), fontsize=7, title="cluster")
            for c in sorted(labels.unique()):
                m = labels.values == c
                axes[1].scatter(emb[m, 0], emb[m, 1], s=18, alpha=0.85, color=pal[c], label=c)
            axes[1].legend(fontsize=7)
            axes[1].set_title("Hierarchical (Jaccard) clusters")
            if eln is not None:
                r = eln.set_index("Sample_ID")["ELN2022_risk"].reindex(Xm.index)
                for k_ in ELN_ORDER:
                    m = (r == k_).values
                    axes[2].scatter(emb[m, 0], emb[m, 1], s=18, alpha=0.85, color=ELN_COLORS[k_], label=k_)
                axes[2].legend(fontsize=7)
                axes[2].set_title("ELN 2022")
            for ax in axes:
                ax.set_xlabel("UMAP 1")
                ax.set_ylabel("UMAP 2")
                ax.grid(False)
            fig.suptitle("UMAP of binary mutation profiles (Jaccard metric) - exploratory", fontsize=10)
            fig.tight_layout()
            _savefig(fig, os.path.join(dirs["figures"], "UMAP_Clusters.png"))
        except Exception as ex:
            log.error("UMAP/HDBSCAN failed: %s", ex)
    elif cfg.run_umap and umap is None:
        log.info("umap-learn not installed - UMAP skipped.")

    # enrichment of genes per cluster
    rows = []
    for c in sorted(labels.unique()):
        inc = labels == c
        for g in genes:
            a = int(Xm.loc[inc, g].sum())
            b = int(inc.sum()) - a
            c2 = int(Xm.loc[~inc, g].sum())
            d2 = int((~inc).sum()) - c2
            orr, p = stats.fisher_exact([[a, b], [c2, d2]])
            rows.append({"cluster": c, "gene": g, "freq_in_cluster": a / max(inc.sum(), 1),
                         "freq_outside": c2 / max((~inc).sum(), 1), "p": p})
    enr = pd.DataFrame(rows)
    enr["q_BH"] = bh_fdr(enr["p"])
    _save_table(enr.sort_values("p"), os.path.join(dirs["tables"], "Cluster_Gene_Enrichment.csv"))
    fr = enr.pivot(index="gene", columns="cluster", values="freq_in_cluster")
    fr = fr.loc[fr.max(1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(1.0 * fr.shape[1] + 3, 0.3 * fr.shape[0] + 1.5))
    sns.heatmap(fr, cmap="Blues", annot=True, fmt=".0%", annot_kws={"fontsize": 7}, ax=ax,
                cbar_kws={"label": "mutation frequency"})
    ax.set_title("Gene frequency per genomic cluster")
    plt.setp(ax.get_yticklabels(), fontstyle="italic")
    _savefig(fig, os.path.join(dirs["figures"], "Cluster_Gene_Frequency.png"))

    full = pd.Series("No_mutation", index=binary.index, name="genomic_cluster")
    full.loc[labels.index] = labels
    full.index.name = "Sample_ID"
    _save_table(full.reset_index(), os.path.join(dirs["tables"], "Genomic_Cluster_Assignments.csv"))
    return full


# --------------------------------------------------------------------------- #
# Supervised machine learning (leakage-free)
# --------------------------------------------------------------------------- #
def _encode_binary_target(s: pd.Series):
    s = s.dropna()
    if s.empty:
        return None, None
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().all() and set(num.unique()) <= {0, 1}:
        return num.astype(int), "1"
    levels = sorted(map(str, s.unique()))
    if len(levels) != 2:
        return None, None
    pos = next((lv for lv in levels if lv.strip().lower() in POSITIVE_TOKENS), levels[1])
    return (s.astype(str) == pos).astype(int), pos


def _make_enet_lr(C: float = 1.0) -> LogisticRegression:
    ver = tuple(int(x) for x in re.findall(r"\d+", sklearn.__version__)[:2])
    kw = dict(solver="saga", l1_ratio=0.5, C=C, class_weight="balanced", max_iter=5000)
    if ver < (1, 8):
        kw["penalty"] = "elasticnet"
    return LogisticRegression(**kw)


def _stratified_bootstrap_auc(y: np.ndarray, p: np.ndarray, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    aucs = []
    for _ in range(n_boot):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        aucs.append(roc_auc_score(y[idx], p[idx]))
    return np.percentile(aucs, [2.5, 97.5])


def run_supervised_analysis(binary: pd.DataFrame, clinical: Optional[pd.DataFrame], cfg: Config,
                            dirs: Dict[str, str], target_col: Optional[str] = None) -> Dict[str, object]:
    """
    Predict a binary clinical endpoint from mutation profiles with repeated stratified
    k-fold CV (outer) and nested hyper-parameter tuning (inner). Every number reported
    is out-of-fold; no model is evaluated on data it was trained on.
    """
    target_col = target_col or cfg.target_col
    res: Dict[str, object] = {}
    if clinical is None or target_col not in clinical.columns:
        log.info("Supervised ML skipped: target '%s' not in clinical data.", target_col)
        return res
    clin = clinical.drop_duplicates("Sample_ID").set_index("Sample_ID")
    y, pos_label = _encode_binary_target(clin[target_col])
    if y is None:
        log.warning("Target '%s' is not binary - ML skipped.", target_col)
        return res
    ids = [s for s in binary.index if s in y.index]
    y = y.loc[ids]
    X = binary.loc[ids]
    X = X[[g for g in X.columns if X[g].sum() >= cfg.min_gene_freq]].astype(float)
    for cov in cfg.ml_covariates:
        if cov in clin.columns:
            X[cov] = pd.to_numeric(clin.loc[ids, cov], errors="coerce")
    minority = int(min(y.sum(), len(y) - y.sum()))
    res.update({"n": len(y), "n_positive": int(y.sum()), "positive_label": pos_label, "n_features": X.shape[1]})
    if minority < 8 or X.shape[1] < 2:
        log.warning("ML skipped: minority class n=%d (<8) or <2 features.", minority)
        return res
    k = min(cfg.n_folds, minority)
    log.info("ML: n=%d, positives=%d (%s='%s'), features=%d, %dx%d-fold CV", len(y), int(y.sum()),
             target_col, pos_label, X.shape[1], cfg.n_repeats, k)

    inner = StratifiedKFold(3, shuffle=True, random_state=cfg.seed)
    models = {
        "ElasticNet_LR": GridSearchCV(
            Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", _make_enet_lr())]),
            {"clf__C": [0.03, 0.1, 0.3, 1.0, 3.0]}, cv=inner, scoring="roc_auc"),
        "RandomForest": Pipeline([("imp", SimpleImputer(strategy="median")),
                                  ("clf", RandomForestClassifier(n_estimators=500, min_samples_leaf=3,
                                                                 class_weight="balanced_subsample",
                                                                 random_state=cfg.seed, n_jobs=-1))]),
    }
    if xgb is not None:
        spw = float((len(y) - y.sum()) / max(y.sum(), 1))
        models["XGBoost"] = Pipeline([("imp", SimpleImputer(strategy="median")),
                                      ("clf", xgb.XGBClassifier(n_estimators=300, max_depth=2, learning_rate=0.05,
                                                                subsample=0.8, colsample_bytree=0.8,
                                                                eval_metric="logloss", scale_pos_weight=spw,
                                                                random_state=cfg.seed, n_jobs=1))])
    explain_model = "XGBoost" if "XGBoost" in models else "RandomForest"

    rskf = RepeatedStratifiedKFold(n_splits=k, n_repeats=cfg.n_repeats, random_state=cfg.seed)
    splits = list(rskf.split(X, y))
    yv = y.values
    perf_rows, oof_store, coefs = [], {}, []
    oof_shap = np.full((len(y), X.shape[1]), np.nan)
    for name, est in models.items():
        oof = np.full((cfg.n_repeats, len(y)), np.nan)
        for si, (tr, te) in enumerate(splits):
            rep = si // k
            m = clone(est)
            m.fit(X.iloc[tr], y.iloc[tr])
            oof[rep, te] = m.predict_proba(X.iloc[te])[:, 1]
            if name == "ElasticNet_LR":
                coefs.append(m.best_estimator_.named_steps["clf"].coef_.ravel())
            if name == explain_model and rep == 0:
                Xte = m.named_steps["imp"].transform(X.iloc[te])
                try:
                    if shap is None:
                        raise ImportError
                    sv = shap.TreeExplainer(m.named_steps["clf"]).shap_values(Xte)
                    if isinstance(sv, list):
                        sv = sv[1]
                    if np.ndim(sv) == 3:
                        sv = sv[:, :, 1]
                    oof_shap[te] = sv
                except Exception:
                    pi = permutation_importance(m, X.iloc[te], y.iloc[te], scoring="roc_auc",
                                                n_repeats=10, random_state=cfg.seed)
                    oof_shap[te] = np.tile(pi.importances_mean, (len(te), 1))
        oof_store[name] = oof
        aucs = [roc_auc_score(yv, oof[r]) for r in range(cfg.n_repeats)]
        aps = [average_precision_score(yv, oof[r]) for r in range(cfg.n_repeats)]
        brs = [brier_score_loss(yv, oof[r]) for r in range(cfg.n_repeats)]
        ci = _stratified_bootstrap_auc(yv, oof[0], cfg.n_bootstrap, cfg.seed)
        perf_rows.append({"model": name, "AUROC_mean": np.mean(aucs), "AUROC_sd_repeats": np.std(aucs),
                          "AUROC_rep1_CI_low": ci[0], "AUROC_rep1_CI_high": ci[1],
                          "AUPRC_mean": np.mean(aps), "AUPRC_baseline(prevalence)": yv.mean(),
                          "Brier_mean": np.mean(brs)})
    perf = pd.DataFrame(perf_rows).sort_values("AUROC_mean", ascending=False)

    # label-permutation test (is any signal above chance?)
    try:
        score, perm_scores, p_perm = permutation_test_score(
            Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", _make_enet_lr(0.3))]),
            X, y, cv=StratifiedKFold(k, shuffle=True, random_state=cfg.seed), n_permutations=cfg.n_permutations,
            scoring="roc_auc", random_state=cfg.seed, n_jobs=-1)
        perf["perm_test_ENLR_AUROC"] = score
        perf["perm_test_p"] = p_perm
        res["perm_p"] = p_perm
    except Exception as ex:
        log.error("Permutation test failed: %s", ex)
        perm_scores = None
    _save_table(perf, os.path.join(dirs["tables"], "ML_Performance_OutOfFold.csv"))
    res["performance"] = perf

    # figures: ROC / PR / calibration
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for name, oof in oof_store.items():
        r = perf.set_index("model").loc[name]
        fpr, tpr, _ = roc_curve(yv, oof[0])
        axes[0].plot(fpr, tpr, lw=1.6, label=f"{name}: {r.AUROC_mean:.3f} ± {r.AUROC_sd_repeats:.3f}")
        pr, rc, _ = precision_recall_curve(yv, oof[0])
        axes[1].plot(rc, pr, lw=1.6, label=f"{name}: AP {r.AUPRC_mean:.3f}")
        fp, mp = calibration_curve(yv, oof.mean(0), n_bins=5, strategy="quantile")
        axes[2].plot(mp, fp, marker="o", label=name)
    axes[0].plot([0, 1], [0, 1], ls=":", color="grey")
    axes[0].set(xlabel="1 - specificity", ylabel="Sensitivity", title="Out-of-fold ROC (repeat 1)")
    axes[1].axhline(yv.mean(), ls=":", color="grey", label="prevalence")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Out-of-fold precision-recall")
    axes[2].plot([0, 1], [0, 1], ls=":", color="grey")
    axes[2].set(xlabel="Mean predicted probability", ylabel="Observed fraction", title="Calibration (OOF, averaged)")
    for ax in axes:
        ax.legend(fontsize=7)
    fig.suptitle(f"Predicting {target_col} = '{pos_label}' from mutation profiles "
                 f"(n={len(y)}, {cfg.n_repeats}x{k}-fold CV)", fontsize=10)
    fig.tight_layout()
    _savefig(fig, os.path.join(dirs["figures"], "ML_ROC_PR_Calibration.png"))

    if perm_scores is not None:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.hist(perm_scores, bins=30, color="#bdbdbd")
        ax.axvline(perf["perm_test_ENLR_AUROC"].iloc[0], color="#d7301f", lw=2)
        ax.set(xlabel="AUROC under permuted labels", ylabel="count",
               title=f"Label-permutation test (p={res.get('perm_p', np.nan):.3g})")
        _savefig(fig, os.path.join(dirs["figures"], "ML_Permutation_Test.png"))

    # elastic-net coefficient stability across outer folds
    C = np.array(coefs)
    stab = pd.DataFrame({"feature": X.columns, "selection_freq": (np.abs(C) > 1e-8).mean(0),
                         "mean_coef": C.mean(0), "sign_consistency": np.abs(np.sign(C).mean(0))})
    stab = stab.sort_values(["selection_freq", "mean_coef"], ascending=[False, False])
    _save_table(stab, os.path.join(dirs["tables"], "ML_ElasticNet_Coefficient_Stability.csv"))
    top = stab.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 0.3 * len(top) + 1.5))
    from matplotlib.colors import to_rgba
    bar_cols = [to_rgba("#d7301f" if c > 0 else "#2171b5", 0.35 + 0.65 * s_)
                for c, s_ in zip(top["mean_coef"], top["selection_freq"])]
    ax.barh(range(len(top)), top["mean_coef"], color=bar_cols)
    ax.set_yticks(range(len(top)), [f"{f} (sel {s:.0%})" for f, s in zip(top["feature"], top["selection_freq"])],
                  fontsize=8)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel(f"Mean standardised log-odds coefficient (+ favours '{pos_label}')")
    ax.set_title(f"Elastic-net coefficient stability over {len(C)} outer fits")
    _savefig(fig, os.path.join(dirs["figures"], "ML_Coefficient_Stability.png"))

    # out-of-fold SHAP
    if not np.isnan(oof_shap).all():
        Xi = SimpleImputer(strategy="median").fit_transform(X)
        imp = pd.DataFrame({"feature": X.columns, "mean_abs_attribution": np.nanmean(np.abs(oof_shap), 0)})
        _save_table(imp.sort_values("mean_abs_attribution", ascending=False),
                    os.path.join(dirs["tables"], f"ML_OOF_Attribution_{explain_model}.csv"))
        if shap is not None:
            plt.figure(figsize=(8, 6))
            shap.summary_plot(oof_shap, pd.DataFrame(Xi, columns=X.columns), show=False, max_display=20)
            plt.title(f"Out-of-fold SHAP ({explain_model}, test folds of repeat 1)", fontsize=10)
            fig = plt.gcf()
            _savefig(fig, os.path.join(dirs["figures"], "SHAP_Gene_Importance_OOF.png"))
    return res


def run_visual_ml_pipeline(vaf_matrix: pd.DataFrame, clinical_df: pd.DataFrame,
                           target_col: str = "Treatment_Response", out_dir: str = "results_visual_ml",
                           cfg: Optional[Config] = None):
    """
    [Original function, rewritten] UMAP/HDBSCAN stratification + supervised ML with
    SHAP. Fixes vs. the draft: binary Jaccard metric instead of scaled VAFs, all
    performance is cross-validated (no in-sample SHAP/accuracy), target is encoded.
    """
    cfg = cfg or Config(out=out_dir, target_col=target_col)
    dirs = _mkdirs(out_dir)
    binary = (vaf_matrix > 0).astype(int)
    binary.index.name = "Sample_ID"
    clinical_df = clinical_df.copy()
    clinical_df["Sample_ID"] = clinical_df["Sample_ID"].astype(str)
    clusters = run_unsupervised_analysis(binary, None, cfg, dirs)
    res = run_supervised_analysis(binary, clinical_df, cfg, dirs, target_col=target_col)
    log.info("Visual ML pipeline finished -> %s", out_dir)
    return clusters, res


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def write_report(cfg: Config, dirs: Dict[str, str], S: Dict[str, object]):
    L = []
    L.append("# Myeloid NGS cohort analysis report\n")
    L.append(f"Generated {datetime.now():%Y-%m-%d %H:%M} | Python {platform.python_version()} | "
             f"pandas {pd.__version__} | scikit-learn {sklearn.__version__}\n")
    L.append("> Research use only. Tiers and ELN 2022 assignments are heuristic approximations from a "
             "targeted panel and must not be used for clinical decisions.\n")
    L.append("## 1. Cohort and QC\n")
    for k in ("n_samples", "n_low_coverage", "n_called_alleles", "n_somatic", "n_drivers",
              "n_samples_with_mutation", "median_mut_per_sample"):
        if k in S:
            L.append(f"- **{k}**: {S[k]}")
    if "triage" in S:
        L.append("\nTriage of all called alleles:\n")
        L.append(_df_md(S["triage"].rename_axis("class").reset_index()))
    if "top_genes" in S:
        L.append("\n## 2. Most frequently mutated genes\n")
        L.append(_df_md(S["top_genes"]))
    if "eln" in S:
        L.append("\n## 3. ELN 2022 genetic risk\n")
        L.append(_df_md(S["eln"].rename_axis("ELN2022_risk").reset_index()))
        L.append(f"\nInput basis: {S.get('eln_basis', '')}")
    if "cooc" in S and S["cooc"] is not None and len(S["cooc"]):
        L.append("\n## 4. Co-occurrence / mutual exclusivity (q<0.10)\n")
        sig = S["cooc"][S["cooc"]["q_BH"] < 0.10]
        L.append(_df_md(sig[["gene_A", "gene_B", "both", "log2_OR_haldane", "p_fisher", "q_BH", "relationship"]])
                 if len(sig) else "No pair reached q<0.10.")
    if "bt" in S:
        L.append("\n## 5. Inferred order of acquisition (Bradley-Terry)\n")
        L.append(_df_md(S["bt"]))
    if "surv" in S and S["surv"]:
        sv = S["surv"]
        L.append("\n## 6. Survival\n")
        L.append(f"- n={sv.get('n')}, events={sv.get('events')}; log-rank p (ELN) = {sv.get('logrank_p_ELN', float('nan')):.3g}")
        if "c_index" in sv:
            L.append(f"- Multivariable Cox C-index = {sv['c_index']:.3f}; min Schoenfeld PH-test p = "
                     f"{sv.get('ph_min_p', float('nan')):.3g}")
        if "cox_multivariable" in sv:
            L.append("\n" + _df_md(sv["cox_multivariable"].reset_index()))
    if "ml" in S and S["ml"].get("performance") is not None:
        L.append("\n## 7. Supervised prediction (out-of-fold)\n")
        L.append(_df_md(S["ml"]["performance"]))
    L.append("\n## 8. Methods (auto-generated draft)\n")
    L.append(METHODS_TEXT.format(**asdict(cfg), n_rep=cfg.n_repeats))
    L.append("\n## 9. Key limitations\n")
    L.append(LIMITATIONS_TEXT)
    L.append("\n## 10. Output files\n")
    for sub in ("tables", "figures"):
        for f in sorted(os.listdir(dirs[sub])):
            L.append(f"- `{sub}/{f}`")
    path = os.path.join(dirs["root"], "REPORT.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    log.info("Report -> %s", path)


def _df_md(df: pd.DataFrame) -> str:
    if df is None or len(df) == 0:
        return "_none_"
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: f"{v:.3g}" if pd.notna(v) else "")
    cols = [str(c) for c in d.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in d.iterrows():
        out.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(out)


METHODS_TEXT = """Variant calls from Torrent Variant Caller (Oncomine Myeloid Research panel, GRCh37) were parsed per
allele; multi-allelic records were decomposed and variant allele fraction (VAF) was computed as flow-corrected
alternate observations over flow depth (FAO/FDP). Reference (0/0) hotspot records were used only for coverage QC.
Alleles were retained if FILTER=PASS, FDP>={min_depth}, FAO>={min_alt_reads}, VAF>={min_vaf}, strand-bias
(STB)<={max_strand_bias}, and were not indels in homopolymers of length>={hrun_min_len} with VAF<{hrun_max_vaf}.
Only protein-altering consequences were analysed. In the absence of matched germline DNA, alleles were considered
benign polymorphisms if ClinVar benign/likely benign or population allele frequency>={max_pop_af}, possible germline
if VAF lay in {germline_vaf_low} or >={germline_vaf_high} and carried a dbSNP identifier or non-zero population
frequency without oncogenic evidence, and recurrent artefacts/polymorphisms if the identical allele without
oncogenic evidence occurred in >={recurrence_frac:.0%} of samples. Oncogenic evidence comprised ClinVar
pathogenic/likely pathogenic, Oncomine hotspot/deleterious class, curated myeloid hotspot codons, truncating
variants in tumour suppressors, NPM1 exon-12 frameshifts, FLT3 internal tandem duplications (in-frame insertions
>=3 nt in the juxtamembrane region) and tyrosine-kinase-domain mutations, and CEBPA bZIP in-frame mutations.
Genetic risk was assigned according to ELN 2022 using panel-detectable lesions (TP53 VAF>={tp53_min_vaf}) and, where
available, cytogenetic risk. Pairwise gene associations were tested with two-sided Fisher's exact tests
(Haldane-corrected odds ratios) and Benjamini-Hochberg FDR. Mutation order was inferred from within-patient
copy-adjusted VAF (x1 for X-linked genes in males, x2 otherwise, scaled by blast fraction when available) and
aggregated with a Bradley-Terry model (MM algorithm; 95% CIs from patient-level bootstrap). Survival was analysed
with Kaplan-Meier estimates, log-rank tests and Cox proportional-hazards models (multivariable model limited to
~10 events per variable, ridge penalty 0.01; proportional hazards assessed by rank-transformed Schoenfeld residual
tests). Unsupervised subgroups were derived by average-linkage clustering of Jaccard distances between binary
mutation profiles (k selected by silhouette), with UMAP/HDBSCAN as an exploratory view. Prediction of the binary
endpoint used {n_rep}x repeated stratified {n_folds}-fold cross-validation with nested 3-fold tuning for elastic-net
logistic regression, random forest and gradient boosting; discrimination (AUROC with stratified bootstrap CI),
AUPRC, Brier score, calibration and a {n_permutations}-permutation label test are reported on out-of-fold
predictions only. Feature attributions are out-of-fold SHAP values. Random seed = {seed}.
"""

LIMITATIONS_TEXT = """- Tumour-only calling: germline vs somatic separation is probabilistic; confirm candidates in the
  germline-review table (DDX41, RUNX1, CEBPA, GATA2, TP53, ETV6...) with remission/skin DNA.
- Amplicon panels under-detect long FLT3-ITDs and cannot size them reliably; confirm with fragment analysis.
- ELN 2022 requires cytogenetics/fusion data; 'molecular-only' assignments systematically under-call
  favourable CBF and adverse karyotype groups.
- CCF approximation assumes copy-neutral heterozygous loci and blast % as purity; CNAs/LOH (e.g. 17p, 5q)
  violate this. Treat mutation-order results as hypothesis-generating.
- Multiple testing is controlled within each analysis family, not across the whole report.
- ML performance on small cohorts has wide uncertainty; external validation is required before any claim of
  predictive utility.
"""


# --------------------------------------------------------------------------- #
# Synthetic demo cohort (Ion Reporter-like VCFs + clinical table)
# --------------------------------------------------------------------------- #
_V = {
    # name: chrom, pos, ref, alt, gene, function, location, protein, coding, exon, clnsig, onco_class, rsid, hrun
    "DNMT3A_R882H": ("chr2", 25457242, "C", "T", "DNMT3A", "missense", "exonic", "p.Arg882His", "c.2645G>A", "23", "Pathogenic", "Hotspot", "", 1),
    "NPM1_W288fs": ("chr5", 170837543, "C", "CTCTG", "NPM1", "frameshiftInsertion", "exonic", "p.Trp288CysfsTer12", "c.860_863dupTCTG", "11", "Pathogenic", "Hotspot", "", 1),
    "FLT3_ITD": ("chr13", 28608250, "A", "A" + "GATATCCTCAAATGGGAGTTTCCAAGAGAA", "FLT3", "nonframeshiftInsertion", "exonic", "p.Tyr597_Glu598insAspIleLeuLysTrpGluPheProArgGlu", "c.1791_1792ins30", "14", "", "", "", 1),
    "FLT3_D835Y": ("chr13", 28592642, "C", "A", "FLT3", "missense", "exonic", "p.Asp835Tyr", "c.2503G>T", "20", "Pathogenic", "Hotspot", "", 1),
    "IDH1_R132H": ("chr2", 209113112, "C", "T", "IDH1", "missense", "exonic", "p.Arg132His", "c.395G>A", "4", "Pathogenic", "Hotspot", "", 1),
    "IDH2_R140Q": ("chr15", 90631934, "C", "T", "IDH2", "missense", "exonic", "p.Arg140Gln", "c.419G>A", "4", "Pathogenic", "Hotspot", "", 1),
    "NRAS_G12D": ("chr1", 115258747, "C", "T", "NRAS", "missense", "exonic", "p.Gly12Asp", "c.35G>A", "2", "Pathogenic", "Hotspot", "", 1),
    "TP53_R248Q": ("chr17", 7577538, "C", "T", "TP53", "missense", "exonic", "p.Arg248Gln", "c.743G>A", "7", "Pathogenic", "Hotspot", "", 1),
    "SRSF2_P95H": ("chr17", 74732959, "G", "T", "SRSF2", "missense", "exonic", "p.Pro95His", "c.284C>A", "1", "Pathogenic", "Hotspot", "", 1),
    "ASXL1_G646fs": ("chr20", 31022441, "A", "AG", "ASXL1", "frameshiftInsertion", "exonic", "p.Gly646TrpfsTer12", "c.1934dupG", "13", "Pathogenic", "Deleterious", "", 8),
    "TET2_Q1034X": ("chr4", 106157199, "C", "T", "TET2", "nonsense", "exonic", "p.Gln1034Ter", "c.3100C>T", "3", "Pathogenic", "Deleterious", "", 1),
    "TET2_R1216X": ("chr4", 106164778, "C", "T", "TET2", "nonsense", "exonic", "p.Arg1216Ter", "c.3646C>T", "6", "Pathogenic", "Deleterious", "", 1),
    "RUNX1_R204X": ("chr21", 36231782, "G", "A", "RUNX1", "nonsense", "exonic", "p.Arg204Ter", "c.610C>T", "6", "Pathogenic", "Deleterious", "", 1),
    "CEBPA_K313dup": ("chr19", 33792385, "C", "CTTG", "CEBPA", "nonframeshiftInsertion", "exonic", "p.Lys313dup", "c.937_939dup", "1", "Likely_pathogenic", "", "", 1),
    "KIT_D816V": ("chr4", 55599321, "A", "T", "KIT", "missense", "exonic", "p.Asp816Val", "c.2447A>T", "17", "Pathogenic", "Hotspot", "", 1),
    "SF3B1_K700E": ("chr2", 198266834, "T", "C", "SF3B1", "missense", "exonic", "p.Lys700Glu", "c.2098A>G", "15", "Pathogenic", "Hotspot", "", 1),
    "U2AF1_S34F": ("chr21", 44524456, "G", "A", "U2AF1", "missense", "exonic", "p.Ser34Phe", "c.101C>T", "2", "Pathogenic", "Hotspot", "", 1),
    "STAG2_R614X": ("chrX", 123197717, "C", "T", "STAG2", "nonsense", "exonic", "p.Arg614Ter", "c.1840C>T", "19", "", "Deleterious", "", 1),
    "WT1_fs": ("chr11", 32417910, "C", "CG", "WT1", "frameshiftInsertion", "exonic", "p.Arg380ProfsTer3", "c.1138dupC", "7", "", "Deleterious", "", 2),
    "PTPN11_E76K": ("chr12", 112888210, "G", "A", "PTPN11", "missense", "exonic", "p.Glu76Lys", "c.226G>A", "3", "Pathogenic", "Hotspot", "", 1),
    # polymorphisms / germline
    "IDH1_G105G": ("chr2", 209113192, "G", "A", "IDH1", "synonymous", "exonic", "p.Gly105=", "c.315C>T", "4", "Benign", "", "rs11554137", 1),
    "SF3B1_G877=": ("chr2", 198265526, "A", "G", "SF3B1", "synonymous", "exonic", "p.Gly877=", "c.2631T>C", "18", "Benign", "", "rs788018", 1),
    "DNMT3A_intron": ("chr2", 25458546, "C", "T", "DNMT3A", "", "intronic", "", "c.2598-?", "", "Benign", "", "rs2276598", 1),
    "KIT_intron": ("chr4", 55524304, "T", "C", "KIT", "", "intronic", "", "c.1638+?", "", "Benign", "", "rs3733542", 1),
    "TET2_I1762V": ("chr4", 106197676, "A", "G", "TET2", "missense", "exonic", "p.Ile1762Val", "c.5284A>G", "11", "Benign", "", "rs2454206", 1),
    "CUX1_rare": ("chr7", 101844916, "G", "A", "CUX1", "missense", "exonic", "p.Ala802Thr", "c.2404G>A", "20", "", "", "rs148591442", 1),
    # artefacts
    "RUNX1_HP": ("chr21", 36171607, "CT", "C", "RUNX1", "frameshiftDeletion", "exonic", "p.Pro390fs", "c.1168del", "9", "", "", "", 7),
    "ETV6_SB": ("chr12", 11905430, "G", "T", "ETV6", "missense", "exonic", "p.Gly210Val", "c.629G>T", "5", "", "", "", 1),
}
_REF_HOTSPOTS = [("chr1", 115256529, "T", "C", "NRAS"), ("chr12", 25398284, "C", "T", "KRAS"),
                 ("chr1", 43815009, "G", "T", "MPL"), ("chr1", 36933434, "G", "A", "CSF3R"),
                 ("chr9", 5073770, "G", "T", "JAK2"), ("chr15", 90631838, "C", "T", "IDH2")]


def _demo_record(v, vaf, depth, gt, rng, stb=None, filt="PASS", gnomad=None):
    chrom, pos, ref, alt, gene, func, loc, prot, coding, exon, cln, ovc, rsid, hrun = v
    fdp = int(depth)
    fao = int(round(vaf * fdp))
    fro = fdp - fao
    fsaf = int(rng.binomial(fao, 0.5)) if fao > 0 else 0
    fsar = fao - fsaf
    stb = stb if stb is not None else 0.5 + abs(rng.normal(0, 0.03))
    typ = "snp" if len(ref) == len(alt) == 1 else ("ins" if len(alt) > len(ref) else "del")
    fd = {"origPos": str(pos), "origRef": ref, "origAlt": alt, "gene": gene, "transcript": "NM_x",
          "location": loc, "function": func, "protein": prot, "coding": coding, "exon": exon,
          "CLNSIG1": cln, "oncomineVariantClass": ovc}
    func_s = "[{" + ",".join(f"'{k}':'{val}'" for k, val in fd.items() if val) + "}]"
    info = (f"AF={fao / fdp:.4f};AO={fao};DP={int(fdp * 1.05)};FAO={fao};FDP={fdp};FRO={fro};FSAF={fsaf};"
            f"FSAR={fsar};HRUN={hrun};STB={stb:.3f};TYPE={typ}")
    if gnomad is not None:
        info += f";GNOMAD_AF={gnomad}"
    info += f";FUNC={func_s}"
    gq = 99 if fao > 20 else 25
    fmt = "GT:GQ:DP:FDP:RO:FRO:AO:FAO:AF"
    val = f"{gt}:{gq}:{int(fdp * 1.05)}:{fdp}:{fro}:{fro}:{fao}:{fao}:{fao / fdp:.4f}"
    return [chrom, str(pos), rsid or ".", ref, alt, f"{min(3000, 10 * fao + 20):.1f}", filt, info, fmt, val]


def generate_demo_cohort(out_dir: str, n_samples: int = 160, seed: int = 7) -> Tuple[str, str]:
    """Write a synthetic Oncomine-Myeloid-like cohort with realistic co-mutation structure."""
    rng = np.random.default_rng(seed)
    vdir = os.path.join(out_dir, "vcf_files")
    os.makedirs(vdir, exist_ok=True)
    header = [
        "##fileformat=VCFv4.2", "##source=\"tvc 5.20 (demo)\"", "##reference=hg19",
        "##INFO=<ID=FUNC,Number=.,Type=String,Description=\"Ion Reporter functional annotation\">",
        "##FORMAT=<ID=FDP,Number=1,Type=Integer,Description=\"Flow Evaluator read depth\">",
        "##FORMAT=<ID=FAO,Number=A,Type=Integer,Description=\"Flow Evaluator alternate observations\">",
    ]
    clin = []
    for i in range(1, n_samples + 1):
        sid = f"DEMO{i:03d}_DNA"
        low_cov = rng.random() < 0.04
        base_depth = rng.uniform(250, 450) if low_cov else rng.uniform(1200, 4000)
        subtype = rng.choice(["NPM1", "MR", "TP53", "other"], p=[0.33, 0.25, 0.09, 0.33])
        muts = {}

        def add(name, lo, hi):
            muts[name] = rng.uniform(lo, hi)

        if subtype == "NPM1":
            add("NPM1_W288fs", 0.25, 0.46)
            if rng.random() < 0.55:
                add("DNMT3A_R882H", 0.35, 0.49)
            if rng.random() < 0.40:
                add("FLT3_ITD", 0.05, 0.35)
            if rng.random() < 0.12:
                add("FLT3_D835Y", 0.04, 0.25)
            if rng.random() < 0.25:
                add("NRAS_G12D", 0.04, 0.25)
            if rng.random() < 0.20:
                add(rng.choice(["IDH1_R132H", "IDH2_R140Q"]), 0.2, 0.45)
            if rng.random() < 0.15:
                add("PTPN11_E76K", 0.05, 0.3)
        elif subtype == "MR":
            add(rng.choice(["ASXL1_G646fs", "RUNX1_R204X", "SRSF2_P95H", "U2AF1_S34F", "STAG2_R614X", "SF3B1_K700E"]), 0.3, 0.48)
            if rng.random() < 0.5:
                add("TET2_Q1034X", 0.35, 0.49)
            if rng.random() < 0.45:
                add("SRSF2_P95H", 0.25, 0.45)
            if rng.random() < 0.35:
                add("IDH2_R140Q", 0.15, 0.40)
            if rng.random() < 0.30:
                add("RUNX1_R204X", 0.1, 0.4)
            if rng.random() < 0.20:
                add("NRAS_G12D", 0.04, 0.2)
        elif subtype == "TP53":
            add("TP53_R248Q", 0.25, 0.85)
            if rng.random() < 0.25:
                add("DNMT3A_R882H", 0.3, 0.45)
        else:
            if rng.random() < 0.25:
                add("DNMT3A_R882H", 0.3, 0.48)
            if rng.random() < 0.20:
                add("TET2_R1216X", 0.3, 0.48)
            if rng.random() < 0.18:
                add("FLT3_ITD", 0.1, 0.4)
            if rng.random() < 0.12:
                add("CEBPA_K313dup", 0.3, 0.48)
            if rng.random() < 0.15:
                add("NRAS_G12D", 0.05, 0.35)
            if rng.random() < 0.10:
                add("WT1_fs", 0.1, 0.4)
            if rng.random() < 0.08:
                add("KIT_D816V", 0.1, 0.4)
            if rng.random() < 0.12:
                add("IDH1_R132H", 0.2, 0.45)
        lines = []
        for name, vaf in muts.items():
            lines.append(_demo_record(_V[name], vaf, base_depth * rng.uniform(0.7, 1.3), "0/1", rng))
        # germline polymorphisms
        for name, frq in [("IDH1_G105G", 0.11), ("SF3B1_G877=", 0.65), ("DNMT3A_intron", 0.40),
                          ("KIT_intron", 0.45), ("TET2_I1762V", 0.35), ("CUX1_rare", 0.03)]:
            if rng.random() < frq:
                hom = rng.random() < (0.35 if name == "SF3B1_G877=" else 0.08)
                gno = {"TET2_I1762V": 0.28, "CUX1_rare": 0.0004}.get(name)
                lines.append(_demo_record(_V[name], rng.uniform(0.97, 1.0) if hom else rng.uniform(0.45, 0.53),
                                          base_depth, "1/1" if hom else "0/1", rng, gnomad=gno))
        # artefacts
        if rng.random() < 0.35:
            lines.append(_demo_record(_V["RUNX1_HP"], rng.uniform(0.03, 0.07), base_depth, "0/1", rng))
        if rng.random() < 0.15:
            lines.append(_demo_record(_V["ETV6_SB"], rng.uniform(0.03, 0.06), base_depth, "0/1", rng, stb=0.99))
        # reference hotspot rows (0/0) used for coverage QC
        for chrom, pos, ref, alt, gene in _REF_HOTSPOTS:
            v = (chrom, pos, ref, alt, gene, "missense", "exonic", "", "", "", "", "Hotspot", "", 1)
            lines.append(_demo_record(v, 0.0, base_depth * rng.uniform(0.7, 1.3), "0/0", rng, filt="PASS"))
        lines.sort(key=lambda r: (r[0], int(r[1])))
        with open(os.path.join(vdir, f"{sid}_v1_Non-Filtered.vcf"), "w") as fh:
            fh.write("\n".join(header) + "\n")
            fh.write("\t".join(["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT", sid]) + "\n")
            for r in lines:
                fh.write("\t".join(r) + "\n")

        # clinical
        age = float(np.clip(rng.normal(52 + (10 if subtype in ("MR", "TP53") else 0), 13), 18, 88))
        sex = rng.choice(["M", "F"])
        if subtype == "TP53":
            cyto = rng.choice(["adverse", "intermediate"], p=[0.8, 0.2])
        elif subtype == "other":
            cyto = rng.choice(["favorable", "intermediate", "adverse"], p=[0.25, 0.6, 0.15])
        else:
            cyto = rng.choice(["intermediate", "adverse"], p=[0.88, 0.12])
        if rng.random() < 0.06:
            cyto = ""
        itd = "FLT3_ITD" in muts
        lp = 0.03 * (age - 55) + 0.4 * itd
        lp += {"NPM1": -0.6 if not itd else 0.0, "MR": 0.6, "TP53": 1.4, "other": 0.0}[subtype]
        lp += {"favorable": -0.7, "adverse": 0.7}.get(cyto, 0.0)
        t_ev = rng.exponential(24 / np.log(2) / np.exp(lp))
        t_c = rng.uniform(6, 72)
        logit = 0.9 - 0.035 * (age - 55) - 2.0 * (subtype == "TP53") - 0.8 * (subtype == "MR") \
            + 0.9 * (subtype == "NPM1" and not itd) + 0.6 * (cyto == "favorable") + rng.normal(0, 0.4)
        clin.append({"Sample_ID": sid, "Age": round(age), "Sex": sex,
                     "Blast_pct": round(float(rng.uniform(20, 90)), 1),
                     "WBC": round(float(np.exp(rng.normal(2.8 + 0.6 * (subtype == "NPM1") + 0.4 * itd, 0.9))), 1),
                     "Cytogenetic_risk": cyto,
                     "OS_months": round(float(min(t_ev, t_c)), 2), "OS_event": int(t_ev <= t_c),
                     "Treatment_Response": "CR" if rng.random() < 1 / (1 + np.exp(-logit)) else "No_CR"})
    cpath = os.path.join(out_dir, "clinical_data.csv")
    pd.DataFrame(clin).to_csv(cpath, index=False)
    log.info("Demo cohort written: %d VCFs in %s, clinical -> %s", n_samples, vdir, cpath)
    return vdir, cpath


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def _step(name, fn, *a, **kw):
    log.info("=== %s ===", name)
    try:
        return fn(*a, **kw)
    except Exception as ex:
        log.exception("Step '%s' failed: %s (continuing)", name, ex)
        return None


def run_full_pipeline(cfg: Config) -> Dict[str, object]:
    dirs = _mkdirs(cfg.out)
    fh = logging.FileHandler(os.path.join(cfg.out, "pipeline_log.txt"), mode="w")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(fh)
    with open(os.path.join(cfg.out, "run_config.json"), "w") as f:
        json.dump({**asdict(cfg), "optional_packages": {
            "umap": umap is not None, "hdbscan": hdbscan is not None, "xgboost": xgb is not None,
            "shap": shap is not None, "lifelines": HAS_LIFELINES}}, f, indent=2, default=str)

    np.random.seed(cfg.seed)
    cohort = process_cohort(cfg.vcf_dir, cfg.clinical, cfg)
    calls, ana, samples = cohort["calls"], cohort["analysis_calls"], cohort["samples"]
    clinical, summary = cohort["clinical"], cohort["sample_summary"]
    binary, vaf, cls = build_mutation_matrices(ana, samples, by="feature")
    _save_table(binary.reset_index(), os.path.join(dirs["tables"], "Mutation_Matrix_Binary.csv"))
    _save_table(vaf.reset_index(), os.path.join(dirs["tables"], "Mutation_Matrix_VAF.csv"))

    S: Dict[str, object] = {
        "n_samples": len(samples),
        "n_low_coverage": int(summary["low_coverage_flag"].sum()),
        "n_called_alleles": len(calls),
        "n_somatic": len(ana),
        "n_drivers": int((calls["final_class"] == "somatic_driver").sum()),
        "n_samples_with_mutation": int((binary.sum(1) > 0).sum()),
        "median_mut_per_sample": float(summary["n_somatic_candidates"].median()),
        "triage": calls["final_class"].value_counts().to_frame("n"),
    }
    freq = binary.sum(0).sort_values(ascending=False)
    S["top_genes"] = pd.DataFrame({"feature": freq.index, "n_samples": freq.values,
                                   "percent": (100 * freq.values / max(len(samples), 1)).round(1)}).head(20)

    eln = _step("ELN 2022 classification", classify_eln2022, ana, samples, clinical, cfg)
    if eln is not None:
        _save_table(eln, os.path.join(dirs["tables"], "ELN2022_Risk.csv"))
        S["eln"] = eln["ELN2022_risk"].value_counts().reindex(ELN_ORDER).fillna(0).astype(int).to_frame("n")
        S["eln_basis"] = eln["ELN2022_input"].value_counts().to_dict()

    tracks: Dict[str, pd.Series] = {}
    if eln is not None:
        tracks["ELN 2022"] = eln.set_index("Sample_ID")["ELN2022_risk"]
    if clinical is not None:
        ci = clinical.drop_duplicates("Sample_ID").set_index("Sample_ID")
        for c in (cfg.cyto_col, cfg.sex_col, cfg.target_col):
            if c in ci.columns and ci[c].nunique() <= 6:
                tracks[c] = ci[c].replace("", np.nan)
    _step("Oncoplot", plot_oncoplot, cls, binary, tracks, os.path.join(dirs["figures"], "Oncoplot.png"),
          title="Somatic mutation landscape")
    _step("Lollipop plots", plot_lollipops, ana, list(ana["gene"].value_counts().head(6).index),
          os.path.join(dirs["figures"], "Lollipop_Top_Genes.png"))
    _step("VAF by gene", plot_vaf_by_gene, ana, os.path.join(dirs["figures"], "VAF_by_Gene.png"))
    S["cooc"] = _step("Co-occurrence / mutual exclusivity", cooccurrence_analysis, binary, cfg, dirs)
    clon = _step("Clonal hierarchy", clonal_hierarchy_analysis, ana, clinical, cfg, dirs)
    if clon and "bradley_terry" in clon:
        S["bt"] = clon["bradley_terry"][["gene", "BT_log_strength", "CI_low", "CI_high", "n_comparisons"]]
    _step("Clinical associations", clinical_association_analysis, binary, summary, clinical, cfg, dirs)
    clusters = _step("Unsupervised subgroups", run_unsupervised_analysis, binary, eln, cfg, dirs)
    if eln is not None:
        S["surv"] = _step("Survival analysis", survival_analysis, binary, eln, clinical,
                          clusters[clusters != "No_mutation"] if clusters is not None else None, cfg, dirs) or {}
    if cfg.run_ml:
        S["ml"] = _step("Supervised ML", run_supervised_analysis, binary, clinical, cfg, dirs) or {}
    _step("Report", write_report, cfg, dirs, S)
    log.info("DONE. Results in %s", os.path.abspath(cfg.out))
    log.removeHandler(fh)
    return {"cohort": cohort, "binary": binary, "eln": eln, "clusters": clusters, "summary": S}


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Ion Torrent myeloid-panel VCF cohort pipeline (research use).",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    d = Config()
    p.add_argument("--vcf-dir", default=d.vcf_dir)
    p.add_argument("--clinical", default=None, help="CSV/XLSX with a Sample_ID column")
    p.add_argument("--out", default=d.out)
    p.add_argument("--demo", action="store_true", help="generate a synthetic cohort and run on it")
    p.add_argument("--demo-n", type=int, default=160)
    p.add_argument("--id-source", choices=["header", "filename"], default=d.id_source)
    p.add_argument("--id-regex", default=None, help="regex applied to the sample ID; group(1) is used if present")
    p.add_argument("--min-depth", type=int, default=d.min_depth)
    p.add_argument("--min-alt-reads", type=int, default=d.min_alt_reads)
    p.add_argument("--min-vaf", type=float, default=d.min_vaf)
    p.add_argument("--min-gq", type=float, default=d.min_gq)
    p.add_argument("--max-strand-bias", type=float, default=d.max_strand_bias)
    p.add_argument("--max-pop-af", type=float, default=d.max_pop_af)
    p.add_argument("--recurrence-frac", type=float, default=d.recurrence_frac)
    p.add_argument("--min-gene-freq", type=int, default=d.min_gene_freq)
    p.add_argument("--drivers-only", action="store_true", help="exclude Tier III VUS from the analysis set")
    p.add_argument("--exclude-low-coverage", action="store_true")
    p.add_argument("--no-filter-pass", action="store_true", help="do not require FILTER=PASS")
    p.add_argument("--target-col", default=d.target_col)
    p.add_argument("--time-col", default=d.time_col)
    p.add_argument("--event-col", default=d.event_col)
    p.add_argument("--age-col", default=d.age_col)
    p.add_argument("--sex-col", default=d.sex_col)
    p.add_argument("--blast-col", default=d.blast_col)
    p.add_argument("--cyto-col", default=d.cyto_col)
    p.add_argument("--ml-covariates", default="", help="comma-separated clinical columns to add to ML features")
    p.add_argument("--n-folds", type=int, default=d.n_folds)
    p.add_argument("--n-repeats", type=int, default=d.n_repeats)
    p.add_argument("--n-permutations", type=int, default=d.n_permutations)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--no-ml", action="store_true")
    p.add_argument("--no-umap", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv=None):
    a = build_arg_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
    for noisy in ("matplotlib", "numba", "PIL", "fontTools"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    cfg = Config(
        vcf_dir=a.vcf_dir, clinical=a.clinical, out=a.out, id_source=a.id_source, id_regex=a.id_regex,
        require_pass=not a.no_filter_pass, min_depth=a.min_depth, min_alt_reads=a.min_alt_reads,
        min_vaf=a.min_vaf, min_gq=a.min_gq, max_strand_bias=a.max_strand_bias, max_pop_af=a.max_pop_af,
        recurrence_frac=a.recurrence_frac, min_gene_freq=a.min_gene_freq, drivers_only=a.drivers_only,
        exclude_low_coverage=a.exclude_low_coverage, target_col=a.target_col, time_col=a.time_col,
        event_col=a.event_col, age_col=a.age_col, sex_col=a.sex_col, blast_col=a.blast_col, cyto_col=a.cyto_col,
        ml_covariates=tuple(c.strip() for c in a.ml_covariates.split(",") if c.strip()),
        n_folds=a.n_folds, n_repeats=a.n_repeats, n_permutations=a.n_permutations, seed=a.seed,
        run_ml=not a.no_ml, run_umap=not a.no_umap,
    )
    if a.demo:
        demo_root = os.path.join(a.out, "demo_input")
        cfg.vcf_dir, cfg.clinical = generate_demo_cohort(demo_root, n_samples=a.demo_n, seed=a.seed)
        if not cfg.ml_covariates:
            cfg.ml_covariates = ("Age",)
    run_full_pipeline(cfg)


if __name__ == "__main__":
    main()

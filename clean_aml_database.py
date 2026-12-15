#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
clean_aml_database.py
=====================

Cleans the KCCC-style AML clinical database (one row per patient, ~200 columns),
merges newly listed patients without creating duplicates, and writes:

  1. <out>/AML_Database_clean.xlsx      IDENTIFIABLE working database for the team
       - AML_DB_clean        original columns, harmonised values, new patients appended
       - Added_patients      who was added and why
       - Duplicate_check     every listed patient with its match status
       - QC_flags            one row per patient per problem found
       - Data_dictionary     derived analysis variables and their definitions
       - AML_DB_original, Sheet2 (normal ranges) copied unchanged
  2. <out>/aml_analysis_dataset.csv     DE-IDENTIFIED, analysis-ready (no names, file
                                         numbers, lab IDs or dates of birth)
  3. <out>/cleaning_report.md           counts of every change

Duplicate rule (default --match-rule file): a listed patient is the same as a database
patient only when the hospital file number matches. With --match-rule file+name, unmatched
patients whose name, sex and age resemble a database patient are also flagged for review.

Usage:
  python clean_aml_database.py --db AML_Database.xlsx --out clean_out
  python clean_aml_database.py --db AML_Database.xlsx --new-list Sheet1 --out clean_out
  python clean_aml_database.py --db AML_Database.xlsx --new-list new_patients.txt --out clean_out

Part of myeloid-ngs-cohort-pipeline (https://github.com/mosaabseta/myeloid-ngs-cohort-pipeline).
"""
from __future__ import annotations

import argparse
import warnings
import difflib
import os
import re
from datetime import date

import numpy as np
import pandas as pd

__version__ = "1.1.0"
warnings.filterwarnings("ignore", category=FutureWarning)

IDENTIFIERS = ["First_Name", "Last_Name", "File_Number", "Lab_ID", "DOB"]
NA_TOKENS = {"", "nan", "none", "na", "n/a", "not done", "not applicable", "missing", "pending",
             "not known", "unknown", "-", "--", "?"}
PANEL_GENES = ["ABL1", "ASXL1", "BCOR", "CBL", "CEBPA", "DNMT3A", "ETV6", "FLT3", "GATA2", "IDH1", "IDH2",
               "IKZF1", "JAK2", "KIT", "KRAS", "MPL", "NF1", "NPM1", "NRAS", "PHF6", "PRPF8", "PTPN11",
               "RUNX1", "SF3B1", "SRSF2", "STAG2", "TET2", "TP53", "U2AF1", "WT1", "ZRSR2"]
GENE_COL = {g: f"{g}_NGS" for g in PANEL_GENES}
GENE_COL["KIT"] = "c_KIT_NGS"

CATEGORY_FIXES = {
    "NPM1": {"negatove": "negative"},
    "Relapse": {"No replase": "No relapse"},
    "BMT": {"Allogenic": "Allogeneic", "haploidentical": "Haploidentical"},
    "Outcome_induction": {"partial remission": "Partial remission"},
    "First_CR": {"Not applicable": "Not Applicable"},
    "Cytogenetics_Type": {"Inv (16)": "Inv(16)", "not done": "Not done"},
    "Nationality": {"Non-Kuwaiti-without nantionality": "Non-Kuwaiti-without nationality",
                    "without nationality": "Non-Kuwaiti-without nationality"},
    "Cause_of_Death": {"Septic shock": "Septic Shock"},
}


# --------------------------------------------------------------------------- helpers
def norm_name(s) -> str:
    return re.sub(r"[^a-z]", "", str(s).lower()) if pd.notna(s) else ""


def is_na_token(v) -> bool:
    return pd.isna(v) or str(v).strip().lower() in NA_TOKENS


def to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", ".", regex=False).str.strip(), errors="coerce")


def pos_neg(v):
    if is_na_token(v):
        return np.nan
    s = str(v).strip().lower()
    if s.startswith("pos"):
        return 1.0
    if s.startswith("neg"):
        return 0.0
    return np.nan


# --------------------------------------------------------------------------- new-patient list
def read_new_list(path_or_sheet: str, db_path: str) -> pd.DataFrame:
    """Parse the multi-block file-retrieval worksheet (Sheet1 layout) into one row per listed patient."""
    if os.path.exists(path_or_sheet):
        t = pd.read_csv(path_or_sheet, sep="\t", header=None, dtype=str)
    else:
        t = pd.read_excel(db_path, sheet_name=path_or_sheet, header=None, dtype=str)
    t = t.reindex(columns=range(max(34, t.shape[1])))
    blocks = {  # name: (number, first, last, file, date)
        "28/8": (None, 0, 1, 2, None),
        "BMT 27/8": (None, 4, 5, 6, None),
        "1-300 29/8": (9, 10, 11, 12, None),
        "303-411": (17, 18, 19, 20, None),
        "410-": (23, 24, 25, 26, 27),
    }
    rows = []
    for b, (n, f, l, fi, dt) in blocks.items():
        for i in range(1, len(t)):
            r = t.iloc[i]
            vals = [r[c] for c in (n, f, l, fi) if c is not None]
            if all(pd.isna(v) for v in vals):
                continue
            agesex = r[28] if b == "410-" else None
            rows.append({
                "list_block": b, "list_number": r[n] if n is not None else None,
                "First_Name": r[f], "Last_Name": r[l],
                "File_Number": pd.to_numeric(r[fi], errors="coerce"),
                "list_date": r[dt] if dt is not None else None,
                "list_age_sex": agesex,
                "list_status": r[29] if b == "410-" else None,
                "list_note": r[30] if b == "410-" else None,
                "list_bsc": r[31] if b == "410-" else None,
            })
    return pd.DataFrame(rows)


def match_new_list(db: pd.DataFrame, L: pd.DataFrame, name_threshold: float = 0.80, use_names: bool = False) -> pd.DataFrame:
    fn = pd.to_numeric(db["File_Number"], errors="coerce")
    names = (db["First_Name"].map(norm_name) + db["Last_Name"].map(norm_name))
    out = []
    for _, r in L.iterrows():
        nm = norm_name(r.First_Name) + norm_name(r.Last_Name)
        rec = r.to_dict()
        hit = db[fn == r.File_Number] if pd.notna(r.File_Number) else db.iloc[0:0]
        if len(hit):
            rec.update(status="already_in_database", db_number=hit["Number"].iloc[0],
                       name_similarity=round(difflib.SequenceMatcher(None, nm, names[hit.index[0]]).ratio(), 2))
        else:
            sims = names.map(lambda x: difflib.SequenceMatcher(None, nm, x).ratio()) if nm else pd.Series([0.0])
            j = sims.idxmax()
            close = use_names and sims[j] >= name_threshold
            rec.update(status="review_possible_duplicate" if close else (
                "new_no_file_number" if pd.isna(r.File_Number) else "new"),
                db_number=db.loc[j, "Number"] if close else None,
                name_similarity=round(float(sims[j]), 2))
        out.append(rec)
    M = pd.DataFrame(out)
    # the same file listed twice in the worksheet counts once
    M["duplicate_within_list"] = M["File_Number"].notna() & M.duplicated("File_Number", keep="first")
    return M


# --------------------------------------------------------------------------- flow cytometry register
AML_FLOW_TERMS = {"AML", "AML-MR", "AML with monocytic differectiation", "AML with monocytic differentiation",
                  "Erythroid Leukemia", "APL", "APML", "M3"}
APL_FLOW_TERMS = {"APL", "APML", "M3"}
NAME_STOP = {"al", "el", "bin", "abu", "abd"}


def name_tokens(s) -> list:
    return [t for t in re.sub(r"[^a-z ]", " ", str(s).lower()).split() if t not in NAME_STOP] if pd.notna(s) else []


def token_coverage(short, full) -> float:
    """Share of tokens in the shorter (database) name found, fuzzily, in the longer (register) name."""
    if not short or not full:
        return 0.0
    hit = sum(max(difflib.SequenceMatcher(None, t, u).ratio() for u in full) >= 0.85 for t in short)
    return hit / len(short)


def read_flow_register(path: str) -> pd.DataFrame:
    """Flow cytometry laboratory register (one row per sample; header in the first row)."""
    r = pd.read_excel(path, header=0)
    r.columns = [str(c).strip() for c in r.columns]
    r = r.rename(columns={r.columns[53]: "Dx", r.columns[55]: "PosCDs", r.columns[56]: "FLC_notes"})
    r = r[r["FLC No"].astype(str) != "FLC No"]
    r["hn"] = pd.to_numeric(r["Hospital Number"], errors="coerce")
    r["blast_pct"] = pd.to_numeric(r["%Blast"], errors="coerce") * 100
    r["sample_date"] = pd.to_datetime(r["Date of sample receipt in lab"], errors="coerce")
    r["tok"] = r["Patient name"].map(name_tokens)
    nm = r["Patient name"].map(tidy_name)
    # note: never name these columns "first"/"last" - they would shadow pandas Series methods
    r["reg_first"] = nm.str.split().str[0]
    r["reg_last"] = nm.str.split().str[1:].str.join(" ").replace("", np.nan)
    r["dob_from_civil_id"] = [dob_from_civil_id(c, a, d) for c, a, d in
                              zip(r.get("Civil ID"), r["Age"], r["sample_date"])]
    marker_cols = [c for c in r.columns if re.fullmatch(r"(CD\w+|TdT|MPO|HLA-DR|GlyA|cCD3|sCD3|TCR)", c)]
    r["markers_positive"] = r[marker_cols].apply(
        lambda row: ", ".join(c for c in marker_cols if str(row[c]).strip().upper() == "POSITIVE"), axis=1).replace("", np.nan)
    r["markers_negative"] = r[marker_cols].apply(
        lambda row: ", ".join(c for c in marker_cols if str(row[c]).strip().upper() == "NEGATIVE"), axis=1).replace("", np.nan)
    return r.drop(columns=["Civil ID"], errors="ignore")  # government IDs are never carried into the database


def dob_from_civil_id(cid, age, sample_date):
    """Kuwaiti civil ID: digit 1 = century (2 = 1900s, 3 = 2000s), digits 2-7 = YYMMDD.
    Returned only when consistent (within 1 year) with the age recorded at the sample date."""
    if pd.isna(cid):
        return pd.NaT
    if isinstance(cid, (float, np.floating)) and float(cid).is_integer():
        cid = int(cid)  # Excel stores 12-digit IDs as floats ("...417.0")
    s = re.sub(r"\D", "", str(cid))
    if len(s) != 12 or s[0] not in "23":
        return pd.NaT
    try:
        dob = pd.Timestamp(year=(1900 if s[0] == "2" else 2000) + int(s[1:3]), month=int(s[3:5]), day=int(s[5:7]))
    except ValueError:
        return pd.NaT
    a = pd.to_numeric(age, errors="coerce")
    if pd.isna(sample_date) or pd.isna(a):
        return pd.NaT
    return dob if abs((sample_date - dob).days / 365.25 - a) <= 1.0 else pd.NaT


def tidy_name(s):
    """Trim, collapse spaces, drop honorifics, Title-Case names typed in all caps or all lower case."""
    if pd.isna(s):
        return np.nan
    t = re.sub(r"\s+", " ", str(s)).strip()
    t = re.sub(r"^(dr|mr|mrs|ms)\.?\s+", "", t, flags=re.I)
    t = re.sub(r"\.(?=\S)", ". ", t)  # "A.Aziz" -> "A. Aziz"
    words = []
    for w in t.split(" "):
        if w.isupper() or w.islower():
            w = "-".join(p[:1].upper() + p[1:].lower() for p in w.split("-"))
        words.append(w)
    return " ".join(words) or np.nan


def match_flow_register(db: pd.DataFrame, reg: pd.DataFrame, use_names: bool = False) -> pd.DataFrame:
    """Same patient = same hospital (file) number; without one, full name coverage + same sex + compatible age."""
    fn = pd.to_numeric(db["File_Number"], errors="coerce")
    dtok = (db["First_Name"].fillna("").astype(str) + " " + db["Last_Name"].fillna("").astype(str)).map(name_tokens)
    out = []
    for _, r in reg.iterrows():
        rec = r.drop(labels=["tok"]).to_dict()
        hit = db.index[fn == r.hn] if pd.notna(r.hn) else []
        if len(hit):
            rec.update(status="already_in_database", db_number=db.at[hit[0], "Number"], match_rule="file number")
        else:
            cov = dtok.map(lambda t: token_coverage(t, r.tok))
            sex = {"M": 1, "F": 0}.get(str(r.Gender).strip().upper())
            age_db = pd.to_numeric(db["Age"], errors="coerce")
            yrs = (r.sample_date - pd.to_datetime(db["DOD"], errors="coerce")).dt.days / 365.25
            age_ok = (pd.to_numeric(r.Age, errors="coerce") - age_db - yrs.fillna(0)).abs() <= 2
            cand = db.index[(cov >= 0.99) & (pd.to_numeric(db["Gender"], errors="coerce") == sex) & age_ok] \
                if use_names else []
            if len(cand):
                rec.update(status="review_possible_duplicate", db_number=db.at[cand[0], "Number"],
                           match_rule="name + sex + age")
            else:
                rec.update(status="new", db_number=None, match_rule="no file-number or name+sex+age match")
        out.append(rec)
    return pd.DataFrame(out)


FLOW_SUBTYPE = {  # register diagnosis -> (Diagnosis_Sub_Type, Diagnosis_Sub_sub_type) in database vocabulary
    "APL": ("AML with recurrent genetic abnormalities", "APL with PML-RARA"),
    "APML": ("AML with recurrent genetic abnormalities", "APL with PML-RARA"),
    "M3": ("AML with recurrent genetic abnormalities", "APL with PML-RARA"),
    "AML-MR": ("AML with myelodysplasia-related changes", np.nan),
    "Erythroid Leukemia": ("Acute Myeloid Leukaemia, not otherwise specified", "Pure erythroid leukemia"),
    "AML with monocytic differectiation": ("Acute Myeloid Leukaemia, not otherwise specified",
                                           "Acute monoblastic and monocytic leukemia"),
}


def flow_fields(r) -> dict:
    """Register values mapped onto database columns (names differ between the two sources)."""
    spec = str(r.Specimen)
    nat = {"K": "Kuwaiti", "NONK": "Non-Kuwaiti"}.get(str(r.Nationality).strip().upper())
    sub, subsub = FLOW_SUBTYPE.get(r.Dx, (np.nan, np.nan))
    if r.Dx == "AML" and str(r.Region).strip() == "Monocytic":
        sub, subsub = "Acute Myeloid Leukaemia, not otherwise specified", "Acute monoblastic and monocytic leukemia"
    new_dx = str(r.get("Case information", "")).strip().lower().startswith("new")
    note = f"Flow register {r['FLC No']} ({r.sample_date:%Y-%m-%d}): {r.Dx}, {spec}, referred from {r.Hospital}" \
        if pd.notna(r.sample_date) else f"Flow register {r['FLC No']}: {r.Dx}, {spec}, referred from {r.Hospital}"
    if subsub == "APL with PML-RARA":
        note += "; APL by immunophenotype, PML-RARA confirmation needed"
    if pd.notna(r.FLC_notes):
        note += f"; {str(r.FLC_notes).strip()}"
    return {
        "Age": pd.to_numeric(r.Age, errors="coerce"),
        "Gender": {"M": 1, "F": 0}.get(str(r.Gender).strip().upper(), np.nan),
        "DOB": r.dob_from_civil_id,
        "DOD": r.sample_date if new_dx else pd.NaT,
        "Nationality": nat, "Kuwaiti": {"Kuwaiti": 1, "Non-Kuwaiti": 0}.get(nat, np.nan),
        "Region": "Middle East" if nat == "Kuwaiti" else np.nan,
        "Diagnosis": "Acute Myeloid Leukemia",
        "Diagnosis_Sub_Type": sub, "Diagnosis_Sub_sub_type": subsub,
        "Immunophenotyping": 1,
        "Flowcytometry": r.markers_positive,
        "BM_Blasts": r.blast_pct if spec.startswith("Bone") else np.nan,
        "PB_Blasts": r.blast_pct if spec.startswith("Peripheral") else np.nan,
        "List_date_unverified": r.sample_date,
        "Comments": note,
    }


ANALYSIS_FIELDS = {"Age", "Gender", "DOB", "DOD", "Kuwaiti", "Region", "BM_Blasts", "PB_Blasts",
                   "Diagnosis_Sub_Type", "Diagnosis_Sub_sub_type"}


# --------------------------------------------------------------------------- cleaning
def clean_database(db: pd.DataFrame, normal_ranges: pd.DataFrame | None):
    db = db.copy()
    flags, changes = [], {}

    def flag(i, field, problem, value=None):
        flags.append({"Number": db.at[i, "Number"], "Patient_ID": db.at[i, "Patient_ID"],
                      "field": field, "problem": problem, "value": value})

    # strings: strip, harmonise spelling
    for c in db.columns:
        if db[c].dtype == object:
            db[c] = db[c].map(lambda v: v.strip() if isinstance(v, str) else v)
    for c, mp in CATEGORY_FIXES.items():
        if c in db:
            n = db[c].isin(mp.keys()).sum()
            db[c] = db[c].replace(mp)
            changes[f"{c}: spelling harmonised"] = int(n)
    for g, c in GENE_COL.items():
        if c in db:
            n = db[c].astype(str).str.fullmatch("positive").sum()
            db[c] = db[c].replace({"positive": "Positive", "negative": "Negative"})
            changes[f"{c}: case harmonised"] = int(n)

    # identity fields: names, file numbers, ages
    for c in ("First_Name", "Last_Name"):
        before = db[c].copy()
        db[c] = db[c].map(tidy_name)
        changes[f"{c}: spacing/case/honorific tidied"] = int((before.astype(str) != db[c].astype(str)).sum())
    for i in db.index:
        f, l = db.at[i, "First_Name"], db.at[i, "Last_Name"]
        if isinstance(f, str) and len(f.split()) > 1 and (pd.isna(l) or f == l):
            # whole name typed in First_Name (or copied into both): first word = first name, rest = last name
            db.at[i, "First_Name"], db.at[i, "Last_Name"] = f.split()[0], " ".join(f.split()[1:])
            flag(i, "Name", "full name was in First_Name (or duplicated in Last_Name); split", f"{f} | {l}")
        if isinstance(f, str) and re.search(r"(^|\s)[A-Z]\.?(\s|$)", f"{f} {db.at[i, 'Last_Name']}"):
            flag(i, "Name", "abbreviated name (initials); complete from the patient file if possible",
                 f"{db.at[i, 'First_Name']} {db.at[i, 'Last_Name']}")
    fnum = pd.to_numeric(db["File_Number"], errors="coerce")
    for i in db.index[db["File_Number"].notna() & fnum.isna()]:
        flag(i, "File_Number", "file number is not numeric", db.at[i, "File_Number"])
    for i in db.index[fnum.notna() & ((fnum % 1) != 0)]:
        flag(i, "File_Number", "file number has decimals", fnum[i])
    for i in db.index[fnum.notna() & (fnum < 10000)]:
        flag(i, "File_Number", "4-digit number: likely another hospital's numbering (paediatric); verify", int(fnum[i]))
    for i in db.index[fnum.notna() & ((fnum > 200000) | ((fnum >= 10000) & (fnum < 20000)))]:
        flag(i, "File_Number", "file number outside the usual KCCC range; verify", int(fnum[i]))
    for i in db.index[db["File_Number"].isna()]:
        flag(i, "File_Number", "file number missing; duplicates cannot be checked")
    dup = fnum.notna() & fnum.duplicated(keep=False)
    for i in db.index[dup]:
        flag(i, "File_Number", "duplicate file number", int(fnum[i]))
    db["File_Number"] = fnum.round().astype("Int64")
    agev = pd.to_numeric(db["Age"], errors="coerce")
    frac = agev.notna() & ((agev % 1) != 0)
    db.loc[frac, "Age"] = np.floor(agev[frac])
    changes["Age: fractional years truncated to completed years"] = int(frac.sum())
    db["Age"] = pd.to_numeric(db["Age"], errors="coerce").astype("Int64")
    for c in ("Number", "Gender", "Kuwaiti"):
        db[c] = pd.to_numeric(db[c], errors="coerce").round().astype("Int64")
    mE = db["Region"].isna() & (db["Nationality"] == "Kuwaiti")
    db.loc[mE, "Region"] = "Middle East"
    mK = db["Kuwaiti"].isna() & db["Nationality"].isin(["Kuwaiti", "Non-Kuwaiti"])
    db.loc[mK, "Kuwaiti"] = (db.loc[mK, "Nationality"] == "Kuwaiti").astype(int)

    # Patient_ID completion
    pid = db["Patient_ID"].astype(str)
    nums = pd.to_numeric(pid.str.extract(r"KW_AML_(\d+)$")[0], errors="coerce")
    nxt = int(np.nanmax(nums)) + 1
    for i in db.index[(pid.str.fullmatch(r"KW_AML_?") | db["Patient_ID"].isna())]:
        db.at[i, "Patient_ID"] = f"KW_AML_{nxt}"
        flag(i, "Patient_ID", "missing or incomplete Patient_ID; new ID assigned", f"KW_AML_{nxt}")
        nxt += 1

    # numbers with decimal commas
    for c in ["Tbil", "Hb", "PLT", "WBC", "Urate", "LDH", "Creat", "Albumin", "PB_Blasts", "BM_Blasts", "LVEF"]:
        if c in db:
            raw = db[c]
            v = to_num(raw)
            bad = raw.notna() & v.isna() & ~raw.map(is_na_token)
            for i in db.index[bad]:
                flag(i, c, "non-numeric value", raw[i])
            db[c] = v

    # haemoglobin: g/dL recorded among g/L
    hb = db["Hb"]
    m = hb.notna() & (hb < 25)
    for i in db.index[m]:
        flag(i, "Hb", "value looks like g/dL; multiplied by 10", hb[i])
    db.loc[m, "Hb"] = hb[m] * 10
    changes["Hb converted g/dL -> g/L"] = int(m.sum())
    for c, lo, hi in [("Hb", 30, 220), ("Albumin", 10, 60), ("PLT", 0, 2000), ("WBC", 0, 600),
                      ("BM_Blasts", 0, 100), ("PB_Blasts", 0, 100), ("LVEF", 10, 90)]:
        bad = db[c].notna() & ((db[c] < lo) | (db[c] > hi))
        for i in db.index[bad]:
            flag(i, c, f"implausible value outside {lo}-{hi}; set to missing", db.at[i, c])
        db.loc[bad, c] = np.nan
        changes[f"{c}: implausible values removed"] = int(bad.sum())

    # dates
    date_cols = [c for c in db.columns if re.search(r"(^DO[BD]$|Date|_date|LFUP)", str(c))]
    for c in date_cols:
        db[c] = pd.to_datetime(db[c], errors="coerce")

    # date logic
    dod, dob = db["DOD"], db["DOB"]
    age_dob = (dod - dob).dt.days / 365.25
    age_rec = to_num(db["Age"])
    mm = age_dob.notna() & ((age_dob - age_rec).abs() > 1.5)
    for i in db.index[mm]:
        flag(i, "Age", "recorded age differs from DOB-derived age at diagnosis by >1.5 y",
             f"recorded {age_rec[i]:.0f}, DOB-derived {age_dob[i]:.1f}")
    died = to_num(db["Overall_survival"]) == 1
    for i in db.index[died & db["Date_death"].isna()]:
        flag(i, "Date_death", "Overall_survival = 1 but no death date")
    for i in db.index[(~died) & db["Date_death"].notna()]:
        flag(i, "Overall_survival", "death date present but Overall_survival = 0")
    for i in db.index[db["Date_LFUP"].notna() & dod.notna() & (db["Date_LFUP"] < dod)]:
        flag(i, "Date_LFUP", "last follow-up before diagnosis")
    for i in db.index[to_num(db["Length_stay_months"]) < 0]:
        flag(i, "Length_stay_months", "negative duration", db.at[i, "Length_stay_months"])

    # exclusions signalled in the free-text tracker column
    note = db["File Needed"].astype(str)
    for pat, why in [(r"CMML", "diagnosis later changed to CMML"), (r"Relapsed ALL", "relapsed ALL"),
                     (r"^Exclude$", "marked Exclude")]:
        for i in db.index[note.str.contains(pat, regex=True)]:
            flag(i, "File Needed", f"exclusion signal: {why}", db.at[i, "File Needed"])
    for i in db.index[db["Diagnosis"].astype(str).str.contains("Biphenotypic")]:
        flag(i, "Diagnosis", "biphenotypic acute leukaemia (not AML)")
    return db, pd.DataFrame(flags), changes, age_dob


# --------------------------------------------------------------------------- analysis dataset
def regimen_group(s):
    s = str(s).lower()
    if s in ("nan", "", "not received"):
        return "none" if s == "not received" else np.nan
    if "atra" in s or "ato" in s or "pathema" in s:
        return "ATRA-based (APL)"
    if "venetoclax" in s:
        return "Venetoclax-based"
    if "azacitidine" in s or "decitabine" in s:
        return "HMA"
    if "low dose" in s:
        return "LDAC"
    if "flag" in s or "fla" in s or "fcs" in s or "mitoxantrone" in s:
        return "Other intensive"
    if "da" in s or "3+7" in s:
        return "7+3 / DA"
    return "Other"


def build_analysis_dataset(db: pd.DataFrame, flags: pd.DataFrame, age_dob: pd.Series) -> pd.DataFrame:
    x = pd.DataFrame(index=db.index)
    x["patient_id"] = db["Patient_ID"]
    x["source"] = db.get("Record_source", "original")
    x["dx_year"] = db["DOD"].dt.year
    age_rec = to_num(db["Age"])
    x["age"] = np.where(age_dob.between(0, 105), age_dob.round(1), age_rec)
    x["male"] = to_num(db["Gender"])
    x["kuwaiti"] = to_num(db["Kuwaiti"])
    x["region_middle_east"] = (db["Region"] == "Middle East").astype(float)
    for c, n in [("ECOG", "ecog"), ("CCI", "cci"), ("CIRS", "cirs"), ("Hb", "hb_g_l"), ("PLT", "plt"), ("WBC", "wbc"),
                 ("PB_Blasts", "pb_blasts"), ("BM_Blasts", "bm_blasts"), ("LDH", "ldh"), ("Albumin", "albumin"),
                 ("Creat", "creatinine"), ("Tbil", "bilirubin"), ("Urate", "urate"), ("LVEF", "lvef"),
                 ("Infection", "infection_at_dx"), ("History_Chemo_XRT", "prior_chemo_rt"),
                 ("Family_history", "family_history"), ("PneumoniaAtDx", "pneumonia_at_dx")]:
        x[n] = to_num(db[c])
    st = db["Diagnosis_Sub_Type"].astype(str)
    x["secondary_or_therapy_related"] = (st.str.contains("Therapy|myelodysplasia|secondary", case=False)
                                         | (x["prior_chemo_rt"] == 1)).astype(float)
    sub = db["Diagnosis_Sub_sub_type"].astype(str) + " " + db["Genetic_Type"].astype(str) + " " + db["Abnormal_FISH"].astype(str)
    x["apl"] = (sub.str.contains("PML-RARA|RARA", case=False)
                | db["Induction"].astype(str).str.contains("ATRA|PATHEMA", case=False)).astype(int)
    x["cbf"] = sub.str.contains(r"t\(8;21\)|t\(8:21\)|inv\(16\)|Inv\(16\)|CBFB|RUNX1-RUNX1T1", case=False).astype(int)
    kt = db["Cytogenetics_Type"].astype(str) + " " + db["Genetic_Type"].astype(str)
    x["complex_karyotype"] = kt.str.contains("Complex", case=False).astype(int)
    x["monosomal_5_7_17p"] = db["Genetic_Type"].astype(str).str.contains("−5|-5|−7|-7|17", regex=True).astype(int)
    x["normal_karyotype"] = (db["Cytogenetics_Type"].astype(str) == "Normal").astype(float)
    for c, n in [("ELN2022", "eln2022"), ("ELN2017", "eln2017")]:
        x[n] = db[c].where(db[c].isin(["Favorable", "Intermediate", "Adverse"]))
    # molecular: PCR first, NGS fills gaps
    x["npm1"] = db["NPM1"].map(pos_neg).fillna(db["NPM1_NGS"].map(pos_neg))
    x["flt3"] = db["FLT3"].map(pos_neg).fillna(db["FLT3_NGS"].map(pos_neg))
    ngs_cols = [c for c in GENE_COL.values() if c in db]
    x["ngs_done"] = db[ngs_cols].notna().any(axis=1).astype(int)
    for g, c in GENE_COL.items():
        if c in db and g not in ("NPM1", "FLT3"):
            x[f"mut_{g.lower()}"] = db[c].map(pos_neg)
    mut_cols = [c for c in x.columns if c.startswith("mut_")]
    x["n_mutations_ngs"] = x[mut_cols].sum(axis=1, min_count=1)
    # treatment
    x["intensity"] = db["Intensity"].replace({"Not received": "No treatment", "Intense": "Intensive", "Low intensity": "Low intensity"})
    x["regimen"] = db["Induction"].map(regimen_group)
    x["allo_hsct"] = db["BMT"].isin(["Allogeneic", "Haploidentical", "MUD", "MRD"]).astype(float).where(db["BMT"].notna())
    # outcomes
    oi = db["Outcome_induction"]
    x["cr_induction"] = np.select([oi.eq("Complete remission"), oi.isin(["No response", "Death", "Partial remission"])],
                                  [1.0, 0.0], default=np.nan)
    x["induction_death"] = np.where(oi.isin(["Complete remission", "No response", "Partial remission", "Death"]),
                                    oi.eq("Death").astype(float), np.nan)
    died = to_num(db["Overall_survival"]) == 1
    end = db["Date_death"].where(died & db["Date_death"].notna(), db["Date_LFUP"])
    os_days = (end - db["DOD"]).dt.days
    os_days = os_days.where(os_days.notna(), to_num(db["OS_Time"]))
    x["os_days"] = os_days.where(os_days >= 0)
    x["os_event"] = died.astype(float).where(db["Overall_survival"].notna())
    x["efs_days"] = to_num(db["EFS_Time"]).where(lambda v: v >= 0)
    x["efs_event"] = to_num(db["Event_TreatmentFailureOrDeath"])
    x["death_60d"] = np.where(x["os_days"].notna(),
                              ((x["os_event"] == 1) & (x["os_days"] <= 60)).astype(float), np.nan)
    x.loc[(x["os_event"] == 0) & (x["os_days"] < 60), "death_60d"] = np.nan  # censored before 60 days
    # exclusion flags
    excl = flags[flags["problem"].str.startswith("exclusion") | flags["problem"].str.contains("biphenotypic")]
    x["exclude_reason"] = db["Number"].map(excl.groupby("Number")["problem"].first())
    x["paediatric"] = (x["age"] < 18).astype(int)
    x["record_incomplete"] = db.get("Record_source", pd.Series("original", index=db.index)).ne("original").astype(int)
    return x


DATA_DICTIONARY = [
    ("patient_id", "Pseudonymous study ID (KW_AML_n)"), ("dx_year", "Year of diagnosis"),
    ("age", "Age at diagnosis (from DOB and diagnosis date; recorded age if DOB missing)"),
    ("male", "1 = male, 0 = female"), ("kuwaiti", "1 = Kuwaiti national"),
    ("ecog, cci, cirs", "Performance status and comorbidity indices"),
    ("hb_g_l, plt, wbc", "Haemoglobin (g/L, g/dL values x10), platelets and WBC (x10^9/L) at diagnosis"),
    ("pb_blasts, bm_blasts", "Peripheral blood and bone marrow blast %"),
    ("ldh, albumin, creatinine, bilirubin, urate", "Biochemistry at diagnosis"),
    ("secondary_or_therapy_related", "AML-MRC, therapy-related, secondary transformation or prior chemo/RT"),
    ("apl", "Acute promyelocytic leukaemia (PML-RARA or ATRA/ATO-based induction)"),
    ("cbf", "Core-binding-factor AML: t(8;21) or inv(16)/t(16;16)"),
    ("complex_karyotype, monosomal_5_7_17p, normal_karyotype", "Cytogenetic features"),
    ("eln2022, eln2017", "ELN genetic risk as recorded in the database"),
    ("npm1, flt3", "Mutation status: PCR/fragment analysis, NGS where PCR missing"),
    ("ngs_done, mut_<gene>", "NGS panel performed; per-gene mutation status (1 = positive)"),
    ("n_mutations_ngs", "Number of mutated panel genes (NGS patients only)"),
    ("intensity, regimen", "Induction intensity and regimen group"), ("allo_hsct", "Allogeneic transplant at any time"),
    ("cr_induction", "1 = complete remission after induction; 0 = no response, partial remission or induction death; missing if not treated or not assessed"),
    ("induction_death", "Death during induction among assessed patients"),
    ("os_days, os_event", "Overall survival from diagnosis to death (event = 1) or last follow-up"),
    ("efs_days, efs_event", "Event-free survival (treatment failure, relapse or death)"),
    ("death_60d", "Death within 60 days of diagnosis (missing if censored before day 60)"),
    ("exclude_reason, paediatric, record_incomplete", "Cohort-selection flags"),
]


# --------------------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser(description="Clean and merge the AML clinical database.")
    p.add_argument("--db", required=True)
    p.add_argument("--sheet", default=0, help="database sheet (name or index)")
    p.add_argument("--new-list", default=None, help="Sheet name in --db, or a tab-separated text file")
    p.add_argument("--confirm-new", default="",
                   help="comma-separated file numbers of look-alike patients checked by hand and confirmed as new")
    p.add_argument("--flow-register", default=None,
                   help="flow cytometry register workbook; AML cases not already in the database are added")
    p.add_argument("--match-rule", choices=["file", "file+name"], default="file",
                   help="duplicate rule: file number only (default), or also flag name look-alikes for review")
    p.add_argument("--out", default="clean_out")
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    sheet = int(a.sheet) if str(a.sheet).isdigit() else a.sheet

    raw = pd.read_excel(a.db, sheet_name=sheet)
    xl = pd.ExcelFile(a.db)
    nr = pd.read_excel(a.db, sheet_name="Sheet2") if "Sheet2" in xl.sheet_names else None
    db = raw.copy()
    db["Record_source"] = "original"

    added = pd.DataFrame()
    match = pd.DataFrame()
    if a.new_list:
        L = read_new_list(a.new_list, a.db)
        match = match_new_list(raw, L, use_names=a.match_rule == "file+name")
        confirmed = {float(x) for x in a.confirm_new.split(",") if x.strip()}
        cm = match["status"].eq("review_possible_duplicate") & match["File_Number"].isin(confirmed)
        match.loc[cm, "status"] = "new_confirmed_after_review"
        new = match[match["status"].isin(["new", "new_no_file_number", "new_confirmed_after_review"]) & ~match["duplicate_within_list"]].copy()
        start = int(pd.to_numeric(raw["Number"], errors="coerce").max()) + 1
        rows = []
        for k, (_, r) in enumerate(new.iterrows()):
            age, sex = (str(r.list_age_sex).split("/") + [None])[:2] if pd.notna(r.list_age_sex) else (None, None)
            row = {c: np.nan for c in raw.columns}
            row.update({
                "Number": start + k, "First_Name": r.First_Name, "Last_Name": r.Last_Name,
                "File_Number": r.File_Number, "Patient_ID": None,
                "Age": pd.to_numeric(age, errors="coerce"),
                "Gender": {"M": 1, "F": 0}.get(str(sex).strip().upper()) if sex else np.nan,
                "Diagnosis": "Acute Myeloid Leukemia",
                "Relapse": {"Relapsed": "Relapse", "Refractory": "Refractory",
                            "Relapsed + Refractory": "Refractory"}.get(r.list_status, np.nan),
                "Intensity": "Not received" if str(r.list_bsc).strip().upper() == "BSC" else np.nan,
                "Comments": "; ".join(str(v) for v in [r.list_note, r.list_status] if pd.notna(v)) or np.nan,
                "File Needed": "1 (new patient: full data extraction needed)",
                "Record_source": f"added {date.today():%Y-%m-%d} from worksheet block {r.list_block}",
                "List_date_unverified": r.list_date,
            })
            rows.append(row)
        if rows:
            db = pd.concat([db, pd.DataFrame(rows)], ignore_index=True)
        added = pd.DataFrame(rows)[["Number", "First_Name", "Last_Name", "File_Number", "Age", "Gender",
                                     "List_date_unverified", "Relapse", "Intensity", "Comments", "Record_source"]] \
            if rows else pd.DataFrame()

    flow_match = pd.DataFrame()
    flow_review = pd.DataFrame()
    pre_flags = []
    if a.flow_register:
        reg = read_flow_register(a.flow_register)
        flow_review = reg[reg["Dx"].isna() & reg["Region"].isin(["Myeloid", "Monocytic", "Blast"])
                          & (reg["blast_pct"] >= 20)][["FLC No", "Region", "blast_pct", "Specimen", "sample_date"]]
        regA = reg[reg["Dx"].isin(AML_FLOW_TERMS)].copy()
        flow_match = match_flow_register(db, regA, use_names=a.match_rule == "file+name")
        start = int(pd.to_numeric(db["Number"], errors="coerce").max()) + 1
        rows, k = [], 0
        for _, r in flow_match.iterrows():
            fields = flow_fields(r)
            if r.status == "already_in_database":
                i = db.index[db["Number"] == r.db_number][0]
                skeleton = db.at[i, "Record_source"] != "original"
                for c, v in fields.items():
                    if c == "Comments" or (not isinstance(v, str) and pd.isna(v)):
                        continue
                    # abstracted records keep every analysis variable; only descriptive flow fields are filled
                    if not skeleton and c in ANALYSIS_FIELDS:
                        continue
                    cur = db.at[i, c] if c in db.columns else np.nan
                    if c == "Gender" and pd.notna(cur) and cur != v:
                        pre_flags.append({"Number": db.at[i, "Number"], "field": "Gender",
                                          "problem": "sex differs between worksheet and flow register; register value used",
                                          "value": f"{cur} -> {v}"})
                        db.at[i, c] = v
                    elif pd.isna(cur):
                        db.at[i, c] = v
                # the register's full name replaces a shorter worksheet name; the old one is kept in Comments
                if skeleton and pd.notna(r["reg_first"]):
                    old = f"{db.at[i, 'First_Name']} {db.at[i, 'Last_Name']}".replace(" nan", "").strip()
                    new_full = f"{r['reg_first']} {r['reg_last']}".replace(" nan", "").strip()
                    if len(new_full.split()) > len(old.split()):
                        db.at[i, "First_Name"], db.at[i, "Last_Name"] = r["reg_first"], r["reg_last"]
                        if norm_name(old) and difflib.SequenceMatcher(None, norm_name(old), norm_name(new_full)).ratio() < 0.6:
                            pre_flags.append({"Number": db.at[i, "Number"], "field": "Name",
                                              "problem": "worksheet and register names differ for the same file number; check",
                                              "value": f"{old} -> {new_full}"})
                        fields["Comments"] += f"; worksheet name: {old}"
                prev = db.at[i, "Comments"]
                db.at[i, "Comments"] = fields["Comments"] if pd.isna(prev) else f"{prev}; {fields['Comments']}"
                continue
            row = {c: np.nan for c in db.columns}
            row.update(fields)
            row.update({"Number": start + k, "First_Name": r["reg_first"], "Last_Name": r["reg_last"], "File_Number": r.hn,
                        "File Needed": "1 (new patient from flow register: full data extraction needed)",
                        "Record_source": f"added {date.today():%Y-%m-%d} from flow cytometry register (FLC {r['FLC No']})"})
            rows.append(row)
            k += 1
        if rows:
            db = pd.concat([db, pd.DataFrame(rows)], ignore_index=True)
            add2 = pd.DataFrame(rows).reindex(columns=["Number", "First_Name", "Last_Name", "File_Number", "Age", "Gender",
                                                       "List_date_unverified", "Relapse", "Intensity", "Comments",
                                                       "Record_source"])
            added = pd.concat([added, add2], ignore_index=True)

    clean, flags, changes, age_dob = clean_database(db, nr)
    if pre_flags:
        pf = pd.DataFrame(pre_flags)
        pf["Patient_ID"] = pf["Number"].map(clean.set_index("Number")["Patient_ID"])
        flags = pd.concat([flags, pf], ignore_index=True)
    for _, r in (added.iterrows() if len(added) else []):
        i = clean.index[clean["Number"] == r.Number][0]
        flags = pd.concat([flags, pd.DataFrame([{"Number": r.Number, "Patient_ID": clean.at[i, "Patient_ID"],
                                                 "field": "record", "problem": "new patient: only name, file number and list data available; extract full record"}])])
    rev = match[match["status"] == "review_possible_duplicate"] if len(match) else pd.DataFrame()
    for _, r in rev.iterrows():
        flags = pd.concat([flags, pd.DataFrame([{"Number": r.db_number, "Patient_ID": None, "field": "File_Number",
                                                 "problem": "listed patient with a different file number but similar name; not added, check manually",
                                                 "value": f"{r.First_Name} {r.Last_Name} file {r.File_Number}"}])])
    ana = build_analysis_dataset(clean, flags, age_dob)

    xlsx = os.path.join(a.out, "AML_Database_clean.xlsx")
    with pd.ExcelWriter(xlsx, engine="openpyxl", datetime_format="yyyy-mm-dd") as w:
        clean.to_excel(w, sheet_name="AML_DB_clean", index=False)
        if len(added):
            added.to_excel(w, sheet_name="Added_patients", index=False)
        if len(match):
            match.to_excel(w, sheet_name="Duplicate_check", index=False)
        if len(flow_match):
            flow_match.drop(columns=[c for c in flow_match.columns if c in ("Civil ID",)], errors="ignore") \
                .to_excel(w, sheet_name="Flow_register_check", index=False)
        if len(flow_review):
            flow_review.to_excel(w, sheet_name="Flow_myeloid_no_diagnosis", index=False)
        flags.to_excel(w, sheet_name="QC_flags", index=False)
        pd.DataFrame(DATA_DICTIONARY, columns=["variable", "definition"]).to_excel(w, sheet_name="Data_dictionary", index=False)
        raw.to_excel(w, sheet_name="AML_DB_original", index=False)
        if nr is not None:
            nr.to_excel(w, sheet_name="Normal_ranges", index=False)
    ana.to_csv(os.path.join(a.out, "aml_analysis_dataset.csv"), index=False)

    with open(os.path.join(a.out, "cleaning_report.md"), "w") as fh:
        fh.write(f"# Cleaning report ({date.today():%Y-%m-%d}, clean_aml_database.py {__version__})\n\n")
        fh.write(f"- Original patients: {len(raw)}\n- Patients added: {len(added)}\n- Final patients: {len(clean)}\n")
        if len(match):
            fh.write("\n## New-list matching\n\n" + match["status"].value_counts().to_frame("n").to_markdown() + "\n")
        if len(flow_match):
            fh.write("\n## Flow register matching (AML cases)\n\n"
                     + flow_match["status"].value_counts().to_frame("n").to_markdown() + "\n")
            fh.write(f"\nMyeloid samples without a recorded diagnosis (>=20% blasts, for review): {len(flow_review)}\n")
        fh.write("\n## Value changes\n\n" + pd.Series(changes).to_frame("n").to_markdown() + "\n")
        fh.write("\n## QC flags by problem\n\n" + flags["problem"].value_counts().to_frame("n").to_markdown() + "\n")
    print(f"Wrote {xlsx}, aml_analysis_dataset.csv and cleaning_report.md to {a.out}")
    return clean, ana, flags, match


if __name__ == "__main__":
    main()

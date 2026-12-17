# myeloid-ngs-cohort-pipeline

Reproducible, research-grade analysis of targeted myeloid NGS data (Ion Torrent / Oncomine Myeloid Research panel VCFs, hg19) for a single sample or a whole cohort, with optional clinical integration.

One Python file turns a folder of VCFs into QC'd somatic mutation calls, publication figures, statistics and a draft methods section. Add a clinical spreadsheet later and the same command adds survival analysis and cross-validated machine learning.

> **Research use only.** Driver tiering and ELN 2022 assignment are heuristic approximations from a targeted panel. They are not a validated clinical interpretation.

## What it does

**Stage 1: NGS only (VCFs)**

- Parses Torrent Variant Caller / Ion Reporter VCFs, including multi-allelic records, `FUNC=[{...}]` annotation blocks and flow-corrected VAF (FAO/FDP). snpEff `ANN` and VEP `CSQ` annotations are also read.
- Applies Ion Torrent-aware QC: depth, alternate reads, VAF, strand bias and homopolymer indel filters.
- Performs tumour-only germline triage using ClinVar, dbSNP, population allele frequency, VAF window, cohort recurrence and a curated list of common polymorphisms. Predisposition-gene variants are flagged for review.
- Annotates driver evidence: curated hotspots, Oncomine classes, NPM1 exon 12, FLT3-ITD/TKD, CEBPA bZIP, and truncating variants in tumour suppressors.
- Assigns molecular ELN 2022 genetic risk.
- Draws an oncoplot, lollipop plots, VAF by gene, a triage funnel, mutational burden and coverage QC.
- Tests pairwise co-occurrence and mutual exclusivity (Fisher's exact test with Benjamini–Hochberg FDR).
- Infers clonal order with a Bradley–Terry ranking of within-patient VAF, with bootstrap confidence intervals.
- Finds genomic subgroups by Jaccard hierarchical clustering, with UMAP/HDBSCAN as an exploratory view.
- Exports MAF files (for R maftools) and writes a `clinical_template.csv` pre-filled with the cohort's sample IDs.

**Stage 2: with clinical data**

- Tests gene-to-clinical associations with FDR control.
- Runs Kaplan–Meier analysis and univariable and multivariable Cox models (events-per-variable constrained), with a Schoenfeld proportional-hazards test and C-index.
- Trains elastic-net, random forest and XGBoost models with repeated nested cross-validation. Reports bootstrap AUROC CIs, a label-permutation test, calibration and out-of-fold SHAP values.

Every run writes `REPORT.md` with summary tables, an auto-generated methods paragraph and limitations.

## Clinical database and outcome ML (v1.1.0)

Two further scripts cover the clinical side of a cohort study:

| Script | Purpose |
| --- | --- |
| `clean_aml_database.py` | Cleans a one-row-per-patient AML clinical workbook. It harmonises categories, fixes units (e.g. haemoglobin in g/dL among g/L), removes implausible values and flags date and age inconsistencies. It also merges newly listed patients, using file number plus a name check to avoid duplicates. It writes an identifiable working database, a QC sheet, a data dictionary and a de-identified analysis dataset. |
| `aml_outcome_ml.py` | Develops and internally validates ML models for overall survival (penalised Cox, random survival forest, gradient-boosted survival), complete remission after intensive induction and 60-day mortality (elastic-net, random forest, XGBoost, each also with nested Platt recalibration). Models are benchmarked against ELN 2022 and ELN 2022 + age with repeated nested cross-validation and a temporal split, and reported with calibration, decision curves, SHAP, ML risk groups vs ELN and an NGS-subset analysis. |

```bash
python clean_aml_database.py --db AML_Database.xlsx --new-list Sheet1 \
    --flow-register Acute_Leukemia_register.xlsx --out clean_out   # duplicates checked by file number
python aml_outcome_ml.py --data clean_out/aml_analysis_dataset.csv --out results_ml
python aml_outcome_ml.py --demo --out results_ml_demo     # synthetic data, no patients
```

Duplicates are decided by hospital file number only (`--match-rule file`, the default); `--match-rule file+name` also flags name look-alikes for review. Patients without a file number are added and listed for manual checking. Civil ID numbers in source registers are never written to outputs.

Journal figures are drawn from the saved results without refitting anything:

```bash
python make_figures.py --results results_ml --out figures_journal   # Figure1.tif ... Figure6.tif (+ PNG)
```

The default style follows the Frontiers figure guidelines (85 or 180 mm width, 300 dpi, text at least 8 pt). Width, font size and line widths are constants at the top of the script.

When VCF sample IDs have been linked to patients, pass a gene-level matrix from the NGS pipeline with `--mutation-matrix` (CSV keyed by `patient_id`).

## Install

Python 3.9 or newer.

```bash
pip install -r requirements.txt
```

`lifelines`, `umap-learn`, `hdbscan`, `xgboost` and `shap` are optional. Without them the corresponding steps are skipped with a warning. On Windows, install `hdbscan` from conda-forge.

## Quick start

```bash
# 1. Check the installation on a synthetic cohort (no real data needed)
python myeloid_ngs_cohort_pipeline.py --demo

# 2. Stage 1: NGS only
python myeloid_ngs_cohort_pipeline.py --vcf-dir ./vcf_files --out results_ngs

# 3. Stage 2: fill results_ngs/clinical_template.csv, then
python myeloid_ngs_cohort_pipeline.py --vcf-dir ./vcf_files \
    --clinical results_ngs/clinical_template.csv --out results_full --ml-covariates Age
```

A 100–300 patient cohort runs in a few minutes on a laptop. No GPU is needed.

### Clinical columns

All columns are optional except `Sample_ID`. Each can be renamed with a CLI flag.

| Column | Meaning |
| --- | --- |
| `Sample_ID` | Must match the VCF sample name |
| `Age`, `Sex`, `Blast_pct`, `WBC` | Baseline features |
| `Cytogenetic_risk` | favorable / intermediate / adverse (ELN 2022) |
| `Treatment_Response` | Binary endpoint, e.g. CR / No_CR |
| `OS_months`, `OS_event` | Overall survival time and event (1 = death) |

Run `python myeloid_ngs_cohort_pipeline.py --help` for all thresholds and options.

## Outputs

```
results/
  REPORT.md                      summary, methods draft, limitations
  clinical_template.csv          stage 1 only
  tables/                        variant calls, matrices, statistics, MAF files
  figures/                       PNG figures at 300 dpi
  run_config.json, pipeline_log.txt
```

## Data privacy

This repository contains code only. Do not commit VCFs, clinical files or results: they are pseudonymised patient data, and germline variants in VCFs can identify individuals. The `.gitignore` excludes the common file types.

## Citation

If you use this software, please cite it (see `CITATION.cff`):

> Agrof M. myeloid-ngs-cohort-pipeline: reproducible analysis of targeted myeloid NGS cohorts (version 1.3.0) [software]. GitHub; 2026. https://github.com/mosaabseta/myeloid-ngs-cohort-pipeline

## License

MIT. See `LICENSE`.

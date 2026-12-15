# Changelog

## 1.2.0 (2026-11-27)

- `aml_outcome_ml.py`: every ML classifier is now also reported after recalibration (`--calibrate sigmoid|isotonic|none`, default Platt scaling). The map is fitted on held-out predictions from a 3-fold split inside each outer training fold, so the outer test data are never used. A new figure compares calibration before and after.
- The diagnosis-time 60-day mortality model (no treatment variables) is now part of the standard run (`sensitivity_no_treatment_D60_*` outputs; skip with `--skip D60NOTX`).

## 1.1.1 (2026-11-22)

- Fixed: patients added from the flow register were written with Python method text instead of names.
- Fixed: date of birth from the civil ID was missed when Excel stored the ID as a number with a decimal.
- Identity scan: names tidied (spacing, titles, capitalisation, initials), full names split out of First_Name, abbreviated names flagged; File_Number checked (text, decimals, 4-digit, out of range, missing, duplicate) and stored as integers; fractional ages truncated.
- Extra flow-register fields for added patients: DOB (from civil ID, checked against age; ID never stored), diagnosis date, region, APL/AML-MR/erythroid/monocytic subtypes, positive marker panel, BM/PB blasts by specimen, register details in Comments. Analysis fields of original abstracted rows are never overwritten.

## 1.1.0 (2026-11-22)

- New `clean_aml_database.py`: clinical database cleaning, duplicate-safe merging of new patients, QC flags, data dictionary, de-identified analysis dataset.
- New `aml_outcome_ml.py`: ML outcome prediction (OS, CR, 60-day mortality) benchmarked against ELN 2022 with nested CV, temporal validation, calibration, decision curves, SHAP and risk groups.
- Lollipop plot no longer labels long in-frame insertion names.

## 1.0.0 (2026-11-22)

- First public release: Ion Torrent / Oncomine Myeloid VCF parsing, QC, germline triage, driver annotation, molecular ELN 2022, oncoplot and figures, co-occurrence, Bradley–Terry clonal order, clustering, survival and cross-validated ML.
- Reads rsIDs from Ion Reporter `CLNID` fields and lets ClinVar benign override heuristic-only driver evidence.
- Curated list of common polymorphisms that annotators write as multi-codon changes (e.g. TP53 P72R).
- Stage 1 writes a clinical template pre-filled with the cohort's sample IDs.

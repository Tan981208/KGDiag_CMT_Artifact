# Data License and Redistribution Notes

This artifact contains processed review data used to inspect KGDiag's implementation and experimental workflow. The data files are included for CMT/PVLDB review only.

## SWaT-A12

`data/swat_a12/` contains a processed SWaT-derived CSV, expected event labels, and a KG export. The original SWaT/WADI family of datasets may be subject to access terms from the dataset providers. The bundled processed file is supplied for confidential review of this submission and should not be redistributed outside the review process.

## WADI

`data/wadi/` contains a processed WADI-derived CSV and attack-event labels. No validated WADI KG edges are bundled. In the manuscript, WADI is used mainly as a graph-limited detection robustness dataset rather than as fine-grained relation-diagnosis evidence.

## SMD

`data/smd_machine_1_1/` contains one processed SMD machine file and a correlation-based KG export used for review-scale inspection. SMD variables are anonymous server metrics, so this dataset is used mainly for detection robustness rather than semantic industrial diagnosis.

## OscGrid

`data/oscgrid_review_12000/` contains a 12,000-row review subset and the corresponding KG export. The full local OscGrid processed CSV is about 1.3 GB and is not bundled to keep the CMT upload compact. The review subset is intended for code inspection, format verification, and smoke testing, not for reproducing full OscGrid paper-scale metrics.

## General Use

The bundled data should be used only for evaluating the associated submission. If reviewers or future users need public long-term reproducibility, they should obtain the original public datasets from their official providers when applicable and regenerate the processed CSV/KG files using the scripts in `main_scripts/`.

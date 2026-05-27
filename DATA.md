# Data Included in This Artifact

This artifact contains review-ready data files derived from the local experiment workspace.

- `data/swat_a12/`: SWaT-A12 processed CSV, expected event labels, and KG export.
- `data/wadi/`: WADI A1 processed CSV and attack-event labels. No validated WADI KG edges are bundled; WADI is treated as graph-limited detection robustness data.
- `data/smd_machine_1_1/`: the SMD machine used by the stored KGDiag run, plus a correlation-based KG export.
- `data/oscgrid_review_12000/`: a 12,000-row prefix of the OscGrid processed CSV, split metadata, and the OscGrid KG export. The local full CSV is 1.3 GB, so only a review-size subset is bundled for CMT upload. The source path on the build machine was:
  `F:\pythonProject9\main_scripts\work_dirs\oscgrid\oscgrid_binary_project9.csv`.

The artifact does not claim that the OscGrid subset reproduces full-table results. It is included to let reviewers inspect format, labels, KG construction, and run smoke tests without a multi-GB upload.

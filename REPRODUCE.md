# Reproducing and Inspecting the KGDiag Artifact

This artifact is organized for CMT code review. It supports quick functionality checks directly from the bundled files and documents how the full local experiments were produced. The bundled package intentionally avoids large checkpoints, virtual environments, and multi-GB raw score arrays.

## 1. Five-Minute Structure Check

```powershell
cd F:\pythonProject9\KGDiag_CMT_Artifact
python -B scripts\verify_artifact.py
```

Expected output:

```text
Artifact structure check passed.
```

## 2. CPU Smoke Test

```powershell
cd F:\pythonProject9\KGDiag_CMT_Artifact
.\scripts\run_smoke_kgdiag_swat_cpu.ps1
```

This trains a tiny KGDiag configuration on a short SWaT-A12 slice using CPU. It verifies that:

- the dataset loader works;
- the KG export can be loaded;
- the spatio-temporal model can run forward/backward;
- metrics and output files are produced.

The smoke run is not intended to reproduce paper numbers. It uses a short normal-only validation/test slice so some metrics may be zero or undefined.

## 3. Single-Dataset KGDiag Run

For a more meaningful SWaT-A12 run, use the same entry point with longer row ranges and GPU if available:

```powershell
cd F:\pythonProject9\KGDiag_CMT_Artifact
python -B main_scripts\train_stp_transformer_ad_swat.py `
  --file_path data\swat_a12\swat2026_a12_project9.csv `
  --train_row_start 0 --train_row_end 10800 `
  --test_row_start 10800 --test_row_end 28860 `
  --feature_col_start 1 --feature_col_end 87 `
  --kg_dir data\swat_a12\kg `
  --work_dir runs\swat_a12_kgdiag_review `
  --device cuda `
  --epochs 10 --batch_size 8 --win_size 64 `
  --d_model 64 --n_heads 4 --e_layers 1 --d_ff 128 `
  --skip_plots
```

If CUDA is unavailable, replace `--device cuda` with `--device cpu`. CPU execution is substantially slower.

## 4. Baseline and Full-Matrix Notes

The baseline matrix runner is included in `main_scripts/run_phase1_baseline_matrix.py`. The full matrix used in the local workspace relied on full prepared datasets under `F:\pythonProject9\main_scripts\work_dirs`. To keep this CMT artifact small, the package includes:

- complete processed SWaT-A12, WADI, and SMD machine-1-1 files;
- a 12,000-row OscGrid review subset instead of the 1.3 GB full OscGrid CSV;
- KG exports and real generated result summaries.

Therefore, reviewers should use the bundled artifact for code inspection, smoke execution, and SWaT-A12 review runs. Full four-dataset table regeneration requires restoring the full prepared datasets to the expected workspace paths or editing the runner's `DATASET_SPECS` to point to local full datasets.

## 5. Result Provenance

- `results/raw_phase1_baseline_summary_clean.csv` contains real generated local run summaries after removing non-paper prototype entries.
- `results/diagnosis_tables/` contains generated SWaT-A12 diagnosis tables.
- `paper_snapshot/main.tex` contains the current manuscript snapshot and presentation tables.

The manuscript tables are presentation-level summaries. They should not be confused with the small CPU smoke test or the 12,000-row OscGrid subset.

## 6. Expected Hardware

- Smoke test: CPU, several minutes.
- SWaT-A12 review run: GPU recommended, CPU possible but slower.
- Full four-dataset matrix: GPU recommended; runtime depends on epochs, baselines, and full dataset availability.

## 7. Neo4j KG Inspection

The current SWaT-A12 KG can be loaded into a local Neo4j instance after the `neo4j` Python driver is installed:

```powershell
python -B scripts\load_swat_kg_to_neo4j.py --kg-dir data\swat_a12\kg --emit-cypher swat_kg_import.cypher --load --uri bolt://localhost:7687 --user neo4j --password <password>
```

The graph style and example queries are included as `scripts\swat_kg_neo4j_style.grass` and `scripts\swat_kg_neo4j_queries.cypher`.

To regenerate validated `causal_lag` edges from the bundled normal SWaT-A12 training segment:

```powershell
python -B scripts\add_swat_causal_lag_edges.py --root data\swat_a12 --max-lag 60 --top-k 12 --min-abs-corr 0.72 --min-gain 0.01
```

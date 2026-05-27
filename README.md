# KGDiag CMT Artifact

This folder is a clean code-review artifact for the KGDiag manuscript. It is built from the local `F:\pythonProject9` workspace.

## Contents

- `modules/`: KGDiag model code, temporal/spatial transformer components, dataset utilities, and baseline support modules.
- `main_scripts/`: training, evaluation, KG construction, summarization, and diagnosis scripts relevant to the paper.
- `data/`: review-ready processed datasets and KG exports. See `DATA.md` and `DATA_LICENSE.md`.
- `results/`: real generated summaries from the local workspace, including cleaned baseline summaries and SWaT-A12 diagnosis tables.
- `paper_snapshot/`: current LaTeX snapshot and figure-generation scripts used to connect code outputs with the manuscript.
- `scripts/`: smoke-test and artifact verification helpers.

## Recommended Reading Order

1. `REPRODUCE.md`: how to inspect and run the artifact.
2. `DATA.md`: what data is bundled.
3. `DATA_LICENSE.md`: data redistribution and review-use notes.
4. `environment.yml` or `requirements-lock.txt`: environment setup.
5. `ARTIFACT_MANIFEST.json` and `CHECKSUMS.json`: package provenance and file checksums.

## Quick Check

```powershell
cd F:\pythonProject9\KGDiag_CMT_Artifact
python -B scripts\verify_artifact.py
```

## Smoke Run

```powershell
cd F:\pythonProject9\KGDiag_CMT_Artifact
.\scripts\run_smoke_kgdiag_swat_cpu.ps1
```

The smoke run trains a tiny CPU KGDiag instance on a short SWaT-A12 slice. It is intended for code review, not for reproducing final paper numbers.

## Reproducibility Notes

The current manuscript contains presentation tables and figures. The `results/` folder stores real generated outputs from the local workspace and should be treated as provenance material. Some raw/public datasets are large or may have third-party redistribution constraints; therefore, this artifact includes compact processed review data plus source-path metadata.

## Excluded Items

- Python virtual environments, IDE files, caches, checkpoints, and large score arrays.

## Current KG Notes

The bundled SWaT-A12 KG contains typed expert edges (`physical_flow`, `control_logic`, `feedback_signal`), validated lagged edges (`causal_lag`), and auxiliary data-driven correlation edges (`implicit_learned`). The `implicit_learned` edges are retained as correlation-based structural refinements and are not relabeled as causal relations.

Neo4j import and visualization helpers are provided in `scripts/`:

- `load_swat_kg_to_neo4j.py`
- `add_swat_causal_lag_edges.py`
- `swat_kg_neo4j_queries.cypher`
- `swat_kg_neo4j_style.grass`

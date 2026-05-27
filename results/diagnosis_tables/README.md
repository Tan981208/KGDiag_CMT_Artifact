# VLDB Diagnosis Table Notes

- Table 1 compares local deviation diagnosis with KG-aware diagnosis on the same SWaT-A12 event windows.
- Table 2 keeps all current paper baselines visible, but most runs only exported scalar anomaly scores; those rows are marked `not exported` for diagnosis.
- Table 3 evaluates relation-level diagnosis from KGDiag relation components.
- Table 4 is the available local-vs-KG ablation from graph localization.

For final VLDB baseline diagnosis, rerun baselines with per-feature contribution exports so `diagnosis_signal` can be reconstruction/prediction/node error instead of `not exported`.

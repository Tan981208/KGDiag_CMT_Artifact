from pathlib import Path
import importlib.util

root = Path(__file__).resolve().parents[1]
required = [
    "modules/spatiotemporal_transformer_ad.py",
    "modules/st_constrained_transformer_ad.py",
    "main_scripts/train_stp_transformer_ad_swat.py",
    "data/swat_a12/swat2026_a12_project9.csv",
    "data/swat_a12/kg/edges_all.csv",
    "data/wadi/wadi_a1_classic_project9.csv",
    "data/smd_machine_1_1/machine-1-1_project9.csv",
    "data/oscgrid_review_12000/oscgrid_binary_project9_head12000.csv",
]
missing = [p for p in required if not (root / p).exists()]
if missing:
    raise SystemExit("Missing required artifact files:\n" + "\n".join(missing))

spec = importlib.util.spec_from_file_location(
    "kgdiag_model", root / "modules" / "spatiotemporal_transformer_ad.py"
)
if spec is None:
    raise SystemExit("Cannot load KGDiag module spec")
print("Artifact structure check passed.")
print(f"Root: {root}")

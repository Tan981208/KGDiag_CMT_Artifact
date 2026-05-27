"""Run Phase-1 baseline matrix for KGDiag VLDB experiments.

Phase 1 baselines:
- lstm_vae
- usad
- gdn
- anomaly_transformer
- kgdiag

Use --dry_run first to inspect commands. Use --mode smoke for quick checks and
--mode full for paper runs.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_PYTHON = r"E:\Anaconda\envs\SMDTrans\python.exe"
WORK_ROOT = SCRIPT_DIR / "work_dirs"


DATASET_SPECS = {
    "swat_a12": {
        "meta": WORK_ROOT / "swat2026_a12" / "summary.json",
        "kg_dir": WORK_ROOT / "swat2026_a12" / "kg",
        "paper_train_rows": 10800,
        "paper_test_rows": 18060,
    },
    "wadi": {
        "meta": WORK_ROOT / "wadi_a1_classic" / "summary.json",
        "kg_dir": WORK_ROOT / "wadi_a1_classic" / "wadi_empty_kg",
        "paper_train_rows": 30000,
        "paper_test_rows": 27014,
    },
    "smd": {
        "meta": WORK_ROOT / "smd" / "smd_default_split.json",
        "kg_dir": WORK_ROOT / "smd_kg",
        "paper_train_rows": 28479,
        "paper_test_rows": 28479,
    },
    "oscgrid": {
        "meta": WORK_ROOT / "oscgrid" / "oscgrid_binary_project9_split.json",
        "kg_dir": WORK_ROOT / "oscgrid_kg",
        "paper_train_rows": 200000,
        "paper_test_rows": 200000,
    },
}


PHASE1_BASELINES = [
    "lstm_vae",
    "usad",
    "gdn",
    "anomaly_transformer",
        "kgdiag",
    "tranad",
    "omnianomaly",
    "timesnet",
    "dcdetector",
]


def parse_csv_list(text: str, allowed: list[str]) -> list[str]:
    if str(text).strip().lower() == "all":
        return list(allowed)
    values = [item.strip() for item in str(text).split(",") if item.strip()]
    bad = [item for item in values if item not in allowed]
    if bad:
        raise ValueError(f"Unsupported values {bad}; allowed={allowed}")
    return values


def load_meta(dataset: str) -> dict:
    spec = DATASET_SPECS[dataset]
    path = Path(spec["meta"])
    if not path.exists():
        raise FileNotFoundError(f"Missing prepared dataset metadata: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def dataset_args(dataset: str, meta: dict, mode: str, win_size: int) -> list[str]:
    spec = DATASET_SPECS[dataset]
    train_start = int(meta["train_row_start"])
    train_end = int(meta["train_row_end"])
    test_start = int(meta["test_row_start"])
    test_end = int(meta.get("test_row_end", 0) or 0)
    if mode == "smoke":
        train_end = min(train_end, train_start + max(4 * int(win_size), 800))
        if "test_normal_rows" in meta:
            test_start = test_start + max(0, int(meta["test_normal_rows"]) - max(2 * int(win_size), 200))
        elif "machine" in meta:
            event_path = Path(meta["file_path"]).with_name(f"{meta['machine']}_test_events.csv")
            if event_path.exists():
                events = pd.read_csv(event_path)
                if not events.empty and "global_start" in events.columns:
                    first_event = int(events.iloc[0]["global_start"])
                    test_start = max(int(meta["test_row_start"]), first_event - max(2 * int(win_size), 200))
        if test_end > 0:
            test_end = min(test_end, test_start + max(8 * int(win_size), 1200))
        else:
            test_end = test_start + max(8 * int(win_size), 1200)
    elif mode == "paper":
        train_cap = int(spec.get("paper_train_rows", 0) or 0)
        test_cap = int(spec.get("paper_test_rows", 0) or 0)
        if train_cap > 0:
            train_end = min(train_end, train_start + train_cap)
        if test_cap > 0:
            test_end = min(test_end, test_start + test_cap) if test_end > 0 else test_start + test_cap

    return [
        "--file_path",
        str(meta["file_path"]),
        "--train_row_start",
        str(train_start),
        "--train_row_end",
        str(train_end),
        "--test_row_start",
        str(test_start),
        "--test_row_end",
        str(test_end),
        "--feature_col_start",
        str(meta["feature_col_start"]),
        "--feature_col_end",
        str(meta["feature_col_end"]),
    ]


def baseline_command(
    python_exe: str,
    dataset: str,
    baseline: str,
    meta: dict,
    mode: str,
    out_root: Path,
    device: str,
    epochs: int,
    batch_size: int,
    win_size: int,
) -> list[str]:
    out_dir = out_root / dataset / baseline
    common_data = dataset_args(dataset, meta, mode=mode, win_size=win_size)
    common_train = [
        "--device",
        device,
        "--epochs",
        str(epochs),
        "--batch_size",
        str(batch_size),
        "--win_size",
        str(win_size),
        "--work_dir",
        str(out_dir),
        "--skip_plots",
    ]

    if baseline == "lstm_vae":
        return [
            python_exe,
            "-B",
            str(SCRIPT_DIR / "train_lstm_vae_swat.py"),
            *common_data,
            *common_train,
            "--hidden_dim",
            "128",
            "--latent_dim",
            "32",
            "--lr",
            "0.001",
        ]
    if baseline == "usad":
        return [
            python_exe,
            "-B",
            str(SCRIPT_DIR / "train_usad_swat.py"),
            *common_data,
            *common_train,
            "--hidden_dim",
            "128",
            "--latent_dim",
            "32",
            "--lr",
            "0.001",
        ]
    if baseline == "gdn":
        return [
            python_exe,
            "-B",
            str(SCRIPT_DIR / "train_gdn_swat.py"),
            *common_data,
            *common_train,
            "--hidden_dim",
            "64",
            "--embed_dim",
            "16",
            "--topk",
            "10",
            "--lr",
            "0.001",
        ]
    if baseline == "anomaly_transformer":
        return [
            python_exe,
            "-B",
            str(SCRIPT_DIR / "train_anomaly_transformer_swat.py"),
            *common_data,
            *common_train,
            "--d_model",
            "128",
            "--n_heads",
            "4",
            "--e_layers",
            "2",
            "--d_ff",
            "256",
        ]
    if baseline in {"tranad", "omnianomaly", "timesnet", "dcdetector"}:
        script_name = {
            "tranad": "train_tranad_swat.py",
            "omnianomaly": "train_omnianomaly_swat.py",
            "timesnet": "train_timesnet_swat.py",
            "dcdetector": "train_dcdetector_swat.py",
        }[baseline]
        phase2_batch = min(int(batch_size), 32) if baseline in {"tranad", "dcdetector", "timesnet"} else min(int(batch_size), 64)
        phase2_dim = "64" if baseline in {"tranad", "dcdetector", "timesnet"} else "96"
        return [
            python_exe,
            "-B",
            str(SCRIPT_DIR / script_name),
            *common_data,
            "--device",
            device,
            "--epochs",
            str(epochs),
            "--batch_size",
            str(phase2_batch),
            "--win_size",
            str(win_size),
            "--work_dir",
            str(out_dir),
            "--skip_plots",
            "--d_model",
            phase2_dim,
            "--n_heads",
            "4",
            "--num_layers",
            "2",
            "--d_ff",
            "128",
            "--latent_dim",
            "32",
            "--lr",
            "0.0001",
        ]
    if baseline == "kgdiag":
        kgdiag_batch = min(int(batch_size), 8)
        return [
            python_exe,
            "-B",
            str(SCRIPT_DIR / "train_stp_transformer_ad_swat.py"),
            *common_data,
            "--device",
            device,
            "--epochs",
            str(epochs),
            "--batch_size",
            str(kgdiag_batch),
            "--win_size",
            str(win_size),
            "--work_dir",
            str(out_dir),
            "--skip_plots",
            "--d_model",
            "64",
            "--n_heads",
            "4",
            "--e_layers",
            "1",
            "--d_ff",
            "128",
            "--kg_dir",
            str(DATASET_SPECS[dataset]["kg_dir"]),
            "--skip_attribution",
        ]
    raise ValueError(f"Unsupported baseline={baseline!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default="swat_a12,wadi,smd,oscgrid")
    parser.add_argument("--baselines", default="lstm_vae,usad,gdn,anomaly_transformer,kgdiag")
    parser.add_argument("--mode", choices=["smoke", "paper", "full"], default="smoke")
    parser.add_argument("--python", default=DEFAULT_PYTHON)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cuda")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--win_size", type=int, default=64)
    parser.add_argument("--out_root", default=str(WORK_ROOT / "phase1_baselines"))
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--skip_existing", action="store_true", help="Skip runs whose metrics.json already exists.")
    parser.add_argument("--continue_on_error", action="store_true", help="Continue the matrix if one command fails.")
    args = parser.parse_args()

    datasets = parse_csv_list(args.datasets, list(DATASET_SPECS))
    baselines = parse_csv_list(args.baselines, PHASE1_BASELINES)
    out_root = Path(args.out_root) / args.mode
    out_root.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[str, str, Path, list[str]]] = []
    for dataset in datasets:
        meta = load_meta(dataset)
        for baseline in baselines:
            out_dir = out_root / dataset / baseline
            jobs.append(
                (
                    dataset,
                    baseline,
                    out_dir,
                baseline_command(
                    python_exe=args.python,
                    dataset=dataset,
                    baseline=baseline,
                    meta=meta,
                    mode=args.mode,
                    out_root=out_root,
                    device=args.device,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    win_size=args.win_size,
                ),
                )
            )

    failures: list[tuple[str, str, int]] = []
    for idx, (dataset, baseline, out_dir, cmd) in enumerate(jobs, start=1):
        metrics_path = out_dir / "metrics.json"
        if args.skip_existing and metrics_path.exists():
            print(f"\n[{idx}/{len(jobs)}] SKIP existing {dataset}/{baseline}: {metrics_path}")
            continue
        print(f"\n[{idx}/{len(jobs)}] {' '.join(str(item) for item in cmd)}")
        if not args.dry_run:
            result = subprocess.run(cmd, check=False)
            if result.returncode != 0:
                failures.append((dataset, baseline, int(result.returncode)))
                print(f"[Failed] {dataset}/{baseline} returncode={result.returncode}")
                if not args.continue_on_error:
                    raise subprocess.CalledProcessError(result.returncode, cmd)

    print(f"\n[Done] result root: {out_root}")
    if failures:
        print("[Failures]")
        for dataset, baseline, code in failures:
            print(f"  - {dataset}/{baseline}: returncode={code}")
    print("Summarize with:")
    print(
        f"  {args.python} -B {SCRIPT_DIR / 'summarize_phase1_baselines.py'} "
        f"--result_root {out_root}"
    )


if __name__ == "__main__":
    main()

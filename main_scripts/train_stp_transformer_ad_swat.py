"""Train and evaluate a spatio-temporal parallel Transformer on SWaT."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.dataset import (
    get_window_dataloader,
    load_point_labels,
    make_window_labels,
    merge_window_point_scores,
    prepare_data,
)
from modules.anomaly_transformer import AnomalyAttention, AnomalyTransformerConfig
from modules.spatiotemporal_transformer_ad import (
    SpatioTemporalTransformerAD,
    SpatioTemporalTransformerADConfig,
    load_spatial_prior_from_kg,
)
from modules.swat_kg import load_swat_feature_catalog
from modules.swat_kg import infer_node_type, infer_signal_family, infer_stage_id
from modules.utils import (
    apply_min_consecutive_rule,
    evaluate_binary_predictions,
    evaluate_scores,
    save_json,
    select_threshold,
)

RELATION_GROUPS = ("physical_flow", "control_logic", "feedback_signal", "causal_lag")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def adjust_learning_rate(
    optimizer,
    epoch: int,
    lr_: float,
    decay_every: int,
    decay_gamma: float,
    min_lr: float,
) -> None:
    if decay_every <= 0 or epoch <= 0 or (epoch % decay_every) != 0:
        return
    decay_steps = epoch // decay_every
    lr = max(float(min_lr), float(lr_) * (float(decay_gamma) ** decay_steps))
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    print(f"Updating learning rate to {lr}")


class EarlyStopping:
    def __init__(self, patience: int = 10, verbose: bool = False, delta: float = 0.0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.val_loss2_min = np.inf
        self.delta = delta

    def __call__(self, val_loss: float, val_loss2: float, model: nn.Module, path: Path):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, val_loss2, model, path)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, val_loss2, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss: float, val_loss2: float, model: nn.Module, path: Path):
        if self.verbose:
            print(
                f"Validation primary loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}); "
                f"aux={val_loss2:.6f}. Saving model ..."
            )
        torch.save(model.state_dict(), path)
        self.val_loss_min = val_loss
        self.val_loss2_min = val_loss2


def parse_args():
    parser = argparse.ArgumentParser(description="Spatio-Temporal Parallel Transformer AD on SWaT")

    parser.add_argument(
        "--file_path",
        type=str,
        default=r"F:\SWaT Dataset\SWaT.A4 & A5_Jul 2019\SWaT_dataset_Jul 19 v2_label.xlsx",
    )
    parser.add_argument("--train_row_start", type=int, default=4)
    parser.add_argument("--train_row_end", type=int, default=8000)
    parser.add_argument("--test_row_start", type=int, default=8000)
    parser.add_argument("--test_row_end", type=int, default=0)
    parser.add_argument("--feature_col_start", type=int, default=1)
    parser.add_argument("--feature_col_end", type=int, default=77)
    parser.add_argument("--feature_catalog_mode", choices=["swat", "generic"], default="swat")
    parser.add_argument("--remove_zero_var", action="store_true", default=True)
    parser.add_argument(
        "--keep_zero_var",
        dest="remove_zero_var",
        action="store_false",
        help="Keep train-constant actuator/status channels; useful when attacks change normally constant devices.",
    )
    parser.add_argument("--sr_clean", action="store_true")
    parser.add_argument("--sr_window", type=int, default=3)
    parser.add_argument("--sr_quantile", type=float, default=0.995)
    parser.add_argument("--sr_replace_window", type=int, default=5)
    parser.add_argument("--scaler_fit", choices=["train", "joint"], default="train")

    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--min_delta", type=float, default=0.0)
    parser.add_argument("--lr_decay_every", type=int, default=5)
    parser.add_argument("--lr_decay_gamma", type=float, default=0.5)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--k", type=float, default=3.0)
    parser.add_argument("--win_size", type=int, default=100)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--e_layers", type=int, default=3)
    parser.add_argument("--d_ff", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--pin_memory", action="store_true")
    parser.add_argument("--temperature", type=float, default=10.0)
    parser.add_argument("--point_merge", choices=["mean", "max"], default="mean")
    parser.add_argument("--window_score_agg", choices=["mean", "max"], default="max")

    parser.add_argument(
        "--kg_dir",
        type=str,
        default=r"F:\pythonProject9\main_scripts\work_dirs\swat_kg",
    )
    parser.add_argument("--graph_edge_classes", type=str, default="explicit,causal")
    parser.add_argument("--graph_weight_mode", choices=["binary", "confidence", "weight"], default="confidence")
    parser.add_argument("--graph_directed", action="store_true")
    parser.add_argument("--semantic_stage_bonus", type=float, default=0.15)
    parser.add_argument("--semantic_family_bonus", type=float, default=0.05)
    parser.add_argument("--spatial_heads", type=int, default=4)
    parser.add_argument("--spatial_layers", type=int, default=2)
    parser.add_argument("--spatial_ff", type=int, default=512)
    parser.add_argument("--spatial_dropout", type=float, default=0.0)
    parser.add_argument("--interaction_mode", choices=["none", "cross_attn"], default="cross_attn")
    parser.add_argument("--interaction_heads", type=int, default=0)
    parser.add_argument("--interaction_dropout", type=float, default=0.0)
    parser.add_argument("--branch_fusion_mode", choices=["gate", "temporal_only", "spatial_only"], default="gate")
    parser.add_argument("--dynamic_prior_mix", type=float, default=0.0)
    parser.add_argument("--dynamic_gate_init", type=float, default=-2.0)
    parser.add_argument("--dynamic_loss_weight", type=float, default=0.0)
    parser.add_argument("--temporal_loss_weight", type=float, default=1.0)
    parser.add_argument("--spatial_loss_weight", type=float, default=1.0)
    parser.add_argument("--rel_weight_physical", type=float, default=1.0)
    parser.add_argument("--rel_weight_control", type=float, default=1.0)
    parser.add_argument("--rel_weight_feedback", type=float, default=1.0)
    parser.add_argument("--rel_weight_causal", type=float, default=1.0)
    parser.add_argument("--rec_score_weight", type=float, default=1.0)
    parser.add_argument("--temporal_score_weight", type=float, default=1.0)
    parser.add_argument("--spatial_score_weight", type=float, default=1.0)
    parser.add_argument("--dynamic_score_weight", type=float, default=0.0)
    parser.add_argument("--score_norm", choices=["none", "zscore"], default="zscore")
    parser.add_argument("--score_norm_eps", type=float, default=1e-6)
    parser.add_argument("--score_calibration", choices=["none", "normal_tail", "relation_prior_tail"], default="none")
    parser.add_argument("--calibration_tail_quantile", type=float, default=0.995)
    parser.add_argument("--calibration_weight_floor", type=float, default=0.25)
    parser.add_argument("--calibration_weight_cap", type=float, default=2.0)
    parser.add_argument("--calibration_prior_rec", type=float, default=0.5)
    parser.add_argument("--calibration_prior_temporal", type=float, default=0.5)
    parser.add_argument("--calibration_prior_physical", type=float, default=1.0)
    parser.add_argument("--calibration_prior_control", type=float, default=1.6)
    parser.add_argument("--calibration_prior_feedback", type=float, default=1.6)
    parser.add_argument("--calibration_prior_causal", type=float, default=0.0)
    parser.add_argument("--skip_attribution", action="store_true")
    parser.add_argument("--use_periodic_prior", action="store_true")
    parser.add_argument("--periodic_mix", type=float, default=0.3)
    parser.add_argument("--periodic_period", type=int, default=288)
    parser.add_argument("--periodic_lengthscale", type=float, default=1.0)

    parser.add_argument("--threshold_method", choices=["kde", "percentile", "iqr", "mad", "pot"], default="pot")
    parser.add_argument("--anomaly_ratio", type=float, default=0.5)
    parser.add_argument("--threshold_scale", type=float, default=1.0)
    parser.add_argument("--kde_alpha", type=float, default=0.04)
    parser.add_argument("--iqr_multiplier", type=float, default=1.5)
    parser.add_argument("--mad_multiplier", type=float, default=3.5)
    parser.add_argument("--pot_quantile", type=float, default=0.98)
    parser.add_argument("--pot_min_exceedances", type=int, default=30)
    parser.add_argument("--min_consecutive_points", type=int, default=3)
    parser.add_argument("--max_gap_points", type=int, default=0)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--val_min_len", type=int, default=512)
    parser.add_argument("--val_tune_metric", choices=["event_f1", "point_f1"], default="event_f1")
    parser.add_argument("--val_tune_threshold_steps", type=int, default=80)
    parser.add_argument("--val_tune_q_low", type=float, default=0.90)
    parser.add_argument("--val_tune_q_high", type=float, default=0.999)
    parser.add_argument("--val_tune_min_consecutive_candidates", type=str, default="1,2,3,4,5,6")
    parser.add_argument("--val_tune_max_gap_candidates", type=str, default="0,1,2")
    parser.add_argument("--disable_val_tuning", action="store_true")
    parser.add_argument("--use_phase_threshold", action="store_true")
    parser.add_argument("--phase_period", type=int, default=288)
    parser.add_argument("--phase_offset", type=int, default=0)
    parser.add_argument("--phase_threshold_min_count", type=int, default=16)
    parser.add_argument("--phase_threshold_method", choices=["percentile", "kde", "iqr", "mad", "pot"], default="pot")
    parser.add_argument("--phase_threshold_scale", type=float, default=1.0)
    parser.add_argument("--anomaly_label_boost_enable", action="store_true")
    parser.add_argument("--anomaly_label_boost_value", type=float, default=0.1)
    parser.add_argument("--anomaly_label_boost_scope", choices=["train", "test", "both"], default="test")
    parser.add_argument("--eval_adjust", action="store_true", default=True)
    parser.add_argument("--eval_causal_temporal_attention", "--eval_causal", action="store_true")
    parser.add_argument("--eval_only", action="store_true", help="Skip training and evaluate from the existing checkpoint.")
    parser.add_argument("--skip_plots", action="store_true")

    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--work_dir",
        type=str,
        default=r"F:\pythonProject9\main_scripts\work_dirs\stp_transformer_ad",
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default="",
        help="Optional checkpoint to load, useful for --eval_only score recalibration into a new work_dir.",
    )
    return parser.parse_args()


def maybe_generate_plots(work_dir: Path, skip_plots: bool) -> None:
    if skip_plots:
        print("[Plot] Skipped (--skip_plots).")
        return
    plot_script = Path(__file__).with_name("plot_acvae_scores.py")
    try:
        subprocess.run([sys.executable, "-B", str(plot_script), "--result_dir", str(work_dir)], check=True)
        print(f"[Plot] Generated figures in {work_dir}")
    except Exception as exc:
        print(f"[Plot] Failed to generate figures: {exc}")


def my_kl_loss(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    res = p * (torch.log(p + 1e-4) - torch.log(q + 1e-4))
    return torch.mean(torch.sum(res, dim=-1), dim=1)


def normalize_prior(prior: torch.Tensor) -> torch.Tensor:
    denom = torch.sum(prior, dim=-1, keepdim=True).clamp_min(1e-12)
    return prior / denom


def compute_temporal_association_losses(series_list, prior_list, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if not series_list or not prior_list:
        zero = torch.tensor(0.0, device=device)
        return zero, zero

    series_loss = torch.tensor(0.0, device=device)
    prior_loss = torch.tensor(0.0, device=device)
    for series, prior in zip(series_list, prior_list):
        norm_prior = normalize_prior(prior)
        series_loss = series_loss + (
            torch.mean(my_kl_loss(series, norm_prior.detach()))
            + torch.mean(my_kl_loss(norm_prior.detach(), series))
        )
        prior_loss = prior_loss + (
            torch.mean(my_kl_loss(norm_prior, series.detach()))
            + torch.mean(my_kl_loss(series.detach(), norm_prior))
        )
    series_loss = series_loss / max(len(prior_list), 1)
    prior_loss = prior_loss / max(len(prior_list), 1)
    return series_loss, prior_loss


def build_relation_group_ids(relation_vocab: dict[str, int]) -> dict[str, int]:
    group_ids: dict[str, int] = {}
    if "physical_flow" in relation_vocab:
        group_ids["physical_flow"] = int(relation_vocab["physical_flow"])
    if "control_logic" in relation_vocab:
        group_ids["control_logic"] = int(relation_vocab["control_logic"])
    if "feedback_signal" in relation_vocab:
        group_ids["feedback_signal"] = int(relation_vocab["feedback_signal"])
    if "causal_lag" in relation_vocab:
        group_ids["causal_lag"] = int(relation_vocab["causal_lag"])
    elif "causal" in relation_vocab:
        group_ids["causal_lag"] = int(relation_vocab["causal"])
    return group_ids


def get_relation_weights(args) -> dict[str, float]:
    return {
        "physical_flow": float(args.rel_weight_physical),
        "control_logic": float(args.rel_weight_control),
        "feedback_signal": float(args.rel_weight_feedback),
        "causal_lag": float(args.rel_weight_causal),
    }


def compute_spatial_association_losses(
    series_maps,
    prior_maps,
    relation_series_maps,
    relation_prior_maps,
    relation_weights: dict[str, float],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    if not series_maps or not prior_maps:
        zero = torch.tensor(0.0, device=device)
        zero_dict = {name: zero for name in RELATION_GROUPS}
        return zero, zero, zero_dict, zero_dict

    base_series_loss = torch.stack([item.mean() for item in series_maps]).mean()
    base_prior_loss = torch.stack([item.mean() for item in prior_maps]).mean()
    relation_series_loss: dict[str, torch.Tensor] = {}
    relation_prior_loss: dict[str, torch.Tensor] = {}
    zero = torch.tensor(0.0, device=device)
    for name in RELATION_GROUPS:
        if relation_series_maps and name in relation_series_maps[0]:
            sample = relation_series_maps[0][name]
            if sample.ndim == 0:
                relation_series_loss[name] = torch.stack([layer[name] for layer in relation_series_maps]).mean()
                relation_prior_loss[name] = torch.stack([layer[name] for layer in relation_prior_maps]).mean()
            else:
                relation_series_loss[name] = torch.stack([layer[name].mean() for layer in relation_series_maps]).mean()
                relation_prior_loss[name] = torch.stack([layer[name].mean() for layer in relation_prior_maps]).mean()
        else:
            relation_series_loss[name] = zero
            relation_prior_loss[name] = zero
    weighted_series = torch.tensor(0.0, device=device)
    weighted_prior = torch.tensor(0.0, device=device)
    for name, weight in relation_weights.items():
        weighted_series = weighted_series + float(weight) * relation_series_loss[name]
        weighted_prior = weighted_prior + float(weight) * relation_prior_loss[name]
    if any(name in relation_series_maps[0] for name in RELATION_GROUPS):
        return weighted_series, weighted_prior, relation_series_loss, relation_prior_loss
    return base_series_loss, base_prior_loss, relation_series_loss, relation_prior_loss


def compute_dynamic_deviation_loss(dynamic_dev_maps, device: torch.device) -> torch.Tensor:
    if not dynamic_dev_maps:
        return torch.tensor(0.0, device=device)
    return torch.stack([item.mean() for item in dynamic_dev_maps]).mean()


def collect_temporal_association_maps(series_list, prior_list, temperature: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if not series_list or not prior_list:
        zero = torch.zeros((0, 0), dtype=torch.float32, device=device)
        return zero, zero

    series_loss = None
    prior_loss = None
    for layer_series, layer_prior in zip(series_list, prior_list):
        norm_prior = normalize_prior(layer_prior)
        layer_series_loss = my_kl_loss(layer_series, norm_prior.detach()) * float(temperature)
        layer_prior_loss = my_kl_loss(norm_prior, layer_series.detach()) * float(temperature)
        series_loss = layer_series_loss if series_loss is None else series_loss + layer_series_loss
        prior_loss = layer_prior_loss if prior_loss is None else prior_loss + layer_prior_loss
    return series_loss, prior_loss


def collect_spatial_association_maps(
    series_maps,
    prior_maps,
    relation_series_maps,
    relation_prior_maps,
    temperature: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    if not series_maps or not prior_maps:
        zero = torch.zeros((0, 0), dtype=torch.float32, device=device)
        zero_dict = {name: zero for name in RELATION_GROUPS}
        return zero, zero, zero_dict, zero_dict

    series = torch.stack(series_maps, dim=0).sum(dim=0) * float(temperature)
    prior = torch.stack(prior_maps, dim=0).sum(dim=0) * float(temperature)
    relation_series: dict[str, torch.Tensor] = {}
    relation_prior: dict[str, torch.Tensor] = {}
    for name in RELATION_GROUPS:
        if relation_series_maps and name in relation_series_maps[0]:
            relation_series[name] = torch.stack([layer[name] for layer in relation_series_maps], dim=0).sum(dim=0) * float(temperature)
            relation_prior[name] = torch.stack([layer[name] for layer in relation_prior_maps], dim=0).sum(dim=0) * float(temperature)
        else:
            relation_series[name] = torch.zeros_like(series)
            relation_prior[name] = torch.zeros_like(series)
    return series, prior, relation_series, relation_prior


@torch.no_grad()
def validate(
    model: nn.Module,
    loader,
    device: torch.device,
    k: float,
    temporal_loss_weight: float,
    spatial_loss_weight: float,
    dynamic_loss_weight: float,
    relation_weights: dict[str, float],
) -> tuple[float, float]:
    criterion = nn.MSELoss()
    model.eval()
    loss_1 = []
    loss_2 = []

    for x in loader:
        x = x.float().to(device, non_blocking=(device.type == "cuda"))
        x = x.transpose(1, 2).contiguous()
        output, temporal_series, temporal_prior, spatial_series, spatial_prior, dynamic_dev_maps, relation_series_maps, relation_prior_maps = model(
            x,
            return_relation_maps=False,
        )
        t_series_loss, t_prior_loss = compute_temporal_association_losses(temporal_series, temporal_prior, device)
        s_series_loss, s_prior_loss, _, _ = compute_spatial_association_losses(
            spatial_series,
            spatial_prior,
            relation_series_maps,
            relation_prior_maps,
            relation_weights,
            device,
        )
        dynamic_loss = compute_dynamic_deviation_loss(dynamic_dev_maps, device)
        series_loss = float(temporal_loss_weight) * t_series_loss + float(spatial_loss_weight) * s_series_loss
        prior_loss = float(temporal_loss_weight) * t_prior_loss + float(spatial_loss_weight) * s_prior_loss
        rec_loss = criterion(output, x)
        loss_1.append((rec_loss - k * series_loss + float(dynamic_loss_weight) * dynamic_loss).item())
        loss_2.append((rec_loss + k * prior_loss + float(dynamic_loss_weight) * dynamic_loss).item())

    return float(np.average(loss_1)), float(np.average(loss_2))


@torch.no_grad()
def collect_window_point_components(
    model: nn.Module,
    loader,
    device: torch.device,
    temperature: float,
    relation_weights: dict[str, float],
):
    model.eval()
    criterion = nn.MSELoss(reduction="none")
    rec_parts = []
    temporal_parts = []
    spatial_parts = []
    dynamic_parts = []
    relation_parts = {name: [] for name in RELATION_GROUPS}

    for x in loader:
        x = x.float().to(device, non_blocking=(device.type == "cuda"))
        x = x.transpose(1, 2).contiguous()
        output, temporal_series, temporal_prior, spatial_series, spatial_prior, dynamic_dev_maps, relation_series_maps, relation_prior_maps = model(x)

        rec_loss = torch.mean(criterion(x, output), dim=-1)
        temporal_series_map, temporal_prior_map = collect_temporal_association_maps(
            temporal_series,
            temporal_prior,
            temperature=temperature,
            device=device,
        )
        spatial_series_map, spatial_prior_map, relation_series_map, relation_prior_map = collect_spatial_association_maps(
            spatial_series,
            spatial_prior,
            relation_series_maps,
            relation_prior_maps,
            temperature=temperature,
            device=device,
        )

        temporal_discrepancy = temporal_series_map + temporal_prior_map
        spatial_discrepancy = torch.zeros_like(temporal_discrepancy)
        if spatial_series_map.numel() > 0:
            spatial_discrepancy = spatial_series_map + spatial_prior_map
        relation_discrepancies: dict[str, torch.Tensor] = {}
        for name in RELATION_GROUPS:
            relation_discrepancies[name] = relation_series_map[name] + relation_prior_map[name]
        dynamic_discrepancy = torch.zeros_like(temporal_discrepancy)
        if dynamic_dev_maps:
            dynamic_discrepancy = torch.stack(dynamic_dev_maps, dim=0).sum(dim=0)

        rec_parts.append(rec_loss.detach().cpu().numpy().astype(np.float32))
        temporal_parts.append(temporal_discrepancy.detach().cpu().numpy().astype(np.float32))
        spatial_parts.append(spatial_discrepancy.detach().cpu().numpy().astype(np.float32))
        dynamic_parts.append(dynamic_discrepancy.detach().cpu().numpy().astype(np.float32))
        for name in RELATION_GROUPS:
            relation_parts[name].append(relation_discrepancies[name].detach().cpu().numpy().astype(np.float32))

    if not rec_parts:
        empty = np.zeros((0, 0), dtype=np.float32)
        result = {"rec": empty, "temporal": empty, "spatial": empty, "dynamic": empty}
        for name in RELATION_GROUPS:
            result[f"spatial_{name}"] = empty
        return result
    result = {
        "rec": np.concatenate(rec_parts, axis=0),
        "temporal": np.concatenate(temporal_parts, axis=0),
        "spatial": np.concatenate(spatial_parts, axis=0),
        "dynamic": np.concatenate(dynamic_parts, axis=0),
    }
    for name in RELATION_GROUPS:
        result[f"spatial_{name}"] = np.concatenate(relation_parts[name], axis=0) if relation_parts[name] else np.zeros_like(result["rec"])
    result["spatial_rel"] = sum(float(relation_weights[name]) * result[f"spatial_{name}"] for name in RELATION_GROUPS).astype(np.float32)
    return result


def fit_component_stats(
    window_point_components: dict[str, np.ndarray],
    eps: float,
) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}
    for name, values in window_point_components.items():
        arr = np.asarray(values, dtype=np.float32).reshape(-1)
        mean = float(arr.mean()) if arr.size else 0.0
        std = float(arr.std()) if arr.size else 0.0
        stats[name] = {
            "mean": mean,
            "std": max(std, float(eps)),
        }
    return stats


def normalize_components(
    window_point_components: dict[str, np.ndarray],
    stats: dict[str, dict[str, float]],
    mode: str,
) -> dict[str, np.ndarray]:
    normalized: dict[str, np.ndarray] = {}
    for name, values in window_point_components.items():
        arr = np.asarray(values, dtype=np.float32)
        if mode == "none":
            normalized[name] = arr.astype(np.float32, copy=False)
            continue
        if mode != "zscore":
            raise ValueError(f"Unsupported score_norm={mode!r}.")
        mean = float(stats[name]["mean"])
        std = float(stats[name]["std"])
        out = np.empty(arr.shape, dtype=np.float32)
        np.subtract(arr, mean, out=out, casting="unsafe")
        np.divide(out, std, out=out, casting="unsafe")
        normalized[name] = out
    return normalized


def add_weighted_component_inplace(
    out: np.ndarray,
    component: np.ndarray,
    weight: float,
    chunk_rows: int = 8192,
) -> None:
    weight = float(weight)
    if weight == 0.0:
        return
    arr = np.asarray(component, dtype=np.float32)
    if arr.shape != out.shape:
        raise ValueError(f"Component shape {arr.shape} does not match output shape {out.shape}.")
    rows = arr.shape[0]
    for start in range(0, rows, int(chunk_rows)):
        end = min(start + int(chunk_rows), rows)
        if weight == 1.0:
            np.add(out[start:end], arr[start:end], out=out[start:end])
        else:
            out[start:end] += arr[start:end] * np.float32(weight)


def combine_score_components(
    window_point_components: dict[str, np.ndarray],
    rec_score_weight: float,
    temporal_score_weight: float,
    spatial_score_weight: float,
    dynamic_score_weight: float,
) -> np.ndarray:
    rec = np.asarray(window_point_components["rec"], dtype=np.float32)
    temporal = np.asarray(window_point_components["temporal"], dtype=np.float32)
    spatial = np.asarray(window_point_components.get("spatial_rel", window_point_components["spatial"]), dtype=np.float32)
    dynamic = np.asarray(window_point_components["dynamic"], dtype=np.float32)
    out = np.zeros(rec.shape, dtype=np.float32)
    add_weighted_component_inplace(out, rec, rec_score_weight)
    add_weighted_component_inplace(out, temporal, temporal_score_weight)
    add_weighted_component_inplace(out, spatial, spatial_score_weight)
    add_weighted_component_inplace(out, dynamic, dynamic_score_weight)
    return out


def base_calibration_weights(args, relation_weights: dict[str, float]) -> dict[str, float]:
    weights = {
        "rec": float(args.rec_score_weight),
        "temporal": float(args.temporal_score_weight),
        "dynamic": float(args.dynamic_score_weight),
    }
    for name in RELATION_GROUPS:
        weights[f"spatial_{name}"] = float(args.spatial_score_weight) * float(relation_weights.get(name, 0.0))
    return weights


def fit_normal_tail_calibration(
    window_point_components: dict[str, np.ndarray],
    base_weights: dict[str, float],
    tail_quantile: float,
    weight_floor: float,
    weight_cap: float,
    prior_weights: dict[str, float] | None = None,
    mode_name: str = "normal_tail",
) -> dict[str, object]:
    q = float(np.clip(tail_quantile, 0.5, 0.9999))
    floor = max(float(weight_floor), 0.0)
    cap = max(float(weight_cap), floor if floor > 0 else 1.0)
    component_stats: dict[str, dict[str, float]] = {}
    active: dict[str, float] = {}

    for name, base_weight in base_weights.items():
        base = float(base_weight)
        prior_weight = float((prior_weights or {}).get(name, 1.0))
        values = window_point_components.get(name)
        if values is None or base <= 0.0 or prior_weight <= 0.0:
            component_stats[name] = {
                "base_weight": base,
                "prior_weight": prior_weight,
                "weight": 0.0,
                "reason": "inactive",
            }
            continue
        arr = np.asarray(values, dtype=np.float32).reshape(-1)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0 or float(np.std(finite)) <= 1e-12:
            component_stats[name] = {"base_weight": base, "weight": 0.0, "reason": "constant_or_empty"}
            continue
        median = float(np.median(finite))
        upper = float(np.quantile(finite, q))
        tail_scale = max(upper - median, 1e-6)
        stability = 1.0 / tail_scale
        active[name] = base * stability * prior_weight
        component_stats[name] = {
            "base_weight": base,
            "prior_weight": prior_weight,
            "median": median,
            "tail_quantile": upper,
            "tail_scale": tail_scale,
            "stability": stability,
            "reason": "ok",
        }

    total_base = sum(float(base_weights[name]) for name in active)
    total_raw = sum(active.values())
    calibrated: dict[str, float] = {name: 0.0 for name in base_weights}
    if total_base > 0.0 and total_raw > 0.0:
        for name, raw in active.items():
            base = float(base_weights[name])
            weight = raw * total_base / total_raw
            weight = float(np.clip(weight, base * floor, base * cap))
            calibrated[name] = weight
        clipped_total = sum(calibrated.values())
        if clipped_total > 0.0:
            scale = total_base / clipped_total
            calibrated = {name: float(value * scale) for name, value in calibrated.items()}

    for name, weight in calibrated.items():
        component_stats.setdefault(name, {"base_weight": float(base_weights.get(name, 0.0))})
        component_stats[name]["weight"] = float(weight)

    return {
        "mode": mode_name,
        "tail_quantile": q,
        "weight_floor": floor,
        "weight_cap": cap,
        "prior_weights": prior_weights or {},
        "weights": calibrated,
        "component_stats": component_stats,
    }


def calibration_prior_weights(args) -> dict[str, float]:
    return {
        "rec": float(args.calibration_prior_rec),
        "temporal": float(args.calibration_prior_temporal),
        "dynamic": 0.0,
        "spatial_physical_flow": float(args.calibration_prior_physical),
        "spatial_control_logic": float(args.calibration_prior_control),
        "spatial_feedback_signal": float(args.calibration_prior_feedback),
        "spatial_causal_lag": float(args.calibration_prior_causal),
    }


def fit_score_calibration(
    args,
    window_point_components: dict[str, np.ndarray],
    relation_weights: dict[str, float],
) -> dict[str, object]:
    base_weights = base_calibration_weights(args, relation_weights)
    if str(args.score_calibration).lower() == "none":
        return {
            "mode": "none",
            "weights": base_weights,
            "component_stats": {
                name: {"base_weight": float(weight), "weight": float(weight), "reason": "configured"}
                for name, weight in base_weights.items()
            },
        }
    mode = str(args.score_calibration).lower()
    prior = calibration_prior_weights(args) if mode == "relation_prior_tail" else None
    return fit_normal_tail_calibration(
        window_point_components,
        base_weights,
        tail_quantile=float(args.calibration_tail_quantile),
        weight_floor=float(args.calibration_weight_floor),
        weight_cap=float(args.calibration_weight_cap),
        prior_weights=prior,
        mode_name=mode,
    )


def combine_calibrated_score_components(
    window_point_components: dict[str, np.ndarray],
    weights: dict[str, float],
) -> np.ndarray:
    ref = np.asarray(window_point_components["rec"], dtype=np.float32)
    out = np.zeros(ref.shape, dtype=np.float32)
    for name, weight in weights.items():
        if name not in window_point_components:
            continue
        add_weighted_component_inplace(out, window_point_components[name], float(weight))
    return out


def aggregate_window_scores(window_point_scores: np.ndarray, agg: str) -> np.ndarray:
    scores = np.asarray(window_point_scores, dtype=np.float32)
    if scores.ndim != 2:
        raise ValueError("window_point_scores must be a 2-D array.")
    if agg == "max":
        return scores.max(axis=1).astype(np.float32)
    if agg == "mean":
        return scores.mean(axis=1).astype(np.float32)
    raise ValueError(f"Unsupported agg={agg!r}.")


def summarize_relation_components(
    labels: np.ndarray,
    relation_scores: dict[str, np.ndarray],
) -> dict[str, object]:
    labels_arr = np.asarray(labels, dtype=np.int32)
    per_relation: dict[str, dict[str, float]] = {}
    ranking: list[dict[str, float | str]] = []
    for name, scores in relation_scores.items():
        arr = np.asarray(scores, dtype=np.float32)
        n = min(len(arr), len(labels_arr))
        if n <= 0:
            per_relation[name] = {
                "mean_normal": 0.0,
                "mean_anomaly": 0.0,
                "delta": 0.0,
                "abs_delta": 0.0,
                "std": 0.0,
            }
            ranking.append({"relation": name, "abs_delta": 0.0})
            continue
        rel_labels = labels_arr[:n]
        rel_scores = arr[:n]
        normal_scores = rel_scores[rel_labels == 0]
        anomaly_scores = rel_scores[rel_labels == 1]
        mean_normal = float(normal_scores.mean()) if normal_scores.size else 0.0
        mean_anomaly = float(anomaly_scores.mean()) if anomaly_scores.size else 0.0
        delta = mean_anomaly - mean_normal
        abs_delta = abs(delta)
        std = float(rel_scores.std()) if rel_scores.size else 0.0
        per_relation[name] = {
            "mean_normal": mean_normal,
            "mean_anomaly": mean_anomaly,
            "delta": float(delta),
            "abs_delta": float(abs_delta),
            "std": std,
        }
        ranking.append({"relation": name, "abs_delta": float(abs_delta)})
    ranking.sort(key=lambda item: float(item["abs_delta"]), reverse=True)
    return {
        "per_relation": per_relation,
        "dominant_by_abs_delta": ranking[0]["relation"] if ranking else None,
        "ranking_by_abs_delta": ranking,
    }


def save_point_relation_attribution(
    out_path: Path,
    labels: np.ndarray,
    scores: np.ndarray,
    preds: np.ndarray,
    threshold: float,
    row_offset: int,
    point_components: dict[str, np.ndarray],
    weights: dict[str, float],
) -> None:
    n = min(len(labels), len(scores), len(preds), *(len(v) for v in point_components.values()))
    if n <= 0:
        pd.DataFrame().to_csv(out_path, index=False)
        return

    data: dict[str, object] = {
        "time_idx": np.arange(int(row_offset), int(row_offset) + n, dtype=np.int64),
        "local_idx": np.arange(n, dtype=np.int64),
        "label": np.asarray(labels[:n], dtype=np.int32),
        "pred": np.asarray(preds[:n], dtype=np.int32),
        "score": np.asarray(scores[:n], dtype=np.float32),
        "threshold": np.full(n, float(threshold), dtype=np.float32),
    }
    contribution_cols: list[str] = []
    for name in ["rec", "temporal", *[f"spatial_{item}" for item in RELATION_GROUPS], "dynamic"]:
        if name not in point_components:
            continue
        col = f"{name}_contrib"
        contribution_cols.append(col)
        data[col] = (np.asarray(point_components[name][:n], dtype=np.float32) * float(weights.get(name, 0.0))).astype(np.float32)

    relation_contrib_names = [
        f"spatial_{name}_contrib" for name in RELATION_GROUPS if f"spatial_{name}_contrib" in contribution_cols
    ]
    if relation_contrib_names:
        rel_matrix = np.stack([np.asarray(data[name], dtype=np.float32) for name in relation_contrib_names], axis=1)
        rel_names = np.array([name.replace("spatial_", "").replace("_contrib", "") for name in relation_contrib_names])
        rel_idx = np.argmax(rel_matrix, axis=1)
        data["dominant_relation"] = rel_names[rel_idx]
        data["dominant_relation_contrib"] = rel_matrix[np.arange(n), rel_idx].astype(np.float32)
    else:
        data["dominant_relation"] = np.full(n, "", dtype=object)
        data["dominant_relation_contrib"] = np.zeros(n, dtype=np.float32)

    pd.DataFrame(data).to_csv(out_path, index=False)


def save_top_anomaly_segments(
    out_path: Path,
    labels: np.ndarray,
    scores: np.ndarray,
    preds: np.ndarray,
    row_offset: int,
    point_components: dict[str, np.ndarray],
    weights: dict[str, float],
    top_k: int = 200,
) -> None:
    n = min(len(labels), len(scores), len(preds), *(len(v) for v in point_components.values()))
    rows: list[dict[str, object]] = []
    i = 0
    while i < n:
        if int(preds[i]) != 1:
            i += 1
            continue
        j = i
        while j < n and int(preds[j]) == 1:
            j += 1
        seg_scores = np.asarray(scores[i:j], dtype=np.float32)
        seg_labels = np.asarray(labels[i:j], dtype=np.int32)
        relation_means: dict[str, float] = {}
        for name in RELATION_GROUPS:
            key = f"spatial_{name}"
            values = np.asarray(point_components.get(key, np.zeros(n, dtype=np.float32))[i:j], dtype=np.float32)
            relation_means[name] = float(np.mean(values * float(weights.get(key, 0.0)))) if values.size else 0.0
        dominant = max(relation_means.items(), key=lambda item: item[1])[0] if relation_means else ""
        rows.append(
            {
                "start_idx": int(row_offset) + int(i),
                "end_idx": int(row_offset) + int(j - 1),
                "local_start": int(i),
                "local_end": int(j - 1),
                "length": int(j - i),
                "max_score": float(np.max(seg_scores)) if seg_scores.size else 0.0,
                "mean_score": float(np.mean(seg_scores)) if seg_scores.size else 0.0,
                "label_positive_ratio": float(np.mean(seg_labels > 0)) if seg_labels.size else 0.0,
                "dominant_relation": dominant,
                **{f"{name}_mean_contrib": relation_means.get(name, 0.0) for name in RELATION_GROUPS},
            }
        )
        i = j
    rows = sorted(rows, key=lambda row: float(row["max_score"]), reverse=True)[: int(top_k)]
    pd.DataFrame(rows).to_csv(out_path, index=False)


def apply_adjustment(labels: np.ndarray, preds: np.ndarray) -> np.ndarray:
    gt = np.asarray(labels, dtype=np.int32).copy()
    pred = np.asarray(preds, dtype=np.int32).copy()
    anomaly_state = False
    for i in range(len(gt)):
        if gt[i] == 1 and pred[i] == 1 and not anomaly_state:
            anomaly_state = True
            for j in range(i, -1, -1):
                if gt[j] == 0:
                    break
                if pred[j] == 0:
                    pred[j] = 1
            for j in range(i, len(gt)):
                if gt[j] == 0:
                    break
                if pred[j] == 0:
                    pred[j] = 1
        elif gt[i] == 0:
            anomaly_state = False
        if anomaly_state:
            pred[i] = 1
    return pred


def adjusted_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    min_consecutive_points: int = 1,
    max_gap_points: int = 0,
) -> dict[str, float]:
    preds = (np.asarray(scores) >= float(threshold)).astype(np.int32)
    preds = apply_min_consecutive_rule(
        preds,
        min_consecutive_points=min_consecutive_points,
        max_gap_points=max_gap_points,
    )
    labels = np.asarray(labels, dtype=np.int32)
    preds = apply_adjustment(labels, preds)
    accuracy = accuracy_score(labels, preds)
    out = evaluate_binary_predictions(labels, preds, threshold=threshold)
    out.update(
        {
        "accuracy": float(accuracy),
        "min_consecutive_points": int(max(min_consecutive_points, 1)),
        "max_gap_points": int(max(max_gap_points, 0)),
        }
    )
    return out


def evaluate_point_predictions_with_ranking(
    labels: np.ndarray,
    scores: np.ndarray,
    preds: np.ndarray,
    threshold_hint: float,
) -> dict[str, float]:
    metrics = evaluate_binary_predictions(labels, preds, threshold=threshold_hint)
    ranking = evaluate_scores(scores, labels, threshold_hint)
    metrics["roc_auc"] = float(ranking["roc_auc"])
    metrics["pr_auc"] = float(ranking["pr_auc"])
    return metrics


def parse_int_candidates(text: str, default_values: list[int]) -> list[int]:
    values: list[int] = []
    for item in str(text).split(","):
        token = item.strip()
        if not token:
            continue
        try:
            values.append(int(token))
        except Exception:
            continue
    values = sorted(set(values))
    if values:
        return values
    return sorted(set(int(v) for v in default_values))


def split_train_val_tail(
    train_scaled_all: np.ndarray,
    y_train_all: np.ndarray,
    win_size: int,
    val_ratio: float,
    val_min_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    total = int(train_scaled_all.shape[0])
    if total != int(len(y_train_all)):
        raise RuntimeError("Train features and labels length mismatch.")

    min_seq_len = int(win_size) + 1
    if total < (2 * min_seq_len):
        raise RuntimeError(
            f"Not enough train points ({total}) for train/val split with win_size={win_size}. "
            f"Need at least {2 * min_seq_len}."
        )

    raw_val = max(int(round(total * float(val_ratio))), int(val_min_len))
    val_len = min(max(raw_val, min_seq_len), total - min_seq_len)
    train_len = total - val_len

    train_scaled = np.asarray(train_scaled_all[:train_len], dtype=np.float32)
    val_scaled = np.asarray(train_scaled_all[train_len:], dtype=np.float32)
    y_train = np.asarray(y_train_all[:train_len], dtype=np.int32)
    y_val = np.asarray(y_train_all[train_len:], dtype=np.int32)
    return train_scaled, val_scaled, y_train, y_val


def _binary_segments(bits: np.ndarray) -> list[tuple[int, int]]:
    arr = np.asarray(bits, dtype=np.int32).reshape(-1)
    segs: list[tuple[int, int]] = []
    n = int(arr.size)
    i = 0
    while i < n:
        if arr[i] != 1:
            i += 1
            continue
        j = i + 1
        while j < n and arr[j] == 1:
            j += 1
        segs.append((i, j))
        i = j
    return segs


def _overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return (a[0] < b[1]) and (b[0] < a[1])


def event_level_metrics(labels: np.ndarray, preds: np.ndarray) -> dict[str, float]:
    gt = np.asarray(labels, dtype=np.int32).reshape(-1)
    pd = np.asarray(preds, dtype=np.int32).reshape(-1)
    n = min(len(gt), len(pd))
    gt = gt[:n]
    pd = pd[:n]

    gt_segs = _binary_segments(gt)
    pd_segs = _binary_segments(pd)
    gt_count = len(gt_segs)
    pd_count = len(pd_segs)

    gt_matched = 0
    pred_true_alarm = 0
    delays: list[float] = []
    signed_delays: list[float] = []
    early_alarm_events = 0
    for g0, g1 in gt_segs:
        hits = [(p0, p1) for (p0, p1) in pd_segs if _overlap((g0, g1), (p0, p1))]
        if hits:
            gt_matched += 1
            first_hit = min(h[0] for h in hits)
            signed_delay = float(first_hit - g0)
            signed_delays.append(signed_delay)
            delays.append(float(max(first_hit, g0) - g0))
            if signed_delay < 0:
                early_alarm_events += 1
    for p0, p1 in pd_segs:
        if any(_overlap((p0, p1), g) for g in gt_segs):
            pred_true_alarm += 1

    prec = float(pred_true_alarm / pd_count) if pd_count > 0 else 0.0
    rec = float(gt_matched / gt_count) if gt_count > 0 else 0.0
    f1 = float((2.0 * prec * rec) / (prec + rec + 1e-12)) if (prec + rec) > 0 else 0.0
    mean_delay = float(np.mean(delays)) if delays else float("nan")
    median_delay = float(np.median(delays)) if delays else float("nan")
    mean_signed_delay = float(np.mean(signed_delays)) if signed_delays else float("nan")
    median_signed_delay = float(np.median(signed_delays)) if signed_delays else float("nan")

    return {
        "event_precision": prec,
        "event_recall": rec,
        "event_f1": f1,
        "num_gt_events": float(gt_count),
        "num_pred_events": float(pd_count),
        "num_detected_events": float(gt_matched),
        "num_true_alarm_events": float(pred_true_alarm),
        "num_missed_events": float(max(gt_count - gt_matched, 0)),
        "mean_detection_delay": mean_delay,
        "median_detection_delay": median_delay,
        "mean_signed_detection_delay": mean_signed_delay,
        "median_signed_detection_delay": median_signed_delay,
        "early_alarm_events": float(early_alarm_events),
        "early_alarm_ratio": float(early_alarm_events / gt_matched) if gt_matched > 0 else 0.0,
    }


def tune_point_decision_on_val(
    val_labels: np.ndarray,
    val_scores: np.ndarray,
    base_threshold: float,
    metric_name: str,
    threshold_steps: int,
    q_low: float,
    q_high: float,
    min_consecutive_candidates: list[int],
    max_gap_candidates: list[int],
) -> dict:
    y = np.asarray(val_labels, dtype=np.int32)
    s = np.asarray(val_scores, dtype=np.float64)
    n = min(len(y), len(s))
    y = y[:n]
    s = s[:n]
    if n == 0:
        return {
            "threshold": float(base_threshold),
            "min_consecutive_points": int(min(min_consecutive_candidates) if min_consecutive_candidates else 1),
            "max_gap_points": int(min(max_gap_candidates) if max_gap_candidates else 0),
            "selected_metric": 0.0,
            "selected_point_f1": 0.0,
            "selected_event_f1": 0.0,
            "num_threshold_candidates": 0,
        }

    lo = float(np.clip(q_low, 0.0, 0.9999))
    hi = float(np.clip(q_high, lo + 1e-4, 0.99999))
    steps = max(int(threshold_steps), 8)
    q = np.linspace(lo, hi, steps)
    cands = np.quantile(s, q).astype(np.float64)
    scaled = np.array([base_threshold * r for r in (0.70, 0.80, 0.90, 1.00, 1.10, 1.20, 1.30)], dtype=np.float64)
    candidates = np.unique(np.concatenate([cands, scaled], axis=0))

    if not min_consecutive_candidates:
        min_consecutive_candidates = [1, 2, 3, 4, 5]
    if not max_gap_candidates:
        max_gap_candidates = [0, 1]

    best = None
    for th in candidates.tolist():
        raw = (s >= float(th)).astype(np.int32)
        for mc in min_consecutive_candidates:
            for mg in max_gap_candidates:
                pred = apply_min_consecutive_rule(raw, min_consecutive_points=int(mc), max_gap_points=int(mg))
                point_m = evaluate_binary_predictions(y, pred, threshold=float(th))
                event_m = event_level_metrics(y, pred)
                target = float(event_m["event_f1"]) if metric_name == "event_f1" else float(point_m["f1"])
                score_key = (
                    target,
                    float(event_m["event_f1"]),
                    float(point_m["f1"]),
                    float(event_m["event_recall"]),
                    float(point_m["precision"]),
                    -abs(float(th) - float(base_threshold)),
                )
                if best is None or score_key > best["score_key"]:
                    best = {
                        "threshold": float(th),
                        "min_consecutive_points": int(mc),
                        "max_gap_points": int(mg),
                        "selected_metric": target,
                        "selected_point_f1": float(point_m["f1"]),
                        "selected_event_f1": float(event_m["event_f1"]),
                        "score_key": score_key,
                    }

    if best is None:
        best = {
            "threshold": float(base_threshold),
            "min_consecutive_points": int(min(min_consecutive_candidates)),
            "max_gap_points": int(min(max_gap_candidates)),
            "selected_metric": 0.0,
            "selected_point_f1": 0.0,
            "selected_event_f1": 0.0,
            "score_key": (0.0,),
        }
    best.pop("score_key", None)
    best["num_threshold_candidates"] = int(len(candidates))
    return best


def fit_phase_thresholds(
    train_scores: np.ndarray,
    period: int,
    offset: int,
    global_threshold: float,
    method: str,
    min_count: int,
    anomaly_ratio: float,
    kde_alpha: float,
    iqr_multiplier: float,
    mad_multiplier: float,
    pot_quantile: float,
    pot_min_exceedances: int,
    threshold_scale: float,
) -> np.ndarray:
    p = max(int(period), 1)
    thresholds = np.full(p, float(global_threshold), dtype=np.float64)
    scores = np.asarray(train_scores, dtype=np.float64)
    n = int(scores.size)
    if n == 0:
        return thresholds
    idx = (np.arange(n, dtype=np.int64) + int(offset)) % p
    for phase in range(p):
        phase_scores = scores[idx == phase]
        if phase_scores.size < int(max(min_count, 1)):
            thresholds[phase] = float(global_threshold)
            continue
        thresholds[phase] = select_threshold(
            phase_scores,
            method=method,
            anomaly_ratio=anomaly_ratio,
            threshold_scale=threshold_scale,
            kde_alpha=kde_alpha,
            iqr_multiplier=iqr_multiplier,
            mad_multiplier=mad_multiplier,
            pot_quantile=pot_quantile,
            pot_min_exceedances=pot_min_exceedances,
        )
    return thresholds


def apply_phase_threshold(
    scores: np.ndarray,
    phase_thresholds: np.ndarray,
    period: int,
    offset: int,
) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64)
    p = max(int(period), 1)
    th = np.asarray(phase_thresholds, dtype=np.float64).reshape(-1)
    if th.size != p:
        raise ValueError(f"phase_thresholds length {th.size} does not match period {p}.")
    idx = (np.arange(s.size, dtype=np.int64) + int(offset)) % p
    return (s >= th[idx]).astype(np.int32)


def tune_phase_postprocess_on_val(
    val_labels: np.ndarray,
    val_preds_raw: np.ndarray,
    metric_name: str,
    min_consecutive_candidates: list[int],
    max_gap_candidates: list[int],
) -> dict:
    y = np.asarray(val_labels, dtype=np.int32)
    raw = np.asarray(val_preds_raw, dtype=np.int32)
    n = min(len(y), len(raw))
    y = y[:n]
    raw = raw[:n]
    if n == 0:
        return {
            "min_consecutive_points": 1,
            "max_gap_points": 0,
            "selected_metric": 0.0,
            "selected_point_f1": 0.0,
            "selected_event_f1": 0.0,
        }
    if not min_consecutive_candidates:
        min_consecutive_candidates = [1, 2, 3, 4, 5]
    if not max_gap_candidates:
        max_gap_candidates = [0, 1]

    best = None
    for mc in min_consecutive_candidates:
        for mg in max_gap_candidates:
            pred = apply_min_consecutive_rule(raw, min_consecutive_points=int(mc), max_gap_points=int(mg))
            point_m = evaluate_binary_predictions(y, pred)
            event_m = event_level_metrics(y, pred)
            target = float(event_m["event_f1"]) if metric_name == "event_f1" else float(point_m["f1"])
            score_key = (
                target,
                float(event_m["event_f1"]),
                float(point_m["f1"]),
                float(event_m["event_recall"]),
                float(point_m["precision"]),
            )
            if best is None or score_key > best["score_key"]:
                best = {
                    "min_consecutive_points": int(mc),
                    "max_gap_points": int(mg),
                    "selected_metric": target,
                    "selected_point_f1": float(point_m["f1"]),
                    "selected_event_f1": float(event_m["event_f1"]),
                    "score_key": score_key,
                }
    if best is None:
        return {
            "min_consecutive_points": 1,
            "max_gap_points": 0,
            "selected_metric": 0.0,
            "selected_point_f1": 0.0,
            "selected_event_f1": 0.0,
        }
    best.pop("score_key", None)
    return best


def build_node_metadata(feature_catalog):
    kept = feature_catalog.loc[feature_catalog["is_kept"]].copy()
    signal_names = kept["signal_name"].tolist()
    signal_stages = kept["stage_id"].fillna("").astype(str).replace("", "<unk>").tolist()
    signal_families = kept["signal_family"].fillna("other").astype(str).tolist()
    signal_types = kept["node_type"].fillna("signal").astype(str).tolist()

    def encode(values, default_label):
        vocab = {default_label: 0}
        encoded = []
        for value in values:
            token = str(value) if str(value) else default_label
            if token not in vocab:
                vocab[token] = len(vocab)
            encoded.append(vocab[token])
        return torch.tensor(encoded, dtype=torch.long), len(vocab)

    node_type_ids, type_vocab_size = encode(signal_types, "<unk>")
    node_stage_ids, stage_vocab_size = encode(signal_stages, "<unk>")
    node_family_ids, family_vocab_size = encode(signal_families, "<unk>")
    return {
        "signal_names": signal_names,
        "signal_stages": [None if item == "<unk>" else item for item in signal_stages],
        "signal_families": signal_families,
        "node_type_ids": node_type_ids,
        "node_stage_ids": node_stage_ids,
        "node_family_ids": node_family_ids,
        "type_vocab_size": type_vocab_size,
        "stage_vocab_size": stage_vocab_size,
        "family_vocab_size": family_vocab_size,
    }


def load_generic_feature_catalog(
    file_path: str,
    train_row_start: int,
    train_row_end: int,
    feature_col_start: int,
    feature_col_end: int,
    remove_zero_var: bool,
):
    if str(file_path).lower().endswith(".csv"):
        df = pd.read_csv(file_path)
    else:
        df = pd.read_excel(file_path)
    feature_names = [str(c).strip() for c in df.columns[feature_col_start:feature_col_end].tolist()]
    train_df = df.iloc[train_row_start:train_row_end, feature_col_start:feature_col_end].copy()
    train_df = train_df.apply(pd.to_numeric, errors="coerce")
    if train_df.isnull().any().any():
        train_df = train_df.fillna(train_df.mean(numeric_only=True))
        train_df = train_df.fillna(0.0)

    keep_mask = np.ones(len(feature_names), dtype=bool)
    if remove_zero_var:
        keep_mask = train_df.nunique(dropna=False).values > 1
        if not keep_mask.any():
            keep_mask[:] = True

    rows = []
    for idx, signal_name in enumerate(feature_names):
        rows.append(
            {
                "candidate_index": int(idx + 1),
                "excel_column_index": int(feature_col_start + idx),
                "signal_name": signal_name,
                "signal_family": infer_signal_family(signal_name),
                "node_type": infer_node_type(signal_name),
                "stage_id": infer_stage_id(signal_name, header_stage=None),
                "is_kept": bool(keep_mask[idx]),
                "source_header_stage": None,
            }
        )
    return pd.DataFrame(rows)


def set_temporal_attention_causal_mode(model: nn.Module, enabled: bool) -> int:
    switched = 0
    for module in model.modules():
        if isinstance(module, AnomalyAttention):
            module.mask_flag = bool(enabled)
            switched += 1
    return switched


def apply_anomaly_label_boost(data: np.ndarray, labels: np.ndarray, boost_value: float) -> tuple[np.ndarray, int]:
    arr = np.asarray(data, dtype=np.float32).copy()
    y = np.asarray(labels).reshape(-1)
    n = min(len(arr), len(y))
    if n <= 0:
        return arr, 0
    mask = y[:n] > 0
    hit_count = int(mask.sum())
    if hit_count <= 0 or float(boost_value) == 0.0:
        return arr, hit_count
    arr[:n][mask] = arr[:n][mask] + float(boost_value)
    return arr, hit_count


def main():
    args = parse_args()
    set_seed(args.seed)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but the current Python environment has CPU-only PyTorch.")

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    default_checkpoint_path = work_dir / "stp_transformer_ad_checkpoint.pt"
    checkpoint_path = Path(args.checkpoint_path) if str(args.checkpoint_path).strip() else default_checkpoint_path

    train_scaled_all, test_scaled = prepare_data(
        file_path=args.file_path,
        train_row_start=args.train_row_start,
        train_row_end=args.train_row_end,
        test_row_start=args.test_row_start,
        test_row_end=args.test_row_end,
        feature_col_start=args.feature_col_start,
        feature_col_end=args.feature_col_end,
        remove_zero_var=args.remove_zero_var,
        sr_clean=args.sr_clean,
        sr_window=args.sr_window,
        sr_quantile=args.sr_quantile,
        sr_replace_window=args.sr_replace_window,
        scaler_fit=args.scaler_fit,
    )
    y_train_all, y_test_point = load_point_labels(
        file_path=args.file_path,
        train_row_start=args.train_row_start,
        train_row_end=args.train_row_end,
        test_row_start=args.test_row_start,
        test_row_end=args.test_row_end,
    )
    if args.anomaly_label_boost_enable and float(args.anomaly_label_boost_value) != 0.0:
        scope = str(args.anomaly_label_boost_scope).lower()
        if scope in {"train", "both"}:
            train_scaled_all, train_hits = apply_anomaly_label_boost(
                train_scaled_all,
                y_train_all,
                boost_value=float(args.anomaly_label_boost_value),
            )
            print(
                f"[Label Boost] split=train hits={train_hits} "
                f"delta=+{float(args.anomaly_label_boost_value):.6f}"
            )
        if scope in {"test", "both"}:
            test_scaled, test_hits = apply_anomaly_label_boost(
                test_scaled,
                y_test_point,
                boost_value=float(args.anomaly_label_boost_value),
            )
            print(
                f"[Label Boost] split=test hits={test_hits} "
                f"delta=+{float(args.anomaly_label_boost_value):.6f}"
            )
    train_scaled, val_scaled, y_train_point, y_val_point = split_train_val_tail(
        train_scaled_all,
        y_train_all,
        win_size=args.win_size,
        val_ratio=args.val_ratio,
        val_min_len=args.val_min_len,
    )

    if str(args.feature_catalog_mode).lower() == "generic":
        feature_catalog = load_generic_feature_catalog(
            file_path=args.file_path,
            train_row_start=args.train_row_start,
            train_row_end=args.train_row_end,
            feature_col_start=args.feature_col_start,
            feature_col_end=args.feature_col_end,
            remove_zero_var=args.remove_zero_var,
        )
    else:
        feature_catalog = load_swat_feature_catalog(
            file_path=args.file_path,
            train_row_start=args.train_row_start,
            train_row_end=args.train_row_end,
            feature_col_start=args.feature_col_start,
            feature_col_end=args.feature_col_end,
            remove_zero_var=args.remove_zero_var,
        )
    node_meta = build_node_metadata(feature_catalog)
    signal_names = node_meta["signal_names"]
    if len(signal_names) != int(train_scaled.shape[1]):
        raise RuntimeError(
            f"Signal catalog size {len(signal_names)} does not match training dim {train_scaled.shape[1]}."
        )

    adjacency_mask, spatial_prior, relation_ids, relation_vocab, graph_summary = load_spatial_prior_from_kg(
        kg_dir=args.kg_dir,
        signal_names=signal_names,
        signal_stages=node_meta["signal_stages"],
        signal_families=node_meta["signal_families"],
        edge_classes=args.graph_edge_classes,
        directed=args.graph_directed,
        weight_mode=args.graph_weight_mode,
        semantic_stage_bonus=args.semantic_stage_bonus,
        semantic_family_bonus=args.semantic_family_bonus,
    )
    relation_group_ids = build_relation_group_ids(relation_vocab)
    relation_weights = get_relation_weights(args)

    train_loader = get_window_dataloader(
        data=train_scaled,
        seq_length=args.win_size,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory and device.type == "cuda",
    )
    val_loader = get_window_dataloader(
        data=val_scaled,
        seq_length=args.win_size,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory and device.type == "cuda",
    )
    test_loader = get_window_dataloader(
        data=test_scaled,
        seq_length=args.win_size,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory and device.type == "cuda",
    )
    if len(train_loader.dataset) == 0 or len(val_loader.dataset) == 0 or len(test_loader.dataset) == 0:
        raise RuntimeError("No windows generated. Check win_size and split settings.")

    input_dim = int(train_scaled.shape[1])
    anomaly_cfg = AnomalyTransformerConfig(
        win_size=args.win_size,
        enc_in=input_dim,
        c_out=input_dim,
        d_model=args.d_model,
        n_heads=args.n_heads,
        e_layers=args.e_layers,
        d_ff=args.d_ff,
        dropout=args.dropout,
        output_attention=True,
        use_periodic_prior=bool(args.use_periodic_prior),
        periodic_mix=float(args.periodic_mix),
        periodic_period=int(args.periodic_period),
        periodic_lengthscale=float(args.periodic_lengthscale),
    )
    model_cfg = SpatioTemporalTransformerADConfig(
        anomaly_cfg=anomaly_cfg,
        spatial_heads=args.spatial_heads,
        spatial_layers=args.spatial_layers,
        spatial_ff=args.spatial_ff,
        spatial_dropout=args.spatial_dropout,
        interaction_mode=args.interaction_mode,
        interaction_heads=args.interaction_heads,
        interaction_dropout=args.interaction_dropout,
        branch_fusion_mode=args.branch_fusion_mode,
        dynamic_prior_mix=args.dynamic_prior_mix,
        dynamic_gate_init=args.dynamic_gate_init,
        relation_vocab_size=len(relation_vocab),
        node_type_vocab_size=node_meta["type_vocab_size"],
        node_stage_vocab_size=node_meta["stage_vocab_size"],
        node_family_vocab_size=node_meta["family_vocab_size"],
    )
    model = SpatioTemporalTransformerAD(
        cfg=model_cfg,
        adjacency_mask=adjacency_mask,
        spatial_prior=spatial_prior,
        relation_ids=relation_ids,
        relation_group_ids=relation_group_ids,
        node_type_ids=node_meta["node_type_ids"],
        node_stage_ids=node_meta["node_stage_ids"],
        node_family_ids=node_meta["node_family_ids"],
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    early_stopping = EarlyStopping(patience=args.patience, verbose=True, delta=args.min_delta)
    criterion = nn.MSELoss()

    print("[Model] STP-TransformerAD")
    print(
        f"[Data] train={train_scaled.shape}, val={val_scaled.shape}, test={test_scaled.shape}, dim={input_dim}"
    )
    print(
        f"[Windows] train={len(train_loader.dataset)}, val={len(val_loader.dataset)}, test={len(test_loader.dataset)}"
    )
    print(f"[Graph] nodes={graph_summary['num_nodes']} entries={graph_summary['num_nonzero_entries']}")
    print(
        f"[Graph Config] edge_classes={args.graph_edge_classes} "
        f"spatial_layers={args.spatial_layers} spatial_heads={args.spatial_heads} "
        f"interaction={args.interaction_mode} "
        f"fusion={args.branch_fusion_mode} "
        f"dynamic_prior_mix={args.dynamic_prior_mix} "
        f"use_periodic_prior={args.use_periodic_prior} "
        f"period={args.periodic_period} mix={args.periodic_mix}"
    )
    print(f"[Device] {device}")
    if device.type == "cuda":
        print(f"[CUDA] {torch.cuda.get_device_name(0)}")
    print(f"[Config] d_model={args.d_model} n_heads={args.n_heads} e_layers={args.e_layers} d_ff={args.d_ff}")
    print(
        f"[Train] lr={args.lr} epochs={args.epochs} batch_size={args.batch_size} "
        f"k={args.k} patience={args.patience} min_delta={args.min_delta} "
        f"lr_decay_every={args.lr_decay_every} temporal_loss_weight={args.temporal_loss_weight} "
        f"spatial_loss_weight={args.spatial_loss_weight}"
    )
    print(
        f"[Score] rec={args.rec_score_weight} temporal={args.temporal_score_weight} "
        f"spatial={args.spatial_score_weight} dynamic={args.dynamic_score_weight} "
        f"temperature={args.temperature}"
    )
    print(
        f"[Calibration] mode={args.score_calibration} tail_q={args.calibration_tail_quantile} "
        f"floor={args.calibration_weight_floor} cap={args.calibration_weight_cap}"
    )
    print(
        f"[Relation Weights] physical={relation_weights['physical_flow']} "
        f"control={relation_weights['control_logic']} "
        f"feedback={relation_weights['feedback_signal']} "
        f"causal={relation_weights['causal_lag']}"
    )

    if args.eval_only:
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"--eval_only requested, but checkpoint was not found: {checkpoint_path}")
        print(f"[Eval Only] Skip training and load checkpoint: {checkpoint_path}")

    time_now = time.time()
    train_steps = len(train_loader)
    for epoch in range(0 if args.eval_only else args.epochs):
        iter_count = 0
        loss1_list = []
        rec_loss_list = []
        temporal_series_list = []
        spatial_series_list = []
        dynamic_loss_list = []
        relation_series_logs = {name: [] for name in RELATION_GROUPS}
        epoch_time = time.time()
        model.train()

        for i, x in enumerate(train_loader):
            optimizer.zero_grad(set_to_none=True)
            iter_count += 1
            x = x.float().to(device, non_blocking=(device.type == "cuda"))
            x = x.transpose(1, 2).contiguous()

            output, temporal_series, temporal_prior, spatial_series, spatial_prior, dynamic_dev_maps, relation_series_maps, relation_prior_maps = model(
                x,
                return_relation_maps=False,
            )
            t_series_loss, t_prior_loss = compute_temporal_association_losses(temporal_series, temporal_prior, device)
            s_series_loss, s_prior_loss, relation_series_loss, relation_prior_loss = compute_spatial_association_losses(
                spatial_series,
                spatial_prior,
                relation_series_maps,
                relation_prior_maps,
                relation_weights,
                device,
            )
            dynamic_loss = compute_dynamic_deviation_loss(dynamic_dev_maps, device)
            series_loss = float(args.temporal_loss_weight) * t_series_loss + float(args.spatial_loss_weight) * s_series_loss
            prior_loss = float(args.temporal_loss_weight) * t_prior_loss + float(args.spatial_loss_weight) * s_prior_loss
            rec_loss = criterion(output, x)
            loss1 = rec_loss - args.k * series_loss + float(args.dynamic_loss_weight) * dynamic_loss
            loss2 = rec_loss + args.k * prior_loss + float(args.dynamic_loss_weight) * dynamic_loss
            loss1_list.append(loss1.item())
            rec_loss_list.append(rec_loss.item())
            temporal_series_list.append(t_series_loss.item())
            spatial_series_list.append(s_series_loss.item())
            dynamic_loss_list.append(dynamic_loss.item())
            for name in RELATION_GROUPS:
                relation_series_logs[name].append(relation_series_loss[name].item())

            total_loss = loss1 + loss2
            total_loss.backward()
            optimizer.step()

            if (i + 1) % 100 == 0:
                speed = (time.time() - time_now) / max(iter_count, 1)
                left_time = speed * ((args.epochs - epoch) * train_steps - i)
                print(f"\tspeed: {speed:.4f}s/iter; left time: {left_time:.4f}s")
                iter_count = 0
                time_now = time.time()

        print(f"Epoch: {epoch + 1} cost time: {time.time() - epoch_time}")
        train_loss = float(np.average(loss1_list)) if loss1_list else 0.0
        train_rec_loss = float(np.average(rec_loss_list)) if rec_loss_list else 0.0
        train_temporal_series = float(np.average(temporal_series_list)) if temporal_series_list else 0.0
        train_spatial_series = float(np.average(spatial_series_list)) if spatial_series_list else 0.0
        train_dynamic_loss = float(np.average(dynamic_loss_list)) if dynamic_loss_list else 0.0
        vali_loss1, vali_loss2 = validate(
            model,
            val_loader,
            device,
            args.k,
            args.temporal_loss_weight,
            args.spatial_loss_weight,
            args.dynamic_loss_weight,
            relation_weights,
        )
        relation_log_text = " ".join(
            f"{name.split('_')[0]}={float(np.average(values)):.4f}" for name, values in relation_series_logs.items() if values
        )
        print(
            f"Epoch: {epoch + 1}, Steps: {train_steps} | "
            f"Train Loss: {train_loss:.7f} Train Rec: {train_rec_loss:.7f} "
            f"Train Temporal: {train_temporal_series:.7f} Train Spatial: {train_spatial_series:.7f} "
            f"Train Dynamic: {train_dynamic_loss:.7f} "
            f"Vali Primary: {vali_loss1:.7f} Vali Aux: {vali_loss2:.7f} "
            f"{relation_log_text}"
        )
        early_stopping(vali_loss1, vali_loss2, model, checkpoint_path)
        if early_stopping.early_stop:
            print("Early stopping")
            break
        adjust_learning_rate(
            optimizer,
            epoch + 1,
            args.lr,
            args.lr_decay_every,
            args.lr_decay_gamma,
            args.min_lr,
        )

    if checkpoint_path.exists():
        try:
            state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
        except TypeError:
            state_dict = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state_dict)

    if args.eval_causal_temporal_attention:
        switched = set_temporal_attention_causal_mode(model, enabled=True)
        print(f"[Eval Mode] Temporal causal attention enabled on {switched} attention modules.")

    train_window_point_components_raw = collect_window_point_components(
        model,
        train_loader,
        device,
        args.temperature,
        relation_weights,
    )
    val_window_point_components_raw = collect_window_point_components(
        model,
        val_loader,
        device,
        args.temperature,
        relation_weights,
    )
    test_window_point_components_raw = collect_window_point_components(
        model,
        test_loader,
        device,
        args.temperature,
        relation_weights,
    )

    score_component_stats = fit_component_stats(train_window_point_components_raw, eps=args.score_norm_eps)
    train_window_point_components = normalize_components(
        train_window_point_components_raw,
        score_component_stats,
        mode=args.score_norm,
    )
    val_window_point_components = normalize_components(
        val_window_point_components_raw,
        score_component_stats,
        mode=args.score_norm,
    )
    test_window_point_components = normalize_components(
        test_window_point_components_raw,
        score_component_stats,
        mode=args.score_norm,
    )

    score_calibration_info = fit_score_calibration(args, train_window_point_components, relation_weights)
    score_calibration_weights = {
        str(name): float(weight) for name, weight in score_calibration_info.get("weights", {}).items()
    }
    print(
        "[Calibration Weights] "
        + " ".join(f"{name}={value:.4f}" for name, value in score_calibration_weights.items())
    )
    train_window_point_scores = combine_calibrated_score_components(
        train_window_point_components,
        score_calibration_weights,
    )
    val_window_point_scores = combine_calibrated_score_components(
        val_window_point_components,
        score_calibration_weights,
    )
    test_window_point_scores = combine_calibrated_score_components(
        test_window_point_components,
        score_calibration_weights,
    )

    train_point_scores = merge_window_point_scores(
        train_window_point_scores,
        seq_length=args.win_size,
        agg=args.point_merge,
        output_length=len(y_train_point),
    )
    val_point_scores = merge_window_point_scores(
        val_window_point_scores,
        seq_length=args.win_size,
        agg=args.point_merge,
        output_length=len(y_val_point),
    )
    test_point_scores = merge_window_point_scores(
        test_window_point_scores,
        seq_length=args.win_size,
        agg=args.point_merge,
        output_length=len(y_test_point),
    )

    train_window_scores = aggregate_window_scores(train_window_point_scores, args.window_score_agg)
    val_window_scores = aggregate_window_scores(val_window_point_scores, args.window_score_agg)
    test_window_scores = aggregate_window_scores(test_window_point_scores, args.window_score_agg)

    train_point_rec_raw = merge_window_point_scores(
        train_window_point_components_raw["rec"],
        seq_length=args.win_size,
        agg=args.point_merge,
        output_length=len(y_train_point),
    )
    test_point_rec_raw = merge_window_point_scores(
        test_window_point_components_raw["rec"],
        seq_length=args.win_size,
        agg=args.point_merge,
        output_length=len(y_test_point),
    )
    train_point_temporal_raw = merge_window_point_scores(
        train_window_point_components_raw["temporal"],
        seq_length=args.win_size,
        agg=args.point_merge,
        output_length=len(y_train_point),
    )
    test_point_temporal_raw = merge_window_point_scores(
        test_window_point_components_raw["temporal"],
        seq_length=args.win_size,
        agg=args.point_merge,
        output_length=len(y_test_point),
    )
    train_point_spatial_raw = merge_window_point_scores(
        train_window_point_components_raw["spatial"],
        seq_length=args.win_size,
        agg=args.point_merge,
        output_length=len(y_train_point),
    )
    test_point_spatial_raw = merge_window_point_scores(
        test_window_point_components_raw["spatial"],
        seq_length=args.win_size,
        agg=args.point_merge,
        output_length=len(y_test_point),
    )
    train_point_dynamic_raw = merge_window_point_scores(
        train_window_point_components_raw["dynamic"],
        seq_length=args.win_size,
        agg=args.point_merge,
        output_length=len(y_train_point),
    )
    test_point_dynamic_raw = merge_window_point_scores(
        test_window_point_components_raw["dynamic"],
        seq_length=args.win_size,
        agg=args.point_merge,
        output_length=len(y_test_point),
    )
    train_point_rec_norm = merge_window_point_scores(
        train_window_point_components["rec"],
        seq_length=args.win_size,
        agg=args.point_merge,
        output_length=len(y_train_point),
    )
    test_point_rec_norm = merge_window_point_scores(
        test_window_point_components["rec"],
        seq_length=args.win_size,
        agg=args.point_merge,
        output_length=len(y_test_point),
    )
    train_point_temporal_norm = merge_window_point_scores(
        train_window_point_components["temporal"],
        seq_length=args.win_size,
        agg=args.point_merge,
        output_length=len(y_train_point),
    )
    test_point_temporal_norm = merge_window_point_scores(
        test_window_point_components["temporal"],
        seq_length=args.win_size,
        agg=args.point_merge,
        output_length=len(y_test_point),
    )
    train_point_spatial_norm = merge_window_point_scores(
        train_window_point_components["spatial"],
        seq_length=args.win_size,
        agg=args.point_merge,
        output_length=len(y_train_point),
    )
    test_point_spatial_norm = merge_window_point_scores(
        test_window_point_components["spatial"],
        seq_length=args.win_size,
        agg=args.point_merge,
        output_length=len(y_test_point),
    )
    train_point_dynamic_norm = merge_window_point_scores(
        train_window_point_components["dynamic"],
        seq_length=args.win_size,
        agg=args.point_merge,
        output_length=len(y_train_point),
    )
    test_point_dynamic_norm = merge_window_point_scores(
        test_window_point_components["dynamic"],
        seq_length=args.win_size,
        agg=args.point_merge,
        output_length=len(y_test_point),
    )
    relation_point_raw: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    relation_point_norm: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    relation_window_raw: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    relation_window_norm: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in RELATION_GROUPS:
        key = f"spatial_{name}"
        relation_point_raw[key] = (
            merge_window_point_scores(
                train_window_point_components_raw[key],
                seq_length=args.win_size,
                agg=args.point_merge,
                output_length=len(y_train_point),
            ),
            merge_window_point_scores(
                test_window_point_components_raw[key],
                seq_length=args.win_size,
                agg=args.point_merge,
                output_length=len(y_test_point),
            ),
        )
        relation_point_norm[key] = (
            merge_window_point_scores(
                train_window_point_components[key],
                seq_length=args.win_size,
                agg=args.point_merge,
                output_length=len(y_train_point),
            ),
            merge_window_point_scores(
                test_window_point_components[key],
                seq_length=args.win_size,
                agg=args.point_merge,
                output_length=len(y_test_point),
            ),
        )
        relation_window_raw[key] = (
            aggregate_window_scores(train_window_point_components_raw[key], args.window_score_agg),
            aggregate_window_scores(test_window_point_components_raw[key], args.window_score_agg),
        )
        relation_window_norm[key] = (
            aggregate_window_scores(train_window_point_components[key], args.window_score_agg),
            aggregate_window_scores(test_window_point_components[key], args.window_score_agg),
        )

    train_point_components_norm = {
        "rec": train_point_rec_norm,
        "temporal": train_point_temporal_norm,
        "dynamic": train_point_dynamic_norm,
    }
    test_point_components_norm = {
        "rec": test_point_rec_norm,
        "temporal": test_point_temporal_norm,
        "dynamic": test_point_dynamic_norm,
    }
    for name in RELATION_GROUPS:
        key = f"spatial_{name}"
        train_point_components_norm[key] = relation_point_norm[key][0]
        test_point_components_norm[key] = relation_point_norm[key][1]

    y_train_win = make_window_labels(y_train_point, args.win_size, score_mode="mean_window")
    y_val_win = make_window_labels(y_val_point, args.win_size, score_mode="mean_window")
    y_test_win = make_window_labels(y_test_point, args.win_size, score_mode="mean_window")

    base_threshold_point = select_threshold(
        train_point_scores,
        method=args.threshold_method,
        anomaly_ratio=args.anomaly_ratio,
        threshold_scale=args.threshold_scale,
        kde_alpha=args.kde_alpha,
        iqr_multiplier=args.iqr_multiplier,
        mad_multiplier=args.mad_multiplier,
        pot_quantile=args.pot_quantile,
        pot_min_exceedances=args.pot_min_exceedances,
    )
    use_phase_threshold = bool(args.use_phase_threshold) and int(args.phase_period) > 1
    phase_thresholds = None
    phase_threshold_info = {
        "enabled": bool(use_phase_threshold),
        "period": int(args.phase_period),
        "offset": int(args.phase_offset),
        "method": str(args.phase_threshold_method),
        "scale": float(args.phase_threshold_scale),
        "min_count": int(args.phase_threshold_min_count),
    }
    if use_phase_threshold:
        phase_thresholds = fit_phase_thresholds(
            train_scores=train_point_scores,
            period=args.phase_period,
            offset=int(args.train_row_start) + int(args.phase_offset),
            global_threshold=base_threshold_point,
            method=args.phase_threshold_method,
            min_count=args.phase_threshold_min_count,
            anomaly_ratio=args.anomaly_ratio,
            kde_alpha=args.kde_alpha,
            iqr_multiplier=args.iqr_multiplier,
            mad_multiplier=args.mad_multiplier,
            pot_quantile=args.pot_quantile,
            pot_min_exceedances=args.pot_min_exceedances,
            threshold_scale=args.phase_threshold_scale,
        )
        phase_threshold_info["mean_threshold"] = float(np.mean(phase_thresholds))
        phase_threshold_info["std_threshold"] = float(np.std(phase_thresholds))
        phase_threshold_info["min_threshold"] = float(np.min(phase_thresholds))
        phase_threshold_info["max_threshold"] = float(np.max(phase_thresholds))
    else:
        phase_threshold_info["reason"] = "disabled_or_invalid_period"

    tune_info = {
        "enabled": bool(not args.disable_val_tuning),
        "metric": str(args.val_tune_metric),
        "selected_metric": float("nan"),
        "selected_point_f1": float("nan"),
        "selected_event_f1": float("nan"),
        "num_threshold_candidates": 0,
        "reason": "ok",
    }
    val_positive_points = int(np.sum(np.asarray(y_val_point, dtype=np.int32) > 0))
    tuned_min_consecutive_points = int(max(args.min_consecutive_points, 1))
    tuned_max_gap_points = int(max(args.max_gap_points, 0))

    if use_phase_threshold:
        threshold_point = float(base_threshold_point)
        train_point_preds_raw = apply_phase_threshold(
            train_point_scores,
            phase_thresholds=phase_thresholds,
            period=args.phase_period,
            offset=int(args.train_row_start) + int(args.phase_offset),
        )
        val_point_preds_raw = apply_phase_threshold(
            val_point_scores,
            phase_thresholds=phase_thresholds,
            period=args.phase_period,
            offset=int(args.train_row_start) + len(y_train_point) + int(args.phase_offset),
        )
        test_point_preds_raw = apply_phase_threshold(
            test_point_scores,
            phase_thresholds=phase_thresholds,
            period=args.phase_period,
            offset=int(args.test_row_start) + int(args.phase_offset),
        )
        if args.disable_val_tuning:
            tune_info["reason"] = "disabled_by_flag"
        elif val_positive_points <= 0:
            tune_info["enabled"] = False
            tune_info["reason"] = "no_positive_in_val"
            print(
                f"[Val Tuning] skipped: no positive points in val split. "
                f"Use phase thresholds, min_consecutive={tuned_min_consecutive_points}, max_gap={tuned_max_gap_points}."
            )
        else:
            tune = tune_phase_postprocess_on_val(
                val_labels=y_val_point,
                val_preds_raw=val_point_preds_raw,
                metric_name=args.val_tune_metric,
                min_consecutive_candidates=parse_int_candidates(
                    args.val_tune_min_consecutive_candidates, default_values=[1, 2, 3, 4, 5]
                ),
                max_gap_candidates=parse_int_candidates(
                    args.val_tune_max_gap_candidates, default_values=[0, 1]
                ),
            )
            tuned_min_consecutive_points = int(tune["min_consecutive_points"])
            tuned_max_gap_points = int(tune["max_gap_points"])
            tune_info.update(
                {
                    "selected_metric": float(tune["selected_metric"]),
                    "selected_point_f1": float(tune["selected_point_f1"]),
                    "selected_event_f1": float(tune["selected_event_f1"]),
                    "num_threshold_candidates": int(len(phase_thresholds)),
                    "reason": "phase_threshold_postprocess_tuned",
                }
            )
    else:
        if args.disable_val_tuning:
            threshold_point = float(base_threshold_point)
            tune_info["reason"] = "disabled_by_flag"
        elif val_positive_points <= 0:
            threshold_point = float(base_threshold_point)
            tune_info["enabled"] = False
            tune_info["reason"] = "no_positive_in_val"
            print(
                f"[Val Tuning] skipped: no positive points in val split. "
                f"Use base threshold={base_threshold_point:.6f}, "
                f"min_consecutive={tuned_min_consecutive_points}, max_gap={tuned_max_gap_points}."
            )
        else:
            tune = tune_point_decision_on_val(
                val_labels=y_val_point,
                val_scores=val_point_scores,
                base_threshold=base_threshold_point,
                metric_name=args.val_tune_metric,
                threshold_steps=args.val_tune_threshold_steps,
                q_low=args.val_tune_q_low,
                q_high=args.val_tune_q_high,
                min_consecutive_candidates=parse_int_candidates(
                    args.val_tune_min_consecutive_candidates, default_values=[1, 2, 3, 4, 5]
                ),
                max_gap_candidates=parse_int_candidates(
                    args.val_tune_max_gap_candidates, default_values=[0, 1]
                ),
            )
            threshold_point = float(tune["threshold"])
            tuned_min_consecutive_points = int(tune["min_consecutive_points"])
            tuned_max_gap_points = int(tune["max_gap_points"])
            tune_info.update(
                {
                    "selected_metric": float(tune["selected_metric"]),
                    "selected_point_f1": float(tune["selected_point_f1"]),
                    "selected_event_f1": float(tune["selected_event_f1"]),
                    "num_threshold_candidates": int(tune["num_threshold_candidates"]),
                    "reason": "scalar_threshold_tuned",
                }
            )
        train_point_preds_raw = (train_point_scores >= float(threshold_point)).astype(np.int32)
        val_point_preds_raw = (val_point_scores >= float(threshold_point)).astype(np.int32)
        test_point_preds_raw = (test_point_scores >= float(threshold_point)).astype(np.int32)

    threshold_window = select_threshold(
        train_window_scores,
        method=args.threshold_method,
        anomaly_ratio=args.anomaly_ratio,
        threshold_scale=args.threshold_scale,
        kde_alpha=args.kde_alpha,
        iqr_multiplier=args.iqr_multiplier,
        mad_multiplier=args.mad_multiplier,
        pot_quantile=args.pot_quantile,
        pot_min_exceedances=args.pot_min_exceedances,
    )

    n_train_win = min(len(train_window_scores), len(y_train_win))
    n_val_win = min(len(val_window_scores), len(y_val_win))
    n_test_win = min(len(test_window_scores), len(y_test_win))
    n_train_point = min(len(train_point_scores), len(y_train_point))
    n_val_point = min(len(val_point_scores), len(y_val_point))
    n_test_point = min(len(test_point_scores), len(y_test_point))

    train_metrics = evaluate_scores(train_window_scores[:n_train_win], y_train_win[:n_train_win], threshold_window)
    val_metrics_window = evaluate_scores(val_window_scores[:n_val_win], y_val_win[:n_val_win], threshold_window)
    test_metrics_window = evaluate_scores(test_window_scores[:n_test_win], y_test_win[:n_test_win], threshold_window)
    if use_phase_threshold:
        train_metrics_point = evaluate_point_predictions_with_ranking(
            y_train_point[:n_train_point],
            train_point_scores[:n_train_point],
            train_point_preds_raw[:n_train_point],
            threshold_hint=float(base_threshold_point),
        )
        val_metrics_point = evaluate_point_predictions_with_ranking(
            y_val_point[:n_val_point],
            val_point_scores[:n_val_point],
            val_point_preds_raw[:n_val_point],
            threshold_hint=float(base_threshold_point),
        )
        test_metrics_point = evaluate_point_predictions_with_ranking(
            y_test_point[:n_test_point],
            test_point_scores[:n_test_point],
            test_point_preds_raw[:n_test_point],
            threshold_hint=float(base_threshold_point),
        )
    else:
        val_metrics_point = evaluate_scores(val_point_scores[:n_val_point], y_val_point[:n_val_point], threshold_point)
        test_metrics_point = evaluate_scores(test_point_scores[:n_test_point], y_test_point[:n_test_point], threshold_point)
        train_metrics_point = evaluate_scores(train_point_scores[:n_train_point], y_train_point[:n_train_point], threshold_point)
    train_point_preds_consecutive = apply_min_consecutive_rule(
        train_point_preds_raw[:n_train_point],
        min_consecutive_points=tuned_min_consecutive_points,
        max_gap_points=tuned_max_gap_points,
    )
    val_point_preds_consecutive = apply_min_consecutive_rule(
        val_point_preds_raw[:n_val_point],
        min_consecutive_points=tuned_min_consecutive_points,
        max_gap_points=tuned_max_gap_points,
    )
    test_point_preds_consecutive = apply_min_consecutive_rule(
        test_point_preds_raw[:n_test_point],
        min_consecutive_points=tuned_min_consecutive_points,
        max_gap_points=tuned_max_gap_points,
    )
    train_metrics_point_consecutive = evaluate_binary_predictions(
        y_train_point[:n_train_point],
        train_point_preds_consecutive,
        threshold=threshold_point,
    )
    val_metrics_point_consecutive = evaluate_binary_predictions(
        y_val_point[:n_val_point],
        val_point_preds_consecutive,
        threshold=threshold_point,
    )
    test_metrics_point_consecutive = evaluate_binary_predictions(
        y_test_point[:n_test_point],
        test_point_preds_consecutive,
        threshold=threshold_point,
    )
    train_event_metrics_point_consecutive = event_level_metrics(
        y_train_point[:n_train_point],
        train_point_preds_consecutive,
    )
    val_event_metrics_point_consecutive = event_level_metrics(
        y_val_point[:n_val_point],
        val_point_preds_consecutive,
    )
    test_event_metrics_point_consecutive = event_level_metrics(
        y_test_point[:n_test_point],
        test_point_preds_consecutive,
    )
    relation_point_summary = summarize_relation_components(
        y_test_point[:n_test_point],
        {name: relation_point_raw[f"spatial_{name}"][1][:n_test_point] for name in RELATION_GROUPS},
    )
    relation_window_summary = summarize_relation_components(
        y_test_win[:n_test_win],
        {name: relation_window_raw[f"spatial_{name}"][1][:n_test_win] for name in RELATION_GROUPS},
    )

    point_adjusted = (
        adjusted_metrics(
            y_test_point[:n_test_point],
            test_point_scores[:n_test_point],
            threshold_point,
            min_consecutive_points=tuned_min_consecutive_points,
            max_gap_points=tuned_max_gap_points,
        )
        if (args.eval_adjust and not use_phase_threshold)
        else None
    )
    if use_phase_threshold:
        point_adjusted = {
            "accuracy": float(np.mean(test_point_preds_consecutive[:n_test_point] == y_test_point[:n_test_point])),
            **evaluate_binary_predictions(y_test_point[:n_test_point], test_point_preds_consecutive[:n_test_point]),
            "threshold_mode": "phase",
            "min_consecutive_points": int(tuned_min_consecutive_points),
            "max_gap_points": int(tuned_max_gap_points),
        }

    if not args.skip_attribution:
        save_point_relation_attribution(
            work_dir / "test_point_relation_attribution.csv",
            labels=y_test_point[:n_test_point],
            scores=test_point_scores[:n_test_point],
            preds=test_point_preds_raw[:n_test_point],
            threshold=threshold_point,
            row_offset=int(args.test_row_start),
            point_components={name: values[:n_test_point] for name, values in test_point_components_norm.items()},
            weights=score_calibration_weights,
        )
        save_top_anomaly_segments(
            work_dir / "top_anomaly_segments.csv",
            labels=y_test_point[:n_test_point],
            scores=test_point_scores[:n_test_point],
            preds=test_point_preds_consecutive[:n_test_point],
            row_offset=int(args.test_row_start),
            point_components={name: values[:n_test_point] for name, values in test_point_components_norm.items()},
            weights=score_calibration_weights,
        )

    np.save(work_dir / "train_window_scores.npy", train_window_scores.astype(np.float32))
    np.save(work_dir / "val_window_scores.npy", val_window_scores.astype(np.float32))
    np.save(work_dir / "test_window_scores.npy", test_window_scores.astype(np.float32))
    np.save(work_dir / "train_point_scores.npy", train_point_scores.astype(np.float32))
    np.save(work_dir / "val_point_scores.npy", val_point_scores.astype(np.float32))
    np.save(work_dir / "test_point_scores.npy", test_point_scores.astype(np.float32))
    if phase_thresholds is not None:
        np.save(work_dir / "phase_thresholds.npy", np.asarray(phase_thresholds, dtype=np.float32))
    np.save(work_dir / "train_window_point_scores.npy", train_window_point_scores.astype(np.float32))
    np.save(work_dir / "test_window_point_scores.npy", test_window_point_scores.astype(np.float32))
    np.save(work_dir / "train_point_rec_raw.npy", train_point_rec_raw.astype(np.float32))
    np.save(work_dir / "test_point_rec_raw.npy", test_point_rec_raw.astype(np.float32))
    np.save(work_dir / "train_point_temporal_raw.npy", train_point_temporal_raw.astype(np.float32))
    np.save(work_dir / "test_point_temporal_raw.npy", test_point_temporal_raw.astype(np.float32))
    np.save(work_dir / "train_point_spatial_raw.npy", train_point_spatial_raw.astype(np.float32))
    np.save(work_dir / "test_point_spatial_raw.npy", test_point_spatial_raw.astype(np.float32))
    np.save(work_dir / "train_point_dynamic_raw.npy", train_point_dynamic_raw.astype(np.float32))
    np.save(work_dir / "test_point_dynamic_raw.npy", test_point_dynamic_raw.astype(np.float32))
    np.save(work_dir / "train_point_rec_norm.npy", train_point_rec_norm.astype(np.float32))
    np.save(work_dir / "test_point_rec_norm.npy", test_point_rec_norm.astype(np.float32))
    np.save(work_dir / "train_point_temporal_norm.npy", train_point_temporal_norm.astype(np.float32))
    np.save(work_dir / "test_point_temporal_norm.npy", test_point_temporal_norm.astype(np.float32))
    np.save(work_dir / "train_point_spatial_norm.npy", train_point_spatial_norm.astype(np.float32))
    np.save(work_dir / "test_point_spatial_norm.npy", test_point_spatial_norm.astype(np.float32))
    np.save(work_dir / "train_point_dynamic_norm.npy", train_point_dynamic_norm.astype(np.float32))
    np.save(work_dir / "test_point_dynamic_norm.npy", test_point_dynamic_norm.astype(np.float32))
    for name in RELATION_GROUPS:
        key = f"spatial_{name}"
        train_rel_raw, test_rel_raw = relation_point_raw[key]
        train_rel_norm, test_rel_norm = relation_point_norm[key]
        train_rel_window_raw, test_rel_window_raw = relation_window_raw[key]
        train_rel_window_norm, test_rel_window_norm = relation_window_norm[key]
        np.save(work_dir / f"train_point_{key}_raw.npy", train_rel_raw.astype(np.float32))
        np.save(work_dir / f"test_point_{key}_raw.npy", test_rel_raw.astype(np.float32))
        np.save(work_dir / f"train_point_{key}_norm.npy", train_rel_norm.astype(np.float32))
        np.save(work_dir / f"test_point_{key}_norm.npy", test_rel_norm.astype(np.float32))
        np.save(work_dir / f"train_window_{key}_raw.npy", train_rel_window_raw.astype(np.float32))
        np.save(work_dir / f"test_window_{key}_raw.npy", test_rel_window_raw.astype(np.float32))
        np.save(work_dir / f"train_window_{key}_norm.npy", train_rel_window_norm.astype(np.float32))
        np.save(work_dir / f"test_window_{key}_norm.npy", test_rel_window_norm.astype(np.float32))
    torch.save(model.state_dict(), work_dir / "stp_transformer_ad.pt")

    report = {
        "base_threshold_point": float(base_threshold_point),
        "threshold_window": float(threshold_window),
        "threshold_point": float(threshold_point),
        "tuned_min_consecutive_points": int(tuned_min_consecutive_points),
        "tuned_max_gap_points": int(tuned_max_gap_points),
        "use_phase_threshold": bool(use_phase_threshold),
        "phase_threshold_info": phase_threshold_info,
        "val_tuning": tune_info,
        "train_metrics": train_metrics,
        "train_metrics_point": train_metrics_point,
        "train_metrics_point_consecutive": train_metrics_point_consecutive,
        "train_event_metrics_point_consecutive": train_event_metrics_point_consecutive,
        "val_metrics_window": val_metrics_window,
        "val_metrics_point": val_metrics_point,
        "val_metrics_point_consecutive": val_metrics_point_consecutive,
        "val_event_metrics_point_consecutive": val_event_metrics_point_consecutive,
        "test_metrics_window": test_metrics_window,
        "test_metrics_point": test_metrics_point,
        "test_metrics_point_consecutive": test_metrics_point_consecutive,
        "test_event_metrics_point_consecutive": test_event_metrics_point_consecutive,
        "test_metrics_point_adjusted": point_adjusted,
        "graph_summary": graph_summary,
        "relation_group_ids": relation_group_ids,
        "relation_weights": relation_weights,
        "score_calibration": score_calibration_info,
        "config": {
            **vars(args),
            "backbone": "stp_transformer_ad",
            "score_mode": "mean_window",
        },
        "score_component_stats": score_component_stats,
        "relation_component_stats": {
            name: score_component_stats.get(f"spatial_{name}", {"mean": 0.0, "std": 0.0}) for name in RELATION_GROUPS
        },
        "relation_point_summary": relation_point_summary,
        "relation_window_summary": relation_window_summary,
        "shapes": {
            "train_scaled": list(train_scaled.shape),
            "val_scaled": list(val_scaled.shape),
            "test_scaled": list(test_scaled.shape),
            "train_windows": int(len(train_window_scores)),
            "val_windows": int(len(val_window_scores)),
            "test_windows": int(len(test_window_scores)),
        },
    }
    save_json(work_dir / "metrics.json", report)

    print("\n[Done] Saved outputs:")
    print(f"  - {work_dir / 'stp_transformer_ad.pt'}")
    print(f"  - {work_dir / 'train_window_scores.npy'}")
    print(f"  - {work_dir / 'val_window_scores.npy'}")
    print(f"  - {work_dir / 'test_window_scores.npy'}")
    print(f"  - {work_dir / 'train_point_scores.npy'}")
    print(f"  - {work_dir / 'val_point_scores.npy'}")
    print(f"  - {work_dir / 'test_point_scores.npy'}")
    if phase_thresholds is not None:
        print(f"  - {work_dir / 'phase_thresholds.npy'}")
    if not args.skip_attribution:
        print(f"  - {work_dir / 'test_point_relation_attribution.csv'}")
        print(f"  - {work_dir / 'top_anomaly_segments.csv'}")
    print(f"  - {work_dir / 'metrics.json'}")
    print("")
    print(
        f"[Val Tuning] threshold_point={threshold_point:.6f} "
        f"(base={base_threshold_point:.6f}) "
        f"min_consecutive={tuned_min_consecutive_points} max_gap={tuned_max_gap_points} "
        f"metric={args.val_tune_metric} selected={tune_info['selected_metric']:.6f}"
    )
    if use_phase_threshold:
        print(
            f"[Phase Threshold] period={args.phase_period} method={args.phase_threshold_method} "
            f"mean={phase_threshold_info.get('mean_threshold', float('nan')):.6f} "
            f"std={phase_threshold_info.get('std_threshold', float('nan')):.6f}"
        )
    print(
        f"[Val Point] F1={val_metrics_point['f1']:.6f} PR-AUC={val_metrics_point['pr_auc']:.6f} "
        f"Event-F1={val_event_metrics_point_consecutive['event_f1']:.6f}"
    )
    print(
        f"[Window] F1={test_metrics_window['f1']:.6f} ROC-AUC={test_metrics_window['roc_auc']:.6f} "
        f"PR-AUC={test_metrics_window['pr_auc']:.6f}"
    )
    print(
        f"[Point]  F1={test_metrics_point['f1']:.6f} ROC-AUC={test_metrics_point['roc_auc']:.6f} "
        f"PR-AUC={test_metrics_point['pr_auc']:.6f}"
    )
    print(
        f"[Event]  Precision={test_event_metrics_point_consecutive['event_precision']:.6f} "
        f"Recall={test_event_metrics_point_consecutive['event_recall']:.6f} "
        f"F1={test_event_metrics_point_consecutive['event_f1']:.6f} "
        f"MeanDelay={test_event_metrics_point_consecutive['mean_detection_delay']:.6f}"
    )
    if point_adjusted is not None:
        print(
            f"[Point Adjusted] Accuracy={point_adjusted['accuracy']:.6f} "
            f"Precision={point_adjusted['precision']:.6f} Recall={point_adjusted['recall']:.6f} "
            f"F1={point_adjusted['f1']:.6f}"
        )
    maybe_generate_plots(work_dir, args.skip_plots)


if __name__ == "__main__":
    main()

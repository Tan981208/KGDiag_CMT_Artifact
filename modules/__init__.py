"""Public module exports.

Keep this package initializer light: plotting and data utilities should not
import torch-backed model modules unless a caller explicitly asks for them.
"""

from .dataset import (
    get_window_dataloader,
    load_point_labels,
    make_window_labels,
    merge_window_point_scores,
    prepare_data,
    scored_point_labels,
    window_to_point_scores,
)
from .swat_kg import (
    build_explicit_edges,
    build_neo4j_edge_frame,
    build_neo4j_node_frame,
    build_observed_nodes,
    build_schema,
    build_stage_nodes,
    load_swat_feature_catalog,
)
from .utils import evaluate_scores, kde_threshold, save_json

_LAZY_EXPORTS = {
    "ACVAE": ("acvae", "ACVAE"),
    "ACVAEConfig": ("acvae", "ACVAEConfig"),
    "AnomalyTransformer": ("anomaly_transformer", "AnomalyTransformer"),
    "AnomalyTransformerConfig": ("anomaly_transformer", "AnomalyTransformerConfig"),
    "SpatioTemporalTransformerAD": ("spatiotemporal_transformer_ad", "SpatioTemporalTransformerAD"),
    "SpatioTemporalTransformerADConfig": (
        "spatiotemporal_transformer_ad",
        "SpatioTemporalTransformerADConfig",
    ),
    "load_spatial_prior_from_kg": ("spatiotemporal_transformer_ad", "load_spatial_prior_from_kg"),
    "STConstrainedTransformerAD": ("st_constrained_transformer_ad", "STConstrainedTransformerAD"),
    "STConstrainedTransformerADConfig": (
        "st_constrained_transformer_ad",
        "STConstrainedTransformerADConfig",
    ),
    "build_st_local_graph": ("st_constrained_transformer_ad", "build_st_local_graph"),
    "load_st_graph_from_kg": ("st_constrained_transformer_ad", "load_st_graph_from_kg"),
    "TransformerPredictor": ("transformer_pred", "TransformerPredictor"),
    "TransformerPredictorConfig": ("transformer_pred", "TransformerPredictorConfig"),
}


def __getattr__(name: str):
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _LAZY_EXPORTS[name]
    module = __import__(f"{__name__}.{module_name}", fromlist=[attr_name])
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


__all__ = [
    *_LAZY_EXPORTS.keys(),
    "prepare_data",
    "load_point_labels",
    "make_window_labels",
    "merge_window_point_scores",
    "scored_point_labels",
    "window_to_point_scores",
    "get_window_dataloader",
    "load_swat_feature_catalog",
    "build_observed_nodes",
    "build_stage_nodes",
    "build_explicit_edges",
    "build_schema",
    "build_neo4j_node_frame",
    "build_neo4j_edge_frame",
    "kde_threshold",
    "evaluate_scores",
    "save_json",
]

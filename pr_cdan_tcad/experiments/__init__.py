"""Multi-Fidelity TCAD Dataset & 5-Method Domain Adaptation Benchmark Suite."""

from .da_trainer import (
    AblationMetrics,
    DictDataset,
    SimToRealTCADModel,
    build_sample_dict,
    evaluate_model_on_sweeps,
    generate_domain_datasets,
    pretrain_source_backbone,
    train_method,
)

__all__ = [
    "DictDataset",
    "SimToRealTCADModel",
    "AblationMetrics",
    "build_sample_dict",
    "generate_domain_datasets",
    "pretrain_source_backbone",
    "train_method",
    "evaluate_model_on_sweeps",
]

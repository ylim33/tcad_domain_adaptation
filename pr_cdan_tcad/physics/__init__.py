"""Multi-Fidelity Semiconductor TCAD Physics Engine (Classical DD vs. Quantum-Silicon)."""

from .multifidelity_tcad import (
    DeviceConfig,
    DualFidelityTCADSolver,
    FoMMetrics,
    TCADFieldSample,
    bernoulli,
    compute_fom_metrics,
)

__all__ = [
    "DeviceConfig",
    "TCADFieldSample",
    "DualFidelityTCADSolver",
    "FoMMetrics",
    "compute_fom_metrics",
    "bernoulli",
]

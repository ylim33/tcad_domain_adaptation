"""Neural Operator Backbone and Domain Adaptation Modules (PR-CDAN, DANN, MMD)."""

from .domain_adaptation import (
    GaussianKernelMMD,
    GradientReversalLayer,
    PhysicsPoissonResidual,
    PhysicsResidualCDAN,
    SoftRegimeProjector,
    UnconditionalDANN,
)
from .fno_backbone import FNOEncoderOperator2d

__all__ = [
    "FNOEncoderOperator2d",
    "GradientReversalLayer",
    "GaussianKernelMMD",
    "UnconditionalDANN",
    "SoftRegimeProjector",
    "PhysicsPoissonResidual",
    "PhysicsResidualCDAN",
]

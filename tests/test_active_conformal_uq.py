"""Unit tests for Physics-Guided Active Domain Adaptation & Weighted Split Conformal UQ."""

import numpy as np
import torch

from pr_cdan_tcad.experiments import DictDataset, SimToRealTCADModel, build_sample_dict
from pr_cdan_tcad.models import ActiveSimToRealProber, WeightedSplitConformalUQ
from pr_cdan_tcad.physics import DeviceConfig, DualFidelityTCADSolver


def test_active_prober_and_weighted_conformal_intervals():
    """Verify diverse active WAT query selection and valid conformal interval bounds."""
    cfg = DeviceConfig(lg_nm=18.0, tsi_nm=5.0, tox_nm=1.8, nx=32, ny=18)
    sols = DualFidelityTCADSolver(cfg, "target_quantum").sweep_vgs([0.0, 0.25, 0.50, 0.75], 0.70)
    ds = DictDataset([build_sample_dict(s) for s in sols])

    ens = [SimToRealTCADModel(width=12, feat_dim=24) for _ in range(3)]
    prober = ActiveSimToRealProber()
    selected, scores = prober.select_queries(ens, ds, n_select=2)
    assert len(selected) == 2 and len(set(selected)) == 2
    assert scores.shape == (4,)

    x_cal = torch.stack([ds[i]["x"] for i in range(4)])
    y_cal = np.array([float(ds[i]["log_id"][0]) for i in range(4)])
    uq = WeightedSplitConformalUQ(alpha=0.10)
    q = uq.calibrate(ens, x_cal, y_cal)
    assert q > 0.0

    mu, lo, hi, metrics = uq.predict_intervals(ens, x_cal, y_cal)
    assert np.all(hi > lo)
    assert metrics is not None and 0.0 <= metrics.empirical_coverage_pct <= 100.0

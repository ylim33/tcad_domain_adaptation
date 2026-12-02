"""Unit tests for Dual-Fidelity Quantum/DD TCAD and PR-CDAN Domain Adaptation."""

import numpy as np
import torch

from pr_cdan_tcad.experiments import SimToRealTCADModel
from pr_cdan_tcad.models import (
    GaussianKernelMMD,
    GradientReversalLayer,
    PhysicsPoissonResidual,
    PhysicsResidualCDAN,
    SoftRegimeProjector,
    UnconditionalDANN,
)
from pr_cdan_tcad.physics import DeviceConfig, DualFidelityTCADSolver, bernoulli


def test_quantum_dark_space_vs_classical_dd():
    """Verify MLDA quantum confinement suppresses wall density and shifts Vth."""
    assert np.isclose(bernoulli(0.0), 1.0, atol=1e-12)
    cfg = DeviceConfig(lg_nm=18.0, tsi_nm=5.0, tox_nm=1.8, nx=32, ny=20)
    s_dd, _ = DualFidelityTCADSolver(cfg, "source_dd").solve(vgs=0.75, vds=0.70)
    s_qm, _ = DualFidelityTCADSolver(cfg, "target_quantum").solve(vgs=0.75, vds=0.70)

    # Quantum + R_sd target has lower on-state current than ideal classical DD
    assert s_qm.id_ua_um < s_dd.id_ua_um

    # Mid-channel vertical electron profile: Quantum MLDA suppresses oxide-wall density
    im = cfg.nx // 2
    si_rows = np.where(s_qm.si_mask[im])[0]
    n_wall_qm = s_qm.n[im, si_rows[0]]
    n_mid_qm = s_qm.n[im, si_rows[len(si_rows) // 2]]
    assert n_wall_qm < n_mid_qm


def test_grl_exact_sign_inversion():
    """Verify Gradient Reversal Layer negates gradients scaled by alpha."""
    grl = GradientReversalLayer()
    x = torch.randn(4, 8, requires_grad=True)
    y = (grl(x, alpha=0.75) * 2.0).sum()
    y.backward()
    assert torch.allclose(x.grad, torch.full_like(x, -1.5))


def test_pr_cdan_mmd_dann_and_operator():
    """Verify FNO operator, SoftRegimeProjector, MMD, DANN, and PR-CDAN passes."""
    model = SimToRealTCADModel(width=16, feat_dim=32)
    x_s = torch.randn(4, 8, 32, 20)
    x_t = torch.randn(4, 8, 32, 20)
    x_t[:, 7] = 0.6  # valid positive normalized thickness

    psi_s, logn_s, lid_s, f_s = model(x_s, target_mode=False)
    psi_t, logn_t, lid_t, f_t = model(x_t, target_mode=True)
    assert psi_t.shape == (4, 1, 32, 20)
    assert f_t.shape == (4, 32)

    proj = SoftRegimeProjector(n_regimes=5)
    g = proj(lid_s, torch.tensor([0.0, 0.25, 0.5, 0.8]))
    assert g.shape == (4, 5)
    assert torch.allclose(g.sum(dim=-1), torch.ones(4), atol=1e-5)

    mmd_loss = GaussianKernelMMD()(f_s, f_t)
    dann_loss = UnconditionalDANN(feat_dim=32)(f_s, f_t, alpha=0.5)

    pde_fn = PhysicsPoissonResidual()
    eps = torch.full((4, 1, 32, 20), 11.7)
    si = torch.ones((4, 1, 32, 20))
    nnet = torch.full((4, 1, 32, 20), 1e22)
    dx = torch.full((4, 1, 1, 1), 1e-9)
    dy = torch.full((4, 1, 1, 1), 4e-10)
    pde_s = pde_fn(psi_s, logn_s, eps, si, nnet, dx, dy)
    pde_t = pde_fn(psi_t, logn_t, eps, si, nnet, dx, dy)

    cdan = PhysicsResidualCDAN(feat_dim=32, n_regimes=5)
    vgs_vec = torch.tensor([[0.0], [0.25], [0.55], [0.80]])
    cdan_loss = cdan(f_s, lid_s, vgs_vec, pde_s, f_t, lid_t, vgs_vec, pde_t, alpha=0.5)

    total = mmd_loss + dann_loss + cdan_loss
    assert torch.isfinite(total)
    total.backward()

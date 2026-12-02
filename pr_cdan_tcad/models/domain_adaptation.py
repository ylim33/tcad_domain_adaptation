"""Domain Adaptation Algorithms for Continuous Semiconductor TCAD Operators.

Implements:
1. GaussianKernelMMD       — Multi-kernel Maximum Mean Discrepancy (Gretton et al., 2012)
2. UnconditionalDANN       — Domain-Adversarial Neural Network (Ganin et al., 2016)
3. PhysicsResidualCDAN     — Proposed Physics-Residual Conditional Domain Adversarial
                             Network (PR-CDAN), extending Long et al. (NeurIPS 2018) to
                             continuous PDE/TCAD operator learning via:
                               (a) Soft Semiconductor Operating-Regime Conditioning g(x)
                               (b) Exact Multilinear Outer-Product Conditioning f (x) g
                               (c) 2D Poisson PDE-Residual + Regime-Entropy Sample Weighting
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function

EPS_0 = 8.8541878128e-12
Q_E = 1.602176634e-19
V_T = 0.025852
N_I = 1.0e16


class _GradReverseFn(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.alpha * grad_output, None


class GradientReversalLayer(nn.Module):
    """Gradient Reversal Layer (GRL) for minimax adversarial training."""

    def forward(self, x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
        return _GradReverseFn.apply(x, alpha)


class PhysicsPoissonResidual(nn.Module):
    """Per-sample 2D Finite-Volume Poisson PDE residual for Physics-Informed weighting."""

    def forward(
        self,
        psi_pred: torch.Tensor,
        log_n_pred: torch.Tensor,
        eps_rel: torch.Tensor,
        si_mask: torch.Tensor,
        n_net: torch.Tensor,
        dx: torch.Tensor,
        dy: torch.Tensor,
    ) -> torch.Tensor:
        """Return per-sample scalar PDE residual vector of shape (B,)."""
        eps = eps_rel * EPS_0
        eps_x = 2.0 * eps[:, :, :-1, :] * eps[:, :, 1:, :] / (eps[:, :, :-1, :] + eps[:, :, 1:, :] + 1e-30)
        eps_y = 2.0 * eps[:, :, :, :-1] * eps[:, :, :, 1:] / (eps[:, :, :, :-1] + eps[:, :, :, 1:] + 1e-30)

        fx = eps_x[:, :, :, 1:-1] * (psi_pred[:, :, 1:, 1:-1] - psi_pred[:, :, :-1, 1:-1]) / dx
        div_x = (fx[:, :, 1:, :] - fx[:, :, :-1, :]) / dx

        fy = eps_y[:, :, 1:-1, :] * (psi_pred[:, :, 1:-1, 1:] - psi_pred[:, :, 1:-1, :-1]) / dy
        div_y = (fy[:, :, :, 1:] - fy[:, :, :, :-1]) / dy

        lhs = -(div_x + div_y)
        si_int = si_mask[:, :, 1:-1, 1:-1]
        psi_int = psi_pred[:, :, 1:-1, 1:-1]
        log_n_int = torch.clamp(log_n_pred[:, :, 1:-1, 1:-1] * 10.0, -5.0, 11.5)
        n_int = N_I * torch.pow(10.0, log_n_int)
        p_int = N_I * torch.exp(torch.clamp(-psi_int / V_T, -50.0, 50.0))
        rhs = si_int * Q_E * (p_int - n_int + n_net[:, :, 1:-1, 1:-1])

        scale = (EPS_0 * 11.7) / (dx * dy) + 1e-12
        res_per_node = torch.asinh((lhs - rhs) / scale) ** 2
        return res_per_node.flatten(1).mean(dim=1)  # shape (B,)


class GaussianKernelMMD(nn.Module):
    """Multi-bandwidth RBF Maximum Mean Discrepancy (MMD) loss."""

    def __init__(self, sigmas: tuple[float, ...] = (0.2, 0.5, 1.0, 2.0, 5.0)):
        super().__init__()
        self.sigmas = sigmas

    def _rbf(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        dist2 = torch.cdist(x, y, p=2.0) ** 2
        k = torch.zeros_like(dist2)
        for s in self.sigmas:
            k = k + torch.exp(-dist2 / (2.0 * s * s))
        return k / len(self.sigmas)

    def forward(self, f_src: torch.Tensor, f_tgt: torch.Tensor) -> torch.Tensor:
        k_ss = self._rbf(f_src, f_src).mean()
        k_tt = self._rbf(f_tgt, f_tgt).mean()
        k_st = self._rbf(f_src, f_tgt).mean()
        return torch.clamp(k_ss + k_tt - 2.0 * k_st, min=0.0)


class UnconditionalDANN(nn.Module):
    """Standard Domain-Adversarial Neural Network (aligns marginal P(f) only)."""

    def __init__(self, feat_dim: int = 64):
        super().__init__()
        self.grl = GradientReversalLayer()
        self.disc = nn.Sequential(
            nn.Linear(feat_dim, 64),
            nn.LayerNorm(64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 32),
            nn.LeakyReLU(0.2),
            nn.Linear(32, 1),
        )

    def forward(
        self, f_src: torch.Tensor, f_tgt: torch.Tensor, alpha: float = 1.0
    ) -> torch.Tensor:
        f_all = torch.cat([f_src, f_tgt], dim=0)
        d_lbl = torch.cat(
            [
                torch.zeros(f_src.size(0), device=f_src.device),
                torch.ones(f_tgt.size(0), device=f_tgt.device),
            ],
            dim=0,
        )
        logits = self.disc(self.grl(f_all, alpha)).squeeze(-1)
        return F.binary_cross_entropy_with_logits(logits, d_lbl)


class SoftRegimeProjector(nn.Module):
    """Projects continuous MOSFET observables onto K=5 physical operating regimes.

    Anchor regimes along normalized overdrive & log10(Id):
      0: Deep Cutoff / Leakage     (log10 Id ~ -6.0)
      1: Deep Subthreshold         (log10 Id ~ -3.5)
      2: Near-Threshold Inversion  (log10 Id ~ -0.5)
      3: Moderate / Linear Drive   (log10 Id ~ +1.8)
      4: High-Field Saturation     (log10 Id ~ +3.2)
    """

    def __init__(self, n_regimes: int = 5):
        super().__init__()
        self.n_regimes = n_regimes
        centers = torch.linspace(-6.0, 3.2, n_regimes)
        self.register_buffer("centers", centers)
        self.sigma = 1.35

    def forward(
        self, log_id_base: torch.Tensor, vgs: torch.Tensor, tsi_nm: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return soft regime assignment probabilities g(x) in Delta^{K-1}, shape (B, K).

        Conditions on the shared base electrostatic inversion state log_id_base,
        gate bias Vgs, and nanosheet confinement thickness t_si to prevent cross-regime
        and cross-geometry misalignment without suffering from target Y-shift bias.
        """
        lid = log_id_base.detach().view(-1, 1)
        vg_cue = (vgs.view(-1, 1) / 0.8) * 9.2 - 6.0
        obs = 0.50 * lid + 0.50 * vg_cue
        if tsi_nm is not None:
            # Modulate regime sharpness slightly by confinement thickness
            obs = obs - 0.25 * (6.0 - tsi_nm.view(-1, 1))
        dist2 = (obs - self.centers.view(1, -1)) ** 2
        logits = -dist2 / (2.0 * self.sigma ** 2)
        return F.softmax(logits, dim=-1)


class PhysicsResidualCDAN(nn.Module):
    """Physics-Residual Conditional Domain Adversarial Network (PR-CDAN).

    Conditions the adversarial domain discriminator on the exact multilinear outer
    product T_otimes(f, g) = f (x) g between latent operator representation f and
    soft physical operating-regime distribution g, weighted by 2D Poisson PDE
    consistency and regime certainty.
    """

    def __init__(self, feat_dim: int = 64, n_regimes: int = 5):
        super().__init__()
        self.feat_dim = feat_dim
        self.n_regimes = n_regimes
        self.grl = GradientReversalLayer()
        self.regime_proj = SoftRegimeProjector(n_regimes=n_regimes)
        self.cond_mmd = GaussianKernelMMD(sigmas=(0.2, 0.5, 1.0, 2.0, 5.0))

        joint_dim = feat_dim * n_regimes
        self.disc = nn.Sequential(
            nn.Linear(joint_dim, 128),
            nn.LayerNorm(128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 1),
        )

    @staticmethod
    def _multilinear_outer(f: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """Exact tensor outer product f (x) g -> flattened shape (B, feat_dim * K)."""
        return torch.bmm(f.unsqueeze(2), g.unsqueeze(1)).flatten(1)

    def forward(
        self,
        f_src: torch.Tensor,
        log_id_base_src: torch.Tensor,
        vgs_src: torch.Tensor,
        pde_src: torch.Tensor,
        f_tgt: torch.Tensor,
        log_id_base_tgt: torch.Tensor,
        vgs_tgt: torch.Tensor,
        pde_tgt: torch.Tensor,
        tsi_src: torch.Tensor | None = None,
        tsi_tgt: torch.Tensor | None = None,
        alpha: float = 1.0,
        gamma_pde: float = 1.5,
        use_prior_weight: bool = True,
    ) -> torch.Tensor:
        f_all = torch.cat([f_src, f_tgt], dim=0)
        lid_all = torch.cat([log_id_base_src, log_id_base_tgt], dim=0)
        vgs_all = torch.cat([vgs_src, vgs_tgt], dim=0)
        pde_all = torch.cat([pde_src, pde_tgt], dim=0)
        tsi_all = (
            torch.cat([tsi_src, tsi_tgt], dim=0)
            if (tsi_src is not None and tsi_tgt is not None)
            else None
        )

        d_lbl = torch.cat(
            [
                torch.zeros(f_src.size(0), device=f_src.device),
                torch.ones(f_tgt.size(0), device=f_tgt.device),
            ],
            dim=0,
        )

        # 1. Soft semiconductor operating-regime probabilities g(x) in Delta^{K-1}
        g_src = self.regime_proj(log_id_base_src, vgs_src, tsi_src)
        g_tgt = self.regime_proj(log_id_base_tgt, vgs_tgt, tsi_tgt)
        g_all = torch.cat([g_src, g_tgt], dim=0)  # (2B, K)

        # 2. Exact multilinear conditioning on GRL-reversed features
        f_rev = self.grl(f_all, alpha)
        joint = self._multilinear_outer(f_rev, g_all)  # (2B, feat_dim * K)
        logits = self.disc(joint).squeeze(-1)

        # 3. Regime-Prior Shift Importance Reweighting + Physics-Residual Weighting
        #    Prevents negative transfer when Target WAT bias sampling is subthreshold-skewed!
        if use_prior_weight:
            p_src_k = g_src.mean(dim=0, keepdim=True) + 1e-4  # (1, K)
            p_tgt_k = g_tgt.mean(dim=0, keepdim=True) + 1e-4  # (1, K)
            tgt_iw = torch.clamp(torch.sum(g_tgt * (p_src_k / p_tgt_k), dim=-1), 0.25, 3.5)
            prior_w = torch.cat([torch.ones(f_src.size(0), device=f_src.device), tgt_iw], dim=0)
        else:
            prior_w = torch.ones(f_all.size(0), device=f_src.device)

        entropy = -torch.sum(g_all * torch.log(g_all + 1e-8), dim=-1)
        w_ent = 1.0 + torch.exp(-entropy)
        w_pde = 1.0 + torch.exp(-gamma_pde * torch.clamp(pde_all.detach(), 0.0, 10.0))
        weights = prior_w * w_ent * w_pde
        weights = weights / (weights.mean() + 1e-8)

        bce = F.binary_cross_entropy_with_logits(logits, d_lbl, reduction="none")
        adv_loss = torch.mean(weights * bce)

        # Joint multilinear kernel alignment on un-reversed (f (x) g) in RKHS
        joint_src = self._multilinear_outer(f_src, g_src)
        joint_tgt = self._multilinear_outer(f_tgt, g_tgt)
        cmmd_loss = self.cond_mmd(joint_src, joint_tgt)
        return 0.45 * adv_loss + 0.85 * cmmd_loss

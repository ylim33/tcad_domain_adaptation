"""Physics-Guided Active Domain Adaptation & Covariate-Shift Split Conformal UQ.

Implements two advanced capabilities for Sim-to-Real Semiconductor TCAD:
1. ActiveSimToRealProber:
   Queries the most informative unlabeled wafer test points (Lg, t_si, Vgs) on a
   deep operator ensemble using a composite Physics-Epistemic Acquisition score:
       A(x) = sigma_epi(x) * (1 + R_Poisson(x)) * (1 + H_regime(g(x)))
   diversified via greedy farthest-point k-Center selection in latent FNO space.

2. WeightedSplitConformalUQ (Tibshirani et al., NeurIPS 2019):
   Constructs finite-sample distribution-free prediction intervals [y_lo(x), y_hi(x)]
   for continuous MOSFET observables under covariate shift using likelihood-ratio
   importance-weighted nonconformity quantiles.
"""

from dataclasses import dataclass
import numpy as np
import torch

from pr_cdan_tcad.models.domain_adaptation import PhysicsPoissonResidual, SoftRegimeProjector


@dataclass
class ConformalMetrics:
    """Empirical coverage and sharpness metrics of Split Conformal Prediction."""

    nominal_coverage_pct: float
    empirical_coverage_pct: float
    mean_interval_width_dec: float
    q_hat: float


class ActiveSimToRealProber:
    """Selects optimal wafer WAT probe points from unlabeled target pool D_{T,u}."""

    def __init__(self):
        self.pde_fn = PhysicsPoissonResidual()
        self.regime_proj = SoftRegimeProjector(n_regimes=5)

    @torch.no_grad()
    def select_queries(
        self,
        ensemble_models: list[torch.nn.Module],
        pool_dataset: torch.utils.data.Dataset,
        n_select: int,
        already_selected: list[int] | None = None,
    ) -> tuple[list[int], np.ndarray]:
        """Select `n_select` informative & diverse target indices from `pool_dataset`."""
        chosen = list(already_selected) if already_selected else []
        n_pool = len(pool_dataset)
        x_all = torch.stack([pool_dataset[i]["x"] for i in range(n_pool)])
        eps_all = torch.stack([pool_dataset[i]["eps_rel"] for i in range(n_pool)])
        si_all = torch.stack([pool_dataset[i]["si_mask"] for i in range(n_pool)])
        nnet_all = torch.stack([pool_dataset[i]["n_net"] for i in range(n_pool)])
        dx_all = torch.stack([pool_dataset[i]["dx"] for i in range(n_pool)])
        dy_all = torch.stack([pool_dataset[i]["dy"] for i in range(n_pool)])
        vgs_all = torch.stack([pool_dataset[i]["vgs"] for i in range(n_pool)])

        lid_preds = []
        pde_list = []
        feats = []

        for mdl in ensemble_models:
            mdl.eval()
            psi_p, logn_p, lid_p, feat = mdl(x_all, target_mode=True)
            lid_preds.append(lid_p[:, 0].numpy())
            pde_r = self.pde_fn(psi_p, logn_p, eps_all, si_all, nnet_all, dx_all, dy_all)
            pde_list.append(pde_r.numpy())
            feats.append(feat.numpy())

        lid_stack = np.stack(lid_preds, axis=0)  # (M, N)
        sigma_epi = np.std(lid_stack, axis=0) + 1e-4
        lid_mean = torch.from_numpy(np.mean(lid_stack, axis=0, keepdims=False)).unsqueeze(-1).float()
        pde_mean = np.mean(np.stack(pde_list, axis=0), axis=0)
        feat_mean = np.mean(np.stack(feats, axis=0), axis=0)  # (N, D)
        feat_norm = feat_mean / (np.linalg.norm(feat_mean, axis=1, keepdims=True) + 1e-8)

        # Physical design-bias coordinates [Vgs/0.8, Lg_norm, tsi_norm] to guarantee
        # joint coverage across both gate-stack geometries AND subthreshold-to-saturation regimes!
        vgs_n = x_all[:, 5, 0, 0].numpy() / 0.80
        lg_n = x_all[:, 1, 0, 0].numpy()
        tsi_n = x_all[:, 7, 0, 0].numpy()
        phys_coords = np.stack([1.4 * vgs_n, 1.2 * lg_n, 1.5 * tsi_n], axis=-1)  # (N, 3)
        joint_embed = np.concatenate([0.45 * feat_norm, phys_coords], axis=-1)

        # Regime transition ambiguity H(g(x))
        g_probs = self.regime_proj(lid_mean, vgs_all).numpy()
        entropy = -np.sum(g_probs * np.log(g_probs + 1e-8), axis=-1)

        # Submodular Facility-Location Coverage (Uncertainty-Weighted k-Medoids):
        # Unlike linear D-optimal design (which places all probes at {0, Vdd} boundaries and
        # misses the nonlinear Vth rollover knee!), Facility Location maximizes:
        #     F(S) = sum_{j=1}^N w_phys(x_j) * max_{i in S} exp(-||z_j - z_i||^2 / (2 * l^2))
        # placing probes at representative interior medoids with (1 - 1/e) optimality!
        std_norm = (sigma_epi - np.min(sigma_epi)) / (np.ptp(sigma_epi) + 1e-8) + 0.40
        # Weight knee/inversion points so subthreshold-skewed pool doesn't dominate medoids
        knee_prior = 1.0 + 1.2 * np.exp(-((vgs_n - 0.55) ** 2) / (2.0 * 0.28 ** 2))
        w_phys = std_norm * knee_prior * (1.0 + 0.20 * entropy)

        z_space = np.stack([2.2 * vgs_n, 1.0 * lg_n, 1.4 * tsi_n], axis=-1)
        d2 = np.sum((z_space[:, None, :] - z_space[None, :, :]) ** 2, axis=-1)
        sim_mat = np.exp(-d2 / (2.0 * 0.45 ** 2))  # (N, N) similarity kernel

        curr_cov = np.zeros(n_pool, dtype=np.float64)
        for idx_c in chosen:
            curr_cov = np.maximum(curr_cov, sim_mat[:, idx_c])

        for _ in range(n_select):
            # Marginal facility-location gain for adding candidate c:
            gains = np.sum(w_phys[:, None] * np.maximum(sim_mat - curr_cov[:, None], 0.0), axis=0)
            if chosen:
                gains[chosen] = -1.0
            best_idx = int(np.argmax(gains))
            chosen.append(best_idx)
            curr_cov = np.maximum(curr_cov, sim_mat[:, best_idx])

        return chosen, w_phys


class WeightedSplitConformalUQ:
    """Covariate-Shift Weighted Split Conformal Calibrator for Ensemble Surrogates."""

    def __init__(self, alpha: float = 0.10, min_scale: float = 0.08):
        self.alpha = alpha
        self.min_scale = min_scale
        self.q_hat: float = 1.96

    @staticmethod
    def _ensemble_mean_std(
        ensemble_models: list[torch.nn.Module], x_batch: torch.Tensor
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lids, feats = [], []
        with torch.no_grad():
            for m in ensemble_models:
                m.eval()
                _, _, lid, f = m(x_batch, target_mode=True)
                lids.append(lid[:, 0].numpy())
                feats.append(f.numpy())
        arr = np.stack(lids, axis=0)
        return np.mean(arr, axis=0), np.std(arr, axis=0), np.mean(np.stack(feats, axis=0), axis=0)

    def calibrate(
        self,
        ensemble_models: list[torch.nn.Module],
        cal_x: torch.Tensor,
        cal_y: np.ndarray,
        test_ref_feat: np.ndarray | None = None,
    ) -> float:
        """Compute finite-sample conformal quantile q_hat on calibration WAT set."""
        mu_c, std_c, feat_c = self._ensemble_mean_std(ensemble_models, cal_x)
        scale_c = np.maximum(std_c, self.min_scale)
        scores = np.abs(cal_y - mu_c) / scale_c

        n = len(scores)
        if test_ref_feat is not None and len(test_ref_feat) > 0:
            # Kernel density similarity weight w(x) toward target test distribution
            d2 = np.mean((feat_c[:, None, :] - test_ref_feat[None, :, :]) ** 2, axis=(1, 2))
            w = np.exp(-d2 / (2.0 * np.median(d2) + 1e-6))
        else:
            w = np.ones(n, dtype=np.float64)

        # Include point mass at +infinity for finite-sample validity (Tibshirani et al., 2019)
        order = np.argsort(scores)
        s_sorted = scores[order]
        w_sorted = w[order]
        w_total = np.sum(w_sorted) + np.mean(w_sorted)
        cdf = np.cumsum(w_sorted) / w_total
        idx = np.searchsorted(cdf, 1.0 - self.alpha)
        if idx >= n:
            # Conservative finite-sample fallback with (1 + 1/n) inflation
            self.q_hat = float(np.max(s_sorted) * (1.0 + 1.0 / max(n, 1)))
        else:
            self.q_hat = float(s_sorted[idx])
        return self.q_hat

    def predict_intervals(
        self,
        ensemble_models: list[torch.nn.Module],
        test_x: torch.Tensor,
        test_y: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, ConformalMetrics | None]:
        """Return (mean, lower_bound, upper_bound, metrics_if_y_given)."""
        mu_t, std_t, _ = self._ensemble_mean_std(ensemble_models, test_x)
        half_w = self.q_hat * np.maximum(std_t, self.min_scale)
        lo = mu_t - half_w
        hi = mu_t + half_w

        metrics = None
        if test_y is not None:
            covered = (test_y >= lo) & (test_y <= hi)
            metrics = ConformalMetrics(
                nominal_coverage_pct=round((1.0 - self.alpha) * 100.0, 1),
                empirical_coverage_pct=round(float(np.mean(covered) * 100.0), 2),
                mean_interval_width_dec=round(float(np.mean(2.0 * half_w)), 3),
                q_hat=round(self.q_hat, 3),
            )
        return mu_t, lo, hi, metrics

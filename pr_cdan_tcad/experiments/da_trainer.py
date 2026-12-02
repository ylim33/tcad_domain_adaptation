"""Sim-to-Real / Multi-Fidelity TCAD Domain Adaptation Trainer & Ablation Suite.

Compares 5 paradigms for adapting Classical DD-TCAD (Source D_S) to Quantum-Confined
Silicon Devices (Target D_T) under fab covariate shift + quantum/non-ideal shift:
  1. source_only : PI-FNO trained purely on abundant Source Classical-DD TCAD
  2. finetune    : Source PI-FNO + naive fine-tuning on 6 sparse Target I-V points
  3. mmd         : Multi-kernel MMD feature alignment + Target few-shot calibration
  4. dann        : Unconditional DANN (GRL) alignment + Target few-shot calibration
  5. pr_cdan     : Proposed Physics-Residual Conditional Adversarial Network (PR-CDAN)
                   with Multilinear Operating-Regime Conditioning, Poisson PDE Residual
                   weighting, and Unsupervised Quantum Dark-Space Boundary Physics.
"""

import copy
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from pr_cdan_tcad.models import (
    FNOEncoderOperator2d,
    GaussianKernelMMD,
    PhysicsPoissonResidual,
    PhysicsResidualCDAN,
    UnconditionalDANN,
)
from pr_cdan_tcad.physics import (
    DeviceConfig,
    DualFidelityTCADSolver,
    TCADFieldSample,
    compute_fom_metrics,
)

N_I = 1.0e16


def build_sample_dict(s: TCADFieldSample) -> dict[str, np.ndarray]:
    """Convert TCADFieldSample into normalized tensors for FNO + PDE losses."""
    nx, ny = s.psi.shape
    l_tot = (2.0 * s.config.lsd_nm + s.config.lg_nm) * 1e-9
    t_tot = (2.0 * s.config.tox_nm + s.config.tsi_nm) * 1e-9
    x = np.linspace(0.0, 1.0, nx, dtype=np.float32)
    y = np.linspace(0.0, 1.0, ny, dtype=np.float32)
    X_n, Y_n = np.meshgrid(x, y, indexing="ij")

    si_f = s.si_mask.astype(np.float32)
    dop = np.sign(s.n_net) * np.log10(1.0 + np.abs(s.n_net) / N_I) / 10.0
    # Encode physical length & gate-stack permittivity shift explicitly in input channels
    lg_norm = np.full((nx, ny), s.config.lg_nm / 34.0, dtype=np.float32)
    eps_n = s.eps_rel / 22.0
    vgs_c = np.full((nx, ny), s.vgs, dtype=np.float32)
    vds_c = np.full((nx, ny), s.vds, dtype=np.float32)
    tsi_c = np.full((nx, ny), s.config.tsi_nm / 8.0, dtype=np.float32)

    x_in = np.stack([X_n, lg_norm, si_f, dop, eps_n, vgs_c, vds_c, tsi_c], axis=0).astype(np.float32)
    log_n = np.where(s.si_mask, np.log10(np.maximum(s.n, 1e-10) / N_I) / 10.0, 0.0).astype(np.float32)

    # Identify top and bottom Si/HfO2 interface rows for quantum dark-space prior
    si_rows = np.where(s.si_mask[nx // 2, :])[0]
    wall_mask = np.zeros((nx, ny), dtype=np.float32)
    if len(si_rows) >= 3:
        # Exclude heavily doped S/D ends; apply dark-space prior along gated channel
        ch_x = (x >= s.config.lsd_nm / (2 * s.config.lsd_nm + s.config.lg_nm)) & (
            x <= (s.config.lsd_nm + s.config.lg_nm) / (2 * s.config.lsd_nm + s.config.lg_nm)
        )
        wall_mask[ch_x, si_rows[0]] = 1.0
        wall_mask[ch_x, si_rows[-1]] = 1.0

    return {
        "x": x_in,
        "psi": s.psi[None, :, :].astype(np.float32),
        "log_n": log_n[None, :, :],
        "log_id": np.array([np.log10(max(s.id_ua_um, 1e-16))], dtype=np.float32),
        "vgs": np.array([s.vgs], dtype=np.float32),
        "lg_nm": np.array([s.config.lg_nm], dtype=np.float32),
        "tsi_nm": np.array([s.config.tsi_nm], dtype=np.float32),
        "eps_rel": s.eps_rel[None, :, :].astype(np.float32),
        "si_mask": si_f[None, :, :],
        "wall_mask": wall_mask[None, :, :],
        "n_net": s.n_net[None, :, :].astype(np.float32),
        "dx": np.array([[[s.dx]]], dtype=np.float32),
        "dy": np.array([[[s.dy]]], dtype=np.float32),
    }


class DictDataset(Dataset):
    def __init__(self, items: list[dict[str, np.ndarray]]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {k: torch.from_numpy(v) for k, v in self.items[idx].items()}


class SimToRealTCADModel(nn.Module):
    """Shared PI-FNO Operator + Domain-Aligned Residual Sim-to-Real Calibration Head.

    In Source mode (`target_mode=False`), predicts Classical DD outputs.
    In Target mode (`target_mode=True`), adds physics-guided Sim-to-Real calibration
    residuals driven by the domain-invariant latent representation f and thickness cue.
    """

    def __init__(self, width: int = 28, feat_dim: int = 64):
        super().__init__()
        self.backbone = FNOEncoderOperator2d(
            in_channels=8, width=width, modes1=10, modes2=8, n_layers=3, feat_dim=feat_dim
        )
        # Lightweight Sim-to-Real residual calibration head (prevents Y-conflict on shared encoder)
        # Uses domain-aligned latent representation f + quantum confinement scale (1 / t_si^2)
        self.id_cal_head = nn.Sequential(
            nn.Linear(feat_dim + 3, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        self.field_cal_conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 2, kernel_size=1),
        )
        # Initialize residual calibration near zero so Source pretraining starts clean
        nn.init.zeros_(self.id_cal_head[-1].weight)
        nn.init.zeros_(self.id_cal_head[-1].bias)
        nn.init.zeros_(self.field_cal_conv[-1].weight)
        nn.init.zeros_(self.field_cal_conv[-1].bias)

    def forward(
        self, x: torch.Tensor, target_mode: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        psi_s, log_n_s, log_id_s, feat = self.backbone(x)
        if not target_mode:
            return psi_s, log_n_s, log_id_s, feat

        # Quantum subband scaling feature (t0 / t_si)^2 + Lg + gate bias Vgs
        tsi_norm = torch.clamp(x[:, 7, 0, 0:1], min=0.3)  # tsi_nm / 8.0
        lg_sc = x[:, 1, 0, 0:1]                            # lg_nm / 34.0
        qm_scale = (0.75 / tsi_norm) ** 2
        vgs_sc = x[:, 5, 0, 0:1]
        cal_in = torch.cat([feat, qm_scale, lg_sc, vgs_sc], dim=-1)
        d_log_id = self.id_cal_head(cal_in)

        # Spatial field calibration (decoupled from terminal current bottleneck)
        ny = x.size(-1)
        y_1d = torch.linspace(0.0, 1.0, ny, device=x.device).view(1, 1, 1, ny).expand_as(psi_s)
        si_mask = x[:, 2:3]
        f_cal_in = torch.cat([psi_s.detach(), log_n_s.detach(), y_1d * si_mask], dim=1)
        d_fields = self.field_cal_conv(f_cal_in)
        psi_t = psi_s.detach() + 0.25 * d_fields[:, 0:1]
        log_n_t = log_n_s.detach() + d_fields[:, 1:2] * si_mask
        return psi_t, log_n_t, log_id_s + d_log_id, feat


def generate_domain_datasets() -> dict:
    """Generate Cross-Node + Multi-Fidelity TCAD Domain Adaptation Benchmark.

    - Source D_S: Legacy 24-34nm SiON/Al2O3 (eps_ox=9.0) Classical-DD TCAD (uniform Vgs)
    - Target D_T: Scaled 15-22nm High-k HfO2 (eps_ox=22.0) Quantum-Silicon Nanosheets
      with realistic fab WAT subthreshold-heavy bias sampling (Covariate + Prior Shift!)
    """
    vgs_src = np.linspace(0.0, 0.80, 9)
    # Realistic fab WAT monitor biases: dense in leakage/subthreshold, sparse at high Vdd!
    vgs_tgt_wat = np.array([0.0, 0.04, 0.08, 0.12, 0.18, 0.25, 0.40, 0.60, 0.80])
    vgs_dense = np.linspace(0.0, 0.80, 17)

    # 1. Source Domain D_S: Legacy node (Lg = 24, 28, 34 nm, tox = 2.4 nm, eps_ox = 9.0)
    src_samples: list[TCADFieldSample] = []
    for lg in (24.0, 28.0, 34.0):
        for tsi in (5.6, 7.2):
            cfg = DeviceConfig(lg_nm=lg, tsi_nm=tsi, tox_nm=2.4)
            src_samples.extend(DualFidelityTCADSolver(cfg, "source_dd").sweep_vgs(vgs_src, 0.70))

    # 2. Target Unlabeled Pool D_{T,u}: Scaled GAA node (Lg = 15, 18, 22 nm, tox = 1.65 nm, HfO2)
    tgt_unlabeled_samples: list[TCADFieldSample] = []
    for lg in (15.0, 18.0, 22.0):
        for tsi in (4.6, 5.8):
            cfg = DeviceConfig(lg_nm=lg, tsi_nm=tsi, tox_nm=1.65)
            tgt_unlabeled_samples.extend(
                DualFidelityTCADSolver(cfg, "target_quantum").sweep_vgs(vgs_tgt_wat, 0.70)
            )

    # 3. Target Few-Shot Calibration D_{T,l}: 2 wafer WAT test structures x 4 sparse biases = 8 points
    #    Also build a 16-point pool (2 structures x 8 biases) for sample-efficiency curve {4, 8, 12, 16}
    vgs_few = [0.05, 0.28, 0.54, 0.80]
    vgs_pool8 = [0.05, 0.16, 0.28, 0.40, 0.54, 0.64, 0.72, 0.80]
    tgt_few_samples: list[TCADFieldSample] = []
    tgt_pool16_samples: list[TCADFieldSample] = []
    for lg_r, tsi_r in ((22.0, 5.8), (19.0, 4.6)):
        cfg_ref = DeviceConfig(lg_nm=lg_r, tsi_nm=tsi_r, tox_nm=1.65)
        solver_ref = DualFidelityTCADSolver(cfg_ref, "target_quantum")
        tgt_few_samples.extend(solver_ref.sweep_vgs(vgs_few, 0.70))
        tgt_pool16_samples.extend(solver_ref.sweep_vgs(vgs_pool8, 0.70))

    # 4. Held-Out Unseen Scaled Target Test Devices D_{T,test}
    test_sweeps: dict[str, dict[str, list[TCADFieldSample]]] = {}
    for name, lg_t, tsi_t in (
        ("Scaled_17nm_tsi4.8nm", 17.0, 4.8),
        ("Scaled_15nm_tsi5.2nm", 15.0, 5.2),
    ):
        cfg_t = DeviceConfig(lg_nm=lg_t, tsi_nm=tsi_t, tox_nm=1.65)
        cfg_s_nom = DeviceConfig(lg_nm=26.0, tsi_nm=6.2, tox_nm=2.4)
        test_sweeps[name] = {
            "target_gt": DualFidelityTCADSolver(cfg_t, "target_quantum").sweep_vgs(vgs_dense, 0.70),
            "source_dd_ref": DualFidelityTCADSolver(cfg_s_nom, "source_dd").sweep_vgs(vgs_dense, 0.70),
        }

    # Interleave the two structures in pool16 so slicing [:k] covers both devices evenly
    interleaved_16 = []
    for i in range(8):
        interleaved_16.append(tgt_pool16_samples[i])
        interleaved_16.append(tgt_pool16_samples[i + 8])

    return {
        "source_ds": DictDataset([build_sample_dict(s) for s in src_samples]),
        "target_unlabeled_ds": DictDataset([build_sample_dict(s) for s in tgt_unlabeled_samples]),
        "target_fewshot_ds": DictDataset([build_sample_dict(s) for s in tgt_few_samples]),
        "target_pool16_items": [build_sample_dict(s) for s in interleaved_16],
        "test_sweeps": test_sweeps,
        "raw_source": src_samples,
        "raw_target_unlabeled": tgt_unlabeled_samples,
    }


def pretrain_source_backbone(
    source_ds: DictDataset, epochs: int = 75, lr: float = 3e-3, seed: int = 42
) -> SimToRealTCADModel:
    """Stage 1: Pretrain shared PI-FNO backbone on abundant Source Classical-DD TCAD."""
    torch.manual_seed(seed)
    model = SimToRealTCADModel(width=28, feat_dim=64)
    pde_fn = PhysicsPoissonResidual()
    loader = DataLoader(source_ds, batch_size=16, shuffle=True)
    opt = torch.optim.AdamW(model.backbone.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for _ in range(epochs):
        model.train()
        for b in loader:
            opt.zero_grad()
            psi_p, logn_p, lid_p, _ = model(b["x"], target_mode=False)
            si = b["si_mask"]
            l_sup = (
                F.mse_loss(psi_p, b["psi"])
                + torch.mean(((logn_p - b["log_n"]) * si) ** 2)
                + 0.35 * F.mse_loss(lid_p, b["log_id"])
            )
            l_pde = pde_fn(psi_p, logn_p, b["eps_rel"], si, b["n_net"], b["dx"], b["dy"]).mean()
            loss = l_sup + 0.02 * l_pde
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    return model


def train_method(
    method: str,
    pretrained_source_model: SimToRealTCADModel,
    source_ds: DictDataset,
    target_unlabeled_ds: DictDataset,
    target_fewshot_ds: DictDataset,
    epochs: int = 85,
    seed: int = 42,
) -> tuple[SimToRealTCADModel, dict[str, list[float]]]:
    """Adapt a pretrained Source PI-FNO model using one of the 5 benchmark methods."""
    torch.manual_seed(seed)
    model = copy.deepcopy(pretrained_source_model)
    logs: dict[str, list[float]] = {"sup_loss": [], "da_loss": [], "pde_loss": []}

    if method == "source_only":
        return model, logs

    pde_fn = PhysicsPoissonResidual()
    src_loader = DataLoader(source_ds, batch_size=18, shuffle=True, drop_last=True)
    unl_loader = DataLoader(target_unlabeled_ds, batch_size=18, shuffle=True, drop_last=True)
    few_batch = next(iter(DataLoader(target_fewshot_ds, batch_size=len(target_fewshot_ds), shuffle=False)))

    if method == "finetune":
        # Naive fine-tuning on the 8 sparse target points without domain alignment -> overfits!
        opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=1e-5)
        for _ in range(epochs):
            model.train()
            opt.zero_grad()
            psi_t, logn_t, lid_t, _ = model(few_batch["x"], target_mode=True)
            loss = F.mse_loss(lid_t, few_batch["log_id"]) + 0.2 * F.mse_loss(psi_t, few_batch["psi"])
            loss.backward()
            opt.step()
            logs["sup_loss"].append(float(loss.item()))
            logs["da_loss"].append(0.0)
            logs["pde_loss"].append(0.0)
        return model, logs

    # Domain Adaptation Methods: mmd, dann, pr_cdan
    mmd_mod = GaussianKernelMMD()
    dann_mod = UnconditionalDANN(feat_dim=64)
    cdan_mod = PhysicsResidualCDAN(feat_dim=64, n_regimes=5)

    params = list(model.parameters())
    if method == "dann":
        params += list(dann_mod.parameters())
    elif method in ("pr_cdan", "pr_cdan_no_prior", "pr_cdan_no_wall"):
        params += list(cdan_mod.parameters())

    opt = torch.optim.AdamW(params, lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for ep in range(epochs):
        model.train()
        p_prog = ep / max(epochs - 1, 1)
        # Standard Ganin/Long schedule for adversarial GRL warmup
        alpha = float(2.0 / (1.0 + np.exp(-6.0 * p_prog)) - 1.0) * 0.55

        ep_sup, ep_da, ep_pde, n_steps = 0.0, 0.0, 0.0, 0
        for b_src, b_unl in zip(src_loader, unl_loader):
            opt.zero_grad()

            # 1. Source supervised anchor (preserves universal multi-geometry physics)
            psi_s, logn_s, lid_s, f_s = model(b_src["x"], target_mode=False)
            si_s = b_src["si_mask"]
            loss_src = (
                F.mse_loss(psi_s, b_src["psi"])
                + torch.mean(((logn_s - b_src["log_n"]) * si_s) ** 2)
                + 0.35 * F.mse_loss(lid_s, b_src["log_id"])
            )

            # 2. Few-shot Target WAT calibration (8 sparse labeled target points)
            psi_fl, logn_fl, lid_fl, _ = model(few_batch["x"], target_mode=True)
            si_fl = few_batch["si_mask"]
            loss_few = (
                1.4 * F.mse_loss(lid_fl, few_batch["log_id"])
                + 0.4 * F.mse_loss(psi_fl, few_batch["psi"])
                + 0.4 * torch.mean(((logn_fl - few_batch["log_n"]) * si_fl) ** 2)
            )

            # 3. Unlabeled Target forward pass (extract both base inversion state & calibrated target)
            _, _, lid_u_base, _ = model(b_unl["x"], target_mode=False)
            psi_u, logn_u, lid_u, f_u = model(b_unl["x"], target_mode=True)

            # 4. Domain Alignment Loss
            loss_pde_val = torch.tensor(0.0)
            if method == "mmd":
                loss_da = 0.14 * mmd_mod(f_s, f_u)
            elif method == "dann":
                loss_da = 0.16 * dann_mod(f_s, f_u, alpha=0.35 * alpha)
            elif method in ("pr_cdan", "pr_cdan_no_prior", "pr_cdan_no_wall"):
                pde_s = pde_fn(psi_s, logn_s, b_src["eps_rel"], si_s, b_src["n_net"], b_src["dx"], b_src["dy"])
                pde_u = pde_fn(psi_u, logn_u, b_unl["eps_rel"], b_unl["si_mask"], b_unl["n_net"], b_unl["dx"], b_unl["dy"])
                loss_da = 0.18 * cdan_mod(
                    f_src=f_s,
                    log_id_base_src=lid_s,
                    vgs_src=b_src["vgs"],
                    pde_src=pde_s,
                    f_tgt=f_u,
                    log_id_base_tgt=lid_u_base,
                    vgs_tgt=b_unl["vgs"],
                    pde_tgt=pde_u,
                    tsi_src=b_src["tsi_nm"],
                    tsi_tgt=b_unl["tsi_nm"],
                    alpha=0.35 * alpha,
                    use_prior_weight=(method != "pr_cdan_no_prior"),
                )
                # Unsupervised Target Physics Constraints:
                # Local Quantum Dark-Space Neumann/Dirichlet slope at top/bottom Si/HfO2 walls
                si_col = b_unl["si_mask"][0, 0, 0].cpu().numpy()
                si_idx = np.where(si_col > 0.5)[0]
                if len(si_idx) >= 4 and method != "pr_cdan_no_wall":
                    r_bot, r_top = int(si_idx[0]), int(si_idx[-1])
                    bot_excess = F.relu(logn_u[:, :, :, r_bot] - (logn_u[:, :, :, r_bot + 1].detach() - 0.02))
                    top_excess = F.relu(logn_u[:, :, :, r_top] - (logn_u[:, :, :, r_top - 1].detach() - 0.02))
                    loss_qm_wall = 0.5 * (torch.mean(bot_excess ** 2) + torch.mean(top_excess ** 2))
                else:
                    loss_qm_wall = torch.tensor(0.0)

                # Local Quantum Dark-Space wall boundary prior on decoupled spatial field head
                loss_pde_val = 0.25 * loss_qm_wall
            else:
                raise ValueError(f"Unknown method: {method}")

            loss = loss_src + loss_few + loss_da + loss_pde_val
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()

            ep_sup += float((loss_src + loss_few).item())
            ep_da += float(loss_da.item())
            ep_pde += float(loss_pde_val.item())
            n_steps += 1

        sched.step()
        logs["sup_loss"].append(ep_sup / max(n_steps, 1))
        logs["da_loss"].append(ep_da / max(n_steps, 1))
        logs["pde_loss"].append(ep_pde / max(n_steps, 1))

    return model, logs


@dataclass
class AblationMetrics:
    """Quantitative Sim-to-Real accuracy across unseen Target Quantum-Silicon devices."""

    method: str
    log_id_rmse_dec: float
    vth_mae_mv: float
    ss_mae_mv_dec: float
    ion_rel_err_pct: float
    psi_rel_l2_pct: float
    carrier_rel_l2_pct: float


@torch.no_grad()
def evaluate_model_on_sweeps(
    method_name: str,
    model: SimToRealTCADModel,
    test_sweeps: dict[str, dict[str, list[TCADFieldSample]]],
) -> tuple[AblationMetrics, dict[str, dict[str, np.ndarray]]]:
    """Evaluate a trained model on unseen Target Quantum-Silicon test sweeps."""
    model.eval()
    target_mode = method_name != "source_only"

    lid_sq_errs = []
    vth_errs, ss_errs, ion_errs = [], [], []
    psi_l2s, n_l2s = [], []
    pred_curves: dict[str, dict[str, np.ndarray]] = {}

    for dev_name, bundle in test_sweeps.items():
        gt_list = bundle["target_gt"]
        dicts = [build_sample_dict(s) for s in gt_list]
        x_batch = torch.from_numpy(np.stack([d["x"] for d in dicts], axis=0))

        psi_p, logn_p, lid_p, _ = model(x_batch, target_mode=target_mode)
        psi_np = psi_p[:, 0].numpy()
        logn_np = logn_p[:, 0].numpy()
        lid_np = lid_p[:, 0].numpy()
        id_pred = np.power(10.0, lid_np)

        vgs_arr = np.array([s.vgs for s in gt_list])
        id_gt = np.array([s.id_ua_um for s in gt_list])
        lid_gt = np.log10(np.maximum(id_gt, 1e-16))

        lid_sq_errs.extend(((lid_np - lid_gt) ** 2).tolist())

        fom_gt = compute_fom_metrics(vgs_arr, id_gt)
        fom_pr = compute_fom_metrics(vgs_arr, id_pred)
        vth_errs.append(abs(fom_pr.vth_v - fom_gt.vth_v) * 1e3)
        ss_errs.append(abs(fom_pr.ss_mv_dec - fom_gt.ss_mv_dec))
        ion_errs.append(abs(fom_pr.ion_ua_um - fom_gt.ion_ua_um) / max(fom_gt.ion_ua_um, 1e-9) * 100.0)

        for idx, s in enumerate(gt_list):
            p_err = np.linalg.norm(psi_np[idx] - s.psi) / (np.linalg.norm(s.psi) + 1e-8)
            psi_l2s.append(p_err * 100.0)
            gt_logn = dicts[idx]["log_n"][0]
            mask = s.si_mask
            n_err = np.linalg.norm((logn_np[idx] - gt_logn) * mask) / (np.linalg.norm(gt_logn * mask) + 1e-8)
            n_l2s.append(n_err * 100.0)

        pred_curves[dev_name] = {
            "vgs": vgs_arr,
            "id_gt": id_gt,
            "id_pred": id_pred,
            "psi_on_gt": gt_list[-1].psi,
            "psi_on_pred": psi_np[-1],
            "logn_on_gt": dicts[-1]["log_n"][0] * 10.0 + 10.0,
            "logn_on_pred": logn_np[-1] * 10.0 + 10.0,
            "si_mask": gt_list[-1].si_mask,
        }

    metrics = AblationMetrics(
        method=method_name,
        log_id_rmse_dec=float(np.sqrt(np.mean(lid_sq_errs))),
        vth_mae_mv=float(np.mean(vth_errs)),
        ss_mae_mv_dec=float(np.mean(ss_errs)),
        ion_rel_err_pct=float(np.mean(ion_errs)),
        psi_rel_l2_pct=float(np.mean(psi_l2s)),
        carrier_rel_l2_pct=float(np.mean(n_l2s)),
    )
    return metrics, pred_curves

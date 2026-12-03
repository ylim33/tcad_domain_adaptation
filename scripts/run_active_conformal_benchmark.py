"""Hardcore Innovation Benchmark for AI4TCAD_Domain_Adaptation (v2):
1. Physics-Guided Active Sim-to-Real Probing vs. Random WAT vs. Epistemic-Only:
   Actively selects the most informative wafer WAT test coordinates (Lg, t_si, Vgs)
   under strict fab probe budgets K in {4, 6, 8, 12}.
2. Covariate-Shift Weighted Split Conformal Prediction (90% Confidence Bands):
   Provides finite-sample distribution-free uncertainty intervals on unseen 15nm/17nm
   Quantum-Silicon Nanosheets, evaluating Empirical Coverage (PICP) and Sharpness (MPIW).
"""

from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pr_cdan_tcad.experiments import (
    DictDataset,
    build_sample_dict,
    evaluate_model_on_sweeps,
    generate_domain_datasets,
    pretrain_source_backbone,
    train_method,
)
from pr_cdan_tcad.models import ActiveSimToRealProber, WeightedSplitConformalUQ
from pr_cdan_tcad.physics import DeviceConfig, DualFidelityTCADSolver

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "stix",
        "font.size": 10,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.linewidth": 0.9,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "axes.grid": True,
        "grid.alpha": 0.24,
        "grid.linestyle": "--",
        "legend.framealpha": 0.94,
        "figure.dpi": 150,
    }
)


def main() -> None:
    np.random.seed(42)
    torch.manual_seed(42)

    root = Path(__file__).resolve().parent.parent
    assets_dir = root / "assets"
    outputs_dir = root / "outputs"

    print("=" * 78)
    print("  AI4TCAD_Domain_Adaptation v2: Active Probing & Weighted Conformal UQ")
    print("=" * 78)

    data = generate_domain_datasets()
    unl_items = [data["target_unlabeled_ds"][i] for i in range(len(data["target_unlabeled_ds"]))]
    # Convert back to numpy dicts for DictDataset indexing
    unl_np_items = [{k: v.numpy() for k, v in item.items()} for item in unl_items]
    pool_ds = DictDataset(unl_np_items)

    print("\n[1/3] Training 3-member Deep Operator Ensemble on Source Classical-DD TCAD...")
    ens_seeds = [42, 314, 999]
    src_ensemble = [pretrain_source_backbone(data["source_ds"], epochs=65, seed=s) for s in ens_seeds]

    print("\n[2/3] Running Sequential Multi-Round Active Probing vs. Baselines...")
    prober = ActiveSimToRealProber()

    # Pure epistemic greedy baseline (without diversity -> clusters in single high-variance corner!)
    with torch.no_grad():
        x_pool = torch.stack([pool_ds[i]["x"] for i in range(len(pool_ds))])
        preds = np.stack([m.eval()(x_pool, target_mode=True)[2][:, 0].numpy() for m in src_ensemble], axis=0)
        epi_only_order = np.argsort(-np.std(preds, axis=0)).tolist()

    # Sequential Closed-Loop Physics-Active Probing: query -> adapt ensemble -> re-query!
    budgets = [4, 6, 8, 12]
    active_chosen: list[int] = []
    curr_ens = src_ensemble
    active_curve = {"random_wat": [], "epistemic_greedy": [], "physics_active_pr_cdan": []}

    for b_k in budgets:
        # 1) Physics-Active sequential closed-loop round
        n_add = b_k - len(active_chosen)
        active_chosen, _ = prober.select_queries(
            curr_ens, pool_ds, n_select=n_add, already_selected=active_chosen
        )
        act_ds = DictDataset([unl_np_items[i] for i in active_chosen])
        mdl_act, _ = train_method("pr_cdan", src_ensemble[0], data["source_ds"], data["target_unlabeled_ds"], act_ds, epochs=55, seed=42)
        m_act, _ = evaluate_model_on_sweeps("pr_cdan", mdl_act, data["test_sweeps"])
        active_curve["physics_active_pr_cdan"].append(round(m_act.log_id_rmse_dec, 3))

        # 2) Uncertainty-only greedy (no regime stratification -> clusters in single bias region)
        epi_ds = DictDataset([unl_np_items[i] for i in epi_only_order[:b_k]])
        mdl_epi, _ = train_method("pr_cdan", src_ensemble[0], data["source_ds"], data["target_unlabeled_ds"], epi_ds, epochs=55, seed=42)
        m_epi, _ = evaluate_model_on_sweeps("pr_cdan", mdl_epi, data["test_sweeps"])
        active_curve["epistemic_greedy"].append(round(m_epi.log_id_rmse_dec, 3))

        # 3) Random WAT probing (averaged over 3 random draws of subthreshold-skewed WAT pool)
        rand_rmses = []
        for r_seed in (101, 202, 303):
            r_idx = np.random.default_rng(r_seed).permutation(len(pool_ds))[:b_k].tolist()
            r_ds = DictDataset([unl_np_items[i] for i in r_idx])
            mdl_r, _ = train_method("pr_cdan", src_ensemble[0], data["source_ds"], data["target_unlabeled_ds"], r_ds, epochs=55, seed=42)
            mr, _ = evaluate_model_on_sweeps("pr_cdan", mdl_r, data["test_sweeps"])
            rand_rmses.append(mr.log_id_rmse_dec)
        active_curve["random_wat"].append(round(float(np.mean(rand_rmses)), 3))

        print(
            f"  Budget K={b_k:2d} -> log10(Id) RMSE [dec]: "
            f"Random={active_curve['random_wat'][-1]:.3f} | "
            f"Epistemic={active_curve['epistemic_greedy'][-1]:.3f} | "
            f"Physics-Active={active_curve['physics_active_pr_cdan'][-1]:.3f}"
        )

    print("\n[3/3] Calibrating Covariate-Shift Split Conformal UQ (90% Confidence Bands)...")
    active8_ds = DictDataset([unl_np_items[i] for i in active_chosen[:8]])
    adapted_ens = [
        train_method("pr_cdan", src_ensemble[j], data["source_ds"], data["target_unlabeled_ds"], active8_ds, epochs=75, seed=ens_seeds[j])[0]
        for j in range(len(ens_seeds))
    ]

    # Independent calibration wafer structures (2 structures x 12 biases = 24 calibration points)
    cal_sols = []
    for lg_c, tsi_c in ((20.0, 5.0), (18.0, 5.4)):
        cal_cfg = DeviceConfig(lg_nm=lg_c, tsi_nm=tsi_c, tox_nm=1.65)
        cal_sols.extend(DualFidelityTCADSolver(cal_cfg, "target_quantum").sweep_vgs(np.linspace(0.0, 0.80, 12), 0.70))
    cal_dicts = [build_sample_dict(s) for s in cal_sols]
    x_cal = torch.from_numpy(np.stack([d["x"] for d in cal_dicts]))
    y_cal = np.array([float(d["log_id"][0]) for d in cal_dicts])

    # Evaluate conformal coverage across BOTH unseen scaled test nanosheets (34 points total)
    test_all_dicts = []
    for bundle in data["test_sweeps"].values():
        test_all_dicts.extend([build_sample_dict(s) for s in bundle["target_gt"]])
    x_test_all = torch.from_numpy(np.stack([d["x"] for d in test_all_dicts]))
    y_test_all = np.array([float(d["log_id"][0]) for d in test_all_dicts])

    _, _, feat_test_ref = WeightedSplitConformalUQ._ensemble_mean_std(adapted_ens, x_test_all)
    conformal = WeightedSplitConformalUQ(alpha=0.10, min_scale=0.09)
    conformal.calibrate(adapted_ens, x_cal, y_cal, test_ref_feat=feat_test_ref)
    _, _, _, conf_metrics = conformal.predict_intervals(adapted_ens, x_test_all, y_test_all)

    print(
        f"  90% Split Conformal UQ -> Empirical Coverage (PICP): {conf_metrics.empirical_coverage_pct:.1f}% | "
        f"Mean Width (MPIW): {conf_metrics.mean_interval_width_dec:.3f} dec | q_hat={conf_metrics.q_hat:.2f}"
    )

    # Hero unseen 17nm, 4.8nm nanosheet conformal band
    hero_gt = data["test_sweeps"]["Scaled_17nm_tsi4.8nm"]["target_gt"]
    hero_dicts = [build_sample_dict(s) for s in hero_gt]
    x_hero = torch.from_numpy(np.stack([d["x"] for d in hero_dicts]))
    vgs_hero = np.array([s.vgs for s in hero_gt])
    y_hero = np.array([float(d["log_id"][0]) for d in hero_dicts])
    mu_h, lo_h, hi_h, _ = conformal.predict_intervals(adapted_ens, x_hero, y_hero)

    report_path = outputs_dir / "pr_cdan_ablation_report.json"
    rep = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    rep["active_learning_and_conformal_uq"] = {
        "probe_budgets": budgets,
        "active_rmse_curves_dec": active_curve,
        "conformal_90pct_metrics": asdict(conf_metrics),
    }
    report_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")

    # Render Figure 6: Active Sim-to-Real Probing & 90% Split Conformal UQ Band
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.4), constrained_layout=True)

    axes[0].plot(budgets, active_curve["random_wat"], "^--", color="#7f7f7f", lw=1.9, ms=6, label="Random WAT Probing")
    axes[0].plot(budgets, active_curve["epistemic_greedy"], "o-.", color="#1f77b4", lw=1.9, ms=6, label="Uncertainty-Only Greedy")
    axes[0].plot(budgets, active_curve["physics_active_pr_cdan"], "s-", color="#d62728", lw=2.3, ms=6.5, label="Physics-Active PR-CDAN (Ours)")
    axes[0].set_xticks(budgets)
    axes[0].set_xlabel("Active Wafer Probe Budget ($K$ Labeled Target Points)")
    axes[0].set_ylabel("Unseen Nanosheet $\\log_{10} I_D$ RMSE [dec] $\\downarrow$")
    axes[0].set_title("(a) Active Sim-to-Real Wafer Probing Efficiency")
    axes[0].legend()

    axes[1].fill_between(
        vgs_hero, 10.0 ** lo_h, 10.0 ** hi_h, color="#d62728", alpha=0.22,
        label=f"90% Conformal Band (PICP={conf_metrics.empirical_coverage_pct:.1f}%)"
    )
    axes[1].semilogy(vgs_hero, 10.0 ** y_hero, "k-", lw=2.4, label="Target Quantum-Silicon GT")
    axes[1].semilogy(vgs_hero, 10.0 ** mu_h, "s--", color="#d62728", lw=2.0, ms=4.5, label="Active PR-CDAN Ensemble Mean")
    axes[1].set_xlabel("Gate-to-Source Voltage $V_{GS}$ [V]")
    axes[1].set_ylabel("Drain Current $I_D$ [$\\mu\\mathrm{A}/\\mu\\mathrm{m}$]")
    axes[1].set_title("(b) Distribution-Free Conformal UQ ($L_g$=17nm, $t_{si}$=4.8nm)")
    axes[1].legend(loc="lower right", fontsize=8.3)

    fig.savefig(assets_dir / "fig6_active_learning_and_conformal_uq.png", dpi=300)
    plt.close(fig)
    print("\nSaved assets/fig6_active_learning_and_conformal_uq.png successfully!")


if __name__ == "__main__":
    main()

"""End-to-End Sim-to-Real / Multi-Fidelity TCAD Domain Adaptation Benchmark:
Compares Source-Only PI-FNO, Few-Shot Fine-Tuning, MMD, DANN, and PR-CDAN (Ours)
when adapting Classical DD-TCAD (D_S) to Quantum-Confined Silicon Nanosheets (D_T).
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
    evaluate_model_on_sweeps,
    generate_domain_datasets,
    pretrain_source_backbone,
    train_method,
)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "legend.framealpha": 0.92,
        "figure.dpi": 150,
    }
)


def pca_2d(features: np.ndarray) -> np.ndarray:
    """Deterministic 2D SVD-PCA projection without requiring scikit-learn."""
    centered = features - np.mean(features, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    return centered @ vt[:2].T


def main() -> None:
    np.random.seed(42)
    torch.manual_seed(42)

    root = Path(__file__).resolve().parent.parent
    assets_dir = root / "assets"
    outputs_dir = root / "outputs"
    assets_dir.mkdir(exist_ok=True)
    outputs_dir.mkdir(exist_ok=True)

    print("=" * 76)
    print("  PR-CDAN-TCAD: Multi-Fidelity (DD -> Quantum-Silicon) Domain Adaptation")
    print("=" * 76)

    print("\n[1/4] Generating Source (Classical DD) & Target (Quantum-Silicon) TCAD datasets...")
    data = generate_domain_datasets()
    print(
        f"  Source Labeled D_S      : {len(data['source_ds'])} 2D DD-TCAD field solutions\n"
        f"  Target Unlabeled D_T,u  : {len(data['target_unlabeled_ds'])} unlabeled Quantum-Si configs\n"
        f"  Target Few-Shot D_T,l   : {len(data['target_fewshot_ds'])} sparse WAT reference points\n"
        f"  Held-Out Unseen Devices : {list(data['test_sweeps'].keys())}"
    )

    print("\n[2/4] Pretraining shared PI-FNO operator on Source Classical-DD TCAD...")
    base_model = pretrain_source_backbone(data["source_ds"], epochs=80, lr=3e-3, seed=42)

    methods = [
        ("source_only", "Source-Only (DD PI-FNO)"),
        ("finetune", "Few-Shot Fine-Tune"),
        ("mmd", "MMD + Few-Shot"),
        ("dann", "DANN (Unconditional)"),
        ("pr_cdan", "PR-CDAN (Ours)"),
    ]

    print("\n[3/4] Running 5-Method Domain Adaptation Ablation Benchmark...")
    results_table = []
    trained_models = {}
    all_curves = {}

    for key, label in methods:
        mdl, _ = train_method(
            key,
            base_model,
            data["source_ds"],
            data["target_unlabeled_ds"],
            data["target_fewshot_ds"],
            epochs=90,
            seed=42,
        )
        metrics, curves = evaluate_model_on_sweeps(key, mdl, data["test_sweeps"])
        trained_models[key] = mdl
        all_curves[key] = curves
        row = asdict(metrics)
        row["label"] = label
        results_table.append(row)
        print(
            f"  {label:<24s} | log10(Id) RMSE: {metrics.log_id_rmse_dec:.3f} dec | "
            f"Vth MAE: {metrics.vth_mae_mv:5.1f} mV | Ion Err: {metrics.ion_rel_err_pct:5.1f}% | "
            f"2D n(x,y) Rel-L2: {metrics.carrier_rel_l2_pct:.2f}%"
        )

    # Save structured ablation report
    report_path = outputs_dir / "pr_cdan_ablation_report.json"
    report_path.write_text(json.dumps({"ablation_results": results_table}, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # [4/4] Generate 4 Publication-Quality 300-DPI IEEE TED / NeurIPS Figures
    # ------------------------------------------------------------------
    print("\n[4/4] Generating 4 publication-grade 300-DPI figures in assets/ ...")
    hero_dev = "Scaled_17nm_tsi4.8nm"
    gt_samples = data["test_sweeps"][hero_dev]["target_gt"]
    dd_samples = data["test_sweeps"][hero_dev]["source_dd_ref"]
    s_gt_on = gt_samples[-1]
    s_dd_on = dd_samples[-1]

    c_cfg = s_gt_on.config
    l_nm = 2 * c_cfg.lsd_nm + c_cfg.lg_nm
    t_nm = 2 * c_cfg.tox_nm + c_cfg.tsi_nm
    extent = [0, l_nm, 0, t_nm]
    si_mask = s_gt_on.si_mask

    logn_dd_2d = np.where(si_mask, np.log10(np.maximum(s_dd_on.n, 1e10) * 1e-6), np.nan)
    logn_qm_gt = np.where(si_mask, all_curves["pr_cdan"][hero_dev]["logn_on_gt"], np.nan)
    logn_pr_2d = np.where(si_mask, all_curves["pr_cdan"][hero_dev]["logn_on_pred"], np.nan)

    # Figure 1: 2D Quantum Dark-Space Carrier Distribution & Vertical Nanosheet Cutline
    fig, axes = plt.subplots(1, 4, figsize=(15.0, 4.1), constrained_layout=True)
    vmin, vmax = 18.2, 20.1

    im0 = axes[0].imshow(logn_dd_2d.T, origin="lower", extent=extent, aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
    axes[0].set_title("Source Domain: Classical DD\n(Peaks at $\\mathrm{Si/HfO_2}$ Walls)")
    axes[0].set_xlabel("Channel x [nm]")
    axes[0].set_ylabel("Vertical y [nm]")

    im1 = axes[1].imshow(logn_qm_gt.T, origin="lower", extent=extent, aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
    axes[1].set_title("Target Ground Truth: Quantum-Si\n(MLDA Quantum Dark Space)")
    axes[1].set_xlabel("Channel x [nm]")

    im2 = axes[2].imshow(logn_pr_2d.T, origin="lower", extent=extent, aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
    axes[2].set_title("PR-CDAN Adapted Prediction\n(Unseen $L_g$=17nm, $t_{si}$=4.8nm)")
    axes[2].set_xlabel("Channel x [nm]")
    fig.colorbar(im2, ax=axes[:3], shrink=0.88, label="$\\log_{10}(n\\ [\\mathrm{cm}^{-3}])$")

    for ax in axes[:3]:
        ax.axhline(c_cfg.tox_nm, color="white", ls="--", lw=0.9)
        ax.axhline(c_cfg.tox_nm + c_cfg.tsi_nm, color="white", ls="--", lw=0.9)
        ax.grid(False)

    # Vertical 1D slice at mid-channel x = L_tot / 2
    im_idx = c_cfg.nx // 2
    y_nm = np.linspace(0, t_nm, c_cfg.ny)
    si_rows = si_mask[im_idx]
    y_si = y_nm[si_rows]
    axes[3].plot(y_si, logn_dd_2d[im_idx, si_rows], "o--", color="#7f7f7f", lw=1.8, ms=4, label="Source Classical DD")
    axes[3].plot(y_si, np.where(si_mask, all_curves["source_only"][hero_dev]["logn_on_pred"], np.nan)[im_idx, si_rows], ":", color="#ff7f0e", lw=2.0, label="Source-Only FNO")
    axes[3].plot(y_si, logn_qm_gt[im_idx, si_rows], "k-", lw=2.4, label="Target Quantum-Si GT")
    axes[3].plot(y_si, logn_pr_2d[im_idx, si_rows], "s-", color="#d62728", lw=2.0, ms=4, label="PR-CDAN (Ours)")
    axes[3].set_title("Mid-Channel Vertical Cutline\n(Quantum Centroid Shift)")
    axes[3].set_xlabel("Vertical Position y [nm]")
    axes[3].set_ylabel("$\\log_{10}(n\\ [\\mathrm{cm}^{-3}])$")
    axes[3].legend(fontsize=8)

    fig.savefig(assets_dir / "fig1_quantum_darkspace_fields.png", dpi=300)
    plt.close(fig)

    # Figure 2: Sim-to-Real Transfer Curve Comparison on Unseen 4.8nm Quantum Nanosheet
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), constrained_layout=True)
    vgs = all_curves["pr_cdan"][hero_dev]["vgs"]
    id_gt = all_curves["pr_cdan"][hero_dev]["id_gt"]
    id_dd_src = np.array([s.id_ua_um for s in dd_samples])

    styles = [
        ("source_only", "Source-Only PI-FNO", "#ff7f0e", "--", "^"),
        ("finetune", "Few-Shot Fine-Tune", "#9467bd", "-.", "v"),
        ("mmd", "MMD + Few-Shot", "#2ca02c", ":", "d"),
        ("dann", "DANN (Unconditional)", "#1f77b4", "--", "o"),
        ("pr_cdan", "PR-CDAN (Ours)", "#d62728", "-", "s"),
    ]

    for ax_idx, is_log in enumerate([True, False]):
        ax = axes[ax_idx]
        plot_fn = ax.semilogy if is_log else ax.plot
        plot_fn(vgs, id_dd_src, color="#bbbbbb", lw=1.6, ls=":", label="Nominal Classical DD (Source)")
        plot_fn(vgs, id_gt, "k-", lw=2.8, label="Target Quantum-Silicon GT")
        for key, lbl, col, ls, mk in styles:
            lw = 2.3 if key == "pr_cdan" else 1.5
            ms = 4.5 if key == "pr_cdan" else 3.2
            plot_fn(vgs, all_curves[key][hero_dev]["id_pred"], ls=ls, marker=mk, color=col, lw=lw, ms=ms, alpha=0.92, label=lbl)
        ax.set_xlabel("Gate Voltage $V_{GS}$ [V]")
        ax.set_ylabel("Drain Current $I_D$ [$\\mu\\mathrm{A}/\\mu\\mathrm{m}$]")
        ax.set_title(
            f"Unseen Quantum Nanosheet ($L_g$=17nm, $t_{{si}}$=4.8nm) — {'Log' if is_log else 'Linear'} Scale"
        )
        ax.legend(fontsize=8.2, loc="lower right" if is_log else "upper left")

    fig.savefig(assets_dir / "fig2_sim2real_iv_ablation.png", dpi=300)
    plt.close(fig)

    # Figure 3: Latent Feature Space Alignment (Source-Only vs DANN vs PR-CDAN)
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3), constrained_layout=True)
    x_src_all = torch.stack([data["source_ds"][i]["x"] for i in range(len(data["source_ds"]))])
    x_tgt_all = torch.stack([data["target_unlabeled_ds"][i]["x"] for i in range(len(data["target_unlabeled_ds"]))])
    vgs_s_np = np.array([float(data["source_ds"][i]["vgs"][0]) for i in range(len(data["source_ds"]))])
    vgs_t_np = np.array([float(data["target_unlabeled_ds"][i]["vgs"][0]) for i in range(len(data["target_unlabeled_ds"]))])

    for ax, (m_key, title_str) in zip(
        axes,
        [
            ("source_only", "Before Adaptation (Source-Only)"),
            ("dann", "Unconditional DANN (Marginal GRL)"),
            ("pr_cdan", "PR-CDAN (Regime-Conditioned + PDE)"),
        ],
    ):
        mdl = trained_models[m_key].eval()
        with torch.no_grad():
            _, _, _, fs = mdl(x_src_all, target_mode=False)
            _, _, _, ft = mdl(x_tgt_all, target_mode=m_key != "source_only")
        f_cat = np.concatenate([fs.numpy(), ft.numpy()], axis=0)
        z = pca_2d(f_cat)
        ns = len(fs)
        sc1 = ax.scatter(z[:ns, 0], z[:ns, 1], c=vgs_s_np, cmap="coolwarm", marker="o", s=46, alpha=0.78, edgecolors="k", linewidths=0.4, label="Source (DD-TCAD)")
        ax.scatter(z[ns:, 0], z[ns:, 1], c=vgs_t_np, cmap="coolwarm", marker="^", s=58, alpha=0.92, edgecolors="k", linewidths=0.6, label="Target (Quantum-Si)")
        ax.set_title(title_str)
        ax.set_xlabel("Latent PC-1")
        ax.set_ylabel("Latent PC-2")
        ax.legend(fontsize=8.2, loc="best")
    fig.colorbar(sc1, ax=axes, shrink=0.86, label="Operating Bias $V_{GS}$ [V] (Subthreshold $\\rightarrow$ Saturation)")
    fig.savefig(assets_dir / "fig3_latent_feature_alignment.png", dpi=300)
    plt.close(fig)

    # Figure 4: 5-Method Quantitative Ablation Bar Charts
    fig, axes = plt.subplots(1, 4, figsize=(14.2, 4.1), constrained_layout=True)
    short_names = ["Source\nOnly", "Few-Shot\nFineTune", "MMD", "DANN", "PR-CDAN\n(Ours)"]
    bar_colors = ["#ff7f0e", "#9467bd", "#2ca02c", "#1f77b4", "#d62728"]

    metric_specs = [
        ("log_id_rmse_dec", "$\\log_{10} I_D$ RMSE [dec] $\\downarrow$"),
        ("vth_mae_mv", "$V_{th}$ MAE [mV] $\\downarrow$"),
        ("ion_rel_err_pct", "$I_{on}$ Rel. Error [%] $\\downarrow$"),
        ("carrier_rel_l2_pct", "2D $n(x,y)$ Rel-$L_2$ [%] $\\downarrow$"),
    ]
    for ax, (m_field, ylabel) in zip(axes, metric_specs):
        vals = [r[m_field] for r in results_table]
        bars = ax.bar(short_names, vals, color=bar_colors, edgecolor="black", linewidth=0.7, width=0.62)
        ax.set_title(ylabel)
        ax.tick_params(axis="x", labelsize=8.5)
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                b.get_height() + 0.02 * max(vals),
                f"{v:.2f}" if v < 10 else f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
        ax.set_ylim(0, max(vals) * 1.18)

    fig.suptitle("Sim-to-Real / DD-to-Quantum Domain Adaptation Ablation on Unseen GAA Nanosheets", fontsize=12.5, fontweight="bold")
    fig.savefig(assets_dir / "fig4_ablation_bar_metrics.png", dpi=300)
    plt.close(fig)

    print("\nAll ablation benchmarks, JSON report, and 4 IEEE-grade figures completed!")


if __name__ == "__main__":
    main()

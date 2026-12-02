"""Rigorous Multi-Seed Sim-to-Real / Multi-Fidelity TCAD Domain Adaptation Benchmark:
1. 5-Method Multi-Seed Comparison (Seeds {42, 1024, 2026} -> Mean +/- Std):
   Source-Only PI-FNO, Few-Shot Fine-Tune, Multi-Kernel MMD, Unconditional DANN, PR-CDAN (Ours)
2. Component-Wise Ablation of PR-CDAN (w/o Prior Reweighting, w/o Regime Cond., w/o Wall Prior)
3. Few-Shot WAT Calibration Sample Efficiency Curve (N_WAT in {4, 8, 12, 16})
4. IEEE Transactions-Style 300-DPI Serif Multi-Panel Figure Generation (assets/fig1..fig5)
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
    evaluate_model_on_sweeps,
    generate_domain_datasets,
    pretrain_source_backbone,
    train_method,
)

# IEEE Transactions publication serif typography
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
        "legend.edgecolor": "#cccccc",
        "figure.dpi": 150,
    }
)


def pca_2d(features: np.ndarray) -> np.ndarray:
    """Deterministic 2D SVD-PCA projection."""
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

    print("=" * 78)
    print("  AI4TCAD_Domain_Adaptation: Multi-Seed PR-CDAN Benchmark & Component Study")
    print("=" * 78)

    print("\n[1/5] Generating Source (Classical DD) & Target (Quantum-Silicon) TCAD datasets...")
    data = generate_domain_datasets()
    print(
        f"  Source Labeled D_S      : {len(data['source_ds'])} 2D DD-TCAD field solutions\n"
        f"  Target Unlabeled D_T,u  : {len(data['target_unlabeled_ds'])} unlabeled Quantum-Si configs\n"
        f"  Target Few-Shot D_T,l   : {len(data['target_fewshot_ds'])} sparse WAT reference points\n"
        f"  Held-Out Unseen Devices : {list(data['test_sweeps'].keys())}"
    )

    seeds = [42, 1024, 2026]
    methods = [
        ("source_only", "Source-Only (DD PI-FNO)"),
        ("finetune", "Few-Shot Fine-Tune"),
        ("mmd", "Multi-Kernel MMD"),
        ("dann", "DANN (Unconditional)"),
        ("pr_cdan", "PR-CDAN (Ours)"),
    ]

    print(f"\n[2/5] Pretraining Source PI-FNO & running {len(seeds)}-seed benchmark...")
    base_models = {s: pretrain_source_backbone(data["source_ds"], epochs=75, lr=3e-3, seed=s) for s in seeds}

    seed_records: dict[str, list[dict]] = {k: [] for k, _ in methods}
    seed42_models = {}
    seed42_curves = {}

    for s in seeds:
        for key, _ in methods:
            mdl, _ = train_method(
                key,
                base_models[s],
                data["source_ds"],
                data["target_unlabeled_ds"],
                data["target_fewshot_ds"],
                epochs=85,
                seed=s,
            )
            m, curves = evaluate_model_on_sweeps(key, mdl, data["test_sweeps"])
            seed_records[key].append(asdict(m))
            if s == 42:
                seed42_models[key] = mdl
                seed42_curves[key] = curves

    summary_table = []
    metric_keys = [
        "log_id_rmse_dec",
        "vth_mae_mv",
        "ss_mae_mv_dec",
        "ion_rel_err_pct",
        "psi_rel_l2_pct",
        "carrier_rel_l2_pct",
    ]
    for key, label in methods:
        recs = seed_records[key]
        entry = {"method": key, "label": label}
        for mk in metric_keys:
            arr = np.array([r[mk] for r in recs], dtype=np.float64)
            entry[f"{mk}_mean"] = round(float(np.mean(arr)), 3)
            entry[f"{mk}_std"] = round(float(np.std(arr)), 3)
        summary_table.append(entry)
        print(
            f"  {label:<24s} | log10(Id) RMSE: {entry['log_id_rmse_dec_mean']:.3f}+/-{entry['log_id_rmse_dec_std']:.3f} dec | "
            f"Vth MAE: {entry['vth_mae_mv_mean']:5.1f}+/-{entry['vth_mae_mv_std']:4.1f} mV | "
            f"Ion Err: {entry['ion_rel_err_pct_mean']:5.1f}+/-{entry['ion_rel_err_pct_std']:4.1f}%"
        )

    # ------------------------------------------------------------------
    # [3/5] Component-Wise Ablation of PR-CDAN
    # ------------------------------------------------------------------
    print("\n[3/5] Running Component-Wise Ablation of PR-CDAN...")
    comp_specs = [
        ("dann", "w/o Multilinear Regime Cond. (DANN)"),
        ("pr_cdan_no_prior", "w/o WAT Prior-Shift Weighting"),
        ("pr_cdan_no_wall", "w/o Quantum Wall Physics Prior"),
        ("pr_cdan", "Full PR-CDAN (Ours)"),
    ]
    comp_results = []
    for c_key, c_lbl in comp_specs:
        if c_key in ("dann", "pr_cdan"):
            m_dict = seed_records[c_key][0]
        else:
            c_mdl, _ = train_method(
                c_key,
                base_models[42],
                data["source_ds"],
                data["target_unlabeled_ds"],
                data["target_fewshot_ds"],
                epochs=85,
                seed=42,
            )
            cm, _ = evaluate_model_on_sweeps(c_key, c_mdl, data["test_sweeps"])
            m_dict = asdict(cm)
        comp_results.append(
            {
                "variant": c_lbl,
                "vth_mae_mv": round(m_dict["vth_mae_mv"], 2),
                "ion_rel_err_pct": round(m_dict["ion_rel_err_pct"], 2),
                "carrier_rel_l2_pct": round(m_dict["carrier_rel_l2_pct"], 2),
            }
        )
        print(
            f"  {c_lbl:<36s} -> Vth MAE: {m_dict['vth_mae_mv']:5.2f} mV | Ion Err: {m_dict['ion_rel_err_pct']:5.2f}%"
        )

    # ------------------------------------------------------------------
    # [4/5] Few-Shot WAT Sample Efficiency Study (N_WAT = 4, 8, 12, 16)
    # ------------------------------------------------------------------
    print("\n[4/5] Evaluating Few-Shot Sample Efficiency Curve (N_WAT = 4, 8, 12, 16)...")
    shot_counts = [4, 8, 12, 16]
    pool16 = data["target_pool16_items"]
    sample_eff: dict[str, list[float]] = {"finetune": [], "dann": [], "pr_cdan": []}

    for n_shots in shot_counts:
        sub_ds = DictDataset(pool16[:n_shots])
        for m_key in ("finetune", "dann", "pr_cdan"):
            s_mdl, _ = train_method(
                m_key,
                base_models[42],
                data["source_ds"],
                data["target_unlabeled_ds"],
                sub_ds,
                epochs=80,
                seed=42,
            )
            sm, _ = evaluate_model_on_sweeps(m_key, s_mdl, data["test_sweeps"])
            sample_eff[m_key].append(round(sm.vth_mae_mv, 2))
        print(
            f"  N_WAT={n_shots:2d} -> Vth MAE [mV]: FineTune={sample_eff['finetune'][-1]:.1f}, "
            f"DANN={sample_eff['dann'][-1]:.1f}, PR-CDAN={sample_eff['pr_cdan'][-1]:.1f}"
        )

    report = {
        "seeds": seeds,
        "multi_seed_ablation": summary_table,
        "component_ablation": comp_results,
        "fewshot_sample_efficiency_vth_mae_mv": {
            "n_wat_points": shot_counts,
            **sample_eff,
        },
    }
    (outputs_dir / "pr_cdan_ablation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # [5/5] Generate 5 Publication-Grade 300-DPI IEEE Figures
    # ------------------------------------------------------------------
    print("\n[5/5] Rendering 5 IEEE Transactions-grade 300-DPI figures in assets/ ...")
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
    logn_qm_gt = np.where(si_mask, seed42_curves["pr_cdan"][hero_dev]["logn_on_gt"], np.nan)
    logn_pr_2d = np.where(si_mask, seed42_curves["pr_cdan"][hero_dev]["logn_on_pred"], np.nan)

    # Figure 1: 2D Quantum Dark-Space Carrier Distribution & Vertical Cutline
    fig, axes = plt.subplots(1, 4, figsize=(15.2, 4.1), constrained_layout=True)
    vmin, vmax = 18.2, 20.1
    axes[0].imshow(logn_dd_2d.T, origin="lower", extent=extent, aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
    axes[0].set_title("(a) Source: Classical DD\n(Peaks at $\\mathrm{Si/Oxide}$ Walls)")
    axes[0].set_xlabel("Lateral $x$ [nm]")
    axes[0].set_ylabel("Vertical $y$ [nm]")

    axes[1].imshow(logn_qm_gt.T, origin="lower", extent=extent, aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
    axes[1].set_title("(b) Target GT: Quantum-Si\n(MLDA Quantum Dark Space)")
    axes[1].set_xlabel("Lateral $x$ [nm]")

    im2 = axes[2].imshow(logn_pr_2d.T, origin="lower", extent=extent, aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
    axes[2].set_title("(c) PR-CDAN Prediction\n(Unseen $L_g$=17nm, $t_{si}$=4.8nm)")
    axes[2].set_xlabel("Lateral $x$ [nm]")
    fig.colorbar(im2, ax=axes[:3], shrink=0.88, label="$\\log_{10}(n\\ [\\mathrm{cm}^{-3}])$")

    for ax in axes[:3]:
        ax.axhline(c_cfg.tox_nm, color="white", ls="--", lw=0.9)
        ax.axhline(c_cfg.tox_nm + c_cfg.tsi_nm, color="white", ls="--", lw=0.9)
        ax.grid(False)

    im_idx = c_cfg.nx // 2
    y_nm = np.linspace(0, t_nm, c_cfg.ny)
    si_rows = si_mask[im_idx]
    y_si = y_nm[si_rows]
    axes[3].plot(y_si, logn_dd_2d[im_idx, si_rows], "o--", color="#7f7f7f", lw=1.7, ms=4, label="Source Classical DD")
    axes[3].plot(y_si, np.where(si_mask, seed42_curves["source_only"][hero_dev]["logn_on_pred"], np.nan)[im_idx, si_rows], ":", color="#ff7f0e", lw=2.0, label="Source-Only FNO")
    axes[3].plot(y_si, logn_qm_gt[im_idx, si_rows], "k-", lw=2.4, label="Target Quantum-Si GT")
    axes[3].plot(y_si, logn_pr_2d[im_idx, si_rows], "s-", color="#d62728", lw=2.0, ms=4, label="PR-CDAN (Ours)")
    axes[3].set_title("(d) Mid-Channel Vertical Slice\n(Quantum Centroid Shift)")
    axes[3].set_xlabel("Vertical Position $y$ [nm]")
    axes[3].set_ylabel("$\\log_{10}(n\\ [\\mathrm{cm}^{-3}])$")
    axes[3].legend(fontsize=8.0)

    fig.savefig(assets_dir / "fig1_quantum_darkspace_fields.png", dpi=300)
    plt.close(fig)

    # Figure 2: Sim-to-Real Transfer Curve Comparison
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5), constrained_layout=True)
    vgs = seed42_curves["pr_cdan"][hero_dev]["vgs"]
    id_gt = seed42_curves["pr_cdan"][hero_dev]["id_gt"]
    id_dd_src = np.array([s.id_ua_um for s in dd_samples])

    styles = [
        ("source_only", "Source-Only PI-FNO", "#ff7f0e", "--", "^"),
        ("finetune", "Few-Shot Fine-Tune", "#9467bd", "-.", "v"),
        ("mmd", "Multi-Kernel MMD", "#2ca02c", ":", "d"),
        ("dann", "DANN (Unconditional)", "#1f77b4", "--", "o"),
        ("pr_cdan", "PR-CDAN (Ours)", "#d62728", "-", "s"),
    ]
    for ax_idx, (is_log, tag) in enumerate([(True, "(a) Logarithmic Subthreshold & On-State"), (False, "(b) Linear Saturation Regime")]):
        ax = axes[ax_idx]
        plot_fn = ax.semilogy if is_log else ax.plot
        plot_fn(vgs, id_dd_src, color="#aaaaaa", lw=1.5, ls=":", label="Legacy Source DD")
        plot_fn(vgs, id_gt, "k-", lw=2.6, label="Target Quantum-Silicon GT")
        for key, lbl, col, ls, mk in styles:
            lw = 2.2 if key == "pr_cdan" else 1.5
            ms = 4.4 if key == "pr_cdan" else 3.2
            plot_fn(vgs, seed42_curves[key][hero_dev]["id_pred"], ls=ls, marker=mk, color=col, lw=lw, ms=ms, alpha=0.92, label=lbl)
        ax.set_xlabel("Gate-to-Source Voltage $V_{GS}$ [V]")
        ax.set_ylabel("Drain Current $I_D$ [$\\mu\\mathrm{A}/\\mu\\mathrm{m}$]")
        ax.set_title(f"{tag} ($L_g$=17nm, $t_{{si}}$=4.8nm)")
        ax.legend(fontsize=8.2, loc="lower right" if is_log else "upper left")

    fig.savefig(assets_dir / "fig2_sim2real_iv_ablation.png", dpi=300)
    plt.close(fig)

    # Figure 3: Latent Feature Space Alignment
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3), constrained_layout=True)
    x_src_all = torch.stack([data["source_ds"][i]["x"] for i in range(len(data["source_ds"]))])
    x_tgt_all = torch.stack([data["target_unlabeled_ds"][i]["x"] for i in range(len(data["target_unlabeled_ds"]))])
    vgs_s_np = np.array([float(data["source_ds"][i]["vgs"][0]) for i in range(len(data["source_ds"]))])
    vgs_t_np = np.array([float(data["target_unlabeled_ds"][i]["vgs"][0]) for i in range(len(data["target_unlabeled_ds"]))])

    for ax, (m_key, title_str) in zip(
        axes,
        [
            ("source_only", "(a) Unadapted Source-Only"),
            ("dann", "(b) Unconditional DANN"),
            ("pr_cdan", "(c) PR-CDAN (Multilinear $f \\otimes \\mathbf{g}$)"),
        ],
    ):
        mdl = seed42_models[m_key].eval()
        with torch.no_grad():
            _, _, _, fs = mdl(x_src_all, target_mode=False)
            _, _, _, ft = mdl(x_tgt_all, target_mode=m_key != "source_only")
        z = pca_2d(np.concatenate([fs.numpy(), ft.numpy()], axis=0))
        ns = len(fs)
        sc1 = ax.scatter(z[:ns, 0], z[:ns, 1], c=vgs_s_np, cmap="coolwarm", marker="o", s=44, alpha=0.80, edgecolors="k", linewidths=0.4, label="Source ($\\mathcal{D}_S$: DD)")
        ax.scatter(z[ns:, 0], z[ns:, 1], c=vgs_t_np, cmap="coolwarm", marker="^", s=56, alpha=0.92, edgecolors="k", linewidths=0.6, label="Target ($\\mathcal{D}_T$: Quantum)")
        ax.set_title(title_str)
        ax.set_xlabel("Principal Component 1")
        ax.set_ylabel("Principal Component 2")
        ax.legend(fontsize=8.0, loc="best")
    fig.colorbar(sc1, ax=axes, shrink=0.86, label="Gate Bias $V_{GS}$ [V] (Cutoff $\\rightarrow$ Saturation)")
    fig.savefig(assets_dir / "fig3_latent_feature_alignment.png", dpi=300)
    plt.close(fig)

    # Figure 4: Multi-Seed Quantitative Bar Charts with +/-1 Std Error Bars
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 4.2), constrained_layout=True)
    short_names = ["Source\nOnly", "Few-Shot\nFineTune", "MMD", "DANN", "PR-CDAN\n(Ours)"]
    bar_colors = ["#ff7f0e", "#9467bd", "#2ca02c", "#1f77b4", "#d62728"]

    metric_specs = [
        ("log_id_rmse_dec", "(a) $\\log_{10} I_D$ RMSE [dec] $\\downarrow$"),
        ("vth_mae_mv", "(b) $V_{th}$ MAE [mV] $\\downarrow$"),
        ("ion_rel_err_pct", "(c) $I_{on}$ Rel. Error [%] $\\downarrow$"),
        ("carrier_rel_l2_pct", "(d) 2D $n(x,y)$ Rel-$L_2$ [%] $\\downarrow$"),
    ]
    for ax, (m_field, ylabel) in zip(axes, metric_specs):
        means = [r[f"{m_field}_mean"] for r in summary_table]
        stds = [r[f"{m_field}_std"] for r in summary_table]
        bars = ax.bar(
            short_names, means, yerr=stds, capsize=3.5, color=bar_colors,
            edgecolor="black", linewidth=0.75, width=0.60, error_kw={"elinewidth": 1.1}
        )
        ax.set_title(ylabel)
        ax.tick_params(axis="x", labelsize=8.3)
        top_max = max(m + s for m, s in zip(means, stds))
        for b, m, s in zip(bars, means, stds):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                m + s + 0.025 * top_max,
                f"{m:.2f}" if m < 10 else f"{m:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
            )
        ax.set_ylim(0, top_max * 1.20)

    fig.suptitle(f"Multi-Seed Sim-to-Real / DD-to-Quantum Benchmark (Mean $\\pm$ SD over $N={len(seeds)}$ Seeds)", fontsize=12, fontweight="bold")
    fig.savefig(assets_dir / "fig4_ablation_bar_metrics.png", dpi=300)
    plt.close(fig)

    # Figure 5: Few-Shot WAT Sample Efficiency & PR-CDAN Component Ablation
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3), constrained_layout=True)
    axes[0].plot(shot_counts, sample_eff["finetune"], "v-.", color="#9467bd", lw=2.0, ms=6, label="Few-Shot Fine-Tune")
    axes[0].plot(shot_counts, sample_eff["dann"], "o--", color="#1f77b4", lw=2.0, ms=6, label="Unconditional DANN")
    axes[0].plot(shot_counts, sample_eff["pr_cdan"], "s-", color="#d62728", lw=2.3, ms=6.5, label="PR-CDAN (Ours)")
    axes[0].set_xticks(shot_counts)
    axes[0].set_xlabel("Number of Labeled Target Wafer WAT Points ($N_{\\mathrm{WAT}}$)")
    axes[0].set_ylabel("Unseen Nanosheet $V_{th}$ MAE [mV] $\\downarrow$")
    axes[0].set_title("(a) Few-Shot Calibration Sample Efficiency")
    axes[0].legend()

    c_names = ["w/o Regime\nCond. (DANN)", "w/o WAT Prior\nWeighting", "w/o Quantum\nWall Prior", "Full PR-CDAN\n(Ours)"]
    c_ion = [c["ion_rel_err_pct"] for c in comp_results]
    c_vth = [c["vth_mae_mv"] for c in comp_results]
    x_pos = np.arange(len(c_names))
    w = 0.34
    b1 = axes[1].bar(x_pos - w / 2, c_vth, width=w, color="#1f77b4", edgecolor="k", lw=0.7, label="$V_{th}$ MAE [mV]")
    b2 = axes[1].bar(x_pos + w / 2, c_ion, width=w, color="#d62728", edgecolor="k", lw=0.7, label="$I_{on}$ Rel. Error [%]")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(c_names, fontsize=8.3)
    axes[1].set_ylabel("Prediction Error $\\downarrow$")
    axes[1].set_title("(b) Component-Wise Ablation of PR-CDAN")
    axes[1].legend()
    top_c = max(max(c_vth), max(c_ion))
    for bar_group in (b1, b2):
        for b in bar_group:
            v = b.get_height()
            axes[1].text(b.get_x() + b.get_width() / 2, v + 0.02 * top_c, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8)
    axes[1].set_ylim(0, top_c * 1.22)

    fig.savefig(assets_dir / "fig5_fewshot_and_component_ablation.png", dpi=300)
    plt.close(fig)

    print("\nAll multi-seed benchmarks, component ablations, and 5 IEEE figures completed!")


if __name__ == "__main__":
    main()

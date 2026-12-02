# AI4TCAD_Domain_Adaptation

**Physics-Residual Conditional Domain Adversarial Network (PR-CDAN) for Multi-Fidelity (DD $\rightarrow$ Quantum) & Sim-to-Real Semiconductor TCAD**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/Tests-pytest%20passing-brightgreen.svg)](tests/)

**AI4TCAD-PR-CDAN** addresses a core bottleneck in advanced-node semiconductor modeling: **bridging the Multi-Fidelity and Sim-to-Real gap** between abundant, low-cost **Classical Drift-Diffusion (DD) TCAD** ($\mathcal{D}_S$) and scarce, high-fidelity **Quantum-Confined / Real-Silicon Nanosheet** behavior ($\mathcal{D}_T$).

---

## Method Overview

```mermaid
flowchart LR
    S["Source Domain D_S<br/>Abundant Classical DD-TCAD<br/>(Legacy 24-34nm SiON)"] --> E["Shared 2D PI-FNO<br/>Operator Encoder f"]
    T["Target Domain D_T<br/>Scaled 15-22nm HfO2 GAA<br/>(Quantum MLDA + D_it + R_sd)"] --> E
    E --> G["Soft Semiconductor<br/>Regime Projector g(x)<br/>(Cutoff -> Saturation)"]
    E --> M["Exact Multilinear Map<br/>T = f ⊗ g"]
    G --> M
    M --> D["PR-CDAN Discriminator<br/>+ Prior-Shift & Poisson PDE<br/>Importance Weighting"]
    E --> C["Sim-to-Real Calibration<br/>+ Quantum Dark-Space Head"]
```

### Why Standard DANN / MMD Struggle on TCAD — and How `PR-CDAN` Solves It
1. **Multilinear Operating-Regime Conditioning ($f \otimes \mathbf{g}$)**:
   Unconditional `DANN` and `MMD` align marginal feature distributions $P(f_S) = P(f_T)$, risking **operating-regime confusion** between subthreshold leakage and velocity saturation. `PR-CDAN` projects continuous MOSFET observables onto $K=5$ soft physical regimes $\mathbf{g}(x) \in \Delta^{K-1}$ and aligns the exact multilinear outer product $T_\otimes(f, \mathbf{g}) = f \otimes \mathbf{g}$ via both adversarial GRL and conditional RKHS matching.
2. **WAT Subthreshold Prior-Shift Reweighting**:
   Wafer Acceptance Test (WAT) monitors sample subthreshold leakage far more densely than high-power saturation. `PR-CDAN` estimates regime-prior ratios $p_S(k)/p_T(k)$ online to prevent saturation accuracy collapse.
3. **2D Poisson PDE-Residual Weighting & Quantum Dark-Space Prior**:
   Replaces classification Shannon entropy in CDAN+E with 2D finite-volume **Poisson PDE consistency weights**, paired with an unsupervised **Paasch-Übensee MLDA quantum dark-space boundary prior** at the $\text{Si}/\text{HfO}_2$ walls.

---

## Verified 5-Method Ablation Benchmark

Evaluated on **completely unseen scaled Quantum-Silicon GAA Nanosheets** ($L_g = 15\text{ nm}, t_{\text{si}} = 5.2\text{ nm}$ and $L_g = 17\text{ nm}, t_{\text{si}} = 4.8\text{ nm}$) using 54 Source DD-TCAD runs + only **8 sparse Target WAT calibration points** (see [`outputs/pr_cdan_ablation_report.json`](outputs/pr_cdan_ablation_report.json)):

| Method | $\log_{10} I_D$ RMSE [dec] $\downarrow$ | $V_{th}$ MAE [mV] $\downarrow$ | $I_{\text{on}}$ Rel. Error [%] $\downarrow$ | 2D $n(x,y)$ Rel-$L_2$ [%] $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: |
| **Source-Only (Classical DD PI-FNO)** | `1.761` | `158.4` | `137.3%` | `20.53%` |
| **Few-Shot Fine-Tune** | `0.549` | `14.0` | `10.9%` | `20.45%` |
| **Unconditional DANN (GRL)** | `0.435` | `16.3` | `11.1%` | `15.96%` |
| **Multi-Kernel MMD + Few-Shot** | **0.289** | `8.3` | `10.4%` | `15.84%` |
| **`PR-CDAN (Ours)`** | `0.307` | **`6.6 mV`** | **`3.8%`** | **`15.71%`** |

---

## Visual Results

### 1. 2D Classical DD vs. Quantum MLDA Dark-Space Electron Density & Vertical Cutline
![Quantum Dark-Space Carrier Fields](assets/fig1_quantum_darkspace_fields.png)

### 2. Unseen Scaled Quantum Nanosheet ($L_g=17\text{ nm}, t_{\text{si}}=4.8\text{ nm}$) $I_D\text{-}V_{GS}$ Transfer Curves
![Sim-to-Real Transfer Curve Ablation](assets/fig2_sim2real_iv_ablation.png)

### 3. Latent Feature Space Alignment Across Semiconductor Operating Regimes
![Latent PCA Alignment](assets/fig3_latent_feature_alignment.png)

### 4. Quantitative 5-Method Sim-to-Real Ablation Summary
![Ablation Bar Charts](assets/fig4_ablation_bar_metrics.png)

---

## Commercial TCAD Sim-to-Real Decks (`tcad_decks/`)
- [`tcad_decks/sentaurus/source_classical_dd_des.cmd`](tcad_decks/sentaurus/source_classical_dd_des.cmd) — **Synopsys SDevice Source Domain**: Fast Classical Poisson + Drift-Diffusion (`PhuMob` + `HighFieldSaturation`).
- [`tcad_decks/sentaurus/target_quantum_silicon_des.cmd`](tcad_decks/sentaurus/target_quantum_silicon_des.cmd) — **Synopsys SDevice Target Domain**: Density-Gradient Quantum Confinement (`eQuantumPotential`) + $\text{Si}/\text{HfO}_2$ Interface Traps (`Conc=1.8e12`) + Lombardi Surface Mobility + Parasitic S/D Resistance.
- [`tcad_decks/silvaco/target_quantum_atlas.in`](tcad_decks/silvaco/target_quantum_atlas.in) — **Silvaco Atlas Target Domain**: Bohm Quantum Potential (`bqp.n`) + `inttrap` + `contact resist`.

---

## Quickstart

```bash
git clone https://github.com/ylim33/AI4TCAD_Domain_Adaptation.git
cd AI4TCAD_Domain_Adaptation
pip install -r requirements.txt

# Run unit tests (Quantum MLDA physics, GRL sign check, MMD/DANN/PR-CDAN)
pytest -v

# Reproduce the full 5-method ablation benchmark & generate all 4 figures
python scripts/run_ablation_benchmark.py
```

## License

Released under the [MIT License](LICENSE).

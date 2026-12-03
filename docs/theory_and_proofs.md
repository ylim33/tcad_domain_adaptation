# Theoretical Formulation & Domain-Adaptation Analysis

This document presents the mathematical foundations of **Physics-Residual Conditional Domain Adversarial Networks (PR-CDAN)** for multi-fidelity ($\text{Classical DD} \rightarrow \text{Quantum-Confined}$) and Sim-to-Real semiconductor TCAD operator learning.

---

## 1. Multi-Fidelity Semiconductor Physics Formulation

### 1.1 Source Domain $\mathcal{D}_S$: Classical Drift–Diffusion (DD)
In the source domain $\mathcal{D}_S$ (abundant low-cost TCAD simulations on nominal gate stacks), electron density follows classical local Boltzmann statistics:

$$n_{\text{DD}}(x, y) = n_i \exp\!\left(\frac{\psi(x, y) - \phi_n(x, y)}{V_T}\right), \qquad (x, y) \in \Omega_{\text{Si}}.$$

Under strong positive gate bias, $n_{\text{DD}}(x, y)$ attains its global maximum directly on the $\text{Si}/\text{Oxide}$ boundary ($y \in \{t_{\text{ox}}, t_{\text{ox}} + t_{\text{si}}\}$), neglecting wave-function boundary conditions and size quantization.

### 1.2 Target Domain $\mathcal{D}_T$: Quantum Confinement & Fab Non-Idealities
In sub-7 nm Silicon nanosheets, strong vertical confinement between high-barrier $\text{HfO}_2$ walls induces two primary quantum-mechanical effects modeled via the **Paasch–Übensee Modified Local Density Approximation (MLDA)** alongside physical silicon parasitics:

1. **Quantum Dark-Space Envelope**: Vanishing of the envelope wave-function at dielectric interfaces suppresses carrier density within the thermal de Broglie wavelength $\lambda_{\text{th}} = \hbar / \sqrt{2 m^* k_B T} \approx 1.65\text{ nm}$:
   $$g_{\text{QM}}(y) = \left[1 - \exp\!\left(-\frac{(y - y_{\text{bot}})^2}{\lambda_{\text{th}}^2}\right)\right] \left[1 - \exp\!\left(-\frac{(y_{\text{top}} - y)^2}{\lambda_{\text{th}}^2}\right)\right].$$
2. **Ground-State Subband Quantization Shift**: Confinement in a quantum well of thickness $t_{\text{si}}$ raises the lowest conduction subband energy by
   $$\Delta E_0(t_{\text{si}}) = \frac{\hbar^2 \pi^2}{2 m^* t_{\text{si}}^2}, \qquad \Delta V_{\text{QM}}(t_{\text{si}}) = \frac{\Delta E_0(t_{\text{si}})}{q} \propto t_{\text{si}}^{-2},$$
   producing a thickness-dependent threshold voltage shift $\Delta V_{th} > 0$ and effective oxide capacitance degradation due to inversion-charge centroid displacement.
3. **Interface Traps & Series Resistance**: Acceptor-like $\text{Si}/\text{HfO}_2$ interface states $D_{it}$ degrade subthreshold electrostatic coupling via $\alpha_{\text{it}} = (1 + q^2 D_{it}/C_{\text{ox}})^{-1}$, while source/drain contact resistance $R_{sd}$ introduces self-consistent internal bias drops $V_{DS,\text{int}} = V_{DS} - I_D R_{sd}$.

---

## 2. Why Unconditional Domain Alignment (`MMD` / `DANN`) Suffers Regime Confusion

Let $f = E_\theta(\mathbf{a}) \in \mathbb{R}^{d_f}$ be the latent operator representation extracted by the 2D Fourier Neural Operator backbone. Standard domain-invariant methods minimize marginal divergence $d_{\mathcal{H}}\big(P_S(f), P_T(f)\big)$.

In semiconductor characterization, two structural shifts occur simultaneously:
- **Covariate Shift ($P_S(\mathbf{a}) \neq P_T(\mathbf{a})$)**: Scaling from legacy nodes ($L_g \in [24, 34]\text{ nm}$, $\text{SiON}$) to advanced nodes ($L_g \in [15, 22]\text{ nm}$, $\text{HfO}_2$).
- **Operating-Regime Prior Shift ($P_S(k) \neq P_T(k)$)**: Target Wafer Acceptance Test (WAT) monitors heavily oversample subthreshold leakage biases ($V_{GS} \ll V_{th}$) compared to high-power saturation biases ($V_{GS} \approx V_{DD}$).

Minimizing unconditional marginal divergence $d_{\mathcal{H}}(P_S(f), P_T(f))$ under $P_S(k) \neq P_T(k)$ forces high-bias target saturation representations toward mid-bias source representations—a classic instance of **mode/regime confusion** (Zhao et al., ICML 2019).

---

## 3. Physics-Residual Conditional Domain Adversarial Network (`PR-CDAN`)

### 3.1 Soft Operating-Regime Projection
To extend Conditional Adversarial Domain Adaptation (Long et al., NeurIPS 2018) from discrete $C$-way classification to continuous PDE operator regression, we project the shared base electrostatic inversion state $\widehat{\log_{10} I}_{D,\text{base}}$, gate bias $V_{GS}$, and confinement thickness $t_{\text{si}}$ onto $K = 5$ canonical semiconductor operating regimes (`Cutoff`, `Subthreshold`, `Near-Vth`, `Linear`, `Velocity-Saturation`) via Gaussian radial anchors $\{\mu_k\}_{k=1}^K$:

$$g_k(\mathbf{a}) = \frac{\exp\!\big(-(z(\mathbf{a}) - \mu_k)^2 / (2\sigma^2)\big)}{\sum_{j=1}^K \exp\!\big(-(z(\mathbf{a}) - \mu_j)^2 / (2\sigma^2)\big)}, \qquad \mathbf{g}(\mathbf{a}) \in \Delta^{K-1}.$$

### 3.2 Exact Multilinear Outer-Product Alignment
Rather than concatenating $[f; \mathbf{g}]$ (which fails to capture multiplicative cross-covariance), `PR-CDAN` maps $(f, \mathbf{g})$ into the tensor product space via the exact multilinear map:

$$T_\otimes(f, \mathbf{g}) = f \otimes \mathbf{g} \in \mathbb{R}^{d_f \times K}.$$

By Theorem 1 of Long et al. (2018), aligning the expectation of $f \otimes \mathbf{g}$ in a Reproducing Kernel Hilbert Space (RKHS) or via a domain discriminator $D_\psi(f \otimes \mathbf{g})$ aligns the joint conditional structure $(f, \mathbf{g})$ across domains without mixing distinct operating regimes. `PR-CDAN` combines minimax adversarial alignment (via a Gradient Reversal Layer) with conditional multi-kernel RKHS matching on $f \otimes \mathbf{g}$.

### 3.3 Prior-Shift Importance Weighting & Physics-Residual Conditioning
To eliminate WAT subthreshold sampling bias and suppress physically inconsistent predictions during adversarial alignment, each sample receives composite weight

$$w(\mathbf{a}) = w_{\text{prior}}(\mathbf{a}) \cdot \Big(1 + e^{-H(\mathbf{g}(\mathbf{a}))}\Big) \cdot \Big(1 + e^{-\gamma \mathcal{R}_{\text{Poisson}}(\hat{\psi}, \hat{n})}\Big),$$

where $w_{\text{prior}}(\mathbf{a}_T) = \sum_{k=1}^K g_k(\mathbf{a}_T) \frac{\hat{p}_S(k)}{\hat{p}_T(k)}$ corrects regime-prior discrepancy, $H(\mathbf{g}) = -\sum_k g_k \ln g_k$ measures regime-boundary ambiguity, and $\mathcal{R}_{\text{Poisson}}$ is the dimensionless 2D finite-volume Gauss's law residual.

---

## 4. Submodular Active Wafer Probing & Weighted Split Conformal UQ

### 4.1 Submodular Facility-Location Active Probing
Given a strict fab probe budget $|S| \le K$ over an unlabeled candidate wafer pool $\mathcal{D}_{T,u}$, naive epistemic greedy selection clusters probes in a single high-variance corner, while linear D-optimal design places probes exclusively at $\{0, V_{DD}\}$ boundaries and misses the curved threshold rollover knee. We maximize the monotone submodular **Physics-Weighted Facility-Location** objective:

$$\max_{|S| \le K} F(S) = \sum_{j=1}^{|\mathcal{D}_{T,u}|} w_{\text{phys}}(\mathbf{a}_j) \max_{i \in S} \exp\!\left(-\frac{\|\mathbf{z}_j - \mathbf{z}_i\|_2^2}{2\ell^2}\right),$$

which admits a provable $(1 - 1/e)$-optimal greedy approximation (Nemhauser et al., 1978) and places probes at uncertainty-weighted interior medoids spanning both geometry $(L_g, t_{\text{si}})$ and bias regimes.

### 4.2 Covariate-Shift Split Conformal Prediction
Following Tibshirani et al. (NeurIPS 2019), given an independent calibration set $\{(\mathbf{a}_i, y_i)\}_{i=1}^{n_c}$ with ensemble mean $\hat{\mu}(\mathbf{a}_i)$ and epistemic scale $\hat{\sigma}(\mathbf{a}_i)$, we compute normalized nonconformity scores $s_i = |y_i - \hat{\mu}(\mathbf{a}_i)| / \max(\hat{\sigma}(\mathbf{a}_i), \sigma_0)$ weighted by latent kernel similarity $w(\mathbf{a}_i)$ to the target test manifold, yielding finite-sample valid $1 - \alpha$ prediction intervals $\hat{C}(\mathbf{a}) = [\hat{\mu}(\mathbf{a}) - \hat{q}_{1-\alpha}\hat{\sigma}(\mathbf{a}),\; \hat{\mu}(\mathbf{a}) + \hat{q}_{1-\alpha}\hat{\sigma}(\mathbf{a})]$.

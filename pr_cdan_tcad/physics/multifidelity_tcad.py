"""Dual-Fidelity 2D Semiconductor TCAD Solver for Domain Adaptation Benchmarks.

Source Domain (D_S - Classical Drift-Diffusion):
  - Fast 2D Poisson + Scharfetter-Gummel Drift-Diffusion
  - Classical Boltzmann/Maxwell statistics (carrier peak at Si/HfO2 wall)
  - Ideal oxide interface (D_it = 0) and zero contact series resistance (R_sd = 0)

Target Domain (D_T - Quantum-Confined + Real Silicon Non-Idealities):
  - Paasch-Ubensee Modified Local Density Approximation (MLDA) Quantum Confinement:
      * Wave-function vanishing at Si/HfO2 walls (Quantum Dark Space, lambda_th ~ 1.65 nm)
      * Size-quantization 1st subband energy shift dE_0 = hbar^2 * pi^2 / (2 * m* * t_si^2)
  - Si/HfO2 interface trap density D_it (~3.5e12 cm^-2 eV^-1) stretching gate control
  - Surface-roughness mobility degradation + parasitic S/D series resistance R_sd
"""

from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.special import erfc

# Physical constants (SI)
Q_E = 1.602176634e-19
K_B = 1.380649e-23
EPS_0 = 8.8541878128e-12
HBAR = 1.054571817e-34
M_0 = 9.1093837015e-31
T_K = 300.0
V_T = K_B * T_K / Q_E  # ~0.025852 V


def bernoulli(x: np.ndarray | float) -> np.ndarray:
    """Overflow-safe Bernoulli function B(x) = x / (exp(x) - 1)."""
    xa = np.asarray(x, dtype=np.float64)
    out = np.empty_like(xa)
    small = np.abs(xa) < 1e-4
    pos = xa > 50.0
    neg = xa < -50.0
    mid = ~(small | pos | neg)

    xs = xa[small]
    out[small] = 1.0 - 0.5 * xs + (xs ** 2) / 12.0 - (xs ** 4) / 720.0
    out[pos] = xa[pos] * np.exp(-xa[pos])
    out[neg] = -xa[neg]
    xm = xa[mid]
    out[mid] = xm / np.expm1(xm)
    return out


@dataclass(frozen=True)
class DeviceConfig:
    """2D GAA Nanosheet n-MOSFET structural configuration."""

    lg_nm: float = 20.0
    tsi_nm: float = 5.5
    tox_nm: float = 1.8
    lsd_nm: float = 11.0
    nsd_cm3: float = 1.0e20
    nch_cm3: float = 1.0e16
    nx: int = 44
    ny: int = 24


@dataclass
class TCADFieldSample:
    """Solved 2D physical fields and terminal current for a single (device, bias, domain)."""

    domain: str               # "source_dd" or "target_quantum"
    config: DeviceConfig
    vgs: float
    vds: float
    psi: np.ndarray           # (nx, ny) Electrostatic potential [V]
    n: np.ndarray             # (nx, ny) Electron density [m^-3]
    si_mask: np.ndarray       # (nx, ny) bool
    eps_rel: np.ndarray       # (nx, ny)
    n_net: np.ndarray         # (nx, ny) [m^-3]
    dx: float
    dy: float
    id_ua_um: float           # Terminal drain current [uA/um]


@dataclass
class FoMMetrics:
    """Extracted MOSFET Figures of Merit from an Id-Vgs curve."""

    vth_v: float
    ss_mv_dec: float
    ion_ua_um: float
    ioff_ua_um: float
    ion_ioff: float


def compute_fom_metrics(vgs: np.ndarray, id_ua_um: np.ndarray, ith: float = 1.0) -> FoMMetrics:
    """Extract Vth, SS, Ion, Ioff, and Ion/Ioff from a transfer sweep."""
    log_i = np.log10(np.maximum(id_ua_um, 1e-18))
    tgt = np.log10(ith)
    vth = float(np.interp(tgt, log_i, vgs))
    dv = np.diff(vgs)
    dlog = np.diff(log_i)
    sub = (vgs[:-1] < vth) & (dlog > 1e-6)
    ss = float(np.min((dv[sub] / dlog[sub]) * 1000.0)) if np.any(sub) else 75.0
    ion = float(id_ua_um[-1])
    ioff = float(id_ua_um[0])
    return FoMMetrics(
        vth_v=vth,
        ss_mv_dec=ss,
        ion_ua_um=ion,
        ioff_ua_um=ioff,
        ion_ioff=ion / max(ioff, 1e-18),
    )


class DualFidelityTCADSolver:
    """Solves either Source (Classical DD) or Target (Quantum MLDA + Silicon Non-Ideal) TCAD."""

    def __init__(
        self,
        config: DeviceConfig,
        domain: str = "source_dd",
        dit_cm2_ev: float = 1.8e12,
        rsd_ohm_um: float = 115.0,
    ):
        if domain not in ("source_dd", "target_quantum"):
            raise ValueError(f"Unknown domain: {domain}")
        self.cfg = config
        self.domain = domain
        self.is_quantum = domain == "target_quantum"
        self.dit_cm2_ev = dit_cm2_ev if self.is_quantum else 0.0
        self.rsd_ohm_um = rsd_ohm_um if self.is_quantum else 0.0

        # Material constants: Source = Legacy SiON/Al2O3 node (eps_ox=9.0), Target = Scaled High-k HfO2 (eps_ox=22.0)
        self.ni = 1.0e16
        self.eps_si_r = 11.7
        self.eps_ox_r = 22.0 if self.is_quantum else 9.0
        self.mu0 = 0.032 if self.is_quantum else 0.046  # Surface roughness scattering in real Si
        self.vsat = 0.92e5 if self.is_quantum else 1.07e5
        self.phi_ms = 0.01

        self._build_grid_and_operators()

    def _build_grid_and_operators(self) -> None:
        c = self.cfg
        lg = c.lg_nm * 1e-9
        tsi = c.tsi_nm * 1e-9
        tox = c.tox_nm * 1e-9
        lsd = c.lsd_nm * 1e-9
        self.l_tot = 2.0 * lsd + lg
        self.t_tot = 2.0 * tox + tsi

        self.x = np.linspace(0.0, self.l_tot, c.nx)
        self.y = np.linspace(0.0, self.t_tot, c.ny)
        self.dx = self.x[1] - self.x[0]
        self.dy = self.y[1] - self.y[0]
        self.X, self.Y = np.meshgrid(self.x, self.y, indexing="ij")

        self.si_mask = (self.Y >= tox - 1e-15) & (self.Y <= tox + tsi + 1e-15)
        self.eps_rel = np.where(self.si_mask, self.eps_si_r, self.eps_ox_r)
        self.eps = self.eps_rel * EPS_0

        gate_x = (self.x >= lsd - 1e-15) & (self.x <= lsd + lg + 1e-15)
        self.gate_mask = np.zeros((c.nx, c.ny), dtype=bool)
        self.gate_mask[gate_x, 0] = True
        self.gate_mask[gate_x, -1] = True

        self.src_mask = np.zeros((c.nx, c.ny), dtype=bool)
        self.src_mask[0, :] = self.si_mask[0, :]
        self.drn_mask = np.zeros((c.nx, c.ny), dtype=bool)
        self.drn_mask[-1, :] = self.si_mask[-1, :]
        self.dir_mask = self.gate_mask | self.src_mask | self.drn_mask

        # Gaussian S/D doping
        nsd = c.nsd_cm3 * 1e6
        nch = c.nch_cm3 * 1e6
        sig = 2.1e-9
        nd_s = 0.5 * nsd * erfc((self.X - lsd) / (np.sqrt(2.0) * sig))
        nd_d = 0.5 * nsd * erfc((lsd + lg - self.X) / (np.sqrt(2.0) * sig))
        self.n_net = np.where(self.si_mask, np.clip(nd_s + nd_d, 0.0, nsd) - nch, 0.0)

        # Quantum MLDA envelope g_QM(y) and 1st subband shift dV_sub
        if self.is_quantum:
            m_eff = 0.19 * M_0
            # Thermal de Broglie wavelength in Si (~1.65 nm at 300 K)
            lam_th = HBAR / np.sqrt(2.0 * m_eff * K_B * T_K)
            d_bot = np.maximum(self.Y - tox, 0.0)
            d_top = np.maximum((tox + tsi) - self.Y, 0.0)
            # Smoothly suppress quantum wall boundary near heavily doped degenerate contacts
            ch_weight = np.exp(-((np.maximum(self.n_net, 0.0) / (0.35 * nsd)) ** 2))
            wall_env = (1.0 - np.exp(-((d_bot / lam_th) ** 2) - 0.04)) * (
                1.0 - np.exp(-((d_top / lam_th) ** 2) - 0.04)
            )
            self.qm_env = np.where(
                self.si_mask,
                (1.0 - ch_weight) + ch_weight * wall_env,
                0.0,
            )
            # Ground-state confinement shift dE_0 / q = hbar^2 * pi^2 / (2 * q * m* * t_si^2)
            dv_sub_0 = (HBAR ** 2) * (np.pi ** 2) / (2.0 * Q_E * m_eff * (tsi ** 2))
            self.dv_qm = ch_weight * dv_sub_0
        else:
            self.qm_env = np.where(self.si_mask, 1.0, 0.0)
            self.dv_qm = np.zeros_like(self.X)

        # Interface trap stretch-out factor alpha_it = 1 / (1 + q*D_it / C_ox)
        c_ox = (self.eps_ox_r * EPS_0) / tox  # F/m^2
        c_it = Q_E * (self.dit_cm2_ev * 1e4)  # D_it [cm^-2 eV^-1] -> [m^-2 V^-1] * q = F/m^2
        self.gate_coupling = 1.0 / (1.0 + c_it / c_ox)

        # Assemble FVM Poisson matrix
        nx, ny = c.nx, c.ny
        eps_x = 2.0 * self.eps[:-1, :] * self.eps[1:, :] / (self.eps[:-1, :] + self.eps[1:, :])
        eps_y = 2.0 * self.eps[:, :-1] * self.eps[:, 1:] / (self.eps[:, :-1] + self.eps[:, 1:])

        wx = np.full(nx, self.dx)
        wx[0] = wx[-1] = 0.5 * self.dx
        wy = np.full(ny, self.dy)
        wy[0] = wy[-1] = 0.5 * self.dy
        self.cell_area = np.outer(wx, wy)

        rows, cols, vals = [], [], []
        for i in range(nx):
            for j in range(ny):
                idx = i * ny + j
                if self.dir_mask[i, j]:
                    rows.append(idx)
                    cols.append(idx)
                    vals.append(1.0)
                    continue
                diag = 0.0
                if i > 0:
                    w = eps_x[i - 1, j] * wy[j] / self.dx
                    rows.append(idx); cols.append((i - 1) * ny + j); vals.append(-w); diag += w
                if i < nx - 1:
                    w = eps_x[i, j] * wy[j] / self.dx
                    rows.append(idx); cols.append((i + 1) * ny + j); vals.append(-w); diag += w
                if j > 0:
                    w = eps_y[i, j - 1] * wx[i] / self.dy
                    rows.append(idx); cols.append(i * ny + j - 1); vals.append(-w); diag += w
                if j < ny - 1:
                    w = eps_y[i, j] * wx[i] / self.dy
                    rows.append(idx); cols.append(i * ny + j + 1); vals.append(-w); diag += w
                rows.append(idx); cols.append(idx); vals.append(diag)

        self.L_poisson = sp.csr_matrix((vals, (rows, cols)), shape=(nx * ny, nx * ny))
        self.si_indices = np.argwhere(self.si_mask)
        self.si_map = np.full((nx, ny), -1, dtype=np.int32)
        for k, (i, j) in enumerate(self.si_indices):
            self.si_map[i, j] = k

    def _solve_internal_bias(
        self, vgs_int: float, vds_int: float, psi_init: np.ndarray | None = None, phi_init: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Solve 2D coupled Poisson + SG continuity at internal electrode voltages."""
        nx, ny = self.cfg.nx, self.cfg.ny
        n0 = 0.5 * (self.n_net + np.sqrt(self.n_net ** 2 + 4.0 * self.ni ** 2))
        psi_bi = V_T * np.log(np.maximum(n0, 1e-30) / self.ni)

        # Effective gate potential accounting for interface trap stretch-out around flatband
        v_gate_eff = self.gate_coupling * vgs_int - self.phi_ms
        psi_bc = np.zeros((nx, ny), dtype=np.float64)
        psi_bc[self.gate_mask] = v_gate_eff
        psi_bc[self.src_mask] = psi_bi[self.src_mask]
        psi_bc[self.drn_mask] = psi_bi[self.drn_mask] + vds_int

        if psi_init is None or phi_init is None:
            phi_n = vds_int * (self.X / self.l_tot)
            psi = np.where(self.si_mask, psi_bi + phi_n, v_gate_eff)
        else:
            psi = psi_init.copy()
            phi_n = phi_init.copy()

        si_flat = self.si_mask.ravel()
        dir_flat = self.dir_mask.ravel()
        free_si = si_flat & (~dir_flat)
        area_flat = self.cell_area.ravel()
        nnet_flat = self.n_net.ravel()
        qmenv_flat = self.qm_env.ravel()
        dvqm_flat = self.dv_qm.ravel()
        bc_flat = psi_bc.ravel()

        n_full = n0.copy()
        id_val = 1e-20

        for it in range(28):
            # 1. Nonlinear Poisson (with MLDA quantum carrier density in Target domain)
            psi_vec = psi.ravel().copy()
            psi_vec[dir_flat] = bc_flat[dir_flat]
            phi_flat = phi_n.ravel()

            for _ in range(20):
                arg_n = np.clip((psi_vec - phi_flat - dvqm_flat) / V_T, -60.0, 60.0)
                arg_p = np.clip(-psi_vec / V_T, -60.0, 60.0)
                n_v = np.where(si_flat, qmenv_flat * self.ni * np.exp(arg_n), 0.0)
                p_v = np.where(si_flat, self.ni * np.exp(arg_p), 0.0)

                rhs = Q_E * area_flat * (p_v - n_v + nnet_flat)
                res = self.L_poisson @ psi_vec - np.where(free_si, rhs, 0.0)
                res[dir_flat] = psi_vec[dir_flat] - bc_flat[dir_flat]

                dd = np.where(free_si, Q_E * area_flat * (p_v + n_v) / V_T, 0.0)
                delta = spla.spsolve(self.L_poisson + sp.diags(dd, format="csr"), -res)
                mstep = np.max(np.abs(delta))
                if mstep > 6.0 * V_T:
                    delta *= (6.0 * V_T) / mstep
                psi_vec += delta
                if mstep < 1e-7:
                    break

            psi_new = psi_vec.reshape((nx, ny))
            diff = float(np.max(np.abs(psi_new - psi)))
            psi = psi_new if it == 0 else (0.35 * psi + 0.65 * psi_new)

            # 2. Effective quantum-corrected potential psi_eff = psi - dv_qm + V_T*ln(qm_env)
            psi_eff = psi - self.dv_qm + V_T * np.log(np.maximum(self.qm_env, 1e-6))

            # Scharfetter-Gummel continuity on Silicon sub-mesh
            n_si = len(self.si_indices)
            rows, cols, vals = [], [], []
            rhs_n = np.zeros(n_si, dtype=np.float64)

            for k, (i, j) in enumerate(self.si_indices):
                if self.src_mask[i, j] or self.drn_mask[i, j]:
                    rows.append(k); cols.append(k); vals.append(1.0)
                    rhs_n[k] = n0[i, j] * self.qm_env[i, j]
                    continue
                diag = 0.0
                for ni_i, nj_j, dist, wid in (
                    (i - 1, j, self.dx, self.dy),
                    (i + 1, j, self.dx, self.dy),
                    (i, j - 1, self.dy, self.dx),
                    (i, j + 1, self.dy, self.dx),
                ):
                    if 0 <= ni_i < nx and 0 <= nj_j < ny and self.si_mask[ni_i, nj_j]:
                        kn = self.si_map[ni_i, nj_j]
                        dp = psi_eff[ni_i, nj_j] - psi_eff[i, j]
                        du = dp / V_T
                        ef = abs(psi[ni_i, nj_j] - psi[i, j]) / dist
                        mu = self.mu0 / np.sqrt(1.0 + (self.mu0 * ef / self.vsat) ** 2)
                        c_edge = (mu * V_T * wid) / dist
                        diag += c_edge * float(bernoulli(-du))
                        rows.append(k); cols.append(kn); vals.append(-c_edge * float(bernoulli(du)))
                rows.append(k); cols.append(k); vals.append(diag)

            n_sub = np.maximum(spla.spsolve(sp.csr_matrix((vals, (rows, cols)), shape=(n_si, n_si)), rhs_n), 1e-10)
            n_full = np.zeros((nx, ny), dtype=np.float64)
            for k, (i, j) in enumerate(self.si_indices):
                n_full[i, j] = n_sub[k]

            # Mid-channel Scharfetter-Gummel drain current [uA/um]
            im = nx // 2
            id_acc = 0.0
            for j in range(ny):
                if self.si_mask[im, j] and self.si_mask[im + 1, j]:
                    dp = psi_eff[im + 1, j] - psi_eff[im, j]
                    du = dp / V_T
                    ef = abs(psi[im + 1, j] - psi[im, j]) / self.dx
                    mu = self.mu0 / np.sqrt(1.0 + (self.mu0 * ef / self.vsat) ** 2)
                    jx = (Q_E * mu * V_T / self.dx) * (
                        n_full[im + 1, j] * float(bernoulli(du)) - n_full[im, j] * float(bernoulli(-du))
                    )
                    id_acc += -jx * self.dy
            id_val = max(float(id_acc), 1e-18)

            phi_new = np.where(
                self.si_mask,
                psi_eff - V_T * np.log(np.maximum(n_full, 1e-10) / self.ni),
                phi_n,
            )
            phi_n = 0.35 * phi_n + 0.65 * phi_new
            if it >= 3 and diff < 1.5e-5:
                break

        return psi, n_full, phi_n, id_val

    def solve(
        self,
        vgs: float,
        vds: float,
        prev: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[TCADFieldSample, tuple[np.ndarray, np.ndarray]]:
        """Solve bias point (including self-consistent S/D series resistance in Target domain)."""
        psi_init, phi_init = prev if prev is not None else (None, None)
        psi, n_full, phi_n, id_ua_um = self._solve_internal_bias(vgs, vds, psi_init, phi_init)

        # Self-consistent S/D parasitic series resistance R_sd [Ohm*um] voltage drop:
        # Id [uA/um] * R_sd [Ohm*um] * 1e-6 = V_drop [V]
        if self.rsd_ohm_um > 0.0 and id_ua_um > 1.0:
            for _ in range(3):
                v_drop_tot = min(id_ua_um * self.rsd_ohm_um * 1e-6, 0.45 * vds)
                vgs_int = max(vgs - 0.5 * v_drop_tot, 0.0)
                vds_int = max(vds - v_drop_tot, 1e-3)
                psi, n_full, phi_n, id_new = self._solve_internal_bias(vgs_int, vds_int, psi, phi_n)
                id_ua_um = 0.5 * id_ua_um + 0.5 * id_new

        sample = TCADFieldSample(
            domain=self.domain,
            config=self.cfg,
            vgs=vgs,
            vds=vds,
            psi=psi,
            n=n_full,
            si_mask=self.si_mask,
            eps_rel=self.eps_rel,
            n_net=self.n_net,
            dx=self.dx,
            dy=self.dy,
            id_ua_um=id_ua_um,
        )
        return sample, (psi, phi_n)

    def sweep_vgs(self, vgs_list: np.ndarray | list[float], vds: float = 0.70) -> list[TCADFieldSample]:
        """Run warm-started Id-Vgs transfer sweep."""
        out: list[TCADFieldSample] = []
        state = None
        for vg in vgs_list:
            s, state = self.solve(float(vg), float(vds), prev=state)
            out.append(s)
        return out

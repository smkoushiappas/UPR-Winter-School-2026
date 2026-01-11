#!/usr/bin/env python3
"""
friedmann_masterclass.py

A single, polished Python script for a ~90-minute hands-on master class on the Friedmann equation.
It implements:

1) H(a), H(z) via E(a)=H/H0
2) t(a) from dt/da = 1/(aH(a)) and a(t) visualization
3) deceleration parameter q(a) and acceleration transition redshift
4) distances: chi(z), dL(z), dA(z)
5) simple "what-if" modifications: curvature Omega_k and constant-w dark energy
6) optional capstone scan: find Omega_m giving acceleration onset near z ~ 0.7

Outputs plots to ./outputs/ by default.

Requires: numpy, matplotlib, scipy

Example:
  python friedmann.py --Omega_m 0.3 --Omega_L 0.7
  python friedmann.py --w -0.9
  python friedmann.py --Omega_k 0.02 --enforce-closure
  python friedmann.py --capstone-scan
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid


# ---------- Constants ----------
C_KM_S = 299_792.458
MPC_KM = 3.085677581e19  # km
GYR_S = 3.15576e16       # s


@dataclass(frozen=True)
class CosmoParams:
    H0_km_s_Mpc: float = 70.0
    Omega_m: float = 0.30
    Omega_L: float = 0.70
    Omega_r: float = 0.0
    Omega_k: float = 0.0
    w: float = -1.0  # constant-w dark energy

    @property
    def H0_SI(self) -> float:
        # H0 (km/s/Mpc) -> 1/s : (km/s)/(Mpc in km)
        return self.H0_km_s_Mpc / MPC_KM

    @property
    def H0_Gyr(self) -> float:
        return self.H0_SI * GYR_S


# ---------- Core cosmology functions ----------
def E_of_a(a: np.ndarray, p: CosmoParams) -> np.ndarray:
    """Dimensionless expansion rate E(a)=H(a)/H0."""
    a = np.asarray(a)
    Omega_DE = p.Omega_L
    return np.sqrt(
        p.Omega_r * a**(-4) +
        p.Omega_m * a**(-3) +
        p.Omega_k * a**(-2) +
        Omega_DE * a**(-3 * (1 + p.w))
    )


def E_of_z(z: np.ndarray, p: CosmoParams) -> np.ndarray:
    a = 1.0 / (1.0 + np.asarray(z))
    return E_of_a(a, p)


def q_of_a(a: np.ndarray, p: CosmoParams) -> np.ndarray:
    """
    Deceleration parameter q(a) = - (a ddot a) / (dot a)^2 = - (ddot a / a) / H^2.

    For a mixture of components with equation-of-state w_i:
      (ddot a / a) = -(H0^2/2) Σ Ω_i (1+3w_i) a^{-3(1+w_i)}.
    Curvature behaves like w=-1/3 -> contributes 0 to acceleration equation (as expected).
    """
    a = np.asarray(a)
    E2 = E_of_a(a, p)**2

    # radiation: w=1/3 -> (1+3w)=2, scaling a^-4
    # matter:    w=0   -> (1+3w)=1, scaling a^-3
    # DE:        w=p.w -> (1+3w), scaling a^{-3(1+w)}
    num = (
        p.Omega_r * 2.0 * a**(-4) +
        p.Omega_m * 1.0 * a**(-3) +
        p.Omega_L * (1.0 + 3.0 * p.w) * a**(-3 * (1 + p.w))
    )

    return 0.5 * num / E2


def age_and_a_of_t(p: CosmoParams, a_min: float = 1e-4, n: int = 2000) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Compute t(a) (in Gyr) from dt/da = 1/(aH(a)) via quadrature on a log grid.
    Returns (t_grid, a_grid, t0) where t0 = t(a=1) - t(a_min).
    """
    a = np.logspace(np.log10(a_min), 0, n)
    H_Gyr = p.H0_Gyr * E_of_a(a, p)
    integrand = 1.0 / (a * H_Gyr)
    t = cumulative_trapezoid(integrand, a, initial=0.0)
    t0 = float(t[-1])
    return t, a, t0


def chi_dists(p: CosmoParams, zmax: float = 3.0, nz: int = 300) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute comoving distance chi(z), luminosity distance dL(z), angular diameter distance dA(z) in Mpc.

    chi(z) = (c/H0) ∫_0^z dz'/E(z').
    """
    z = np.linspace(0.0, zmax, nz)
    Ez = E_of_z(z, p)

    # integral via cumulative trapezoid
    integrand = 1.0 / Ez
    integral = cumulative_trapezoid(integrand, z, initial=0.0)

    chi = (C_KM_S / p.H0_km_s_Mpc) * integral
    dL = (1.0 + z) * chi
    dA = chi / (1.0 + z)
    return z, chi, dL, dA


def find_accel_transition(p: CosmoParams, a_min: float = 1e-4, n: int = 4000) -> float | None:
    """Return z* where q crosses 0 (accel onset), or None if no crossing found."""
    a = np.logspace(np.log10(a_min), 0, n)
    q = q_of_a(a, p)
    s = np.sign(q)
    idx = np.where(s[:-1] != s[1:])[0]
    if len(idx) == 0:
        return None
    a_star = a[idx[0]]
    z_star = 1.0 / a_star - 1.0
    return float(z_star)


# ---------- Plotting helpers ----------
def ensure_outdir(outdir: str) -> None:
    os.makedirs(outdir, exist_ok=True)


def savefig(path: str) -> None:
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


# ---------- Capstone scan ----------
def z_transition_for_Omega_m(Omega_m_try: float, H0_km_s_Mpc: float, Omega_r: float = 0.0, w: float = -1.0) -> float:
    """
    For a flat universe with Omega_L = 1 - Omega_m - Omega_r, compute z* where q=0.
    Returns NaN if no transition.
    """
    Omega_L_try = 1.0 - Omega_m_try - Omega_r
    if Omega_L_try < 0:
        return np.nan
    p = CosmoParams(
        H0_km_s_Mpc=H0_km_s_Mpc,
        Omega_m=Omega_m_try,
        Omega_L=Omega_L_try,
        Omega_r=Omega_r,
        Omega_k=0.0,
        w=w,
    )
    z_star = find_accel_transition(p)
    return np.nan if z_star is None else z_star


def run_capstone_scan(base: CosmoParams, outdir: str) -> None:
    Omega_m_grid = np.linspace(0.15, 0.50, 50)
    zstar = np.array([z_transition_for_Omega_m(om, base.H0_km_s_Mpc, Omega_r=base.Omega_r, w=base.w) for om in Omega_m_grid])

    plt.figure()
    plt.plot(Omega_m_grid, zstar)
    plt.axhline(0.7, lw=1)
    plt.xlabel(r"$\Omega_m$ (flat: $\Omega_\Lambda=1-\Omega_m-\Omega_r$)")
    plt.ylabel(r"transition redshift $z_\ast$ (where $q=0$)")
    plt.title("Acceleration transition vs matter density")
    savefig(os.path.join(outdir, "capstone_zstar_vs_Omega_m.png"))

    mask = np.isfinite(zstar)
    if mask.any():
        best = int(np.argmin(np.abs(zstar[mask] - 0.7)))
        om_best = float(Omega_m_grid[mask][best])
        z_best = float(zstar[mask][best])
        print("\nCapstone (flat scan):")
        print(f"  Best match to z* ~ 0.7 is Ωm ≈ {om_best:.3f}, ΩΛ ≈ {1-om_best-base.Omega_r:.3f}, z* ≈ {z_best:.3f}")
    else:
        print("\nCapstone: no valid transitions found in scan range.")


# ---------- Main ----------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Hands-on Friedmann equation master class script.")
    ap.add_argument("--H0", type=float, default=70.0, help="H0 in km/s/Mpc (default: 70)")
    ap.add_argument("--Omega_m", type=float, default=0.30, help="Omega_m (default: 0.30)")
    ap.add_argument("--Omega_L", type=float, default=0.70, help="Omega_L / Omega_DE (default: 0.70)")
    ap.add_argument("--Omega_r", type=float, default=0.0, help="Omega_r (default: 0.0)")
    ap.add_argument("--Omega_k", type=float, default=0.0, help="Omega_k (default: 0.0)")
    ap.add_argument("--w", type=float, default=-1.0, help="Constant dark energy w (default: -1)")

    ap.add_argument("--enforce-closure", action="store_true",
                    help="If set, overwrite Omega_L so that Omega_m+Omega_r+Omega_k+Omega_L=1.")

    ap.add_argument("--a-min", type=float, default=1e-4, help="Minimum scale factor for time integration (default: 1e-4)")
    ap.add_argument("--zmax", type=float, default=3.0, help="Maximum redshift for distance plots (default: 3)")
    ap.add_argument("--outdir", type=str, default="outputs", help="Directory for saved figures (default: outputs)")
    ap.add_argument("--capstone-scan", action="store_true", help="Run capstone scan for z* ~ 0.7 in flat models.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    ensure_outdir(args.outdir)

    Omega_L = args.Omega_L
    if args.enforce_closure:
        Omega_L = 1.0 - (args.Omega_m + args.Omega_r + args.Omega_k)
        if Omega_L < -1e-12:
            raise ValueError("Enforcing closure produced Omega_L < 0. Check your Omegas.")
        Omega_L = max(Omega_L, 0.0)

    p = CosmoParams(
        H0_km_s_Mpc=args.H0,
        Omega_m=args.Omega_m,
        Omega_L=Omega_L,
        Omega_r=args.Omega_r,
        Omega_k=args.Omega_k,
        w=args.w
    )

    print("Cosmology parameters:")
    print(f"  H0 = {p.H0_km_s_Mpc:.3f} km/s/Mpc")
    print(f"  Ωm = {p.Omega_m:.6f}, Ωr = {p.Omega_r:.6f}, Ωk = {p.Omega_k:.6f}, ΩDE = {p.Omega_L:.6f}, w = {p.w:.3f}")
    print(f"  Closure sum Ωtot = {p.Omega_m + p.Omega_r + p.Omega_k + p.Omega_L:.6f}")

    # --- Exercise 1: t(a) and a(t) ---
    t, a, t0 = age_and_a_of_t(p, a_min=args.a_min, n=2000)

    plt.figure()
    plt.plot(t, a)
    plt.yscale("log")
    plt.xlabel("t [Gyr] (zero at a=a_min)")
    plt.ylabel("scale factor a(t)")
    plt.title("Expansion history a(t) from Friedmann equation")
    savefig(os.path.join(args.outdir, "exercise1_a_of_t.png"))
    print(f"\nExercise 1:")
    print(f"  Age since a={args.a_min:g}: t0 ≈ {t0:.3f} Gyr (model-dependent)")

    # --- Exercise 2: q(a) and transition ---
    q = q_of_a(a, p)
    plt.figure()
    plt.plot(a, q)
    plt.axhline(0.0, lw=1)
    plt.xscale("log")
    plt.xlabel("scale factor a")
    plt.ylabel("q(a)")
    plt.title("Deceleration parameter")
    savefig(os.path.join(args.outdir, "exercise2_q_of_a.png"))

    z_star = find_accel_transition(p, a_min=args.a_min, n=5000)
    print(f"\nExercise 2:")
    if z_star is None:
        print("  No acceleration transition (q crossing 0) found in the scanned range.")
    else:
        print(f"  Acceleration onset near z* ≈ {z_star:.3f}")

    # --- Exercise 3: distances ---
    z, chi, dL, dA = chi_dists(p, zmax=args.zmax, nz=400)

    plt.figure()
    plt.plot(z, chi, label=r"$\chi(z)$")
    plt.plot(z, dL, label=r"$d_L(z)$")
    plt.plot(z, dA, label=r"$d_A(z)$")
    plt.xlabel("redshift z")
    plt.ylabel("distance [Mpc]")
    plt.title("Distances derived from H(z)")
    plt.legend()
    savefig(os.path.join(args.outdir, "exercise3_distances.png"))

    i_max = int(np.argmax(dA))
    print(f"\nExercise 3:")
    print(f"  d_A peaks near z ≈ {z[i_max]:.3f} (for this cosmology)")

    # --- Exercise 4 is implicit via parameters (Ωk, w) ---
    print("\nExercise 4:")
    print("  Modify --Omega_k and/or --w (and optionally --enforce-closure) and rerun to compare outputs.")

    # --- Capstone scan (optional) ---
    if args.capstone_scan:
        run_capstone_scan(p, args.outdir)

    print(f"\nSaved figures in: {os.path.abspath(args.outdir)}")
    print("  - exercise1_a_of_t.png")
    print("  - exercise2_q_of_a.png")
    print("  - exercise3_distances.png")
    if args.capstone_scan:
        print("  - capstone_zstar_vs_Omega_m.png")


if __name__ == "__main__":
    main()

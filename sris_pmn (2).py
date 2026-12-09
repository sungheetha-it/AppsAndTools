#!/usr/bin/env python3
"""
SRIS-PMN: synthetic CIOB data generator and worked-example reproducer.

Companion code of the manuscript "Swarm Robotic Intervention Systems for
Seabed Polymetallic Nodule Mapping".

Usage
-----
    python sris_pmn.py --synth              # synthetic bathymetry + nodule density, calibration check
    python sris_pmn.py --examples           # every worked-example value of the paper
    python sris_pmn.py --scalability        # Panel E of the results table (protocol parameters)
    python sris_pmn.py --all                # everything above
    python sris_pmn.py --synth --res 20 --size 100   # full 100 km x 100 km grid at 20 m (needs ~4 GB RAM)

Requires: Python >= 3.9, NumPy.   Optional: --save writes sris_synth.npz.

Scope
-----
The script regenerates the synthetic fields and the closed-form worked examples
of the paper. It does NOT re-run the 50-run Monte Carlo coverage experiments;
those tables are produced by the authors' multi-agent simulation environment.
Bathymetric base data: https://www.gebco.net/data-products/gridded-bathymetry-data
"""
import argparse
import math
import numpy as np

# ---- Calibration constants (manuscript, Dataset and Simulation Environment) ----
SIGMA_H, ELL, MEAN_DEPTH = 18.0, 2400.0, -5270.0     # m
RHO_MEAN, RHO_STD = 0.182, 0.061
# ---- PSO / objective -----------------------------------------------------------
C1 = C2 = 1.49
T_MAX = 200
ALPHA = 0.3
# ---- Energy model --------------------------------------------------------------
KAPPA, P_SENSOR, P_COMPUTE, P_COMMS = 12.0, 8.0, 5.0, 3.0
E0_J = 2.88e6
# ---- CACP ----------------------------------------------------------------------
TAU_S, M_CELLS = 1.5, 400


def gaussian_field(n, dx, corr_len, rng):
    """Zero-mean, unit-variance Gaussian field with exponential covariance exp(-r/l)
    obtained by spectral synthesis (periodic FFT method)."""
    kx = np.fft.fftfreq(n, d=dx) * 2.0 * np.pi
    k2 = kx[:, None] ** 2 + kx[None, :] ** 2
    # 2-D spectrum of exp(-r/l): S(k) ~ (l^2) / (1 + (k l)^2)^(3/2)
    spec = corr_len ** 2 / (1.0 + k2 * corr_len ** 2) ** 1.5
    white = rng.standard_normal((n, n))
    field = np.fft.ifft2(np.fft.fft2(white) * np.sqrt(spec)).real
    return (field - field.mean()) / field.std()


def synthesize(size_km=100.0, res_m=250.0, seed=2026):
    rng = np.random.default_rng(seed)
    n = int(round(size_km * 1000.0 / res_m))
    depth = MEAN_DEPTH + SIGMA_H * gaussian_field(n, res_m, ELL, rng)
    g = gaussian_field(n, res_m, ELL, rng)
    lognormal = np.exp(0.33 * g)                        # spatially correlated log-normal
    z = (lognormal - lognormal.mean()) / lognormal.std()
    rho = np.clip(RHO_MEAN + RHO_STD * z, 0.005, 0.95)  # calibrated mean / std
    return depth, rho


def report_synth(args):
    depth, rho = synthesize(args.size, args.res, args.seed)
    print(f"grid {depth.shape[0]}x{depth.shape[1]} at {args.res:g} m, seed {args.seed}")
    print(f"depth: mean {depth.mean():.1f} m, std {depth.std():.1f} m  (target std {SIGMA_H} m)")
    print(f"density: mean {rho.mean():.3f}, std {rho.std():.3f}, "
          f"min {rho.min():.3f}, max {rho.max():.3f}  (targets 0.182 / 0.061)")
    if args.save:
        np.savez_compressed("sris_synth.npz", depth=depth, rho=rho)
        print("saved sris_synth.npz")


def examples():
    out = {}
    # --- inertia and PSO update (Eqs. omega, pso_v, pso_x) ---
    omega = 0.9 - 0.5 * 50 / T_MAX
    x, pb, gb, v = map(np.array, ([42, 17], [38, 22], [45, 19], [1.2, -0.8]))
    r1, r2 = 0.63, 0.41
    v_new = omega * v + C1 * r1 * (pb - x) + C2 * r2 * (gb - x)
    x_new = x + v_new
    print(f"omega(t=50) = {omega:.3f}")
    print(f"v(51) = ({v_new[0]:.3f}, {v_new[1]:.3f}); x(51) = ({x_new[0]:.3f}, {x_new[1]:.3f})")
    # --- objective weights (Eq. coverage) ---
    for r in (0.28, 0.09, 0.27):
        w = 1 + ALPHA * (r - RHO_MEAN) / RHO_STD
        print(f"w(rho={r:.2f}) = {w:.3f}")
    # --- Bayesian running mean and RMSE (Eqs. bayes, rmse) ---
    obs = [0.224, 0.197, 0.215, 0.208, 0.231]
    run = [float(np.mean(obs[:k])) for k in range(1, 6)]
    rmse = math.sqrt(sum((r - 0.21) ** 2 for r in run) / 5)
    print("running estimates:", [round(r, 3) for r in run], f"RMSE_5 = {rmse:.4f}")
    # --- packet priority (Eq. priority) ---
    p3 = 0.5 * (0.08 / RHO_STD) + 0.3 * 0.28
    p7 = 0.5 * (0.02 / RHO_STD) + 0.3 * 0.05 + 0.2
    print(f"pi_3j = {p3:.3f}, pi_7j = {p7:.3f}, ratio = {100 * (p3 / p7 - 1):.1f} %")
    # --- AOSFM worked example (Eqs. aco, rel, fused) ---
    b_tilde = (0.63 - 0.512) / 0.091
    sig = 1.0 / (1.0 + math.exp(-(-0.8 + 1.2 * b_tilde)))
    rho_aco, rho_vis, r_aco, r_vis = 0.196, 0.223, 0.79, min(1.0, 6.0 / 5.0)
    fused = (r_aco * rho_aco + r_vis * rho_vis) / (r_aco + r_vis)
    conf = 0.5 * (r_aco + r_vis)
    print(f"B~ = {b_tilde:.3f}, sigmoid = {sig:.3f}, fused = {fused:.3f}, C = {conf:.3f}")
    low = 1.5 / 5.0
    print(f"low-visibility weights: sonar {100 * r_aco / (r_aco + low):.1f} %, "
          f"optical {100 * low / (r_aco + low):.1f} %, C = {0.5 * (r_aco + low):.3f}")
    # --- energy model (Eqs. energy, prop, endurance) ---
    for v_t in (1.5, 1.2):
        p = KAPPA * v_t ** 3 + P_SENSOR + P_COMPUTE + P_COMMS
        print(f"v = {v_t} m/s: P_total = {p:.1f} W, endurance = {E0_J / p:.0f} s = {E0_J / p / 3600:.1f} h")
    # --- CACP latency and framing ---
    prop_ms = 300.0 / 1484.0 * 1000.0
    total = 30 + round(prop_ms) + 25 + 20 + 35
    print(f"propagation = {prop_ms:.0f} ms, priority-1 latency = {total} ms (bound 420 ms)")
    tx = 96 * 8 / 4800.0
    print(f"packet time = {tx:.3f} s, packets/slot = {int(TAU_S // tx)}, frame (N=12) = {12 * TAU_S:.0f} s")
    return out


def scalability():
    print(f"{'N':>3} {'F(s)':>6} {'2tau+F(s)':>10} {'dist/frame(m)':>14} {'NxM':>7} {'re-opt(s)':>10}")
    for n in (4, 8, 12, 16, 20, 24, 32, 40):
        f = n * TAU_S
        tag = "" if n <= 20 else "  (analytic)"
        print(f"{n:>3} {f:>6.0f} {2 * TAU_S + f:>10.0f} {1.5 * f:>14.0f} {n * M_CELLS:>7d} "
              f"{6.0 * n / 12.0:>10.1f}{tag}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synth", action="store_true", help="generate synthetic bathymetry and nodule density")
    ap.add_argument("--examples", action="store_true", help="print all worked-example values")
    ap.add_argument("--scalability", action="store_true", help="print Panel E scalability values")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--size", type=float, default=100.0, help="domain edge length in km")
    ap.add_argument("--res", type=float, default=250.0, help="horizontal resolution in m (paper: 20)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    if not (a.synth or a.examples or a.scalability or a.all):
        a.all = True
    if a.synth or a.all:
        report_synth(a)
    if a.examples or a.all:
        examples()
    if a.scalability or a.all:
        scalability()


if __name__ == "__main__":
    main()

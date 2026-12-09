#!/usr/bin/env python3
"""
sris_pmn.py -- companion code for
"Swarm Robotic Intervention Systems for Seabed Polymetallic Nodule Mapping".

Requires only NumPy (Python >= 3.9).  Usage:

    python sris_pmn.py --synth                    # synthetic CIOB depth / nodule fields + calibration check
    python sris_pmn.py --worked                   # reproduces the worked examples of the paper
    python sris_pmn.py --timelapse --out data     # 12-stage coverage table behind the time-lapse figure
    python sris_pmn.py --all --out dashboard_data # everything, plus one CSV per dashboard panel

Honesty note: the equation-based panels (endurance, fusion weights, power
budget, Bayesian error) are computed exactly here.  Panels that show reported
values are copied from the paper's Table (A)-(E).  The time-lapse table is an
illustrative saturating-coverage model, NOT a measurement.  GEBCO bathymetry:
https://www.gebco.net/data-products/gridded-bathymetry-data
"""
import argparse
import csv
import math
import os

import numpy as np

# ----------------------------------------------------------------- constants
RHO_BAR, SIGMA_RHO = 0.182, 0.061            # nodule coverage mean / SD
SIGMA_H, ELL_KM = 18.0, 2.4                  # depth SD (m), correlation length (km)
E0_J, KAPPA = 2.88e6, 12.0                   # battery (J), cubic drag coefficient
P_SENSOR, P_COMPUTE, P_COMMS = 8.0, 5.0, 3.0
TAU_S, N_AGENTS = 1.5, 12


# ----------------------------------------------------------- synthetic fields
def gaussian_field(n, dx_km, ell_km, rng):
    """Zero-mean unit-variance field with exponential covariance exp(-r/ell)
    (spectral synthesis on a periodic n x n grid)."""
    k = np.fft.fftfreq(n, d=dx_km)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    # 2-D spectrum of exp(-r/ell):  S(k) ~ (1 + (2*pi*ell*|k|)^2)^(-3/2)
    spec = (1.0 + (2 * math.pi * ell_km) ** 2 * (kx ** 2 + ky ** 2)) ** (-1.5)
    noise = np.fft.fft2(rng.standard_normal((n, n)))
    f = np.real(np.fft.ifft2(noise * np.sqrt(spec)))
    return (f - f.mean()) / f.std()


def synth_fields(n=250, extent_km=100.0, seed=7):
    rng = np.random.default_rng(seed)
    dx = extent_km / n
    depth = -5270.0 + SIGMA_H * gaussian_field(n, dx, ELL_KM, rng)
    g = gaussian_field(n, dx, ELL_KM, rng)
    s2 = math.log(1 + (SIGMA_RHO / RHO_BAR) ** 2)       # log-normal parameters
    rho = np.exp(math.log(RHO_BAR) - s2 / 2 + math.sqrt(s2) * g)
    rho = RHO_BAR + (rho - rho.mean()) / rho.std() * SIGMA_RHO   # exact calibration
    return depth, np.clip(rho, 0.01, 0.6)


# ------------------------------------------------------------ paper formulas
def omega(t, t_max=200):
    return 0.9 - 0.5 * t / t_max


def pso_step(x, v, pbest, gbest, w, c1=1.49, c2=1.49, r1=0.63, r2=0.41):
    x, v, pbest, gbest = map(np.asarray, (x, v, pbest, gbest))
    v_new = w * v + c1 * r1 * (pbest - x) + c2 * r2 * (gbest - x)
    return x + v_new, v_new


def fuse(rho_aco, rho_vis, r_aco, h_vis):
    r_vis = min(1.0, h_vis / 5.0)
    fused = (r_aco * rho_aco + r_vis * rho_vis) / (r_aco + r_vis)
    return fused, 0.5 * (r_aco + r_vis), r_vis


def power_total(v):
    return KAPPA * v ** 3 + P_SENSOR + P_COMPUTE + P_COMMS


def endurance_h(v, p_compute=P_COMPUTE):
    return E0_J / (KAPPA * v ** 3 + P_SENSOR + p_compute + P_COMMS) / 3600.0


def priority(d_rho, e_frac_used, fault, b1=0.5, b2=0.3, b3=0.2):
    return b1 * d_rho / SIGMA_RHO + b2 * e_frac_used + b3 * float(fault)


def acoustic_weight(h, r_aco=0.79):
    return r_aco / (r_aco + np.minimum(1.0, h / 5.0))


def worked_examples():
    print("omega(t=50)           =", round(omega(50), 3))
    x, v = pso_step((42, 17), (1.2, -0.8), (38, 22), (45, 19), omega(50))
    print("PSO new position      =", np.round(x, 3), " velocity =", np.round(v, 3))
    f, c, rv = fuse(0.196, 0.223, 0.79, 6.0)
    print("fused estimate (h=6)  =", round(f, 3), " confidence =", round(c, 3))
    print("w_j (rho=0.28)        =", round(1 + 0.3 * (0.28 - RHO_BAR) / SIGMA_RHO, 3))
    print("endurance 1.5 m/s     =", round(endurance_h(1.5), 2), "h  (P=", power_total(1.5), "W)")
    print("endurance 1.2 m/s     =", round(endurance_h(1.2), 2), "h")
    print("priority a3 / a7      =", round(priority(0.08, 0.28, 0), 3), "/", round(priority(0.02, 0.05, 1), 3))
    obs, run, errs = [0.224, 0.197, 0.215, 0.208, 0.231], [], []
    for n, o in enumerate(obs, 1):
        m = o if n == 1 else (run[-1] * (n - 1) + o) / n   # Bayesian running mean
        run.append(m)
        errs.append(abs(m - 0.21))
    print("running means         =", np.round(run, 4))
    print("RMSE after 5 obs      =", round(math.sqrt(np.mean(np.square(errs))), 4))
    print("latency budget (ms)   =", 30 + 202 + 25 + 20 + 35)


# --------------------------------------------------------------- figure data
REPORTED = {  # copied from the paper's tables (reported values)
    "d03_peragent_panelC": [("cells", 33.3, 2.7, 27, 41), ("dist_km", 11.02, 0.94, 8.70, 13.40),
                            ("energy_MJ", 2.07, 0.18, 1.65, 2.41), ("resid_batt_pct", 28.1, 6.2, 16.2, 42.7),
                            ("lat_ms", 312, 21, 268, 389), ("mae", 0.047, 0.005, 0.036, 0.061)],
    "d07_mae_panelB": [("Sonar ANN", 0.078), ("Sonar LSTM", 0.075), ("Vision YOLOv10", 0.073),
                       ("Vision YOLOv11", 0.071), ("Fixed fusion", 0.058), ("AOSFM equal", 0.054),
                       ("Hybrid CNN-LSTM", 0.051), ("AOSFM reliability", 0.047)],
    "d09_pso_panelD": [("S1", 192, 11, 88.7, 2.1), ("S2", 163, 10, 90.9, 1.7), ("S3", 121, 8, 89.5, 2.0),
                       ("S4", 176, 12, 90.2, 1.8), ("S5", 129, 11, 90.6, 1.9), ("S6", 148, 9.3, 92.8, 1.4)],
    "d10_scal_panelE": [(4, 6, 62.1), (8, 12, 79.4), (12, 18, 92.8), (16, 24, 95.1), (20, 30, 96.7)],
    "d12_waterfall_panelA": [("Single AUV", 39.2), ("Swarm", 32.2), ("PMAPP", 11.7), ("AOSFM-CACP", 9.7), ("SRIS-PMN", 92.8)],
    "d15_cost_panelA": [("Single lawnmower", 1, 0.980, 39.2), ("Single PSO", 1, 0.910, 43.0),
                        ("Random walk", 12, 0.352, 71.4), ("PMAPP only", 12, 0.296, 83.1),
                        ("SRIS-PMN", 12, 0.283, 92.8), ("Random walk", 20, 0.331, 77.4),
                        ("PMAPP only", 20, 0.279, 89.6), ("SRIS-PMN", 20, 0.268, 96.7)],
}


def timelapse_rows():
    rows = []
    for k in range(1, 13):
        cov = 96.3 * (1 - math.exp(-0.3 * k)) / (1 - math.exp(-3.6))
        rows.append((k, chr(64 + k), round(0.29583 * k, 2), round(cov, 1), "sweep" if k <= 6 else "re-tasking"))
    return rows


def write_csv(path, header, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def figure_data(out):
    os.makedirs(out, exist_ok=True)
    depth, rho = synth_fields()
    np.save(os.path.join(out, "d01_density_field.npy"), rho)
    vs = np.linspace(0.5, 2.0, 16)
    ps = np.linspace(2, 10, 9)
    write_csv(os.path.join(out, "d02_endurance_surface.csv"), ["v_mps", "P_compute_W", "T_end_h"],
              [(round(v, 3), p, round(endurance_h(v, p), 3)) for v in vs for p in ps])
    write_csv(os.path.join(out, "d04_bayes_error.csv"), ["n", "abs_error", "envelope_sigma_over_sqrt_n"],
              [(1, 0.014, 0.03), (2, 0.0005, 0.03 / math.sqrt(2)), (3, 0.002, 0.03 / math.sqrt(3)),
               (4, 0.001, 0.03 / 2), (5, 0.005, 0.03 / math.sqrt(5))])
    write_csv(os.path.join(out, "d05_fault_timeline.csv"), ["event", "start_s", "end_s"],
              [("heartbeat timeout", 0, 3), ("PMAPP re-optimisation", 3, 9), ("CACP frame", 3, 21)])
    hs = np.linspace(0, 8, 33)
    write_csv(os.path.join(out, "d06_fusion_weights.csv"), ["h_m", "acoustic_pct", "optical_pct"],
              [(round(h, 2), round(100 * a, 2), round(100 * (1 - a), 2)) for h, a in zip(hs, acoustic_weight(hs))])
    z = (np.linspace(250, 440, 39) - 312) / 21
    write_csv(os.path.join(out, "d08_latency_cdf_gaussian_approx.csv"), ["latency_ms", "cdf"],
              [(round(312 + 21 * zz, 1), round(1 / (1 + math.exp(-1.702 * zz)), 4)) for zz in z])
    p = [("propulsion", KAPPA * 1.5 ** 3), ("sensors", P_SENSOR), ("compute", P_COMPUTE), ("comms", P_COMMS)]
    tot = sum(q for _, q in p)
    write_csv(os.path.join(out, "d13_power_budget.csv"), ["term", "watts", "percent"],
              [(n, q, round(100 * q / tot, 1)) for n, q in p])
    write_csv(os.path.join(out, "d11_timelapse_illustrative.csv"),
              ["stage", "panel", "time_h", "coverage_pct", "phase"], timelapse_rows())
    heads = {"d03_peragent_panelC": ["metric", "mean", "sd", "min", "max"],
             "d07_mae_panelB": ["method", "mae"],
             "d09_pso_panelD": ["config", "iterations", "iter_sd", "coverage_pct", "cov_sd"],
             "d10_scal_panelE": ["N", "frame_s", "coverage_pct"],
             "d12_waterfall_panelA": ["step", "value_pct"],
             "d15_cost_panelA": ["method", "N", "cost_per_km2", "coverage_pct"]}
    for name, rows in REPORTED.items():
        write_csv(os.path.join(out, name + ".csv"), heads[name], rows)
    slots = [(i, i * TAU_S) for i in range(N_AGENTS)]
    write_csv(os.path.join(out, "d14_tdma_slots.csv"), ["agent", "slot_start_s"], [(i + 1, t) for i, t in slots])
    print("wrote figure data to", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synth", action="store_true")
    ap.add_argument("--worked", action="store_true")
    ap.add_argument("--timelapse", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", default="dashboard_data")
    a = ap.parse_args()
    if not (a.synth or a.worked or a.timelapse or a.all):
        ap.print_help()
        return
    if a.synth or a.all:
        depth, rho = synth_fields()
        print("depth SD (m)  =", round(float(depth.std()), 2), "| density mean/SD =",
              round(float(rho.mean()), 3), "/", round(float(rho.std()), 3),
              "| min/max =", round(float(rho.min()), 3), "/", round(float(rho.max()), 3))
    if a.worked or a.all:
        worked_examples()
    if a.timelapse and not a.all:
        os.makedirs(a.out, exist_ok=True)
        write_csv(os.path.join(a.out, "d11_timelapse_illustrative.csv"),
                  ["stage", "panel", "time_h", "coverage_pct", "phase"], timelapse_rows())
        print("wrote time-lapse table to", a.out)
    if a.all:
        figure_data(a.out)


if __name__ == "__main__":
    main()

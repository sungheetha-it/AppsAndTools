#!/usr/bin/env python3
"""
holo_mp_dust_pipeline.py
========================
Companion code for: "Holographic Classification of Microplastics Amid Mineral
Dust: A Position Paper on Resolving Particulate Interference (TRL 5)".

This is a conceptual, synthetic-data reference implementation of the roadmap:

  1. Angular-spectrum propagation / reconstruction        (Eq. 2)
  2. Procedural plastic-like and dust-like hologram simulator
  3. Dust-discriminative feature vector                   (Eq. 3)
  4. Domain-adapted classifier (weighted simulated dust)  (Eq. 4, lambda term)
     + optional adversarial domain-confusion variant (needs PyTorch)
  5. Composite dust-confusion score C_dust                (Eq. 5)
  6. Synthetic frame generator for the 3x4 panel figure

All numbers produced by this script are SYNTHETIC. It does not reproduce any
measured result and is not a validated instrument.

Usage
-----
  python holo_mp_dust_pipeline.py demo                 # end-to-end synthetic demo
  python holo_mp_dust_pipeline.py frames --out frames  # save 12 synthetic frames (PNG)
  python holo_mp_dust_pipeline.py dataset-info --root /path/to/DIH_dataset

Dataset: the public DIH microplastic dataset (7 classes, 649 images):
  https://github.com/YOUR-USERNAME/microplastic-dih-dataset   <-- edit this link
"""
from __future__ import annotations

import argparse
import os
import time
from collections import Counter

import numpy as np
from scipy import ndimage as ndi
from scipy.stats import kurtosis
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------------------------------
# Optical parameters (nominal; edit to match your setup)
# --------------------------------------------------------------------------
WAVELENGTH = 0.532e-6      # m
PIXEL = 1.4e-6             # m
Z_PLANE = 1.5e-3           # m, particle-to-sensor distance
N_PIX = 128

DATASET_CLASSES = {        # sample counts reported for the public dataset
    "Mixed": 191, "PHA": 118, "PS": 86, "PE": 80,
    "PE with dust": 78, "LEPD with dust": 56, "PHA with dust": 40,
}


# --------------------------------------------------------------------------
# 1. Angular-spectrum propagation (Eq. 2)
# --------------------------------------------------------------------------
def transfer_function(n: int, dx: float, wl: float, z: float) -> np.ndarray:
    fx = np.fft.fftfreq(n, d=dx)
    FX, FY = np.meshgrid(fx, fx)
    arg = 1.0 - (wl * FX) ** 2 - (wl * FY) ** 2
    H = np.exp(1j * 2 * np.pi * z / wl * np.sqrt(np.maximum(arg, 0.0)))
    H[arg < 0] = 0.0       # drop evanescent waves
    return H


def propagate(field: np.ndarray, z: float) -> np.ndarray:
    H = transfer_function(field.shape[0], PIXEL, WAVELENGTH, z)
    return np.fft.ifft2(np.fft.fft2(field) * H)


def reconstruct(hologram: np.ndarray, z: float = Z_PLANE) -> np.ndarray:
    """Back-propagate sqrt(I) to the particle plane (twin image remains)."""
    return propagate(np.sqrt(np.maximum(hologram, 0.0)).astype(complex), -z)


# --------------------------------------------------------------------------
# 2. Procedural hologram simulator
# --------------------------------------------------------------------------
def _particle_mask(kind: str, radius_px: float, rng: np.random.Generator) -> np.ndarray:
    yy, xx = np.mgrid[:N_PIX, :N_PIX] - N_PIX / 2
    r = np.hypot(xx, yy)
    th = np.arctan2(yy, xx)
    if kind == "plastic":                      # smooth, near-elliptical fragment
        e = rng.uniform(0.75, 1.0)
        rr = radius_px * (1 + 0.06 * np.cos(2 * th + rng.uniform(0, 6.28)))
        return (r * np.hypot(np.cos(th), e * np.sin(th)) < rr).astype(float)
    # dust: rough, irregular grain with random radial harmonics
    prof = 1 + sum(rng.uniform(0.05, 0.22) / k * np.cos(k * th + rng.uniform(0, 6.28))
                   for k in range(2, 8))
    return (r < radius_px * prof).astype(float)


def simulate_hologram(kind: str, rng: np.random.Generator,
                      noise: float = 0.02) -> np.ndarray:
    """Return a normalised in-line hologram I = |U(z)|^2 for one particle."""
    radius = rng.uniform(5, 9)
    mask = _particle_mask(kind, radius, rng)
    absorb = rng.uniform(0.7, 0.95) if kind == "plastic" else rng.uniform(0.5, 0.9)
    phase = (rng.uniform(0.5, 1.0) if kind == "plastic" else rng.uniform(0.4, 1.4)) * mask
    if kind == "dust":                          # rough phase texture
        phase = phase + 0.8 * ndi.gaussian_filter(rng.standard_normal(mask.shape), 1.2) * mask
    obj = (1 - absorb * mask) * np.exp(1j * phase)
    U = propagate(obj, Z_PLANE)
    I = np.abs(U) ** 2
    I = I / I.mean() + noise * rng.standard_normal(I.shape)   # sensor + speckle noise
    return np.clip(I, 0, None)


# --------------------------------------------------------------------------
# 3. Feature vector v = [A_mean, A_std, phi_mean, phi_std, kappa_fringe, r_eq]
# --------------------------------------------------------------------------
def extract_features(hologram: np.ndarray) -> np.ndarray:
    U = reconstruct(hologram)
    A = np.abs(U)
    phi = np.angle(U)
    mask = A < (A.mean() - 0.5 * A.std())
    if mask.sum() < 10:                          # fall back to a central window
        mask = np.zeros_like(A, bool)
        mask[N_PIX // 2 - 8:N_PIX // 2 + 8, N_PIX // 2 - 8:N_PIX // 2 + 8] = True
    # fringe-contrast kurtosis from the radial intensity profile of the hologram
    yy, xx = np.mgrid[:N_PIX, :N_PIX] - N_PIX / 2
    rbin = np.hypot(xx, yy).astype(int).ravel()
    prof = np.bincount(rbin, weights=hologram.ravel()) / np.maximum(np.bincount(rbin), 1)
    kappa = float(kurtosis(np.diff(prof[:N_PIX // 2]), fisher=True))
    r_eq = float(np.sqrt(mask.sum() / np.pi))
    return np.array([A[mask].mean(), A[mask].std(), phi[mask].mean(),
                     phi[mask].std(), kappa, r_eq])


def build_set(n_each: int, rng: np.random.Generator):
    X, y = [], []
    for label, kind in enumerate(["plastic", "dust"]):
        for _ in range(n_each):
            X.append(extract_features(simulate_hologram(kind, rng)))
            y.append(label)
    return np.array(X), np.array(y)


# --------------------------------------------------------------------------
# 5. Composite confusion score C_dust (Eq. 5)
# --------------------------------------------------------------------------
def c_dust(y_true: np.ndarray, y_pred: np.ndarray, mp: int = 0, dust: int = 1) -> float:
    tp = int(((y_true == mp) & (y_pred == mp)).sum())
    fp = int(((y_true == dust) & (y_pred == mp)).sum())
    return fp / max(tp + fp, 1)


# --------------------------------------------------------------------------
# 4. Domain-adapted classifier
#    L = L_cls(real MP) + lambda * L_cls(sim dust) + gamma * L_adv
#    Here the lambda term is realised by sample weighting; the adversarial
#    term is provided separately (train_dann_torch) when PyTorch is installed.
# --------------------------------------------------------------------------
def train_weighted(X_mp, y_mp, X_dust_sim, y_dust_sim, lam: float, seed: int = 0):
    X = np.vstack([X_mp, X_dust_sim])
    y = np.concatenate([y_mp, y_dust_sim])
    scaler = StandardScaler().fit(X)
    clf = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=3000, random_state=seed)
    # sklearn's MLP has no sample_weight; emulate lambda by resampling
    rng = np.random.default_rng(seed)
    w = np.where(np.arange(len(y)) < len(y_mp), 1.0, lam)
    idx = rng.choice(len(y), size=len(y), p=w / w.sum())
    clf.fit(scaler.transform(X[idx]), y[idx])
    return scaler, clf


def train_dann_torch(X_src, y_src, X_tgt, gamma=0.1, epochs=200, seed=0):
    """Optional DANN-style adversarial domain confusion (requires PyTorch)."""
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:                    # pragma: no cover
        raise RuntimeError("PyTorch is required for train_dann_torch") from exc

    class GRL(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, g):
            ctx.g = g
            return x.view_as(x)

        @staticmethod
        def backward(ctx, grad):
            return -ctx.g * grad, None

    torch.manual_seed(seed)
    d = X_src.shape[1]
    feat = nn.Sequential(nn.Linear(d, 16), nn.ReLU(), nn.Linear(16, 8), nn.ReLU())
    cls = nn.Linear(8, 2)
    dom = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 2))
    params = list(feat.parameters()) + list(cls.parameters()) + list(dom.parameters())
    opt = torch.optim.Adam(params, lr=1e-2)
    ce = nn.CrossEntropyLoss()
    Xs = torch.tensor(X_src, dtype=torch.float32)
    ys = torch.tensor(y_src, dtype=torch.long)
    Xt = torch.tensor(X_tgt, dtype=torch.float32)
    for _ in range(epochs):
        opt.zero_grad()
        fs, ft = feat(Xs), feat(Xt)
        loss_cls = ce(cls(fs), ys)
        d_in = GRL.apply(torch.cat([fs, ft]), gamma)
        d_lab = torch.cat([torch.zeros(len(fs)), torch.ones(len(ft))]).long()
        loss = loss_cls + ce(dom(d_in), d_lab)
        loss.backward()
        opt.step()
    return feat, cls


# --------------------------------------------------------------------------
# Synthetic 3x4 frame generator (companion to the panel figure in the paper)
# --------------------------------------------------------------------------
def make_frames(out_dir: str, seed: int = 3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    dust_specks = [0, 1, 2, 2, 3, 3, 6, 7, 9, 11, 13, 16]    # A..L
    letters = "ABCDEFGHIJKL"
    for i, n_dust in enumerate(dust_specks):
        frame = simulate_hologram("plastic", rng, noise=0.01 + 0.004 * i)
        for _ in range(n_dust):
            x, y = rng.integers(8, N_PIX - 8, size=2)
            frame[y - 1:y + 2, x - 1:x + 2] *= 0.35
        fig, ax = plt.subplots(figsize=(4.2, 2.5), dpi=200)
        ax.imshow(frame, cmap="gray", aspect="auto")
        ax.set_axis_off()
        ax.text(0.02, 0.96, letters[i], transform=ax.transAxes, color="black",
                fontsize=9, fontweight="bold", va="top",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        ax.plot([N_PIX * 0.72, N_PIX * 0.94], [N_PIX * 0.93] * 2, color="white", lw=2)
        ax.text(N_PIX * 0.83, N_PIX * 0.90, "50 \u00b5m (nominal)", color="white",
                fontsize=5, ha="center")
        fig.savefig(os.path.join(out_dir, f"frame_{letters[i]}.png"),
                    bbox_inches="tight", pad_inches=0)
        plt.close(fig)
    print(f"Saved 12 synthetic frames to {out_dir}/")


# --------------------------------------------------------------------------
# Command-line entry points
# --------------------------------------------------------------------------
def demo(seed: int = 0, n_each: int = 120):
    rng = np.random.default_rng(seed)
    print("Building synthetic plastic and dust hologram features ...")
    X_mp, y_mp = build_set(n_each, rng)               # stand-in for real MP data
    mp_only = y_mp == 0
    X_train_mp, y_train_mp = X_mp[mp_only][: n_each // 2], y_mp[mp_only][: n_each // 2]
    X_dust_sim, y_dust_sim = X_mp[~mp_only][: n_each // 2], y_mp[~mp_only][: n_each // 2]
    X_test, y_test = X_mp[mp_only][n_each // 2:], y_mp[mp_only][n_each // 2:]
    # held-out "real-like" dust drawn with a different seed (domain shift proxy)
    rng2 = np.random.default_rng(seed + 99)
    Xd, yd = [], []
    for _ in range(n_each // 2):
        Xd.append(extract_features(simulate_hologram("dust", rng2, noise=0.04)))
        yd.append(1)
    X_test = np.vstack([X_test, np.array(Xd)])
    y_test = np.concatenate([y_test, np.array(yd)])

    t0 = time.perf_counter()
    for lam in (0.0, 0.5, 1.0):
        if lam == 0.0:                      # H2 baseline: plastic-only plus one dust anchor
            sc, clf = train_weighted(X_train_mp, y_train_mp, X_dust_sim[:2], y_dust_sim[:2], 1.0)
        else:
            sc, clf = train_weighted(X_train_mp, y_train_mp, X_dust_sim, y_dust_sim, lam)
        pred = clf.predict(sc.transform(X_test))
        f1 = f1_score(y_test, pred, average="macro")
        print(f"lambda={lam:3.1f}  macro-F1={f1:.3f}  C_dust={c_dust(y_test, pred):.3f}")
        print("  confusion matrix [[TP_MP, FN],[FP_dust->MP, TN]]:\n",
              confusion_matrix(y_test, pred, labels=[0, 1]))
    per_frame_ms = 1e3 * (time.perf_counter() - t0) / (3 * len(y_test))
    print(f"Mean inference+train cost per test frame (rough): {per_frame_ms:.2f} ms")
    print("NOTE: all values are synthetic and illustrative only.")


def dataset_info(root: str):
    print("Class counts reported for the public DIH dataset:")
    total = sum(DATASET_CLASSES.values())
    for k, v in DATASET_CLASSES.items():
        print(f"  {k:<16}{v:>5}  ({100 * v / total:4.1f}%)")
    print(f"  {'Total':<16}{total:>5}")
    if root and os.path.isdir(root):
        ext = Counter(os.path.splitext(f)[1].lower() for _, _, fs in os.walk(root) for f in fs)
        print("Files found under", root, "->", dict(ext))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="end-to-end synthetic demo")
    f = sub.add_parser("frames", help="write 12 synthetic frames")
    f.add_argument("--out", default="frames")
    d = sub.add_parser("dataset-info", help="print dataset class counts")
    d.add_argument("--root", default="")
    a = ap.parse_args()
    if a.cmd == "demo":
        demo()
    elif a.cmd == "frames":
        make_frames(a.out)
    else:
        dataset_info(a.root)


if __name__ == "__main__":
    main()

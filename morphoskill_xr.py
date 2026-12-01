"""
MorphoSkill-XR: simulated check (no headset, participant or evaluator involved).

Dataset : UCI Motion Capture Hand Postures (id 405)
          https://archive.ics.uci.edu/dataset/405/motion+capture+hand+postures
Usage   : pip install numpy pandas scikit-learn
          python morphoskill_xr.py
All numbers printed are sample values from a synthetic skill generator.
"""
import io
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

URL = "https://archive.ics.uci.edu/static/public/405/motion+capture+hand+postures.zip"
J, N_FRAMES, SEED = 12, 6000, 0
rng = np.random.default_rng(SEED)
sigmoid = lambda z: 1.0 / (1.0 + np.exp(-z))


def load_markers():
    """Return (class labels, markers[n, 12, 3] in metres). Falls back to synthetic data offline."""
    try:
        raw = urllib.request.urlopen(URL, timeout=30).read()
        zf = zipfile.ZipFile(io.BytesIO(raw))
        name = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
        df = pd.read_csv(zf.open(name), na_values="?")
        df = df[df["Class"] > 0]
        cols = [f"{a}{i}" for i in range(J) for a in "XYZ"]
        df = df[["Class"] + cols].fillna(df[cols].median())
        df = df.sample(n=min(N_FRAMES, len(df)), random_state=SEED)
        return df["Class"].to_numpy(), df[cols].to_numpy().reshape(-1, J, 3) / 1000.0
    except Exception as err:  # offline: clearly flagged stand-in, not the real dataset
        print(f"[warning] dataset download failed ({err}); using synthetic stand-in")
        y = rng.integers(1, 6, N_FRAMES)
        base = rng.normal(0, 0.05, (5, J, 3))
        return y, base[y - 1] + rng.normal(0, 0.02, (N_FRAMES, J, 3))


def min_jerk(tau):
    return 10 * tau**3 - 15 * tau**4 + 6 * tau**5          # Eq. (1), unit reach


def jerk_cost(x, dt):
    return 0.5 * np.sum(np.diff(x, 3) ** 2) / dt**5 * dt   # discrete C_J


def skill_score(tremor, T=0.8, reach=0.30, fs=72):
    """Ten-point skill from jerk cost relative to the ideal minimum-jerk reach."""
    t = np.linspace(0, 1, int(T * fs))
    ideal = reach * min_jerk(t)
    noisy = ideal + tremor * rng.standard_normal(t.size)
    ratio = jerk_cost(noisy, T / t.size) / jerk_cost(ideal, T / t.size)
    return float(np.clip(10.0 / max(ratio, 1.0), 0, 10)), float(ratio)


def pair_features(m):
    i, j = np.triu_indices(J, k=1)                          # 66 joint pairs
    d = np.linalg.norm(m[:, i] - m[:, j], axis=2)
    sigma = np.median(d)
    return d, np.exp(-d / sigma), sigma                     # Eq. (2)


def stress(m, w=10, lat=0.4, b0=1.0, b1=1.2, b2=0.9):
    e = np.linalg.norm(np.diff(m, axis=0), axis=2).mean(1)  # tracking-error proxy
    e = np.r_[e[:1], e]
    var = pd.Series(e).rolling(w, min_periods=1).var().fillna(0).to_numpy()
    var = var / (var.max() + 1e-9)
    return sigmoid(b1 * var + b2 * lat - b0)                # Eq. (4)


def scaffold(u, e_hat, s, eta=0.2, tau0=0.30):
    return float(np.clip(u + eta * (e_hat - tau0 * (1 - s)), 0, 1))  # Eq. (5)


def main():
    y, m = load_markers()
    d, g, sigma = pair_features(m)
    s = stress(m)
    base = m.reshape(len(m), -1)
    gated = np.c_[d * g, g, s]                              # gated features + stress
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.30, random_state=SEED, stratify=y)
    for name, X in [("baseline (raw markers)", base), ("gated (proximity+stress)", gated)]:
        clf = RandomForestClassifier(n_estimators=60, random_state=SEED, n_jobs=-1)
        clf.fit(X[tr], y[tr])
        print(f"{name:26s} macro-F1 = {f1_score(y[te], clf.predict(X[te]), average='macro'):.3f}")
    print(f"sigma = {sigma:.4f} m, mean stress = {s.mean():.3f}")
    sk, ratio = skill_score(tremor=1.2e-5)
    print(f"sample reach: jerk-cost ratio = {ratio:.2f}, skill = {sk:.1f} / 10")
    print("worked scaffold update (u=0.50, e_hat=0.35, s=0.58): "
          f"{scaffold(0.50, 0.35, 0.58):.3f}")                # 0.545 as in the paper


if __name__ == "__main__":
    main()

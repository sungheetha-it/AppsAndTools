#!/usr/bin/env python3
"""QEdge-Stream: simulated 4-qubit ring circuit + hysteretic router + non-inferiority gate.

Needs only numpy, pandas and scikit-learn (no quantum library, no hardware).
Run in Colab / locally:   python qedge_stream.py
Offline smoke test:       python qedge_stream.py --demo
Local copy of the CSV:    python qedge_stream.py --csv energydata_complete.csv
"""
import argparse, json, time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00374/energydata_complete.csv"
SEED, DELTA = 7, 0.05
GROUPS = {
    "indoor_temp": [f"T{i}" for i in range(1, 10)],
    "indoor_hum": [f"RH_{i}" for i in range(1, 10)],
    "out_thermal_pressure": ["T_out", "Press_mm_hg", "Tdewpoint"],
    "out_hum_wind_vis": ["RH_out", "Windspeed", "Visibility"],
}
CHANNELS = [c for g in GROUPS.values() for c in g]  # 24 channels


def demo_frame(n=19735):
    r = np.random.default_rng(SEED)
    d = pd.DataFrame(r.normal(size=(n, 24)).cumsum(0) * 0.01 + r.normal(size=(n, 24)), columns=CHANNELS)
    d["Appliances"] = 90 + 40 * d[CHANNELS[:4]].mean(axis=1) + r.gamma(2, 25, n)
    return d


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# ---- 4-qubit statevector simulator (qubit 0 = most significant bit) ----------
def _ry(a):
    c, s = np.cos(a / 2), np.sin(a / 2)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)  # (...,2,2)


def _apply(psi, U, q):
    psi = np.moveaxis(psi, q + 1, -1)
    psi = np.einsum("bij,b...j->b...i", U, psi)
    return np.moveaxis(psi, -1, q + 1)


def _cnot_perm(c, t):
    perm = np.arange(16)
    for i in range(16):
        if (i >> (3 - c)) & 1:
            perm[i] = i ^ (1 << (3 - t))
    return perm


RING = [_cnot_perm(c, (c + 1) % 4) for c in range(4)]  # 0>1, 1>2, 2>3, 3>0
BITS = np.array([[(i >> (3 - q)) & 1 for q in range(4)] for i in range(16)])


def circuit(theta, X):
    """theta: (8,), X: (B,4) angles -> <Z_q> of shape (B,4)."""
    B = len(X)
    psi = np.zeros((B, 16)); psi[:, 0] = 1.0
    psi = psi.reshape(B, 2, 2, 2, 2)
    for q in range(4):
        psi = _apply(psi, _ry(X[:, q]), q)
    th = theta.reshape(2, 4)
    for l in range(2):
        for q in range(4):
            psi = _apply(psi, np.broadcast_to(_ry(np.array(th[l, q])), (B, 2, 2)), q)
        flat = psi.reshape(B, 16)
        for perm in RING:
            flat = flat[:, perm]
        psi = flat.reshape(B, 2, 2, 2, 2)
    prob = psi.reshape(B, 16) ** 2
    return prob @ (1 - 2 * BITS)


def spsa(X, t, steps=150, batch=256, rng=None):
    theta = rng.uniform(-0.1, 0.1, 8)
    loss = lambda th, idx: np.mean((circuit(th, X[idx])[:, 0] - t[idx]) ** 2)
    hist = []
    for k in range(1, steps + 1):
        a, c = 0.4 / k ** 0.3, 0.15 / k ** 0.1
        d = rng.choice([-1.0, 1.0], 8)
        idx = rng.integers(0, len(X), batch)
        g = (loss(theta + c * d, idx) - loss(theta - c * d, idx)) / (2 * c)
        theta = theta - a * g * d
        if k % 25 == 0 or k == 1:
            hist.append((k, float(loss(theta, idx))))
    return theta, hist


def route(p, entry=(0.30, 0.70), exit_=(0.20, 0.80)):
    m, prev = np.zeros(len(p), dtype=int), 0
    for i, v in enumerate(p):
        lo, hi = exit_ if prev else entry
        prev = int(lo < v < hi)
        m[i] = prev
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=URL)
    ap.add_argument("--demo", action="store_true", help="synthetic data, no download")
    ap.add_argument("--out", default="results.json")
    a = ap.parse_args()
    t0, rng = time.perf_counter(), np.random.default_rng(SEED)

    df = demo_frame() if a.demo else pd.read_csv(a.csv)
    n = len(df); ntr = int(0.7 * n)                       # chronological 70/30 split
    F = df[CHANNELS].to_numpy(float)
    lo, hi = F[:ntr].min(0), F[:ntr].max(0)
    F = (F - lo) / np.where(hi - lo == 0, 1, hi - lo)     # train-window limits only
    y = (df["Appliances"].to_numpy() > np.percentile(df["Appliances"].to_numpy()[:ntr], 75)).astype(int)

    A = np.stack([F[:, [CHANNELS.index(c) for c in g]].mean(1) for g in GROUPS.values()], 1)
    mu, sd = A[:ntr].mean(0), A[:ntr].std(0) + 1e-12
    X = np.pi * sigmoid((A - mu) / sd)                    # Eq. (1)
    Ftr, Fte, Xtr, Xte, ytr, yte = F[:ntr], F[ntr:], X[:ntr], X[ntr:], y[:ntr], y[ntr:]

    lr24 = LogisticRegression(class_weight="balanced", max_iter=1000).fit(Ftr, ytr)
    lr4 = LogisticRegression(class_weight="balanced", max_iter=1000).fit(Xtr, ytr)
    theta, hist = spsa(Xtr, 2.0 * ytr - 1.0, rng=rng)
    head = LogisticRegression(class_weight="balanced", max_iter=1000).fit(circuit(theta, Xtr), ytr)

    s = time.perf_counter(); p = lr24.predict_proba(Fte)[:, 1]; tc = (time.perf_counter() - s) / len(Fte) * 1e3
    s = time.perf_counter(); pq = head.predict_proba(circuit(theta, Xte))[:, 1]; tq = (time.perf_counter() - s) / len(Fte) * 1e3
    m = route(p); qcr = float(m.mean())
    pred = {"LR-24": (p > .5).astype(int), "LR-4": lr4.predict(Xte), "QNN-4q": (pq > .5).astype(int),
            "Hybrid": np.where(m == 1, pq > .5, p > .5).astype(int)}
    lat = {"LR-24": tc, "LR-4": tc, "QNN-4q": tc + tq, "Hybrid": tc + qcr * tq}
    ref = f1_score(yte, pred["LR-24"])
    out = {}
    for k, v in pred.items():
        f1 = f1_score(yte, v)
        out[k] = dict(F1=round(f1, 3), Acc=round(accuracy_score(yte, v), 3), ms=round(lat[k], 3),
                      dF1=round(f1 - ref, 3), gate_pass=bool(f1 - ref > -DELTA))
        print(f"{k:7s} F1={f1:.3f} Acc={out[k]['Acc']:.3f} ms/sample={lat[k]:.3f} dF1={f1-ref:+.3f} gate={'PASS' if out[k]['gate_pass'] else 'FAIL'}")
    tn, fp, fn, tp = confusion_matrix(yte, pred["Hybrid"]).ravel()
    out["hybrid_confusion"] = dict(TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp))
    out["QCR"] = round(qcr, 3); out["router_switches"] = int(np.abs(np.diff(m)).sum())
    out["spsa_loss"] = hist; out["theta"] = theta.round(4).tolist()
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"QCR={qcr:.3f} switches={out['router_switches']} test_n={len(Fte)} elapsed={time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()

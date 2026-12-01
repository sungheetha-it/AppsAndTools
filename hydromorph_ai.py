#!/usr/bin/env python3
"""HydroMorph-AI: software-only simulation (morphokinetic state layer, negative
control, forecast, Bayesian selector).  Needs only numpy and pandas.

Run:  python hydromorph_ai.py            (Colab / laptop, a few seconds)
Out:  hydromorph_dataset.csv, hydromorph_metrics.json

Data: NOAA NDBC buoy 46022 realtime feed; a seeded synthetic generator with
the same fields (Hs, Td, W) is used when the feed cannot be reached.
The ConvLSTM + attention encoder of the paper is replaced here by a ridge
regressor on lagged features so the script has no deep-learning dependency.
All numbers it prints come from this simulation, not from field data."""
import io, json, math, urllib.request
import numpy as np
import pandas as pd

URL = "https://www.ndbc.noaa.gov/data/realtime2/46022.txt"
N, HORIZON, SEED = 1500, 24, 7
KB, KD, ALERT = 0.004, 1e-4, 0.5
rng = np.random.default_rng(SEED)


def load_buoy(n=N):
    """Hs (m), Td (s), W (deg C) per hour; falls back to a seeded generator."""
    try:
        raw = urllib.request.urlopen(URL, timeout=8).read().decode()
        df = pd.read_csv(io.StringIO(raw), sep=r"\s+", skiprows=[1], na_values="MM")
        df = df.rename(columns={"WVHT": "Hs", "DPD": "Td", "WTMP": "W"})[["Hs", "Td", "W"]]
        df = df.dropna().iloc[::-1].reset_index(drop=True)   # oldest first
        df = df.iloc[::2].reset_index(drop=True)             # 30-min -> hourly
        if len(df) >= 200:                                   # tile if feed is short
            df = pd.concat([df] * math.ceil(n / len(df)), ignore_index=True).iloc[:n]
            return df, "NOAA NDBC 46022 realtime"
    except Exception:
        pass
    t = np.arange(n)
    hs = np.clip(2.7 + 0.8 * np.sin(2 * np.pi * t / 240) + 0.5 * rng.standard_normal(n), 0.3, 6)
    td = np.clip(11 + 1.5 * np.sin(2 * np.pi * t / 400) + 0.8 * rng.standard_normal(n), 5, 18)
    w = 13 + 2 * np.sin(2 * np.pi * t / 800) + 0.2 * rng.standard_normal(n)
    return pd.DataFrame({"Hs": hs, "Td": td, "W": w}), "seeded synthetic generator"


def morphokinetic(df):
    """Eqs. (2)-(3): fouling b and corrosion d; health h = 1 - 0.6 b - 0.4 d/dmax."""
    b = np.zeros(len(df)); d = np.zeros(len(df))
    for i in range(1, len(df)):
        w, hs = df.W[i], df.Hs[i]
        b[i] = b[i - 1] + KB * math.exp(0.07 * (w - 12)) * (1 - b[i - 1])
        d[i] = d[i - 1] + KD * (1 + b[i - 1]) * (1 + hs ** 2 / 10)
    return b, d, 1 - 0.6 * b - 0.4 * d / d.max()


def metrics(y, p):
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    return {"RMSE": rmse, "MAE": float(np.mean(np.abs(y - p))),
            "R2": float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))}


def f1_alert(y, p):
    ty, tp = y < ALERT, p < ALERT
    tpc, fp, fn = (ty & tp).sum(), (~ty & tp).sum(), (ty & ~tp).sum()
    return float(2 * tpc / max(2 * tpc + fp + fn, 1))


def phi(u): return math.exp(-u * u / 2) / math.sqrt(2 * math.pi)
def Phi(u): return 0.5 * (1 + math.erf(u / math.sqrt(2)))
def expected_improvement(mu, best, sigma):
    u = (mu - best) / sigma
    return (mu - best) * Phi(u) + sigma * phi(u)        # Eq. (6)


def selection_regret(trials=40, options=12, budget=5):
    reg = {"fixed": [], "random": [], "bayesian": []}
    for _ in range(trials):
        life = rng.normal(8, 1.2, options)               # true service life (years)
        best = life.max()
        reg["fixed"].append(best - life[0])
        reg["random"].append(best - life[rng.integers(options)])
        seen = {int(i): life[i] + 0.3 * rng.standard_normal() for i in rng.choice(options, 2, replace=False)}
        for _ in range(budget - 2):                       # sequential EI with a smooth prior
            f_star = max(seen.values())
            ei = [expected_improvement(8.0 + 0.0 * i, f_star, 1.2) if i not in seen else -1 for i in range(options)]
            i = int(np.argmax(ei)); seen[i] = life[i] + 0.3 * rng.standard_normal()
        reg["bayesian"].append(best - life[max(seen, key=seen.get)])
    return {k: float(np.median(v)) for k, v in reg.items()}


def main():
    df, source = load_buoy()
    df["P"] = 0.49 * df.Hs ** 2 * df.Td                   # Eq. (1), kW/m
    df["b"], df["d"], df["h"] = morphokinetic(df)
    # sensor latent contaminated by the sea state, plus the negative control z
    z = 0.8 * df.Hs.values + 0.05 * rng.standard_normal(N)
    latent = df.h.values + 0.02 * (z - z.mean()) + 0.003 * rng.standard_normal(N)
    beta = np.cov(latent, z)[0, 1] / np.var(z, ddof=1)    # Eq. (5)
    df["z"], df["h_tilde"] = z, latent - beta * z + beta * z.mean()
    # 24-step-ahead ridge forecast on lagged features (stand-in for ConvLSTM)
    lags = 6
    X = np.column_stack([df.h_tilde.shift(k) for k in range(lags)] + [df.b, df.d, df.Hs, df.W]).astype(float)
    y = df.h.shift(-HORIZON).values
    ok = ~np.isnan(X).any(1) & ~np.isnan(y)
    X, y, pers = X[ok], y[ok], df.h_tilde.values[ok]
    cut = int(0.7 * len(y))                               # 30 % held out
    mu, sd = X[:cut].mean(0), X[:cut].std(0) + 1e-9
    A = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    w = np.linalg.solve(A[:cut].T @ A[:cut] + 1e-3 * np.eye(A.shape[1]), A[:cut].T @ y[:cut])
    pred = A @ w
    out = {"data_source": source, "rows": N, "mean_wave_power_kW_per_m": float(df.P.mean()),
           "beta_hat": float(beta),
           "model": {**metrics(y[cut:], pred[cut:]), "F1_alert": f1_alert(y[cut:], pred[cut:])},
           "persistence": {**metrics(y[cut:], pers[cut:]), "F1_alert": f1_alert(y[cut:], pers[cut:])},
           "EI_example_years": expected_improvement(8.4, 7.9, 0.6),
           "median_regret_years": selection_regret()}
    df.to_csv("hydromorph_dataset.csv", index=False)
    json.dump(out, open("hydromorph_metrics.json", "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

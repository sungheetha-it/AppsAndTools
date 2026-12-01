"""CG-CRN: checkpoint-gated chaperone residual network (reference implementation).

Physics baseline (Abrams-style, 3 coefficients) + boosted residual learner
+ random-forest-spread checkpoint + per-prediction material passport.
Dataset: UCI Concrete Compressive Strength (1030 mixes).
Run:  python cgcrn_pipeline.py        (about 6 s on a free notebook CPU)
"""
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

URL = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
       "concrete/compressive/Concrete_Data.xls")
SEED = 0
MODEL_VERSION = "cg-crn-0.1"
COLS = ["c", "s", "f", "w", "sp", "ca", "fa", "age", "y"]


def physics_features(A):
    """ln(w/c) and ln(age): inputs of the baseline f0."""
    return np.c_[np.log(A["w"] / A["c"]), np.log(A["age"])]


def metrics(name, y, p, coverage=1.0):
    return {"model": name,
            "MAE": round(float(mean_absolute_error(y, p)), 2),
            "RMSE": round(float(np.sqrt(mean_squared_error(y, p))), 2),
            "R2": round(float(r2_score(y, p)), 2),
            "coverage": round(float(coverage), 2)}


def main():
    d = pd.read_excel(URL)  # needs xlrd: pip install xlrd
    d.columns = COLS
    X, y = d.drop(columns="y"), d["y"]
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.3, random_state=SEED)

    rf = RandomForestRegressor(200, random_state=SEED).fit(Xa, ya)
    gb = GradientBoostingRegressor(random_state=SEED).fit(Xa, ya)
    f0 = LinearRegression().fit(physics_features(Xa), ya)
    g = GradientBoostingRegressor(random_state=SEED).fit(
        Xa, ya - f0.predict(physics_features(Xa)))
    g_nophys = GradientBoostingRegressor(random_state=SEED).fit(Xa, ya)

    p0 = f0.predict(physics_features(Xb))
    p = p0 + g.predict(Xb)                        # y_hat = f0 + g
    s = np.std([t.predict(Xb.values) for t in rf.estimators_], axis=0)

    rows = [metrics("Physics baseline f0", yb, p0),
            metrics("Random forest", yb, rf.predict(Xb)),
            metrics("Gradient boosting", yb, gb.predict(Xb)),
            metrics("CG-CRN (ungated)", yb, p),
            metrics("Residual only, no f0", yb, g_nophys.predict(Xb))]
    for q in (0.9, 0.8, 0.7):
        k = s < np.quantile(s, q)                 # checkpoint
        rows.append(metrics(f"CG-CRN (gated, {int(q*100)}%)",
                            yb[k], p[k], k.mean()))
    print(pd.DataFrame(rows).to_string(index=False))

    # material passport: provenance for every prediction
    k80 = s < np.quantile(s, 0.8)
    passport = pd.DataFrame({
        "row_id": Xb.index, "y_hat_MPa": np.round(p, 2),
        "spread_s_MPa": np.round(s, 3), "released": k80,
        "model_version": MODEL_VERSION, "split_seed": SEED,
        "data_source": URL})
    passport.to_csv("passport.csv", index=False)
    with open("passport_meta.json", "w") as fh:
        json.dump({"model_version": MODEL_VERSION, "seed": SEED,
                   "dataset": URL, "gate_quantile": 0.8,
                   "gate_cutoff_MPa": float(np.quantile(s, 0.8))}, fh, indent=2)
    print("Saved passport.csv and passport_meta.json")


if __name__ == "__main__":
    main()

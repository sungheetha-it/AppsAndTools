#!/usr/bin/env python3
"""BASIS: Bayesian-abstaining spectral inference and vehicle-based surveillance.

Reproduces every number and figure dataset used in the manuscript.
Run:  python basis_simulation.py            (about 10 s on a CPU, seed 42)
Output: results.json (all quantities), data/basis_spectra.csv.gz (the dataset)
Requires: numpy, scipy, scikit-learn
"""
import json, os, time, gzip
import numpy as np
from scipy.signal import savgol_filter
from scipy.stats import ttest_ind
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.metrics import roc_curve, f1_score, confusion_matrix

t0 = time.time()
SEED = 42
rng = np.random.default_rng(SEED)
POLY = ["PE", "PP", "PS", "PET", "PVC", "PA"]
WN = np.linspace(400, 3200, 700)
BANDS = {  # (centre cm-1, relative amplitude, width) from published Raman band positions
    "PE": [(1062, .6, 9), (1130, .6, 9), (1295, 1.0, 10), (1440, .8, 12), (2850, 1.0, 14), (2883, .9, 12)],
    "PP": [(808, .7, 8), (841, .6, 8), (973, .5, 9), (1153, .6, 9), (1330, .5, 10), (1458, .8, 12), (2840, .9, 13), (2950, 1.0, 14)],
    "PS": [(621, .4, 7), (1001, 1.0, 7), (1031, .5, 7), (1155, .3, 9), (1583, .3, 9), (1602, .6, 8), (3054, .7, 14)],
    "PET": [(632, .3, 8), (858, .3, 8), (1096, .4, 9), (1286, .6, 9), (1615, 1.0, 9), (1727, .8, 10), (3080, .3, 14)],
    "PVC": [(637, .9, 9), (693, 1.0, 9), (1100, .3, 10), (1330, .4, 10), (1430, .5, 11), (2912, .8, 14)],
    "PA": [(935, .4, 9), (1080, .5, 10), (1130, .5, 10), (1297, .8, 10), (1440, .9, 12), (1640, .6, 10), (2900, 1.0, 14), (2930, .8, 12)],
}
N, SNRS = 1800, np.array([2, 4, 8, 16])


def make_spectrum(c, weather, snr):
    s = np.zeros_like(WN)
    for ctr, a, w in BANDS[POLY[c]]:
        s += a * rng.uniform(.7, 1.3) * np.exp(-0.5 * ((WN - ctr - rng.uniform(-7, 7)) / (w * rng.uniform(.9, 1.15))) ** 2)
    s += 0.9 * weather * np.exp(-0.5 * ((WN - 1715 - rng.uniform(-7, 7)) / 11.0) ** 2)
    s /= s.max()
    x = (WN - WN.min()) / np.ptp(WN)
    base = rng.uniform(.1, .5) + rng.uniform(-.4, .4) * x + rng.uniform(-.5, .5) * x ** 2 \
        + rng.uniform(.1, .5) * np.exp(-0.5 * ((x - rng.uniform(.2, .8)) / .25) ** 2)
    return s, s + base + rng.normal(0, 1.0 / snr, WN.size)


cls = np.arange(N) % 6
rng.shuffle(cls)
snr = rng.choice(SNRS, N)
wthr = np.where(rng.random(N) < .4, rng.uniform(.3, 1, N), 0.0)
clean, X = np.zeros((N, 700)), np.zeros((N, 700))
for i in range(N):
    clean[i], X[i] = make_spectrum(cls[i], wthr[i], snr[i])
F = savgol_filter(X, 11, 2, deriv=1, axis=1)
F = (F - F.mean(1, keepdims=True)) / F.std(1, keepdims=True)

idx = np.arange(N)
tr, te = train_test_split(idx, test_size=.4, stratify=cls, random_state=SEED)
ytr = cls[tr].copy()
flip = rng.random(len(tr)) < .05
ytr[flip] = rng.integers(0, 6, flip.sum())  # 5 percent label noise
yte = cls[te]
R = {"n": N, "n_train": len(tr), "n_test": len(te), "label_noise_rate": float(flip.mean())}


def lr(Xa, ya, seed=0):
    return LogisticRegression(C=1.0, max_iter=300).fit(Xa, ya)


def ens_proba(Xa, ya, Xb, M=10, seed=0):
    r = np.random.default_rng(seed)
    P = np.zeros((len(Xb), 6))
    for _ in range(M):
        b = r.integers(0, len(Xa), len(Xa))
        while len(np.unique(ya[b])) < 6:
            b = r.integers(0, len(Xa), len(Xa))
        P += lr(Xa[b], ya[b]).predict_proba(Xb)
    return P / M


def entropy(P):
    return -(P * np.log(np.clip(P, 1e-12, 1))).sum(1)


p_single = lr(F[tr], ytr).predict_proba(F[te])
p_rf = RandomForestClassifier(200, random_state=SEED, n_jobs=1).fit(F[tr], ytr).predict_proba(F[te])
p_ens = ens_proba(F[tr], ytr, F[te], 10, SEED)
MODELS = {"Single LR": p_single, "Random forest": p_rf, "Ensemble": p_ens}
acc = lambda P: float((P.argmax(1) == yte).mean())
R["accuracy"] = {k: acc(v) for k, v in MODELS.items()}
H = entropy(p_ens)
ok = p_ens.argmax(1) == yte

# gate
def sel_acc(conf_order, correct, cov):
    k = int(round(cov * len(correct)))
    return float(correct[conf_order[:k]].mean())

R["selective_accuracy"] = {str(c): sel_acc(np.argsort(H), ok, c) for c in (.5, .75, .9, 1.0)}
tau = np.quantile(H, .5)
R["gate_pass_at_0.5"] = int((H <= tau).sum())
R["accuracy_by_snr"] = {str(s): float(ok[snr[te] == s].mean()) for s in SNRS}

# A confusion matrix
R["A_confusion"] = confusion_matrix(yte, p_ens.argmax(1), labels=range(6)).tolist()
# B reference spectra (noise-free band component, pristine, mean per polymer), decimated
sel = slice(0, 700, 5)
R["B_wn"] = WN[sel].tolist()
R["B_spectra"] = [clean[(cls == c) & (wthr == 0)].mean(0)[sel].tolist() for c in range(6)]
# C PCA
pca = PCA(2, random_state=SEED).fit(F[tr])
Z = pca.transform(F[te])
R["C_pca_var"] = pca.explained_variance_ratio_.tolist()
R["C_pca"] = [Z[yte == c][:45].tolist() for c in range(6)]
# D ROC micro-average
grid = np.concatenate([np.linspace(0, .1, 16), np.linspace(.12, 1, 20)])
Y1 = np.eye(6)[yte]
R["D_roc_x"] = grid.tolist()
R["D_auc"], R["D_roc"] = {}, {}
for k, P in MODELS.items():
    f, t, _ = roc_curve(Y1.ravel(), P.ravel())
    R["D_roc"][k] = np.interp(grid, f, t).tolist()
    R["D_auc"][k] = float(np.trapezoid(t if False else np.interp(grid, f, t), grid))
# E reliability
conf = p_ens.max(1)
bins = np.linspace(0, 1, 11)
rel = []
ece = 0.0
for a, b in zip(bins[:-1], bins[1:]):
    m = (conf > a) & (conf <= b)
    if m.sum() >= 3:
        rel.append([float(conf[m].mean()), float(ok[m].mean()), int(m.sum())])
    if m.sum():
        ece += m.sum() / len(conf) * abs(conf[m].mean() - ok[m].mean())
R["E_reliability"], R["ECE_ensemble"] = rel, float(ece)


def ece_of(P):
    c, o = P.max(1), P.argmax(1) == yte
    return float(sum(((c > a) & (c <= b)).mean() * abs(c[(c > a) & (c <= b)].mean() - o[(c > a) & (c <= b)].mean())
                     for a, b in zip(bins[:-1], bins[1:]) if ((c > a) & (c <= b)).any()))

# F entropy histogram
edges = np.linspace(0, np.log(6) * .85, 13)
R["F_edges"] = edges.tolist()
R["F_correct"] = np.histogram(H[ok], edges)[0].tolist()
R["F_wrong"] = np.histogram(H[~ok], edges)[0].tolist()
R["F_clipped"] = int((H > edges[-1]).sum())
# G risk-coverage
covs = np.round(np.arange(.1, 1.0001, .05), 2)
R["G_cov"] = covs.tolist()
orders = {"Ensemble (entropy)": np.argsort(H), "Single LR (max prob)": np.argsort(-p_single.max(1)),
          "Random forest (max prob)": np.argsort(-p_rf.max(1))}
corr = {"Ensemble (entropy)": ok, "Single LR (max prob)": p_single.argmax(1) == yte, "Random forest (max prob)": p_rf.argmax(1) == yte}
R["G_risk"] = {k: [1 - sel_acc(orders[k], corr[k], c) for c in covs] for k in orders}
# H Welch test (SG-smoothed, linear-detrended spectra; weathered vs pristine)
S = savgol_filter(X, 11, 2, axis=1)
S = S - S.mean(1, keepdims=True)
w, p0 = wthr > 0, wthr == 0
_, pv = ttest_ind(S[w], S[p0], axis=0, equal_var=False)
nl = -np.log10(np.clip(pv, 1e-300, 1))
R["H_significant_bins"] = int((pv < 1e-3).sum())
R["H_peak_wn"] = float(WN[np.argmax(nl)])
bl = nl.reshape(140, 5).max(1)
R["H_wn"], R["H_nl"] = WN.reshape(140, 5).mean(1).tolist(), np.minimum(bl, 40).tolist()
# I entropy box plot by SNR
box = []
for s in SNRS:
    h = np.sort(H[snr[te] == s])
    q1, md, q3 = np.percentile(h, [25, 50, 75])
    lo, hi = h[h >= q1 - 1.5 * (q3 - q1)].min(), h[h <= q3 + 1.5 * (q3 - q1)].max()
    box.append([float(v) for v in (lo, q1, md, q3, hi)])
R["I_box"] = box
# J learning curve
sizes = [120, 240, 400, 600, 800, 1080]
lc = []
for n in sizes:
    a = []
    for rep in range(3):
        r = np.random.default_rng(100 + rep)
        s = r.choice(len(tr), n, replace=False)
        a.append(acc(ens_proba(F[tr][s], ytr[s], F[te], 6, rep)))
    lc.append([float(np.mean(a)), float(np.std(a))])
R["J_sizes"], R["J_curve"] = sizes, lc
# K / L spatial routing
g = gaussian_filter(rng.gamma(2.0, 1.0, (10, 10)), 1.2)
g = (g - g.min()) / np.ptp(g)
cells = np.array([(i, j) for i in range(10) for j in range(10)])
gv = g.ravel()


def rmse(S_):
    d = cdist(cells, cells[S_])
    return float(np.sqrt(np.mean((gv - gv[np.array(S_)[d.argmin(1)]]) ** 2)))


def maximin(K):
    S_ = [int(gv.argmax())]
    while len(S_) < K:
        S_.append(int(cdist(cells, cells[S_]).min(1).argmax()))
    return S_

rr = np.random.default_rng(SEED)
KS = [4, 8, 12, 16, 20]
R["L_K"], R["L_random"], R["L_maximin"] = KS, [], []
for K in KS:
    v = [rmse(rr.choice(100, K, replace=False)) for _ in range(200)]
    R["L_random"].append([float(np.mean(v)), float(np.std(v))])
    R["L_maximin"].append(rmse(maximin(K)))
R["K_load"] = g.tolist()
R["K_sites"] = maximin(12)
R["rmse_random_12"], R["rmse_maximin_12"] = R["L_random"][2][0], R["L_maximin"][2]
# M answered/deferred per SNR: answered-correct, answered-wrong, deferred-correct, deferred-wrong
m_ = []
for s in SNRS:
    k = snr[te] == s
    ans = H[k] <= tau
    c_ = ok[k]
    m_.append([float((ans & c_).mean()), float((ans & ~c_).mean()), float((~ans & c_).mean()), float((~ans & ~c_).mean())])
R["M_stack"] = m_
# N radar
rad = {}
for k, P in MODELS.items():
    o = P.argmax(1) == yte
    rad[k] = [float(o.mean()), float(f1_score(yte, P.argmax(1), average="macro")),
              sel_acc(np.argsort(-P.max(1)) if k != "Ensemble" else np.argsort(H), o, .75),
              1 - ece_of(P), float(o[snr[te] == 2].mean())]
R["N_radar"] = rad
# O per-polymer F1
R["O_f1"] = {k: f1_score(yte, P.argmax(1), average=None).tolist() for k, P in MODELS.items()}
R["runtime_s"] = round(time.time() - t0, 1)

os.makedirs("data", exist_ok=True)
with gzip.open("data/basis_spectra.csv.gz", "wt") as fh:
    fh.write("id,polymer,weathering,snr,split," + ",".join(f"w{int(v)}" for v in WN) + "\n")
    sp = np.array(["train"] * N, dtype=object); sp[te] = "test"
    for i in range(N):
        fh.write(f"{i},{POLY[cls[i]]},{wthr[i]:.3f},{snr[i]},{sp[i]}," + ",".join(f"{v:.4f}" for v in X[i]) + "\n")
json.dump(R, open("results.json", "w"))
print(json.dumps({k: R[k] for k in ("accuracy", "selective_accuracy", "gate_pass_at_0.5", "accuracy_by_snr", "H_significant_bins",
                                   "H_peak_wn", "rmse_random_12", "rmse_maximin_12", "ECE_ensemble", "D_auc", "runtime_s")}, indent=1))

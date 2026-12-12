"""EdgeDR-Screen: reproducible companion code (position paper, no measured results).

Part 1 regenerates blocks A-F of the consolidated results table from the closed-form
PLACEHOLDER functions in the manuscript and checks them against the printed values.
Part 2 is a documented pipeline skeleton (distillation loss, gate, retention) in NumPy.
Nothing here uses patient data; datasets (public, de-identified):
  EyePACS : https://www.kaggle.com/c/diabetic-retinopathy-detection
  APTOS   : https://www.kaggle.com/c/aptos2019-blindness-detection
"""
from decimal import Decimal, ROUND_HALF_UP
import numpy as np

def r(x, nd):                       # round half up, as printed in the table
    q = Decimal(1).scaleb(-nd)
    return float(Decimal(str(round(float(x), 9))).quantize(q, rounding=ROUND_HALF_UP))

# ---- closed-form placeholder surfaces (manuscript, Results) ----
Rg   = lambda rho, T: 1 - 0.42 * rho**1.7 - 0.004 * T
Einf = lambda rho, f: 0.085 * (1 - rho) * f
Dfr  = lambda tau, rho: 5 + 60 * tau * (0.4 + rho)
Lat  = lambda rho, f: 24000 * (1 - rho) / f
Reff = lambda tau, rho: 1 - 0.42 * rho**1.7 * (1 - 0.55 * tau)
Ram  = lambda rho, b: 32.4 * (1 - rho) * b

rho4, T5, f5 = [0.1, 0.3, 0.5, 0.7], [2, 4, 6, 8, 10], [48, 96, 144, 192, 240]
tau4, rho5, b5 = [0.1, 0.3, 0.5, 0.7], [0.1, 0.3, 0.5, 0.7, 0.8], [2, 4, 8, 16, 32]

def grid(fn, rows, cols, nd):
    return [[r(fn(a, c), nd) for c in cols] for a in rows]

BLOCKS = {
 "A  Rg(rho,T)":        (grid(Rg, rho4, T5, 2),   [[.98,.98,.97,.96,.95],[.94,.93,.92,.91,.91],[.86,.85,.85,.84,.83],[.76,.75,.75,.74,.73]]),
 "B  Einf(rho,f) mJ":   (grid(Einf, rho4, f5, 1), [[3.7,7.3,11.0,14.7,18.4],[2.9,5.7,8.6,11.4,14.3],[2.0,4.1,6.1,8.2,10.2],[1.2,2.4,3.7,4.9,6.1]]),
 "C  D(tau,rho) %":     (grid(Dfr, tau4, rho5, 0),[[8,9,10,12,12],[14,18,21,25,27],[20,26,32,38,41],[26,34,43,51,55]]),
 "D  L(rho,f) ms":      (grid(Lat, rho4, f5, 0),  [[450,225,150,113,90],[350,175,117,88,70],[250,125,83,63,50],[150,75,50,38,30]]),
 "E  Reff(tau,rho)":    (grid(Reff, tau4, rho5, 2),[[.99,.95,.88,.78,.73],[.99,.95,.89,.81,.76],[.99,.96,.91,.83,.79],[.99,.97,.92,.86,.82]]),
 "F  RAM(rho,b) KB":    (grid(Ram, rho4, b5, 0),  [[58,117,233,467,933],[45,91,181,363,726],[32,65,130,259,518],[19,39,78,156,311]]),
}

def regenerate_and_check():
    bad = 0
    for name, (calc, printed) in BLOCKS.items():
        print("Block", name)
        for row in calc: print("   ", row)
        diff = [(i, j, calc[i][j], printed[i][j]) for i in range(4) for j in range(5)
                if abs(calc[i][j] - printed[i][j]) > 1e-9]
        bad += len(diff)
        print("    -> matches printed table" if not diff else f"    -> MISMATCH {diff}")
    print("Total mismatching cells:", bad)
    return bad

# ---- Part 2: pipeline skeleton (functions only; plug real logits/data in) ----
def softmax(z, T=1.0):
    z = np.asarray(z, float) / T
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

def distill_loss(z_s, z_t, y, alpha=0.5, T=4.0):
    """Eq. (1): alpha*CE + (1-alpha)*T^2*KL(teacher_T || student_T). y = integer labels."""
    p_s = softmax(z_s); ce = -np.log(p_s[np.arange(len(y)), y] + 1e-12).mean()
    pt, ps = softmax(z_t, T), softmax(z_s, T)
    kl = (pt * (np.log(pt + 1e-12) - np.log(ps + 1e-12))).sum(axis=-1).mean()
    return alpha * ce + (1 - alpha) * T**2 * kl

def compression_ratio(p_student, p_teacher):            # Eq. (2)
    return 1 - p_student / p_teacher

def gate(probs, tau):                                   # Eq. (3): True = local grade, False = defer
    s = np.sort(probs, axis=-1)
    return (s[..., -1] - s[..., -2]) >= tau

def energy(macs, mem, e_mac, e_acc):                    # Eq. (4): constants MUST be measured on the board
    return float(np.sum(np.asarray(macs) * e_mac + np.asarray(mem) * e_acc))

def retention(sens_student, sens_teacher):              # Eq. (5), per grade
    return np.asarray(sens_student, float) / np.asarray(sens_teacher, float)

# TODO (real study): 1) load APTOS/EyePACS, 2) pre-process (green channel, CLAHE, resize),
# 3) train teacher, 4) structured pruning of MobileNet-family student, 5) distil with
# alpha in {0.3,0.5,0.7}, T in {2,4,8}, 6) INT8 post-training quantization,
# 7) profile RAM/latency/energy on the board, 8) calibrate tau on a held-out split.

if __name__ == "__main__":
    regenerate_and_check()
    print("compression_ratio(1.15M,5.4M) =", round(compression_ratio(1.15, 5.4), 3))

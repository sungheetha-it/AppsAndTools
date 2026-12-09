# %% [markdown]
# # EdgeDR-Screen: reproducible companion code
# **Ultra-Lightweight Edge-AI Framework for Real-Time Diabetic Retinopathy Screening in Low-Resource Clinics**
#
# This notebook accompanies the position paper. It (1) regenerates every value of the consolidated
# results table (Table 3, blocks A-F) from the closed-form **placeholder** functions of the Methods
# section, (2) checks each regenerated value against the number printed in the manuscript, and
# (3) provides a documented skeleton of the pruning / distillation / quantization / referral-gate pipeline.
#
# **Important:** all numbers in blocks A-F are synthetic, hand-chosen illustrations of the hypothesis space.
# They are *not* measured results. No human participants or clinical evaluators are involved.
#
# Public datasets (links also in the paper):
# * EyePACS / Kaggle Diabetic Retinopathy Detection: https://www.kaggle.com/c/diabetic-retinopathy-detection
# * APTOS 2019 Blindness Detection: https://www.kaggle.com/c/aptos2019-blindness-detection

# %%
import math
import numpy as np

def round_half_up(x, nd=0):
    """Round half away from zero (matches the rounding used in the manuscript table)."""
    f = 10 ** nd
    return math.floor(x * f + 0.5 + 1e-9) / f

# %% [markdown]
# ## 1. Closed-form placeholder functions (Methods section, Eqs. 1-5 and Results blocks A-F)

# %%
def compression_ratio(p_student, p_teacher):          # Eq. (2)
    return 1.0 - p_student / p_teacher

def R_g(rho, T):                                      # block A
    return 1 - 0.42 * rho ** 1.7 - 0.004 * T

def E_inf(rho, f):                                    # block B (mJ)
    return 0.085 * (1 - rho) * f

def deferral(tau, rho):                               # block C (%)
    return 5 + 60 * tau * (0.4 + rho)

def latency(rho, f):                                  # block D (ms)
    return 24000 * (1 - rho) / f

def R_g_eff(tau, rho):                                # block E
    return 1 - 0.42 * rho ** 1.7 * (1 - 0.55 * tau)

def peak_ram(rho, b):                                 # block F (KB)
    return 32.4 * (1 - rho) * b

# %% [markdown]
# ## 2. Regenerate the consolidated results table (blocks A-F)

# %%
RHO4 = [0.1, 0.3, 0.5, 0.7]
blocks = {
    "A": dict(title="R_g(rho,T)",  rows=RHO4, cols=[2, 4, 6, 8, 10],
              fn=R_g, nd=2, rl="rho", cl="T"),
    "B": dict(title="E_inf(rho,f) [mJ]", rows=RHO4, cols=[48, 96, 144, 192, 240],
              fn=E_inf, nd=1, rl="rho", cl="f (MHz)"),
    "C": dict(title="D(tau,rho) [%]", rows=[0.1, 0.3, 0.5, 0.7], cols=[0.1, 0.3, 0.5, 0.7, 0.8],
              fn=deferral, nd=0, rl="tau", cl="rho"),
    "D": dict(title="L(rho,f) [ms]", rows=RHO4, cols=[48, 96, 144, 192, 240],
              fn=latency, nd=0, rl="rho", cl="f (MHz)"),
    "E": dict(title="R_g^eff(tau,rho)", rows=[0.1, 0.3, 0.5, 0.7], cols=[0.1, 0.3, 0.5, 0.7, 0.8],
              fn=R_g_eff, nd=2, rl="tau", cl="rho"),
    "F": dict(title="Peak RAM [KB]", rows=RHO4, cols=[2, 4, 8, 16, 32],
              fn=peak_ram, nd=0, rl="rho", cl="b (bits)"),
}

def build(block):
    b = blocks[block]
    return np.array([[round_half_up(b["fn"](r, c), b["nd"]) for c in b["cols"]] for r in b["rows"]])

results = {k: build(k) for k in blocks}

for k, b in blocks.items():
    print(f"\nBlock {k}: {b['title']}   (rows: {b['rl']}, cols: {b['cl']})")
    print("        " + "".join(f"{c:>8}" for c in b["cols"]))
    for r, row in zip(b["rows"], results[k]):
        fmt = (lambda v: f"{v:8.{b['nd']}f}")
        print(f"{r:>8}" + "".join(fmt(v) for v in row))

# %% [markdown]
# ## 3. Verify against the values printed in the manuscript (Table 3)

# %%
PAPER = {
 "A": [[0.98,0.98,0.97,0.96,0.95],[0.94,0.93,0.92,0.91,0.91],[0.86,0.85,0.85,0.84,0.83],[0.76,0.75,0.75,0.74,0.73]],
 "B": [[3.7,7.3,11.0,14.7,18.4],[2.9,5.7,8.6,11.4,14.3],[2.0,4.1,6.1,8.2,10.2],[1.2,2.4,3.7,4.9,6.1]],
 "C": [[8,9,10,12,12],[14,18,21,25,27],[20,26,32,38,41],[26,34,43,51,55]],
 "D": [[450,225,150,113,90],[350,175,117,88,70],[250,125,83,63,50],[150,75,50,38,30]],
 "E": [[0.99,0.95,0.88,0.78,0.73],[0.99,0.95,0.89,0.81,0.76],[0.99,0.96,0.91,0.83,0.79],[0.99,0.97,0.92,0.86,0.82]],
 "F": [[58,117,233,467,933],[45,91,181,363,726],[32,65,130,259,518],[19,39,78,156,311]],
}
all_ok = True
for k in blocks:
    ok = np.allclose(results[k], np.array(PAPER[k]), atol=1e-9)
    all_ok &= ok
    print(f"Block {k}: {'MATCHES manuscript' if ok else 'MISMATCH'}")
assert all_ok, "Regenerated values differ from the manuscript table."

# Headline statements quoted in the Results section
print("\nBlock A: R_g(0.1,2) =", round_half_up(R_g(0.1, 2), 2), "; R_g(0.7,10) =", round_half_up(R_g(0.7, 10), 2))
print("Block B: E range =", results["B"].min(), "-", results["B"].max(), "mJ")
print("Block C: deferral range =", results["C"][0, 0], "-", results["C"][-1, -1], "%")
print("Block D: latency range =", results["D"].min(), "-", results["D"].max(), "ms")
print("Block E: R_g^eff range =", results["E"].min(), "-", results["E"].max())
print("Block F: 8-bit RAM range =", results["F"][-1, 2], "-", results["F"][0, 2], "KB")
print("H1 check on the placeholder surface (worst case T=10): R_g >= 0.9 only for rho <= ",
      max(r for r in np.arange(0.05, 0.76, 0.01) if R_g(r, 10) >= 0.9).round(2))

# %% [markdown]
# ## 4. Export Table 3 blocks as LaTeX rows (optional)

# %%
def latex_rows(block):
    b = blocks[block]
    out = []
    for r, row in zip(b["rows"], results[block]):
        out.append(f"{r} & " + " & ".join(f"{v:.{b['nd']}f}" for v in row) + r" \\")
    return "\n".join(out)

print(latex_rows("A"))

# %% [markdown]
# ## 5. Pipeline skeleton (Methods: Eqs. 1-5)
# The functions below are numpy-only so that they run anywhere. Framework-specific pieces
# (pruning, INT8 conversion) are documented as TODO hooks to be completed with real fundus data.

# %%
def softmax(z, T=1.0):
    z = np.asarray(z, dtype=float) / T
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

def distillation_loss(y_onehot, z_s, z_t, alpha=0.5, T=4.0):
    """Eq. (1): L = alpha*CE(y, y_s) + (1-alpha)*T^2*KL(softmax(z_t/T) || softmax(z_s/T))."""
    p_s = softmax(z_s)
    ce = -np.sum(y_onehot * np.log(p_s + 1e-12), axis=-1).mean()
    q_t, q_s = softmax(z_t, T), softmax(z_s, T)
    kl = np.sum(q_t * (np.log(q_t + 1e-12) - np.log(q_s + 1e-12)), axis=-1).mean()
    return alpha * ce + (1 - alpha) * T ** 2 * kl

def softmax_margin(probs):
    """Delta = max_k p_k - second-max_k p_k (Eq. 3)."""
    s = np.sort(probs, axis=-1)
    return s[..., -1] - s[..., -2]

def referral_gate(probs, tau):
    """Eq. (3): local grade if Delta >= tau, otherwise defer to specialist review."""
    delta = softmax_margin(probs)
    return np.where(delta >= tau, "local", "defer"), delta

def energy_per_inference(macs, mem, e_mac, e_acc):
    """Eq. (4): sum over layers of MACs_l*e_MAC + Mem_l*e_acc (constants must be MEASURED on the board)."""
    return float(np.sum(np.asarray(macs) * e_mac + np.asarray(mem) * e_acc))

def sensitivity_retention(sens_student, sens_teacher):
    """Eq. (5): R_g = Sens_g(student) / Sens_g(teacher) per DR grade."""
    return np.asarray(sens_student) / np.asarray(sens_teacher)

# %% [markdown]
# ### Smoke test of the skeleton on SYNTHETIC logits (no dataset, illustrative only)

# %%
rng = np.random.default_rng(0)
z_teacher = rng.normal(0, 2.0, size=(1000, 5))
z_student = z_teacher + rng.normal(0, 0.8, size=(1000, 5))
y = np.eye(5)[z_teacher.argmax(1)]

print("Distillation loss (alpha,T) grid from the study design:")
for a in (0.3, 0.5, 0.7):
    print(f"  alpha={a}: " + ", ".join(f"T={T}: {distillation_loss(y, z_student, z_teacher, a, T):.3f}" for T in (2, 4, 8)))

probs = softmax(z_student)
for tau in (0.1, 0.3, 0.5, 0.7):
    dec, _ = referral_gate(probs, tau)
    print(f"tau={tau}: synthetic deferral rate = {np.mean(dec == 'defer') * 100:.1f}%")

print("rho for 5.4M -> 1.1M parameters:", round(compression_ratio(1.1, 5.4), 3))
print("Sens retention demo:", sensitivity_retention([0.97, 0.90, 0.86, 0.83, 0.80], [0.99, 0.96, 0.94, 0.93, 0.92]).round(3))

# %% [markdown]
# ## 6. Hooks to complete with real data (not executed here)
# 1. Download EyePACS / APTOS 2019 with the Kaggle API (`kaggle competitions download -c aptos2019-blindness-detection`).
# 2. Pre-process: green channel + CLAHE + resize to a fixed square input.
# 3. Train a MobileNet-family teacher; apply structured channel pruning; distil with the (alpha, T) grid above.
# 4. INT8 post-training quantization with a small representative image set (e.g. TensorFlow Lite or PyTorch).
# 5. Profile peak RAM, latency and energy on the target board or an instruction-level simulator; fit e_MAC and e_acc.
# 6. Calibrate tau on a held-out split and audit per-grade sensitivity retention R_g (H1-H3).

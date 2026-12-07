#!/usr/bin/env python3
"""
EdgeDR-Screen -- companion code for the manuscript
"Towards Ubiquitous Edge-AI: A Conceptual Framework for Low-Power Real-Time
Diabetic Retinopathy Screening in Resource-Constrained Settings".

Part 1 (no dependencies beyond the standard library)
    Regenerates every value of the consolidated results table (blocks A-F)
    from the closed-form placeholder functions. These values are SYNTHETIC
    illustrations of the hypothesis space, not measured results.
        python edgedr_screen.py tables        # human-readable grids
        python edgedr_screen.py latex         # LaTeX rows for the table

Part 2 (needs TensorFlow >= 2.12 and tensorflow-model-optimization)
    Documented skeleton of the study protocol: distillation loss (Eq. 1),
    compression ratio (Eq. 2), confidence gate (Eq. 3), per-grade sensitivity
    retention (Eq. 5), INT8 post-training quantization.
    Datasets (public, de-identified):
        EyePACS : https://www.kaggle.com/c/diabetic-retinopathy-detection
        APTOS   : https://www.kaggle.com/c/aptos2019-blindness-detection
"""
import sys

# ----------------------------------------------------------------- Part 1 --
def r_g(rho, T):        return 1 - 0.42 * rho ** 1.7 - 0.004 * T            # block A
def e_inf(rho, f):      return 0.085 * (1 - rho) * f                         # block B (mJ)
def deferral(tau, rho): return 5 + 60 * tau * (0.4 + rho)                    # block C (%)
def latency(rho, f):    return 24000 * (1 - rho) / f                         # block D (ms)
def r_eff(tau, rho):    return 1 - 0.42 * rho ** 1.7 * (1 - 0.55 * tau)      # block E
def ram_kb(rho, b):     return 32.4 * (1 - rho) * b                          # block F (KB)

BLOCKS = [
    ("A  R_g(rho,T)",        "rho\\T",   [0.1, 0.3, 0.5, 0.7], [2, 4, 6, 8, 10],        r_g,      2),
    ("B  E_inf(rho,f) mJ",   "rho\\f",   [0.1, 0.3, 0.5, 0.7], [48, 96, 144, 192, 240], e_inf,    1),
    ("C  deferral(tau,rho) %", "tau\\rho", [0.1, 0.3, 0.5, 0.7], [0.1, 0.3, 0.5, 0.7, 0.8], deferral, 0),
    ("D  latency(rho,f) ms", "rho\\f",   [0.1, 0.3, 0.5, 0.7], [48, 96, 144, 192, 240], latency,  0),
    ("E  R_eff(tau,rho)",    "tau\\rho", [0.1, 0.3, 0.5, 0.7], [0.1, 0.3, 0.5, 0.7, 0.8], r_eff,    2),
    ("F  peak RAM(rho,b) KB", "rho\\b",  [0.1, 0.3, 0.5, 0.7], [2, 4, 8, 16, 32],        ram_kb,   0),
]

def print_tables(latex=False):
    for title, corner, rows, cols, fn, nd in BLOCKS:
        print(("%% " if latex else "") + title)
        print(("%% " if latex else "") + corner + "  " + "  ".join(str(c) for c in cols))
        for r in rows:
            vals = [f"{fn(r, c):.{nd}f}" for c in cols]
            print(f"{r} & " + " & ".join(vals) + r" \\" if latex else f"{r:>4}  " + "  ".join(f"{v:>6}" for v in vals))
        print()

# ----------------------------------------------------------------- Part 2 --
def compression_ratio(p_student, p_teacher):
    """Eq. (2)."""
    return 1.0 - p_student / p_teacher

def gate(probs, tau):
    """Eq. (3): return 'local' if softmax margin >= tau, else 'defer'."""
    s = sorted(probs, reverse=True)
    return "local" if (s[0] - s[1]) >= tau else "defer"

def retention(sens_student, sens_teacher):
    """Eq. (5): per-grade sensitivity retention R_g."""
    return {g: sens_student[g] / sens_teacher[g] for g in sens_teacher}

def build_pipeline():
    """Skeleton only: fill in data loading for EyePACS/APTOS and run on a GPU."""
    import tensorflow as tf
    import tensorflow_model_optimization as tfmot

    IMG = 224  # fixed square input after green-channel + CLAHE pre-processing

    def preprocess(img):
        import cv2
        g = img[..., 1]                                           # green channel
        g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
        return cv2.resize(g, (IMG, IMG))[..., None] / 255.0

    def backbone(alpha_w):
        return tf.keras.applications.MobileNetV2(
            input_shape=(IMG, IMG, 3), alpha=alpha_w, weights=None, classes=5)

    def distill_loss(y, z_s, z_t, alpha=0.5, T=4.0):
        """Eq. (1): alpha*CE + (1-alpha)*T^2*KL(softmax(z_t/T) || softmax(z_s/T))."""
        ce = tf.keras.losses.sparse_categorical_crossentropy(y, z_s, from_logits=True)
        kl = tf.keras.losses.KLD(tf.nn.softmax(z_t / T), tf.nn.softmax(z_s / T))
        return alpha * ce + (1 - alpha) * (T ** 2) * kl

    teacher = backbone(1.0)
    student = backbone(0.35)
    # structured/magnitude pruning of the student (target sparsity from the rho sweep)
    pruned = tfmot.sparsity.keras.prune_low_magnitude(
        student, pruning_schedule=tfmot.sparsity.keras.ConstantSparsity(0.5, 0))

    def to_int8(model, rep_data):
        conv = tf.lite.TFLiteConverter.from_keras_model(model)
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = rep_data
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        return conv.convert()          # flat buffer for TFLite-Micro (Cortex-M)

    return teacher, pruned, distill_loss, to_int8

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "tables"
    if mode in ("tables", "latex"):
        print_tables(latex=(mode == "latex"))
    else:
        build_pipeline()

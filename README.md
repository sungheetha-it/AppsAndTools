# QMalware-VQC

Four-qubit, two-frequency quantum kernel (data re-uploading, exact NumPy statevector simulation)
for polymorphic malware detection. Companion code for the paper
"QMalware-VQC: Parameterized Variational Quantum Circuits and Quantum Kernel Feature Mapping
for High-Dimensional Polymorphic Malware Detection in NISQ Environments".

## Dataset
TUANDROMD, UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/813/tuandromd
The script downloads it automatically and falls back to a binary surrogate (4,465 x 241) if it cannot.

## Run
    pip install -r requirements.txt
    python qmalware_vqc.py                      # writes results.json
    python qmalware_vqc.py --panels panels.tex  # also writes the Fig. 8 panel data

Runs in about 10 seconds on a laptop. Works in Google Colab without changes.

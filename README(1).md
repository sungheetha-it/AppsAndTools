# QEdge-Stream

Simulated 4-qubit ring circuit + hysteretic router + non-inferiority gate for IoT-edge telemetry.

- Dataset: https://archive.ics.uci.edu/ml/machine-learning-databases/00374/energydata_complete.csv
- Run: `pip install numpy pandas scikit-learn` then `python qedge_stream.py` (use `--demo` for an offline smoke test)
- Output: console table + `results.json` (metrics, confusion matrix, QCR, router switches, SPSA loss, angles)
- Paper: `main.tex` (compile with pdfLaTeX on Overleaf; no extra files needed)

Numbers printed by the script come from your own run and may differ from the sample values in the paper.

# CG-CRN for composite property prediction

Checkpoint-gated chaperone residual network: physics baseline + boosted residual + ensemble-spread gate + material passport.

- Dataset (UCI Concrete Compressive Strength): https://archive.ics.uci.edu/ml/machine-learning-databases/concrete/compressive/Concrete_Data.xls
- Run: `pip install -r requirements.txt && python cgcrn_pipeline.py`
- Output: metric table (replace the sample values in the paper) plus `passport.csv`.
- Paper figures are LaTeX/pgfplots in `main.tex`; all dashboard values are illustrative until replaced by this script's output.
- Licence: BSD-3-Clause suggested (add a LICENSE file).

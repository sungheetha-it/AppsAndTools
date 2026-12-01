# OntoPharm-RWE

Proof-of-concept pipeline for the paper "OntoPharm-RWE: A Scalable Knowledge-Graph and
Biomedical Ontology Framework for Contextual Real-World Evidence Synthesis in Immersive
Pharmacovigilance".

- Dataset: openFDA drug adverse-event data, https://open.fda.gov/data/downloads/
  (API: https://api.fda.gov/drug/event.json)
- Code: `ontopharm_rwe.py` (Python 3.8+, standard library only)
- Manuscript: `main.tex` (compiles on Overleaf with pdfLaTeX)

## Run
    python ontopharm_rwe.py

Outputs go to `results/`: `scores.csv`, `top20_scene.json`, `supp_stage_01.csv` ... `supp_stage_12.csv`.

All numbers in the paper are illustrative sample values from a proof-of-concept simulation;
live openFDA data will give different results. Licence: Apache-2.0.

## Upload to GitHub
    git init && git add . && git commit -m "OntoPharm-RWE"
    git branch -M main
    git remote add origin https://github.com/YOUR-USERNAME/OntoPharm-RWE.git
    git push -u origin main

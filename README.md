# HydroMorph-AI

Software-only simulation accompanying the paper *HydroMorph-AI: Spatio-Temporal
Morphokinetic Deep Learning for Marine Renewable Energy Component Selection and
Offshore Predictive Maintenance*.

## Run
```bash
pip install -r requirements.txt
python hydromorph_ai.py
```
Writes `hydromorph_dataset.csv` (Hs, Td, W, P, b, d, h, z, h_tilde) and
`hydromorph_metrics.json`. Runs in seconds on a free Colab notebook.

## Data
NOAA National Data Buoy Center, station 46022:
- Station page: https://www.ndbc.noaa.gov/station_page.php?station=46022
- Realtime feed: https://www.ndbc.noaa.gov/data/realtime2/46022.txt
- Archive: https://www.ndbc.noaa.gov/data/historical/stdmet/

If the feed is unreachable the script uses a seeded synthetic generator with the same fields.

## Notes
- The ConvLSTM + attention encoder is replaced by a ridge regressor on lagged features so that
  only numpy/pandas are required. Metrics printed by the script come from this simulation and
  will not match the illustrative sample values in the manuscript exactly.
- The 15 dashboard panels in the manuscript are LaTeX/pgfplots drawings of sample values.

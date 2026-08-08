# 🏁 Podium Predictor

A gradient-boosted machine learning model that predicts a Formula 1 driver's odds of a top-3 finish — trained on 70+ years of real race data, validated on a held-out season, and served through a browser app that runs the actual trained model client-side.

**[▶ Try the live app](./app/index.html)** — open in any browser, no server required.

![App screenshot](./assets/app_screenshot.png)

---

## The problem

Grid position alone is a strong predictor of a podium finish, but it's not the whole story — driver form, team pace, and how prone a circuit is to reshuffling the order all matter. This project asks: **given only information available before lights-out, what's the probability a driver finishes top 3?**

## Approach

**Data.** Ergast/F1 historical results, 1950–2021 (~23,400 driver-race entries after cleaning), sourced from a public GitHub mirror of the classic Kaggle F1 dataset.

**Feature engineering.** Every feature is computed using *only information available before the race*, with rolling stats shifted so a race never sees its own outcome:

| Feature | Description |
|---|---|
| `grid` | Starting grid position |
| `driver_recent_form` | Avg. finish position, driver's last 5 races |
| `driver_recent_points` | Avg. points, driver's last 5 races |
| `team_recent_pace` | Avg. constructor points, last 5 races |
| `team_recent_form` | Avg. constructor finish position, last 5 races |
| `quali_gap_ms` | Qualifying gap to pole, in milliseconds |
| `circuit_overtake_diff` | Historical avg. \|grid − finish\| at that circuit — a proxy for how much a track shuffles the running order |
| `driver_circuit_experience` | Prior starts by this driver at this circuit |

**Model.** `scikit-learn` `GradientBoostingClassifier` — 120 trees, max depth 3, learning rate 0.08.

**Validation.** A **time-based split**, not a random one: train on every season before 2021, test only on 2021. This matters — a random split leaks future information (a driver's 2021 form would help predict their 2015 races), so it's the only honest way to measure whether this generalizes to races the model has never seen.

## Results

| Metric | Score |
|---|---|
| Accuracy | **88.5%** |
| ROC-AUC | **0.925** |
| Precision (podium calls that were right) | 63.9% |
| Recall (real podiums it caught) | 59.0% |

<table>
<tr>
<td><img src="./assets/roc_curve.png" width="400"/></td>
<td><img src="./assets/confusion_matrix.png" width="360"/></td>
</tr>
<tr>
<td><img src="./assets/feature_importance.png" width="400"/></td>
<td><img src="./assets/calibration_curve.png" width="400"/></td>
</tr>
</table>

Grid position dominates feature importance (expected — it's the single best predictor of finishing position in motorsport), but recent driver/team form and circuit volatility measurably improve on a grid-only baseline, and the model is well-calibrated: when it says 70% podium chance, that group of predictions podiums roughly 70% of the time.

## The app

`app/index.html` is a single self-contained file — the trained model's 120 decision trees are exported to JSON and re-implemented as a small tree-traversal function in vanilla JS, verified to match `scikit-learn`'s `predict_proba` output exactly (see `src/export.py` for the export + verification). Pick a real driver and circuit, the app autofills their actual recent stats, and sliders let you test hypothetical scenarios (different grid slot, hotter form, etc.) with the real model, live, with no backend.

## Project structure

```
f1-podium-predictor/
├── app/
│   └── index.html          # self-contained web app (model runs client-side)
├── src/
│   ├── train.py             # feature engineering + model training + time-based validation
│   ├── export.py            # exports trees + reference data to JSON for the app
│   └── plots.py             # generates the evaluation charts in assets/
├── assets/                  # charts + screenshot used in this README
└── README.md
```

## Running it yourself

```bash
pip install pandas scikit-learn joblib matplotlib

# fetch the CSVs (races, results, drivers, constructors, circuits, qualifying)
# from the Ergast mirror — see src/train.py header for exact source

python src/train.py    # trains and validates the model
python src/export.py   # exports the model + reference data to JSON
python src/plots.py    # regenerates the charts above
```

Then open `app/index.html` in a browser.

## Honest limitations

- Qualifying-session **weather isn't in this historical dataset**, so it isn't a model input — rather than fake the effect, it's left out.
- The model predicts from **pre-race information only**; it doesn't account for in-race events (safety cars, mechanical failures, strategy).
- Circuit and driver stats in the app auto-fill from each driver's **most recent race in the 1950–2021 dataset** — for a production version, this would pull from a live results feed.

## Tech stack

`Python` · `pandas` · `scikit-learn` · `matplotlib` · vanilla `JavaScript`/`HTML`/`CSS` (no framework, no backend)

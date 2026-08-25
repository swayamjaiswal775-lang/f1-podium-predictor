# 🏁 Podium Predictor

A gradient-boosted machine learning model that predicts a Formula 1 driver's odds of a top-3 finish — trained on 70+ years of real race data, validated across five independent held-out seasons, and served through a browser app that runs the actual trained model client-side.

   **[▶ Try the live app](https://swayamjaiswal775-lang.github.io/f1-podium-predictor/app/)** — open in any browser, no server required.

![App screenshot](./assets/app_screenshot.png)

---

## The problem

Grid position alone is a strong predictor of a podium finish, but it's not the whole story — driver form, team pace, and how prone a circuit is to reshuffling the order all matter. This project asks: **given only information available before lights-out, what's the probability a driver finishes top 3?**

## Approach

**Data.** Ergast/F1 historical results, 1950–2021 (~23,600 driver-race entries after cleaning), sourced from a public GitHub mirror of the classic Kaggle F1 dataset.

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

## Validation

A single train/test split can be misleading — a model might just get lucky (or unlucky) on whichever season you happened to hold out. So this project validates three separate ways:

### 1. Time-based split (not random)
Train on every season before the test year, test only on that year. A random split would leak future information (a driver's 2021 form helping predict their 2015 races), so this is the only honest way to measure generalization.

### 2. Walk-forward backtest across 5 independent seasons
Instead of trusting one holdout, the model is retrained and re-evaluated on **five separate seasons in a row (2017–2021)**, each time trained only on data strictly before that season:

![Walk-forward backtest](./assets/walkforward_backtest.png)

| Metric | Mean across 5 seasons | Std dev |
|---|---|---|
| Accuracy | **90.5%** | ±1.2% |
| ROC-AUC | **93.6%** | ±1.2% |

Low variance across seasons is the actual evidence that 2021's numbers weren't a fluke.

### 3. Bootstrap confidence intervals
1,000 bootstrap resamples of the 2021 holdout give **88.6% accuracy [95% CI: 84.6%–92.5%]** and **0.926 ROC-AUC [95% CI: 0.877–0.962]** — so the headline numbers come with an honest error bar, not a bare point estimate.

## Is gradient boosting actually the right model? A baseline comparison

This is the question most "I trained model X" projects skip. All models below are evaluated on the identical 2021 holdout:

![Baseline comparison](./assets/baseline_comparison.png)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Heuristic (grid ≤ 3) | 90.5% | 0.692 | 0.692 | 0.692 | — | — |
| Logistic Regression | 89.7% | 0.659 | 0.692 | 0.675 | 0.921 | 0.701 |
| Random Forest | 89.7% | 0.686 | 0.615 | 0.649 | 0.931 | **0.757** |
| **Gradient Boosting** | 88.5% | 0.639 | 0.590 | 0.613 | 0.925 | 0.741 |

**The honest finding:** at a default 0.5 probability threshold, a dumb heuristic ("predict podium if grid ≤ 3") actually *beats* every ML model on raw accuracy, and Random Forest edges out Gradient Boosting on this holdout. Here's why that's not the contradiction it looks like:

- **Podium finishes are only 13.4% of all entries.** On imbalanced data, accuracy rewards models for agreeing with the majority class — the heuristic wins by construction, since it's almost the same signal as the single most important feature.
- **ROC-AUC and PR-AUC** (how well a model *ranks* and separates the classes, independent of a fixed threshold) are the more honest metrics here, and Random Forest and Gradient Boosting both clearly separate from the heuristic and Logistic Regression on PR-AUC.
- **The default 0.5 threshold isn't tuned for this problem.** Tuning Gradient Boosting's decision threshold to maximize F1 (found at 0.32, via a precision-recall curve) moves it from **61.3% → 69.6% F1** and pushes accuracy to **88.9%** — ahead of the untuned baseline. This is included in `src/rigor_eval.py`.

Gradient Boosting is kept as the deployed model because of its feature-importance transparency and easy portability to a client-side JSON export (see below) — but Random Forest is a legitimate, competitive alternative, and that trade-off is worth naming rather than hiding.

## Results (main model)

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

`app/index.html` is a single self-contained file — the trained model's 120 decision trees are exported to JSON and re-implemented as a small tree-traversal function in vanilla JS, verified to match `scikit-learn`'s `predict_proba` output exactly (see `src/export.py` for the export). Pick a real driver and circuit, the app autofills their actual recent stats, and sliders let you test hypothetical scenarios (different grid slot, hotter form, etc.) with the real model, live, with no backend.

## Project structure

```
f1-podium-predictor/
├── app/
│   └── index.html          # self-contained web app (model runs client-side)
├── src/
│   ├── features.py          # shared feature engineering (no lookahead)
│   ├── train.py             # trains the deployed model, saves gbm_model.joblib
│   ├── export.py            # exports trees + reference data to JSON for the app
│   ├── plots.py              # ROC / confusion matrix / importance / calibration charts
│   ├── rigor_eval.py         # walk-forward backtest + baseline comparison + bootstrap CI
│   └── rigor_plots.py        # charts for the rigor evaluation
├── assets/                  # charts + screenshot used in this README
└── README.md
```

## Running it yourself

```bash
pip install pandas scikit-learn joblib matplotlib

# fetch the CSVs (races, results, drivers, constructors, circuits, qualifying)
# from the Ergast mirror — see src/train.py header for the exact source

python src/train.py       # trains and validates the deployed model
python src/export.py      # exports the model + reference data to JSON for the app
python src/plots.py       # regenerates the core evaluation charts
python src/rigor_eval.py  # walk-forward backtest + baseline comparison + bootstrap CI
python src/rigor_plots.py # regenerates the rigor charts
```

Then open `app/index.html` in a browser.

## Honest limitations

- Qualifying-session **weather isn't in this historical dataset**, so it isn't a model input — rather than fake the effect, it's left out.
- The model predicts from **pre-race information only**; it doesn't account for in-race events (safety cars, mechanical failures, strategy).
- Circuit and driver stats in the app auto-fill from each driver's **most recent race in the 1950–2021 dataset** — for a production version, this would pull from a live results feed.
- The class imbalance (13.4% podium rate) means accuracy alone is a misleading headline metric — see the baseline comparison above for why PR-AUC and a tuned decision threshold matter more here.

## Tech stack

`Python` · `pandas` · `scikit-learn` · `matplotlib` · vanilla `JavaScript`/`HTML`/`CSS` (no framework, no backend)

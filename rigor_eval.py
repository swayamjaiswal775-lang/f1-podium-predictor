"""
Two things a rigorous evaluation needs that a single train/test split doesn't give you:

1. WALK-FORWARD BACKTEST: instead of one holdout season, test on several seasons in a row
   (each time training only on data strictly before that season). This shows whether 88.5%
   was a real result or got lucky on 2021 specifically.

2. BASELINE COMPARISON: how much is the gradient boosting model actually buying you over a
   much simpler model? If logistic regression gets 85%, that changes the story.
"""
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score, average_precision_score
from features import build_features
import json

model_df, feature_cols = build_features()
print(f"Class balance: {model_df['podium'].mean()*100:.1f}% of entries are podium finishes\n")

# ---------- 1. Walk-forward backtest (GBM only, across 5 held-out seasons) ----------
test_seasons = [2017, 2018, 2019, 2020, 2021]
backtest_rows = []

for test_year in test_seasons:
    train = model_df[model_df['year'] < test_year]
    test = model_df[model_df['year'] == test_year]
    if len(test) < 20:
        continue
    Xtr, ytr = train[feature_cols], train['podium']
    Xte, yte = test[feature_cols], test['podium']

    clf = GradientBoostingClassifier(n_estimators=120, max_depth=3, learning_rate=0.08,
                                      subsample=0.9, random_state=42)
    clf.fit(Xtr, ytr)
    proba = clf.predict_proba(Xte)[:, 1]
    pred = clf.predict(Xte)

    acc = accuracy_score(yte, pred)
    auc = roc_auc_score(yte, proba)
    backtest_rows.append({'test_year': test_year, 'n_train': len(train), 'n_test': len(test),
                           'accuracy': acc, 'roc_auc': auc})
    print(f"Test {test_year}: n_train={len(train):6d}  n_test={len(test):4d}  "
          f"accuracy={acc:.3f}  ROC-AUC={auc:.3f}")

bt_df = pd.DataFrame(backtest_rows)
print(f"\nAcross {len(bt_df)} held-out seasons ({test_seasons[0]}-{test_seasons[-1]}):")
print(f"  Mean accuracy: {bt_df['accuracy'].mean():.3f}  (std {bt_df['accuracy'].std():.3f})")
print(f"  Mean ROC-AUC:  {bt_df['roc_auc'].mean():.3f}  (std {bt_df['roc_auc'].std():.3f})")
bt_df.to_csv('backtest_results.csv', index=False)

# ---------- 2. Baseline comparison on the 2021 holdout (same split as the main model) ----------
last_year = model_df['year'].max()
train_df = model_df[model_df['year'] < last_year]
test_df = model_df[model_df['year'] == last_year]
Xtr, ytr = train_df[feature_cols], train_df['podium']
Xte, yte = test_df[feature_cols], test_df['podium']

scaler = StandardScaler().fit(Xtr)
Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)

results_compare = []

# Heuristic baseline: predict podium iff grid <= 3
heuristic_pred = (Xte['grid'] <= 3).astype(int)
results_compare.append({
    'model': 'Heuristic (grid <= 3)', 'accuracy': accuracy_score(yte, heuristic_pred),
    'precision': precision_score(yte, heuristic_pred), 'recall': recall_score(yte, heuristic_pred),
    'f1': f1_score(yte, heuristic_pred), 'roc_auc': np.nan, 'pr_auc': np.nan
})

lr = LogisticRegression(max_iter=1000, random_state=42).fit(Xtr_s, ytr)
lr_proba = lr.predict_proba(Xte_s)[:, 1]
lr_pred = lr.predict(Xte_s)
results_compare.append({
    'model': 'Logistic Regression', 'accuracy': accuracy_score(yte, lr_pred),
    'precision': precision_score(yte, lr_pred), 'recall': recall_score(yte, lr_pred),
    'f1': f1_score(yte, lr_pred), 'roc_auc': roc_auc_score(yte, lr_proba),
    'pr_auc': average_precision_score(yte, lr_proba)
})

rf = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42, n_jobs=-1).fit(Xtr, ytr)
rf_proba = rf.predict_proba(Xte)[:, 1]
rf_pred = rf.predict(Xte)
results_compare.append({
    'model': 'Random Forest', 'accuracy': accuracy_score(yte, rf_pred),
    'precision': precision_score(yte, rf_pred), 'recall': recall_score(yte, rf_pred),
    'f1': f1_score(yte, rf_pred), 'roc_auc': roc_auc_score(yte, rf_proba),
    'pr_auc': average_precision_score(yte, rf_proba)
})

gbm = GradientBoostingClassifier(n_estimators=120, max_depth=3, learning_rate=0.08,
                                  subsample=0.9, random_state=42).fit(Xtr, ytr)
gbm_proba = gbm.predict_proba(Xte)[:, 1]
gbm_pred = gbm.predict(Xte)
results_compare.append({
    'model': 'Gradient Boosting (final model)', 'accuracy': accuracy_score(yte, gbm_pred),
    'precision': precision_score(yte, gbm_pred), 'recall': recall_score(yte, gbm_pred),
    'f1': f1_score(yte, gbm_pred), 'roc_auc': roc_auc_score(yte, gbm_proba),
    'pr_auc': average_precision_score(yte, gbm_proba)
})

cmp_df = pd.DataFrame(results_compare)
print("\nBaseline comparison (all evaluated on the same 2021 holdout):")
print(cmp_df.to_string(index=False))
cmp_df.to_csv('baseline_comparison.csv', index=False)

# ---------- 3. Bootstrap confidence interval on the final model's accuracy/AUC ----------
rng = np.random.RandomState(42)
n_boot = 1000
boot_acc, boot_auc = [], []
yte_arr = yte.values
for _ in range(n_boot):
    idx = rng.randint(0, len(yte_arr), len(yte_arr))
    boot_acc.append(accuracy_score(yte_arr[idx], gbm.predict(Xte)[idx]))
    boot_auc.append(roc_auc_score(yte_arr[idx], gbm_proba[idx]))

acc_lo, acc_hi = np.percentile(boot_acc, [2.5, 97.5])
auc_lo, auc_hi = np.percentile(boot_auc, [2.5, 97.5])
print(f"\nBootstrap 95% CI (2021 holdout, n={n_boot} resamples):")
print(f"  Accuracy: {np.mean(boot_acc):.3f}  [{acc_lo:.3f}, {acc_hi:.3f}]")
print(f"  ROC-AUC:  {np.mean(boot_auc):.3f}  [{auc_lo:.3f}, {auc_hi:.3f}]")

with open('rigor_results.json', 'w') as f:
    json.dump({
        'backtest': backtest_rows,
        'baseline_comparison': results_compare,
        'bootstrap_ci': {
            'accuracy_mean': float(np.mean(boot_acc)), 'accuracy_ci': [float(acc_lo), float(acc_hi)],
            'roc_auc_mean': float(np.mean(boot_auc)), 'roc_auc_ci': [float(auc_lo), float(auc_hi)],
        },
        'class_balance_pct': float(model_df['podium'].mean() * 100)
    }, f, indent=2)
print("\nSaved backtest_results.csv, baseline_comparison.csv, rigor_results.json")

# ---------- 4. Threshold tuning: is 0.5 actually the right cutoff for GBM? ----------
from sklearn.metrics import precision_recall_curve
prec, rec, thresh = precision_recall_curve(yte, gbm_proba)
f1s = 2 * prec * rec / (prec + rec + 1e-9)
best_i = np.argmax(f1s[:-1])
best_thresh = thresh[best_i]
tuned_pred = (gbm_proba >= best_thresh).astype(int)
print(f"\nGBM default threshold 0.5:  precision={precision_score(yte, gbm_pred):.3f}  "
      f"recall={recall_score(yte, gbm_pred):.3f}  f1={f1_score(yte, gbm_pred):.3f}")
print(f"GBM tuned threshold {best_thresh:.3f}:  precision={precision_score(yte, tuned_pred):.3f}  "
      f"recall={recall_score(yte, tuned_pred):.3f}  f1={f1_score(yte, tuned_pred):.3f}  "
      f"accuracy={accuracy_score(yte, tuned_pred):.3f}")

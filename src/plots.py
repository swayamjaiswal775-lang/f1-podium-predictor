import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.calibration import calibration_curve

plt.rcParams.update({
    'figure.facecolor': '#0B0D10', 'axes.facecolor': '#15181C',
    'savefig.facecolor': '#0B0D10', 'text.color': '#F1F2F4',
    'axes.labelcolor': '#F1F2F4', 'axes.edgecolor': '#282D33',
    'xtick.color': '#868D97', 'ytick.color': '#868D97',
    'grid.color': '#282D33', 'font.size': 11, 'font.family': 'DejaVu Sans',
    'axes.grid': True, 'grid.alpha': 0.4,
})
RED, PURPLE, GREEN, YELLOW = '#E10600', '#9D4EDD', '#00D26A', '#FFC845'

clf = joblib.load('gbm_model.joblib')
model_df = pd.read_csv('model_df.csv')
feature_cols = ['grid', 'driver_recent_form', 'driver_recent_points', 'team_recent_pace',
                 'team_recent_form', 'quali_gap_ms', 'circuit_overtake_diff', 'driver_circuit_experience']

last_year = model_df['year'].max()
train_df = model_df[model_df['year'] < last_year]
test_df = model_df[model_df['year'] == last_year]
X_test, y_test = test_df[feature_cols], test_df['podium']
proba = clf.predict_proba(X_test)[:, 1]
pred = clf.predict(X_test)

# --- ROC curve ---
fpr, tpr, _ = roc_curve(y_test, proba)
auc = roc_auc_score(y_test, proba)
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(fpr, tpr, color=PURPLE, linewidth=2.5, label=f'Model (AUC = {auc:.3f})')
ax.plot([0, 1], [0, 1], color='#5D636B', linewidth=1, linestyle='--', label='Random guess')
ax.set_xlabel('False positive rate'); ax.set_ylabel('True positive rate')
ax.set_title('ROC Curve — held-out 2021 season', color='#F1F2F4', fontweight='bold', pad=14)
ax.legend(facecolor='#15181C', edgecolor='#282D33', labelcolor='#F1F2F4')
plt.tight_layout()
plt.savefig('roc_curve.png', dpi=160)
plt.close()

# --- Confusion matrix ---
cm = confusion_matrix(y_test, pred)
fig, ax = plt.subplots(figsize=(5, 5))
im = ax.imshow(cm, cmap='magma')
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                 color='white' if cm[i, j] < cm.max() * 0.6 else 'black', fontsize=16, fontweight='bold')
ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax.set_xticklabels(['No podium', 'Podium']); ax.set_yticklabels(['No podium', 'Podium'])
ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
ax.set_title('Confusion Matrix — 2021 season', color='#F1F2F4', fontweight='bold', pad=14)
ax.grid(False)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=160)
plt.close()

# --- Feature importance ---
imp = sorted(zip(feature_cols, clf.feature_importances_), key=lambda x: x[1])
names_map = {
    'grid': 'Grid position', 'driver_recent_form': 'Driver recent form',
    'driver_recent_points': 'Driver recent points', 'team_recent_pace': 'Team recent pace',
    'team_recent_form': 'Team recent form', 'quali_gap_ms': 'Qualifying gap to pole',
    'circuit_overtake_diff': 'Circuit shuffle factor', 'driver_circuit_experience': 'Circuit experience'
}
labels = [names_map[f] for f, _ in imp]
vals = [v for _, v in imp]
fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.barh(labels, vals, color=PURPLE)
bars[-1].set_color(RED)
for i, v in enumerate(vals):
    ax.text(v + 0.01, i, f'{v*100:.1f}%', va='center', color='#F1F2F4', fontsize=10)
ax.set_xlabel('Relative importance')
ax.set_title('What the model weighs most', color='#F1F2F4', fontweight='bold', pad=14)
ax.set_xlim(0, max(vals) * 1.25)
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=160)
plt.close()

# --- Calibration curve ---
frac_pos, mean_pred = calibration_curve(y_test, proba, n_bins=10, strategy='quantile')
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(mean_pred, frac_pos, marker='o', color=GREEN, linewidth=2, label='Model')
ax.plot([0, 1], [0, 1], color='#5D636B', linewidth=1, linestyle='--', label='Perfectly calibrated')
ax.set_xlabel('Mean predicted probability'); ax.set_ylabel('Observed podium rate')
ax.set_title('Calibration — predicted vs. actual podium rate', color='#F1F2F4', fontweight='bold', pad=14)
ax.legend(facecolor='#15181C', edgecolor='#282D33', labelcolor='#F1F2F4')
plt.tight_layout()
plt.savefig('calibration_curve.png', dpi=160)
plt.close()

print("Saved: roc_curve.png, confusion_matrix.png, feature_importance.png, calibration_curve.png")
print(f"\nAUC={auc:.4f}")
print(f"Confusion matrix:\n{cm}")
tn, fp, fn, tp = cm.ravel()
precision = tp / (tp + fp)
recall = tp / (tp + fn)
print(f"Precision (of predicted podiums, how many really podiumed): {precision:.3f}")
print(f"Recall (of real podiums, how many we caught): {recall:.3f}")

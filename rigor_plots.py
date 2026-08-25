import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    'figure.facecolor': '#0B0D10', 'axes.facecolor': '#15181C',
    'savefig.facecolor': '#0B0D10', 'text.color': '#F1F2F4',
    'axes.labelcolor': '#F1F2F4', 'axes.edgecolor': '#282D33',
    'xtick.color': '#868D97', 'ytick.color': '#868D97',
    'grid.color': '#282D33', 'font.size': 11, 'font.family': 'DejaVu Sans',
    'axes.grid': True, 'grid.alpha': 0.4,
})
RED, PURPLE, GREEN, YELLOW = '#E10600', '#9D4EDD', '#00D26A', '#FFC845'

bt = pd.read_csv('backtest_results.csv')
cmp = pd.read_csv('baseline_comparison.csv')

# --- Walk-forward backtest ---
fig, ax1 = plt.subplots(figsize=(7.5, 5))
x = np.arange(len(bt))
ax1.bar(x, bt['accuracy'], width=0.35, color=PURPLE, label='Accuracy')
ax1.bar(x + 0.35, bt['roc_auc'], width=0.35, color=GREEN, label='ROC-AUC')
ax1.axhline(bt['accuracy'].mean(), color=PURPLE, linestyle='--', linewidth=1, alpha=0.6)
ax1.axhline(bt['roc_auc'].mean(), color=GREEN, linestyle='--', linewidth=1, alpha=0.6)
ax1.set_xticks(x + 0.175)
ax1.set_xticklabels(bt['test_year'].astype(int))
ax1.set_ylim(0.7, 1.0)
ax1.set_xlabel('Held-out test season (trained only on prior seasons)')
ax1.set_title('Walk-forward backtest — 5 independent held-out seasons',
               color='#F1F2F4', fontweight='bold', pad=14)
ax1.legend(facecolor='#15181C', edgecolor='#282D33', labelcolor='#F1F2F4', loc='lower right')
for i, (a, u) in enumerate(zip(bt['accuracy'], bt['roc_auc'])):
    ax1.text(i, a + 0.01, f'{a:.3f}', ha='center', fontsize=9, color=PURPLE)
    ax1.text(i + 0.35, u + 0.01, f'{u:.3f}', ha='center', fontsize=9, color=GREEN)
plt.tight_layout()
plt.savefig('walkforward_backtest.png', dpi=160)
plt.close()

# --- Baseline comparison (ROC-AUC + PR-AUC, since accuracy is misleading under class imbalance) ---
cmp_ml = cmp[cmp['model'] != 'Heuristic (grid <= 3)']
fig, ax = plt.subplots(figsize=(7.5, 5))
x = np.arange(len(cmp_ml))
colors = [YELLOW, GREEN, RED]
ax.bar(x, cmp_ml['roc_auc'], width=0.35, color=colors, label='ROC-AUC')
ax.bar(x + 0.35, cmp_ml['pr_auc'], width=0.35, color=[c+'88' for c in colors], label='PR-AUC (avg precision)')
ax.set_xticks(x + 0.175)
ax.set_xticklabels([m.replace(' (final model)', '\n(final model)') for m in cmp_ml['model']], fontsize=9.5)
ax.set_ylim(0, 1.0)
ax.set_title('Model comparison — 2021 holdout (imbalanced classes: 13.4% podium)',
              color='#F1F2F4', fontweight='bold', pad=14)
ax.legend(facecolor='#15181C', edgecolor='#282D33', labelcolor='#F1F2F4', loc='lower right')
for i, (a, p) in enumerate(zip(cmp_ml['roc_auc'], cmp_ml['pr_auc'])):
    ax.text(i, a + 0.02, f'{a:.3f}', ha='center', fontsize=9)
    ax.text(i + 0.35, p + 0.02, f'{p:.3f}', ha='center', fontsize=9)
plt.tight_layout()
plt.savefig('baseline_comparison.png', dpi=160)
plt.close()

print("Saved walkforward_backtest.png, baseline_comparison.png")

# Data source: Ergast F1 historical results (1950-2021), CSV mirror at
# https://github.com/rfordatascience/tidytuesday/tree/master/data/2021/2021-09-07
# Download races.csv, results.csv, drivers.csv, constructors.csv, circuits.csv,
# qualifying.csv into this same folder before running.
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss
from features import build_features
import joblib

model_df, feature_cols = build_features()
model_df.to_csv('model_df.csv', index=False)

last_year = model_df['year'].max()
train_df = model_df[model_df['year'] < last_year]
test_df = model_df[model_df['year'] == last_year]

X_train, y_train = train_df[feature_cols], train_df['podium']
X_test, y_test = test_df[feature_cols], test_df['podium']

clf = GradientBoostingClassifier(n_estimators=120, max_depth=3, learning_rate=0.08,
                                  subsample=0.9, random_state=42)
clf.fit(X_train, y_train)

pred_proba = clf.predict_proba(X_test)[:, 1]
pred = clf.predict(X_test)

print(f"Train rows: {len(train_df)}  Test rows (year {last_year}): {len(test_df)}")
print(f"Test accuracy: {accuracy_score(y_test, pred):.3f}")
print(f"Test ROC-AUC: {roc_auc_score(y_test, pred_proba):.3f}")
print(f"Test log-loss: {log_loss(y_test, pred_proba):.3f}")
print()
print("Feature importances:")
for f, imp in sorted(zip(feature_cols, clf.feature_importances_), key=lambda x: -x[1]):
    print(f"  {f:28s} {imp:.3f}")

joblib.dump(clf, 'gbm_model.joblib')
print("\nSaved gbm_model.joblib and model_df.csv")
print("\nFor rigorous evaluation (walk-forward backtest + baseline comparison), run rigor_eval.py")

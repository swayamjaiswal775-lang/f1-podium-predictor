# Data source: Ergast F1 historical results (1950-2021), CSV mirror at
# https://github.com/rfordatascience/tidytuesday/tree/master/data/2021/2021-09-07
# Download races.csv, results.csv, drivers.csv, constructors.csv, circuits.csv,
# qualifying.csv into this same folder before running.
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss
import json



races = pd.read_csv('races.csv', na_values='\\N')
results = pd.read_csv('results.csv', na_values='\\N')
drivers = pd.read_csv('drivers.csv', na_values='\\N')
constructors = pd.read_csv('constructors.csv', na_values='\\N')
circuits = pd.read_csv('circuits.csv', na_values='\\N')
qualifying = pd.read_csv('qualifying.csv', na_values='\\N')

races = races[['raceId', 'year', 'round', 'circuitId', 'name', 'date']].rename(columns={'name': 'raceName'})
results['position'] = pd.to_numeric(results['position'], errors='coerce')
results['grid'] = pd.to_numeric(results['grid'], errors='coerce')

df = results.merge(races, on='raceId').merge(drivers[['driverId','driverRef','forename','surname']], on='driverId')
df = df.merge(constructors[['constructorId','constructorRef','name']].rename(columns={'name':'constructorName'}), on='constructorId')
df = df.merge(circuits[['circuitId','name','country']].rename(columns={'name':'circuitName'}), on='circuitId')

df = df.sort_values(['date','raceId']).reset_index(drop=True)
df['podium'] = (df['position'] <= 3).astype(int)
df['finished'] = df['position'].notna()

# --- Qualifying gap to pole (ms) ---
def q_to_ms(t):
    if pd.isna(t):
        return np.nan
    try:
        parts = str(t).split(':')
        if len(parts) == 2:
            m, s = parts
            return (int(m) * 60 + float(s)) * 1000
        return float(t) * 1000
    except:
        return np.nan

qualifying['best_ms'] = qualifying[['q1','q2','q3']].map(q_to_ms).min(axis=1)
pole = qualifying.groupby('raceId')['best_ms'].min().rename('pole_ms')
qualifying = qualifying.merge(pole, on='raceId')
qualifying['quali_gap_ms'] = qualifying['best_ms'] - qualifying['pole_ms']
df = df.merge(qualifying[['raceId','driverId','quali_gap_ms']], on=['raceId','driverId'], how='left')
df['quali_gap_ms'] = df['quali_gap_ms'].fillna(df.groupby('raceId')['quali_gap_ms'].transform('median'))
df['quali_gap_ms'] = df['quali_gap_ms'].fillna(1500)

# --- Rolling features computed with only PAST data (no leakage) ---
df['finish_pos_filled'] = df['position'].fillna(21)

def rolling_past_mean(group_col, value_col, window, newname):
    df[newname] = (
        df.groupby(group_col)[value_col]
        .transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    )

rolling_past_mean('driverId', 'finish_pos_filled', 5, 'driver_recent_form')
rolling_past_mean('driverId', 'points', 5, 'driver_recent_points')
rolling_past_mean('constructorId', 'points', 5, 'team_recent_pace')
rolling_past_mean('constructorId', 'finish_pos_filled', 5, 'team_recent_form')

# circuit overtaking difficulty: historical mean |grid - finish| at that circuit (past only, expanding)
df['pos_change'] = (df['grid'] - df['finish_pos_filled']).abs()
df['circuit_overtake_diff'] = (
    df.groupby('circuitId')['pos_change']
    .transform(lambda s: s.shift(1).expanding(min_periods=1).mean())
)

# driver experience at this circuit (past starts)
df['driver_circuit_experience'] = (
    df.groupby(['driverId','circuitId']).cumcount()
)

# fill early-career NaNs with sensible defaults (mid-field)
defaults = {
    'driver_recent_form': 12, 'driver_recent_points': 2, 'team_recent_pace': 4,
    'team_recent_form': 12, 'circuit_overtake_diff': 3.0
}
for c, v in defaults.items():
    df[c] = df[c].fillna(v)

df = df.dropna(subset=['grid'])
df = df[df['grid'] > 0]  # drop pit-lane-start rows with grid=0 ambiguity for a cleaner signal

feature_cols = ['grid', 'driver_recent_form', 'driver_recent_points', 'team_recent_pace',
                 'team_recent_form', 'quali_gap_ms', 'circuit_overtake_diff', 'driver_circuit_experience']

model_df = df.dropna(subset=feature_cols + ['podium']).copy()

# Time-based split: hold out the most recent season as test set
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

import joblib
joblib.dump(clf, 'gbm_model.joblib')
model_df.to_csv('model_df.csv', index=False)
print("\nSaved gbm_model.joblib and model_df.csv")

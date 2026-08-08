import joblib
import json
import pandas as pd
import numpy as np

clf = joblib.load('gbm_model.joblib')
model_df = pd.read_csv('model_df.csv')

feature_cols = ['grid', 'driver_recent_form', 'driver_recent_points', 'team_recent_pace',
                 'team_recent_form', 'quali_gap_ms', 'circuit_overtake_diff', 'driver_circuit_experience']

def export_tree(tree):
    t = tree.tree_
    nodes = []
    for i in range(t.node_count):
        if t.children_left[i] == -1:
            nodes.append({"leaf": True, "value": float(t.value[i][0][0])})
        else:
            nodes.append({
                "leaf": False,
                "feature": int(t.feature[i]),
                "threshold": float(t.threshold[i]),
                "left": int(t.children_left[i]),
                "right": int(t.children_right[i]),
            })
    return nodes

trees = [export_tree(est[0]) for est in clf.estimators_]

prior = clf.init_.class_prior_[1]
init_log_odds = np.log(prior / (1 - prior))

model_export = {
    "feature_names": feature_cols,
    "learning_rate": float(clf.learning_rate),
    "init_log_odds": float(init_log_odds),
    "trees": trees,
}

with open('model_export.json', 'w') as f:
    json.dump(model_export, f)

print(f"Exported {len(trees)} trees, {sum(len(t) for t in trees)} total nodes")
print(f"init_log_odds = {init_log_odds:.4f}, learning_rate = {clf.learning_rate}")

circuits = pd.read_csv('circuits.csv', na_values='\\N')
races = pd.read_csv('races.csv', na_values='\\N')
drivers = pd.read_csv('drivers.csv', na_values='\\N')
constructors = pd.read_csv('constructors.csv', na_values='\\N')

circ_stats = model_df.sort_values(['year']).groupby('circuitId').tail(1)[['circuitId','circuit_overtake_diff']]
circuit_list = []
for _, r in circuits.merge(circ_stats, on='circuitId').iterrows():
    circuit_list.append({
        "circuitId": int(r['circuitId']),
        "name": r['name'],
        "country": r['country'],
        "overtake_diff": round(float(r['circuit_overtake_diff']), 2)
    })

latest = model_df.sort_values(['year','round']).groupby('driverId').tail(1)
latest = latest.merge(drivers[['driverId','forename','surname','driverRef']], on='driverId', how='left', suffixes=('','_d'))
recent_years = model_df['year'].max() - 3
latest_active = latest[latest['year'] >= recent_years].sort_values('year', ascending=False)

driver_list = []
for _, r in latest_active.iterrows():
    driver_list.append({
        "driverId": int(r['driverId']),
        "name": f"{r['forename']} {r['surname']}",
        "team": r['constructorName'],
        "driver_recent_form": round(float(r['driver_recent_form']), 2),
        "driver_recent_points": round(float(r['driver_recent_points']), 2),
        "team_recent_pace": round(float(r['team_recent_pace']), 2),
        "team_recent_form": round(float(r['team_recent_form']), 2),
        "driver_circuit_experience": int(r['driver_circuit_experience']),
        "last_year": int(r['year']),
    })

with open('circuits_export.json', 'w') as f:
    json.dump(circuit_list, f)
with open('drivers_export.json', 'w') as f:
    json.dump(driver_list, f)

print(f"\nExported {len(circuit_list)} circuits, {len(driver_list)} recent drivers")
print(f"Data covers seasons {int(model_df['year'].min())}-{int(model_df['year'].max())}")
print("quali_gap_ms range:", model_df['quali_gap_ms'].min(), model_df['quali_gap_ms'].max(),
      "median:", model_df['quali_gap_ms'].median())

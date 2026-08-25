import pandas as pd
import numpy as np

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

def build_features():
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

    qualifying['best_ms'] = qualifying[['q1','q2','q3']].map(q_to_ms).min(axis=1)
    pole = qualifying.groupby('raceId')['best_ms'].min().rename('pole_ms')
    qualifying = qualifying.merge(pole, on='raceId')
    qualifying['quali_gap_ms'] = qualifying['best_ms'] - qualifying['pole_ms']
    df = df.merge(qualifying[['raceId','driverId','quali_gap_ms']], on=['raceId','driverId'], how='left')
    df['quali_gap_ms'] = df['quali_gap_ms'].fillna(df.groupby('raceId')['quali_gap_ms'].transform('median'))
    df['quali_gap_ms'] = df['quali_gap_ms'].fillna(1500)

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

    df['pos_change'] = (df['grid'] - df['finish_pos_filled']).abs()
    df['circuit_overtake_diff'] = (
        df.groupby('circuitId')['pos_change']
        .transform(lambda s: s.shift(1).expanding(min_periods=1).mean())
    )
    df['driver_circuit_experience'] = df.groupby(['driverId','circuitId']).cumcount()

    defaults = {
        'driver_recent_form': 12, 'driver_recent_points': 2, 'team_recent_pace': 4,
        'team_recent_form': 12, 'circuit_overtake_diff': 3.0
    }
    for c, v in defaults.items():
        df[c] = df[c].fillna(v)

    df = df.dropna(subset=['grid'])
    df = df[df['grid'] > 0]

    feature_cols = ['grid', 'driver_recent_form', 'driver_recent_points', 'team_recent_pace',
                     'team_recent_form', 'quali_gap_ms', 'circuit_overtake_diff', 'driver_circuit_experience']

    model_df = df.dropna(subset=feature_cols + ['podium']).copy()
    return model_df, feature_cols

if __name__ == '__main__':
    model_df, feature_cols = build_features()
    model_df.to_csv('model_df.csv', index=False)
    print(f"Built {len(model_df)} rows, seasons {model_df['year'].min()}-{model_df['year'].max()}")

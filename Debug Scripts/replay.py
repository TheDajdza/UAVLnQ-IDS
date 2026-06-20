import pandas as pd
import numpy as np
import joblib
import time

history_df = pd.read_csv("history_df.csv")

global_scaler = joblib.load("global_scaler.pkl")
fed_gate_model = joblib.load("fed_gate_model.pkl")
fed_sorter_model = joblib.load("fed_sorter_model.pkl")
global_encoder = joblib.load("global_encoder.pkl")
training_columns = joblib.load("feature_columns.pkl")

def engineer_and_format_row(df_history):
    df = df_history.copy()

    vx = df['velocity_x']
    vy = df['velocity_y']
    vz = df['velocity_z']
    df['kinematic_velocity'] = np.sqrt(vx**2 + vy**2 + vz**2)
    df['kinematic_acceleration'] = df['kinematic_velocity'].diff().fillna(0)
    df['z_axis_jerk'] = df['velocity_z'].diff().fillna(0)

    df['altitude_delta'] = df['alt'].diff().fillna(0)
    df['heading_delta'] = df['heading'].diff().fillna(0)
    df['heading_delta'] = (df['heading_delta'] + 180) % 360 - 180
    df['speed_divergence'] = (df['ground_speed'] - df['air_speed']).abs()

    df['packet_density_log'] = np.log1p(df['packet_count'])
    df['packet_variance_3s'] = df['packet_count'].rolling(window=3, min_periods=1).var().fillna(0)

    df['byte_density_log'] = np.log1p(df['byte_count'])
    df['byte_velocity'] = df['byte_count'].diff().fillna(0)

    drop_cols = [
        'timestamp', 'battery_level', 'battery_voltage', 'lat', 'lon',
        'mode', 'armed', 'system_status', 'fix_type'
    ]

    df_cleaned = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')
    X_numeric = df_cleaned.select_dtypes(include=[np.number])

    X_t1 = X_numeric.shift(1).fillna(0).add_suffix('_t-1')
    X_t2 = X_numeric.shift(2).fillna(0).add_suffix('_t-2')

    X = pd.concat([X_numeric, X_t1, X_t2], axis=1)

    return X.iloc[-1:]

history_df = history_df.reset_index(drop=True)

results = []

for i in range(3, len(history_df)):
    window = history_df.iloc[:i]   # mimic growing buffer (like your live system)

    features = engineer_and_format_row(window)

    # align columns exactly like runtime
    features = features.reindex(columns=training_columns, fill_value=0)

    # scale
    X_scaled = global_scaler.transform(features)

    # predict
    is_anomaly = fed_gate_model.predict(X_scaled)[0]

    if is_anomaly == 0:
        label = "NORMAL"
    else:
        pred_idx = fed_sorter_model.predict(X_scaled)[0]
        label = global_encoder.classes_[pred_idx]

    results.append({
        "step": i,
        "prediction": label,
        "is_anomaly": is_anomaly
    })

    print(i, label)

results_df = pd.DataFrame(results)

print(results_df["prediction"].value_counts())

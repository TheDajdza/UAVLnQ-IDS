import os
import joblib
import glob
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# Configuration
FUSED_DIR = "/home/adin/QGroundControl/UAVLnQ/fused-dataset"
COLS_TO_DROP = ['timestamp', 'battery_level', 'battery_voltage', 'mode','lat', 'lon', 'armed', 'system_status', 'fix_type']

def engineer_telemetry_features(df):
    df = df.copy()
    # Physical Kinematics
    vx, vy, vz = df.get('velocity_x', 0), df.get('velocity_y', 0), df.get('velocity_z', 0)
    df['kinematic_velocity'] = np.sqrt(vx**2 + vy**2 + vz**2)
    df['kinematic_acceleration'] = df['kinematic_velocity'].diff().fillna(0)
    df['z_axis_jerk'] = df['velocity_z'].diff().fillna(0) 
    
    if 'alt' in df.columns: df['altitude_delta'] = df['alt'].diff().fillna(0)
    if 'heading' in df.columns:
        df['heading_delta'] = (df['heading'].diff().fillna(0) + 180) % 360 - 180
    if 'ground_speed' in df.columns and 'air_speed' in df.columns:
        df['speed_divergence'] = (df['ground_speed'] - df['air_speed']).abs()
        
    # Network Payload
    if 'packet_count' in df.columns:
        df['packet_density_log'] = np.log1p(df['packet_count'])
        df['packet_variance_3s'] = df['packet_count'].rolling(window=3, min_periods=1).var().fillna(0)
    if 'byte_count' in df.columns:
        df['byte_density_log'] = np.log1p(df['byte_count'])
        df['byte_velocity'] = df['byte_count'].diff().fillna(0)
    return df

def balance_dataset(X_raw, y_raw):
    classes, counts = np.unique(y_raw, return_counts=True)
    max_samples = np.max(counts)
    X_b, y_b = [], []
    for cls in classes:
        mask = (y_raw == cls)
        X_c, y_c = X_raw[mask], y_raw[mask]
        num_to_add = max_samples - len(X_c)
        if num_to_add > 0:
            idx = np.random.choice(len(X_c), size=num_to_add, replace=True)
            X_c = pd.concat([X_c, X_c.iloc[idx]], ignore_index=True)
            y_c = np.concatenate([y_c, y_c[idx]])
        X_b.append(X_c); y_b.append(y_c)
    return pd.concat(X_b, ignore_index=True), np.concatenate(y_b)

# --- STEP 1: Load and Prepare Single Dataset ---
fused_files = glob.glob(os.path.join(FUSED_DIR, "fused_drone_3*.csv"))
all_data = []

for file_path in fused_files:
    df = pd.read_csv(file_path)
    if 'attackType' not in df.columns: continue
    df_e = engineer_telemetry_features(df).drop(columns=[c for c in COLS_TO_DROP if c in df.columns])
    X_n = df_e.drop(columns=['attackType'], errors='ignore').select_dtypes(include=[np.number])
    X_seq = pd.concat([X_n, X_n.shift(1).fillna(0).add_suffix('_t-1'), X_n.shift(2).fillna(0).add_suffix('_t-2')], axis=1)
    all_data.append((X_seq, df_e['attackType']))

X_all = pd.concat([d[0] for d in all_data], ignore_index=True)
y_all = pd.concat([d[1] for d in all_data], ignore_index=True)

feature_names = list(X_all.columns)
joblib.dump(feature_names, 'feature_columns_3.pkl')


scaler = StandardScaler().fit(X_all)
encoder = LabelEncoder().fit(y_all)

# --- STEP 2: Training ---
print("⚖️ Training unified model on consolidated dataset...")
y_binary = np.where(y_all == 'normal', 0, 1)

# Stage 1: Binary Gate
X_b1, y_b1 = balance_dataset(X_all, y_binary)
clf1 = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42).fit(scaler.transform(X_b1), y_b1)

# Stage 2: Multiclass Sorter
attack_mask = (y_all != 'normal')
X_att, y_att = balance_dataset(X_all[attack_mask], encoder.transform(y_all[attack_mask]))
clf2 = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=350, random_state=42).fit(scaler.transform(X_att), y_att)

# --- STEP 3: Save and Evaluate ---
joblib.dump(scaler, 'scaler_3.pkl'); joblib.dump(clf1, 'gate_model_3.pkl')
joblib.dump(clf2, 'sorter_model_3.pkl'); joblib.dump(encoder, 'encoder_3.pkl')

preds_gate = clf1.predict(scaler.transform(X_all))
final_preds = ['normal' if p == 0 else encoder.classes_[clf2.predict([scaler.transform(X_all)[i]])[0]] 
               for i, p in enumerate(preds_gate)]

print(f"Accuracy: {accuracy_score(y_all, final_preds):.4f}")
print(classification_report(y_all, final_preds))

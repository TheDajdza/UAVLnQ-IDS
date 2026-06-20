import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib
import copy
import os
import glob

COLS_TO_DROP = ['timestamp', 'battery_level', 'battery_voltage', 'lat', 'lon', 'mode', 'armed', 'system_status', 'fix_type']
LOG_DIR = "logs"

def find_drone_files(drone_num, log_dir="logs"):
    files = []
    if os.path.exists(log_dir):
        files.extend(glob.glob(os.path.join(log_dir, f"drone_{drone_num}*.csv")))
    files.extend(glob.glob(f"drone_{drone_num}*.csv"))
    return list(set(os.path.abspath(f) for f in files))

def engineer_telemetry_features(df):
    df = df.copy()
    vx = df['velocity_x'] if 'velocity_x' in df.columns else 0
    vy = df['velocity_y'] if 'velocity_y' in df.columns else 0
    vz = df['velocity_z'] if 'velocity_z' in df.columns else 0
    df['kinematic_velocity'] = np.sqrt(vx**2 + vy**2 + vz**2)
    
    if 'alt' in df.columns:
        df['altitude_delta'] = df['alt'].diff().fillna(0)
    if 'heading' in df.columns:
        df['heading_delta'] = df['heading'].diff().fillna(0)
        df['heading_delta'] = (df['heading_delta'] + 180) % 360 - 180
    if 'ground_speed' in df.columns and 'air_speed' in df.columns:
        df['speed_divergence'] = (df['ground_speed'] - df['air_speed']).abs()
    return df

# --- STEP 1: Data Aggregation & Dynamic Splits ---
print("🔍 Loading and engineering data profiles...")
drone_log_map = {f"drone_{i}": find_drone_files(i, LOG_DIR) for i in [2, 3]} # Drop Drone 1 (Control Group Noise)

all_X_data = []
drone_datasets = {f"drone_{i}": [] for i in [2, 3]}

for drone_name, files in drone_log_map.items():
    for file_path in files:
        try:
            df = pd.read_csv(file_path)
            if 'attackType' not in df.columns: continue
            df_eng = engineer_telemetry_features(df)
            df_cleaned = df_eng.drop(columns=[col for col in COLS_TO_DROP if col in df_eng.columns])
            
            features = df_cleaned.drop(columns=['attackType'], errors='ignore').select_dtypes(include=[np.number])
            df_final = features.copy()
            df_final['attackType'] = df_cleaned['attackType']
            
            drone_datasets[drone_name].append(df_final)
            all_X_data.append(features)
        except Exception as e:
            print(f"Error compiling {file_path}: {e}")

global_scaler = StandardScaler().fit(pd.concat(all_X_data, ignore_index=True))

# --- STEP 2: Hierarchical Training Pipeline ---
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
        X_b.append(X_c)
        y_b.append(y_c)
    return pd.concat(X_b, ignore_index=True), np.concatenate(y_b)

print("\n🏋️ Training Dual-Stage Hierarchical Federated Models...")
stage1_weights, stage2_weights = [], []
test_sets = {}

for drone_name in ['drone_2', 'drone_3']:
    df_drone = pd.concat(drone_datasets[drone_name], ignore_index=True)
    
    # Create Targets
    X = df_drone.drop(columns=['attackType'])
    y_multi_str = df_drone['attackType'].astype(str)
    y_binary = np.where(y_multi_str == 'normal', 0, 1) # 0 = Normal, 1 = Attack
    
    # --- STAGE 1: Train Binary Detector (Normal vs Attack) ---
    X_b1, y_b1 = balance_dataset(X, y_binary)
    X_train1, X_test1, y_train1, y_test1 = train_test_split(X_b1, y_b1, test_size=0.2, random_state=42)
    
    clf_stage1 = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=200, random_state=42)
    clf_stage1.fit(global_scaler.transform(X_train1), y_train1)
    stage1_weights.append(clf_stage1.coefs_)
    
    # --- STAGE 2: Train Attack Classifier (Attacks Only) ---
    df_attacks = df_drone[df_drone['attackType'] != 'normal']
    X_att = df_attacks.drop(columns=['attackType'])
    
    encoder = LabelEncoder()
    y_att = encoder.fit(df_attacks['attackType']) # Global across iterations
    y_att_enc = encoder.transform(df_attacks['attackType'])
    
    X_b2, y_b2 = balance_dataset(X_att, y_att_enc)
    X_train2, X_test2, y_train2, y_test2 = train_test_split(X_b2, y_b2, test_size=0.2, random_state=42)
    
    clf_stage2 = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=250, random_state=42)
    clf_stage2.fit(global_scaler.transform(X_train2), y_train2)
    stage2_weights.append(clf_stage2.coefs_)
    
    # Save raw unprocessed testing lines for validation
    test_sets[drone_name] = (X, y_multi_str, encoder)

# --- STEP 3: Server Side FedAvg for Both Models ---
print("\n🌐 Performing Server-Side Federated Averaging...")
fed_stage1 = copy.deepcopy(clf_stage1)
fed_stage2 = copy.deepcopy(clf_stage2)

fed_stage1.coefs_ = [np.mean([client[i] for client in stage1_weights], axis=0) for i in range(len(stage1_weights[0]))]
fed_stage2.coefs_ = [np.mean([client[i] for client in stage2_weights], axis=0) for i in range(len(stage2_weights[0]))]

# --- STEP 4: Evaluation ---
print("\n================ HIERARCHICAL MODEL PERFORMANCE ================")
for drone_name, (X_raw, y_str, attack_encoder) in test_sets.items():
    X_scaled = global_scaler.transform(X_raw)
    
    # 1. Get raw probability arrays from the Binary Gate
    # Index 0 = Normal Probability, Index 1 = Attack Probability
    pred_probs = fed_stage1.predict_proba(X_scaled)
    
    final_predictions = []
    for idx, probs in enumerate(pred_probs):
        # CONFIDENCE GUARD: Only escalate if the model is heavily convinced it's an attack
        if probs[1] >= 0.85: 
            pred_attack_idx = fed_stage2.predict([X_scaled[idx]])[0]
            final_predictions.append(attack_encoder.classes_[pred_attack_idx])
        else:
            # If the model is unsure or leans normal, keep it in the "normal" bucket
            final_predictions.append('normal')
            
    print(f"\n📊 Consolidated System Performance Report ({drone_name.upper()}):")
    print(f"System Accuracy: {accuracy_score(y_str, final_predictions):.4f}")
    print(classification_report(y_str, final_predictions, zero_division=0))

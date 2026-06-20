import os
import joblib
import glob
import pandas as pd
import numpy as np
import copy
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

import sklearn
print(sklearn.__version__)
# Directory pointing to our new unified data assets
FUSED_DIR = "/home/adin/QGroundControl/UAVLnQ/fused-dataset"

# Strict dropped categories to prevent tracking leaks (keeping packet_count and byte_count intact)
COLS_TO_DROP = ['timestamp', 'battery_level', 'battery_voltage', 'mode','lat', 'lon', 'armed', 'system_status', 'fix_type']

def engineer_telemetry_features(df):
    df = df.copy()
    
    # --- Physical Kinematics Acceleration Updates ---
    vx = df['velocity_x'] if 'velocity_x' in df.columns else 0
    vy = df['velocity_y'] if 'velocity_y' in df.columns else 0
    vz = df['velocity_z'] if 'velocity_z' in df.columns else 0
    df['kinematic_velocity'] = np.sqrt(vx**2 + vy**2 + vz**2)
    
    # Capture cross-drone inertia by tracking raw acceleration shifts (Jerk/Delta Velocity)
    df['kinematic_acceleration'] = df['kinematic_velocity'].diff().fillna(0)
    df['z_axis_jerk'] = df['velocity_z'].diff().fillna(0) 
    
    if 'alt' in df.columns:
        df['altitude_delta'] = df['alt'].diff().fillna(0)
    if 'heading' in df.columns:
        df['heading_delta'] = df['heading'].diff().fillna(0)
        df['heading_delta'] = (df['heading_delta'] + 180) % 360 - 180
    if 'ground_speed' in df.columns and 'air_speed' in df.columns:
        df['speed_divergence'] = (df['ground_speed'] - df['air_speed']).abs()
        
    # --- Advanced Network Payload Smoothing ---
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
        X_b.append(X_c)
        y_b.append(y_c)
    return pd.concat(X_b, ignore_index=True), np.concatenate(y_b)

# --- STEP 1: Discovery & Dynamic Global State Alignment ---
print("🔍 Scanning and loading fused network-telemetry profiles...")
fused_files = glob.glob(os.path.join(FUSED_DIR, "fused_drone_*.csv"))

if not fused_files:
    raise FileNotFoundError(f"No fused files found inside {FUSED_DIR}. Did you run the fusion step first?")

drone_data_map = {'drone_2': [], 'drone_3': []}
all_global_features = []
all_global_labels = []

for file_path in fused_files:
    filename = os.path.basename(file_path)
    drone_tag = 'drone_2' if 'drone_2' in filename else 'drone_3' if 'drone_3' in filename else None
    if not drone_tag:
        continue 
        
    try:
        df = pd.read_csv(file_path)
        if 'attackType' not in df.columns: 
            continue
        
        # 1. Run our advanced physics + network feature extraction
        df_engineered = engineer_telemetry_features(df)
        df_cleaned = df_engineered.drop(columns=[col for col in COLS_TO_DROP if col in df_engineered.columns])
        
        # Isolate baseline numeric metrics
        X_numeric = df_cleaned.drop(columns=['attackType'], errors='ignore').select_dtypes(include=[np.number])
        
        # --- THE TEMPORAL CONTEXT WINDOW ---
        # Create lookback features (t-1 and t-2 seconds) to build sequential dependency
        X_t_minus_1 = X_numeric.shift(1).fillna(0).add_suffix('_t-1')
        X_t_minus_2 = X_numeric.shift(2).fillna(0).add_suffix('_t-2')
        
        # Concatenate current features with historical frames horizontally
        X_sequential = pd.concat([X_numeric, X_t_minus_1, X_t_minus_2], axis=1)
        
        drone_data_map[drone_tag].append((X_sequential, df_cleaned['attackType']))
        all_global_features.append(X_sequential)
        all_global_labels.extend(df_cleaned['attackType'].astype(str).tolist())
    except Exception as e:
        print(f"⚠️ Error compiling {filename}: {e}")

# Place this right after fitting your global_scaler inside federated_fused_ids.py
joblib.dump(list(all_global_features[0].columns), 'feature_columns.pkl')
print("📐 Saved exact training feature column order layout!")

# Establish globally uniform scalers and label dimensions over the new concatenated shape
global_scaler = StandardScaler().fit(pd.concat(all_global_features, ignore_index=True))
global_encoder = LabelEncoder().fit(all_global_labels)
global_classes = np.arange(len(global_encoder.classes_))

print(f"📦 Successfully aligned uniform sequential features shape: {all_global_features[0].shape[1]} metrics.")
print(f"🎯 Total Multi-Attack Classes Managed: {list(global_encoder.classes_)}")

# --- STEP 2: Hierarchical Balanced Neural Network Loop ---
print("\n⚖️ Balancing local training partitions and compiling weights...")
stage1_weights = []
stage1_biases = []

stage2_weights = []
stage2_biases = []
local_test_sets = {}

for drone_name, partition_list in drone_data_map.items():
    if not partition_list: 
        continue
    
    # Merge local sequential data arrays
    X_loc = pd.concat([item[0] for item in partition_list], ignore_index=True)
    y_loc_str = pd.concat([item[1] for item in partition_list], ignore_index=True).astype(str)
    
    # Create Binary Target Mask (0 = Normal, 1 = Any Attack Window)
    y_loc_binary = np.where(y_loc_str == 'normal', 0, 1)
    
    # 1. Train Stage 1 Binary Gate
    X_b1, y_b1 = balance_dataset(X_loc, y_loc_binary)
    X_train1, X_test1, y_train1, y_test1 = train_test_split(X_b1, y_b1, test_size=0.2, random_state=42)
    
    clf1 = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42)
    clf1.fit(global_scaler.transform(X_train1), y_train1)
    stage1_weights.append(clf1.coefs_)
    stage1_biases.append(clf1.intercepts_)
    # 2. Train Stage 2 Multiclass Sorter (Attacks Only)
    attack_mask = (y_loc_str != 'normal')
    X_att = X_loc[attack_mask]
    y_att = global_encoder.transform(y_loc_str[attack_mask])
    
    X_b2, y_b2 = balance_dataset(X_att, y_att)
    X_train2, X_test2, y_train2, y_test2 = train_test_split(X_b2, y_b2, test_size=0.2, random_state=42)
    
    clf2 = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=350, random_state=42)
    clf2.fit(global_scaler.transform(X_train2), y_train2)
    stage2_weights.append(clf2.coefs_)
    stage2_biases.append(clf2.intercepts_)
    # Retain structured unsampled test sets for realistic runtime reporting
    local_test_sets[drone_name] = (X_loc, y_loc_str)
    print(f" -> {drone_name.upper()} edge updates successfully generated.")

# --- STEP 3: Server Side Parameter Aggregation (FedAvg) ---
print("\n🌐 Performing Server-Side Parameter Aggregations (FedAvg)...")
fed_gate_model = copy.deepcopy(clf1)
fed_sorter_model = copy.deepcopy(clf2)

fed_gate_model.coefs_ = [
    np.mean([client[i] for client in stage1_weights], axis=0)
    for i in range(len(stage1_weights[0]))
]

fed_gate_model.intercepts_ = [
    np.mean([client[i] for client in stage1_biases], axis=0)
    for i in range(len(stage1_biases[0]))
]

fed_sorter_model.coefs_ = [
    np.mean([client[i] for client in stage2_weights], axis=0)
    for i in range(len(stage2_weights[0]))
]

fed_sorter_model.intercepts_ = [
    np.mean([client[i] for client in stage2_biases], axis=0)
    for i in range(len(stage2_biases[0]))
]

# --- STEP 4: Evaluation Metrics Extraction ---
print("\n================ FUSED MULTI-DOMAIN MODEL PERFORMANCE ================")
for drone_name, (X_test_raw, y_test_str) in local_test_sets.items():
    X_scaled = global_scaler.transform(X_test_raw)
    
    # Stage 1: Fast Binary Isolation
    preds_gate = fed_gate_model.predict(X_scaled)
    
    final_system_predictions = []
    for idx, is_anomaly in enumerate(preds_gate):
        if is_anomaly == 0:
            final_system_predictions.append('normal')
        else:
            # Stage 2: Detailed Attack Sorter
            pred_idx = fed_sorter_model.predict([X_scaled[idx]])[0]
            final_system_predictions.append(global_encoder.classes_[pred_idx])



    # Add these lines to your training script once to save the models
    joblib.dump(global_scaler, 'global_scaler.pkl')
    joblib.dump(fed_gate_model, 'fed_gate_model.pkl')
    joblib.dump(fed_sorter_model, 'fed_sorter_model.pkl')
    joblib.dump(global_encoder, 'global_encoder.pkl')
    print(global_encoder.classes_)
    print("💾 Production packages successfully saved!")

            
    print(f"\n📊 System Classification Report ({drone_name.upper()}):")
    print(f"Global Fused Accuracy Score: {accuracy_score(y_test_str, final_system_predictions):.4f}")
    print(classification_report(y_test_str, final_system_predictions, zero_division=0))
    print(confusion_matrix(y_test_str, final_system_predictions))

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

# 1. Define configuration and features to drop (forcing kinematic physics)
COLS_TO_DROP = ['timestamp', 'battery_level', 'lat', 'lon', 'mode', 'armed', 'system_status']
LOG_DIR = "logs"

def find_drone_files(drone_num, log_dir="logs"):
    """Finds all CSV files starting with drone_X in log_dir or current directory."""
    files = []
    if os.path.exists(log_dir):
        files.extend(glob.glob(os.path.join(log_dir, f"drone_{drone_num}*.csv")))
    files.extend(glob.glob(f"drone_{drone_num}*.csv"))
    # Deduplicate absolute paths
    return list(set(os.path.abspath(f) for f in files))

# --- STEP 1: Discover Files and Align Global Schema ---
print("🔍 Discovering distributed log files for all drones...")
drone_log_map = {f"drone_{i}": find_drone_files(i, LOG_DIR) for i in [1, 2, 3]}

for drone, files in drone_log_map.items():
    print(f" -> {drone.upper()}: Found {len(files)} log file(s).")

# Gather all unique attack types across all files to build a global class map
print("\n🎯 Synchronizing global target encoder and feature scaler...")
all_attack_labels = pd.Series(dtype=str)
all_X_data = []

local_raw_datasets = {f"drone_{i}": [] for i in [1, 2, 3]}

for drone_name, files in drone_log_map.items():
    for file_path in files:
        try:
            df = pd.read_csv(file_path)
            if 'attackType' not in df.columns:
                print(f"⚠️ Warning: 'attackType' column missing in {os.path.basename(file_path)}. Skipping.")
                continue
            
            # Extract target labels
            all_attack_labels = pd.concat([all_attack_labels, df['attackType'].astype(str)])
            
            # Drop features to avoid target leak / coordinate memorization
            df_cleaned = df.drop(columns=[col for col in COLS_TO_DROP if col in df.columns])
            local_raw_datasets[drone_name].append(df_cleaned)
            
            # Save features for global scaling template
            X_temp = df_cleaned.drop(columns=['attackType'], errors='ignore')
            all_X_data.append(X_temp)
        except Exception as e:
            print(f"❌ Error reading {file_path}: {e}")

# Build global encoders
global_target_encoder = LabelEncoder()
global_target_encoder.fit(all_attack_labels)
print(f"📦 Total Global Classes Identified ({len(global_target_encoder.classes_)}): {list(global_target_encoder.classes_)}")

# Build global feature scaler
combined_all_X = pd.concat(all_X_data, ignore_index=True)
global_scaler = StandardScaler()
global_scaler.fit(combined_all_X)
print(f"📐 Global Feature Shape: {combined_all_X.shape[1]} inputs aligned.")

# --- STEP 2: Local Dataset Consolidation ---
local_processed_data = {}
total_samples_per_drone = {}

for drone_name, df_list in local_raw_datasets.items():
    if not df_list:
        print(f"⚠️ No valid data found for {drone_name}. Skipping local training.")
        continue
    
    # Merge all attack logs for this specific drone into a single matrix
    drone_df = pd.concat(df_list, ignore_index=True)
    
    X_loc = drone_df.drop(columns=['attackType'])
    y_loc = global_target_encoder.transform(drone_df['attackType'])
    
    local_processed_data[drone_name] = (X_loc, y_loc)
    total_samples_per_drone[drone_name] = len(X_loc)

# --- STEP 3: Train Local Multi-Class Neural Networks ---
local_weights = []
local_biases = []
test_sets = {}

print("\n🏋️ Training Independent Local Drone Neural Networks...")
global_classes = np.arange(len(global_target_encoder.classes_))

for drone_name, (X_loc, y_loc) in local_processed_data.items():
    # Safe stratify check to protect against runtime split errors
    unique_classes, counts = np.unique(y_loc, return_counts=True)
    stratify_param = y_loc if (np.min(counts) > 1 and len(unique_classes) > 1) else None
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_loc, y_loc, test_size=0.2, random_state=42, stratify=stratify_param
    )
    
    # Standardize features locally using the unified scaling layout
    X_train_scaled = global_scaler.transform(X_train)
    X_test_scaled = global_scaler.transform(X_test)
    test_sets[drone_name] = (X_test_scaled, y_test)
    
    # Multi-Layer Perceptron expanded to give extra capacity for cross-attack sorting
    model = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42, activation='relu')
    
    # CRITICAL FL STEP: First partial_fit specifies ALL possible classes to ensure
    # output weight dimensions match across different nodes regardless of local data distribution
    model.partial_fit(X_train_scaled, y_train, classes=global_classes)
    
    # Simulate 150 local epochs
    for _ in range(150):
        model.partial_fit(X_train_scaled, y_train)
        
    print(f" -> {drone_name.upper()} model optimized successfully (Samples: {len(X_train_scaled)}).")
    
    local_weights.append(model.coefs_)
    local_biases.append(model.intercepts_)

# --- STEP 4: Server-Side Sample-Weighted Federated Aggregation (FedAvg) ---
print("\n🌐 Server Side: Performing Sample-Weighted Federated Averaging (FedAvg)...")
total_fleet_samples = sum(total_samples_per_drone.values())
drone_weights = [total_samples_per_drone[name] / total_fleet_samples for name in local_processed_data.keys()]

federated_model = copy.deepcopy(model)

# Compute sample-weighted weight averages across hidden and output layers
avg_weights = []
for layer_idx in range(len(local_weights[0])):
    weighted_layer = [local_weights[i][layer_idx] * drone_weights[i] for i in range(len(local_weights))]
    avg_weights.append(np.sum(weighted_layer, axis=0))

# Compute sample-weighted bias averages
avg_biases = []
for layer_idx in range(len(local_biases[0])):
    weighted_bias = [local_biases[i][layer_idx] * drone_weights[i] for i in range(len(local_biases))]
    avg_biases.append(np.sum(weighted_bias, axis=0))

# Inject aggregated parameters directly back into the global model shell
federated_model.coefs_ = avg_weights
federated_model.intercepts_ = avg_biases

# --- STEP 5: Fleet-Wide Cross-Attack Evaluation ---
print("\n================ GLOBAL FEDERATED MULTI-ATTACK MODEL PERFORMANCE ================")

for drone_name, (X_test_scaled, y_test) in test_sets.items():
    y_pred = federated_model.predict(X_test_scaled)
    
    print(f"\n📊 Cross-Attack Evaluation on {drone_name.upper()} Testing Logs:")
    print(f"Accuracy Score: {accuracy_score(y_test, y_pred):.4f}")
    
    # Identify unique classes in test/pred sets to map class names cleanly
    present_indices = np.unique(np.concatenate([y_test, y_pred]))
    target_names = [global_target_encoder.classes_[i] for i in present_indices]
    
    print(classification_report(y_test, y_pred, target_names=target_names, zero_division=0))

# --- STEP 6: Save Multi-Attack Production Assets ---
print("\n💾 Archiving global federated production files...")
joblib.dump(federated_model, 'global_multi_attack_ids.pkl')
joblib.dump(global_scaler, 'global_multi_attack_scaler.pkl')
joblib.dump(global_target_encoder, 'global_multi_attack_encoder.pkl')
print("Saved artifacts: 'global_multi_attack_ids.pkl', 'global_multi_attack_scaler.pkl', and 'global_multi_attack_encoder.pkl'")

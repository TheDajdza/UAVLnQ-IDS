import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib
import copy

# 1. Define configuration and features
COLS_TO_DROP = ['timestamp', 'battery_level', 'battery_voltage', 'lat', 'lon']
CATEGORICAL_COLS = ['mode', 'system_status', 'armed']

DRONE_LOGS = {
    "drone_1": "drone_1_log_20260524_181941.csv",
    "drone_2": "drone_2_log_20260524_181941.csv",
    "drone_3": "drone_3_log_20260524_181942.csv"
}

def preprocess_drone_data(file_path):
    """Loads and cleans data tailored to a universal feature set."""
    df = pd.read_csv(file_path)
    
    # Drop time-leaking and location-specific features
    df = df.drop(columns=[col for col in COLS_TO_DROP if col in df.columns])
    
    # Handle categorical variables
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            
    if 'attackType' not in df.columns:
        raise ValueError(f"Target column 'attackType' missing in {file_path}")
        
    X = df.drop(columns=['attackType'])
    y = df['attackType']
    
    return X, y

# --- STEP 1: Global Setup & Alignment ---
print("Initializing global configurations...")

# We need a master global target encoder so all models agree on class indices (e.g., 0='ForceDisarm', 1='normal')
all_y = pd.Series(dtype=str)
for path in DRONE_LOGS.values():
    df_temp = pd.read_csv(path)
    if 'attackType' in df_temp.columns:
        all_y = pd.concat([all_y, df_temp['attackType'].astype(str)])

global_target_encoder = LabelEncoder()
global_target_encoder.fit(all_y)

# Store local datasets
local_data = {}
global_scaler = StandardScaler()

# Fit a global feature scaler across all aggregated telemetry to ensure structural uniformity
all_X = pd.DataFrame()
for name, path in DRONE_LOGS.items():
    X_loc, y_loc = preprocess_drone_data(path)
    local_data[name] = (X_loc, y_loc)
    all_X = pd.concat([all_X, X_loc])

global_scaler.fit(all_X)
feature_columns = all_X.columns.tolist()

# --- STEP 2: Local Model Training (On-Edge Simulation) ---
local_weights = []
local_biases = []
test_sets = {}

print("\n--- Training Independent Local Drone Models ---")
for drone_name, (X_loc, y_loc) in local_data.items():
    y_encoded = global_target_encoder.transform(y_loc)
    
    # Split into train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X_loc, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded if len(np.unique(y_encoded)) > 1 else None
    )
    
    # Scale features using the global scaling template
    X_train_scaled = global_scaler.transform(X_train)
    X_test_scaled = global_scaler.transform(X_test)
    test_sets[drone_name] = (X_test_scaled, y_test)
    
    # Initialize Local MLP Neural Network
    # Using partial_fit to ensure all layers initialize cleanly across classes
    model = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=200, random_state=42, activation='relu')
    
    # Workaround to force initialization of array weights across all possible globally known labels
    model.partial_fit(X_train_scaled, y_train, classes=np.arange(len(global_target_encoder.classes_)))
    
    # Continue full training loop
    for _ in range(150):
        model.partial_fit(X_train_scaled, y_train)
        
    print(f"-> {drone_name.upper()} local model trained successfully.")
    
    # Extract structural weights and biases
    local_weights.append(model.coefs_)
    local_biases.append(model.intercepts_)

# --- STEP 3: Federated Aggregation (Server Weight Averaging) ---
print("\n--- Server Side: Performing Federated Averaging (FedAvg) ---")

# Deep-copy one model blueprint structure to host our final federated coefficients
federated_model = copy.deepcopy(model)

# Compute mathematical averages across weight matrices
avg_weights = []
for layer_idx in range(len(local_weights[0])):
    layer_weights = [client[layer_idx] for client in local_weights]
    avg_weights.append(np.mean(layer_weights, axis=0))

# Compute mathematical averages across bias matrices
avg_biases = []
for layer_idx in range(len(local_biases[0])):
    layer_biases = [client[layer_idx] for client in local_biases]
    avg_biases.append(np.mean(layer_biases, axis=0))

# Assign the blended federated parameters directly into our global blueprint
federated_model.coefs_ = avg_weights
federated_model.intercepts_ = avg_biases

# --- STEP 4: Evaluating the Global Federated IDS Model ---
print("\n================ GLOBAL FEDERATED MODEL PERFORMANCE ================")

for drone_name, (X_test_scaled, y_test) in test_sets.items():
    y_pred = federated_model.predict(X_test_scaled)
    
    print(f"\nEvaluation on {drone_name.upper()} Test Telemetry:")
    print(f"Accuracy Score: {accuracy_score(y_test, y_pred):.4f}")
    
    # Handle unique check if a drone never experienced or witnessed an attack state split
    unique_test_classes = np.unique(y_test)
    target_names = [global_target_encoder.classes_[i] for i in unique_test_classes]
    
    print(classification_report(y_test, y_pred, target_names=target_names))

# --- STEP 5: Save Federated Production Artifacts ---
print("\nSaving Global Federated IDS Models...")
joblib.dump(federated_model, 'global_federated_ids.pkl')
joblib.dump(global_scaler, 'global_federated_scaler.pkl')
joblib.dump(global_target_encoder, 'global_federated_encoder.pkl')
print("Saved artifacts: 'global_federated_ids.pkl', 'global_federated_scaler.pkl', and 'global_federated_encoder.pkl'")

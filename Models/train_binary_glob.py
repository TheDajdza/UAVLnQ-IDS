import os
import glob
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

# --- CONFIGURATION LAYER (ALIGNED TO YOUR DATA) ---
LABEL_COLUMN = 'attackType'  # Matched to your exact CSV header
SCALER_PATH = 'binary_scaler.pkl'
MODEL_PATH = 'binary_gate_model.pkl'
COLUMNS_PATH = 'binary_columns.pkl'

# --- STEP 1: DYNAMIC LOG AGGREGATION ---
print("📂 Scanning directory for drone CSV logs...")
csv_files = glob.glob("fused_drone_*.csv")

if not csv_files:
    print("❌ No files matching 'fused_drone_*.csv' found in the current directory.")
    exit(1)

print(f"Found {len(csv_files)} CSV log parts. Combining datasets cleanly...")

all_dfs = []
for file in csv_files:
    try:
        temp_df = pd.read_csv(file)
        temp_df.columns = temp_df.columns.str.strip()
        if len(temp_df) >= 3:  # Maintain sliding window capacity
            all_dfs.append(temp_df)
    except Exception as e:
        print(f"⚠️ Skipping damaged file {file}: {e}")

# Combine into sequential master timeline
df_master = pd.concat(all_dfs, ignore_index=True)
print(f"📈 Master dataset compiled successfully! Total rows: {len(df_master)}")

# --- STEP 2: BINARY TARGET MAPPER ---
if LABEL_COLUMN not in df_master.columns:
    print(f"❌ Could not find column '{LABEL_COLUMN}' in the dataset.")
    print(f"Available columns are: {list(df_master.columns)}")
    exit(1)

# Trim trailing strings/whitespaces
df_master[LABEL_COLUMN] = df_master[LABEL_COLUMN].astype(str).str.strip()

# Target mapping aligned to your lower-case 'normal' string value
df_master['target'] = np.where(df_master[LABEL_COLUMN] == 'normal', 0, 1)

n_secure = list(df_master['target']).count(0)
n_attack = list(df_master['target']).count(1)
print(f"📊 Class Distribution -> SECURE (0): {n_secure} rows | ATTACKS (1): {n_attack} rows")

if n_secure == 0 or n_attack == 0:
    print("❌ CRITICAL ERROR: Target split failed. Verify your 'attackType' values match 'normal'.")
    exit(1)

# --- STEP 3: NATIVE FEATURE ENGINEERING ---
print("⚙️ Engineering real-time kinematics and network density parameters...")

vx = df_master['velocity_x']
vy = df_master['velocity_y']
vz = df_master['velocity_z']
df_master['kinematic_velocity'] = np.sqrt(vx**2 + vy**2 + vz**2)
df_master['kinematic_acceleration'] = df_master['kinematic_velocity'].diff().fillna(0)
df_master['z_axis_jerk'] = df_master['velocity_z'].diff().fillna(0)

df_master['altitude_delta'] = df_master['alt'].diff().fillna(0)
df_master['heading_delta'] = df_master['heading'].diff().fillna(0)
df_master['heading_delta'] = (df_master['heading_delta'] + 180) % 360 - 180
df_master['speed_divergence'] = (df_master['ground_speed'] - df_master['air_speed']).abs()

df_master['packet_density_log'] = np.log1p(df_master['packet_count'])
df_master['packet_variance_3s'] = df_master['packet_count'].rolling(window=3, min_periods=1).var().fillna(0)

df_master['byte_density_log'] = np.log1p(df_master['byte_count'])
df_master['byte_velocity'] = df_master['byte_count'].diff().fillna(0)

# --- STEP 4: EXTRACTION & SEQUENTIAL LAG ALIGNMENT ---
# Drop non-numeric payload metadata columns along with the attackType string column
COLS_TO_DROP = [LABEL_COLUMN, 'target', 'timestamp', 'battery_level', 'battery_voltage', 
                'lat', 'lon', 'mode', 'armed', 'system_status', 'fix_type', 'alt']
features_to_use = [col for col in df_master.columns if col not in COLS_TO_DROP]

X_numeric = df_master[features_to_use].copy().replace([np.inf, -np.inf], np.nan).fillna(0)
y = df_master['target'].values

# Generate lagging contexts (t-1 and t-2 sequential shifts)
X_t_minus_1 = X_numeric.shift(1).fillna(0).add_suffix('_t-1')
X_t_minus_2 = X_numeric.shift(2).fillna(0).add_suffix('_t-2')

X_sequential = pd.concat([X_numeric, X_t_minus_1, X_t_minus_2], axis=1)

# Export precise column configuration array
feature_columns_list = list(X_sequential.columns)
joblib.dump(feature_columns_list, COLUMNS_PATH)

# --- STEP 5: MODEL TRAINING ---
X_train, X_test, y_train, y_test = train_test_split(X_sequential, y, test_size=0.2, random_state=42, stratify=y)

print("⚖️ Normalizing global feature mappings...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("🤖 Training Binary Random Forest Engine...")
binary_model = RandomForestClassifier(n_estimators=150, max_depth=15, random_state=42, n_jobs=-1)
binary_model.fit(X_train_scaled, y_train)

# Output evaluation performance report
y_pred = binary_model.predict(X_test_scaled)
print("\n📊 [TRAINING COMPLETE - INDEPENDENT VALIDATION SCORE]")
print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print("\nClassification Matrix:")
print(classification_report(y_test, y_pred, target_names=['SECURE (0)', 'ATTACK (1)']))

# Save artifacts
joblib.dump(scaler, SCALER_PATH)
joblib.dump(binary_model, MODEL_PATH)
print("\n✅ Clean binary pipeline serialized objects successfully exported!")

import os
import glob
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, RepeatVector, TimeDistributed

# --- TUNED CONFIGURATION ---
LOG_DIR = "."             
TIME_STEPS = 25           # TUNING METHOD B: Increased lookback window from 10 to 25 to catch slow drifts
BATCH_SIZE = 32           
EPOCHS = 15               
THRESHOLD_PERC = 95.5       # TUNING METHOD A: Tightened threshold from 97 to 94 for higher sensitivity

# ==========================================
# STEP 1: DYNAMIC DATA FUSING
# ==========================================
print("⚡ Step 1: Locating and fusing drone log files...")

csv_files = glob.glob(os.path.join(LOG_DIR, 'fused_drone_*.csv'))
if not csv_files:
    raise FileNotFoundError(f"No log files found matching 'fused_drone_*.csv' in directory: {LOG_DIR}")

df_list = []
for file in csv_files:
    try:
        temp_df = pd.read_csv(file)
        file_name = os.path.basename(file)
        drone_id = int(file_name.split('_')[2])
        temp_df['drone_id'] = drone_id
        df_list.append(temp_df)
    except Exception as e:
        print(f"⚠️ Error reading {file}: {e}")

raw_df = pd.concat(df_list, ignore_index=True)
raw_df['timestamp'] = pd.to_datetime(raw_df['timestamp'])
raw_df = raw_df.sort_values(by='timestamp').reset_index(drop=True)

print(f"✅ Fusing complete. Combined shape: {raw_df.shape}\n")


# ==========================================
# STEP 2: TUNING METHOD C - FEATURE ENGINEERING
# ==========================================
print("🧠 Step 2: Engineering physical derivative features to expose stealth attacks...")

# Calculate physical changes between consecutive packets (delta t is assumed relatively uniform)
raw_df['acceleration'] = raw_df['ground_speed'].diff().fillna(0)
raw_df['jerk'] = raw_df['acceleration'].diff().fillna(0)  # Rate of change of acceleration catches erratic spoofing

# Geometric differences catch slow coordinate drifting that absolute coordinates hide
raw_df['lat_diff'] = raw_df['lat'].diff().fillna(0)
raw_df['lon_diff'] = raw_df['lon'].diff().fillna(0)

# Extract and isolate categorical data
target_labels = raw_df['attackType'].values

le_mode = LabelEncoder()
raw_df['mode'] = le_mode.fit_transform(raw_df['mode'].astype(str))
raw_df['armed'] = raw_df['armed'].astype(int)

le_status = LabelEncoder()
raw_df['system_status'] = le_status.fit_transform(raw_df['system_status'].astype(str))

# Drop non-predictive baseline IDs and timestamps
features_to_drop = ['timestamp', 'attackType']
feature_df = raw_df.drop(columns=features_to_drop)

# Standardize the expanded feature set
scaler = StandardScaler()
scaled_features = scaler.fit_transform(feature_df)

import joblib
joblib.dump(scaler, 'global_scaler.pkl') 
print("💾 Saved new LSTM-compatible global_scaler.pkl!")

# ==========================================
# STEP 3: CREATING SLIDING WINDOW SEQUENCES
# ==========================================
print(f"🔄 Step 3: Structuring data into expanded sequences (Lookback: {TIME_STEPS})...")

def create_sequences(data, labels, time_steps):
    X, y = [], []
    for i in range(len(data) - time_steps):
        X.append(data[i : (i + time_steps)])
        y.append(labels[i + time_steps]) 
    return np.array(X), np.array(y)

X, y_sequences = create_sequences(scaled_features, target_labels, TIME_STEPS)

# Filter for pure 'normal' operational baselines
normal_mask = (y_sequences == 'normal')
X_train_normal = X[normal_mask]

print(f"Total structured sequences: {X.shape[0]}")
print(f"Normal sequences selected for training: {X_train_normal.shape[0]}")


# ==========================================
# STEP 4: BUILDING & TRAINING THE LSTM AUTOENCODER
# ==========================================
print("\n🏗️ Step 4: Compiling LSTM Autoencoder architecture...")

n_timesteps = X_train_normal.shape[1]
n_features = X_train_normal.shape[2]

model = Sequential([
    LSTM(64, activation='relu', input_shape=(n_timesteps, n_features), return_sequences=False),
    RepeatVector(n_timesteps),
    LSTM(64, activation='relu', return_sequences=True),
    TimeDistributed(Dense(n_features))
])

model.compile(optimizer='adam', loss='mae')

print("\n🚀 Step 5: Training model on enhanced features...")
history = model.fit(
    X_train_normal, X_train_normal,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.1,
    verbose=1
)


# ==========================================
# STEP 5: EVALUATION & TUNED THRESHOLDING
# ==========================================
print("\n📊 Step 6: Computing Reconstruction Thresholds...")

# Predict on training data to map normal behavior error profile
X_train_pred = model.predict(X_train_normal, verbose=0)
train_mae_loss = np.mean(np.abs(X_train_pred - X_train_normal), axis=(1, 2))

# TUNING METHOD A: Apply strict percentile boundary
threshold = np.percentile(train_mae_loss, THRESHOLD_PERC)
print(f"🔥 Tuned Anomaly Threshold Limit ({THRESHOLD_PERC}th Percentile): {threshold:.4f}")

# Predict across entire merged framework
X_all_pred = model.predict(X, verbose=0)
all_mae_loss = np.mean(np.abs(X_all_pred - X), axis=(1, 2))

predicted_anomalies = all_mae_loss > threshold


# ==========================================
# STEP 6: EXPORT AND SUMMARIZE
# ==========================================
results_df = pd.DataFrame({
    'Actual_Class': y_sequences,
    'Reconstruction_Loss': all_mae_loss,
    'Is_Anomaly_Predicted': predicted_anomalies
})

print("\n📈 TUNED CLASSIFICATION REPORT MATRIX:")
confusion_matrix = results_df.groupby(['Actual_Class', 'Is_Anomaly_Predicted']).size().unstack(fill_value=0)
print(confusion_matrix)

model.save('drone_lstm_autoencoder.h5')
print("\nPipeline execution complete! Model trained and saved.")

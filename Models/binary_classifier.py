import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

# --- CONFIGURATION ---
DATASET_PATH = 'fused_drone_dataset.csv'  # <-- Change this to your CSV file path
LABEL_COLUMN = 'label'                    # <-- Change this to your label column name

SCALER_PATH = 'binary_scaler.pkl'
MODEL_PATH = 'binary_gate_model.pkl'
COLUMNS_PATH = 'binary_columns.pkl'

print("⏳ Loading dataset and preprocessing features...")
df = pd.read_csv(DATASET_PATH)

# Clean up any trailing whitespaces in column names or labels
df.columns = df.columns.str.strip()
if df[LABEL_COLUMN].dtype == 'object':
    df[LABEL_COLUMN] = df[LABEL_COLUMN].str.strip()

# Create the true binary target: 0 for Normal/Secure, 1 for ANY Attack
# (Adjust 'Normal' if your dataset uses 'Secure' or 'Baseline')
df['target'] = np.where(df[LABEL_COLUMN] == 'Normal', 0, 1)

# Drop non-numeric, structural, or highly volatile unique features to ensure generalization
COLS_TO_DROP = [LABEL_COLUMN, 'target', 'timestamp', 'battery_level', 'battery_voltage', 
                'lat', 'lon', 'mode', 'armed', 'system_status', 'fix_type']
features_to_use = [col for col in df.columns if col not in COLS_TO_DROP]

X = df[features_to_use].copy()
y = df['target'].values

# Handle any infinite or missing values gracefully
X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

# Save the exact column order so the live script matches it precisely
feature_columns_list = list(X.columns)
joblib.dump(feature_columns_list, COLUMNS_PATH)
print(f"📦 Extracted {len(feature_columns_list)} feature columns for training.")

# Split into train/test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Fit the scaler using the static historical training dataset distribution
print("⚖️ Fitting Standard Scaler across dataset profiles...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train a high-performance, resilient Random Forest binary classifier
print("🤖 Training Binary Random Forest Classifier...")
binary_model = RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
binary_model.fit(X_train_scaled, y_train)

# Evaluate model performance
y_pred = binary_model.predict(X_test_scaled)
print("\n📊 [TRAINING METRICS EVALUATION]")
print(f"Overall Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['SECURE (0)', 'ATTACK (1)']))

# Save assets to disk
joblib.dump(scaler, SCALER_PATH)
joblib.dump(binary_model, MODEL_PATH)
print("\n✅ Binary assets successfully exported to disk!")
print(f" -> Scaler: {SCALER_PATH}\n -> Model: {MODEL_PATH}\n -> Columns: {COLUMNS_PATH}")

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib

def load_and_preprocess_data(file_path):
    print("Loading data...")
    df = pd.read_csv(file_path)
    
    # 1. Drop identifiers and timestamps that don't help generalize behavior
    # If you have multiple drone IDs, drop 'drone_id' if it's in your CSV
    cols_to_drop = ['timestamp', 'battery_level', 'battery_voltage', 'lat', 'lon']
    df = df.drop(columns=[col for col in cols_to_drop if col in df.columns])
    
    # 2. Handle Categorical Features (Flight mode, System Status)
    # Convert text strings like 'GUIDED' or 'ACTIVE' into numeric categories
    categorical_cols = ['mode', 'system_status', 'armed']
    for col in categorical_cols:
        if col in df.columns:
            le = LabelEncoder()
            # Convert to string first just in case there are missing values
            df[col] = le.fit_transform(df[col].astype(str))
            
    # 3. Separate features (X) and target (y)
    if 'attackType' not in df.columns:
        raise ValueError("Target column 'attackType' not found in CSV file.")
        
    X = df.drop(columns=['attackType'])
    y = df['attackType']
    
    # Encode target column if it contains strings ('normal', 'gps_spoof', etc.)
    target_encoder = LabelEncoder()
    y_encoded = target_encoder.fit_transform(y.astype(str))
    
    return X, y_encoded, target_encoder

def train_classifier(file_path):
    # Preprocess data
    X, y, target_encoder = load_and_preprocess_data(file_path)
    
    # Split into training (80%) and testing (20%) sets
    # stratify=y ensures both sets have the same ratio of 'normal' vs 'attack' rows
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if len(np.unique(y)) > 1 else None
    )
    
    # 4. Scale Numeric Features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 5. Initialize and Train Random Forest Classifier
    print("Training Random Forest Classifier...")
    classifier = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    classifier.fit(X_train_scaled, y_train)
    
    # 6. Evaluate Model
    y_pred = classifier.predict(X_test_scaled)
    
    print("\n================ MODEL PERFORMANCE ================")
    print(f"Accuracy Score: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=target_encoder.classes_))
    
    # 7. Save Model Artifacts
    print("\nSaving models...")
    joblib.dump(classifier, 'drone_attack_classifier.pkl')
    joblib.dump(scaler, 'feature_scaler.pkl')
    joblib.dump(target_encoder, 'target_encoder.pkl')
    print("Saved: 'drone_attack_classifier.pkl', 'feature_scaler.pkl', and 'target_encoder.pkl'")
    
    # Feature Importance Breakdown
    importances = classifier.feature_importances_
    indices = np.argsort(importances)[::-1]
    print("\nTop 5 Most Important Features for Detection:")
    for i in range(min(5, len(X.columns))):
        print(f"{i+1}. {X.columns[indices[i]]} ({importances[indices[i]]*100:.2f}%)")

if __name__ == "__main__":
    # Replace with your actual log file path
    CSV_FILE_PATH = "drone_2_log_20260528_164720.csv" 
    train_classifier(CSV_FILE_PATH)

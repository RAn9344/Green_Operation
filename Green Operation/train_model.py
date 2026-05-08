import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from preprocess import load_and_preprocess

DATA_PATH = "dataset/data.csv"

df = load_and_preprocess(DATA_PATH)

# Identify target column (Downtime / Machine Failure)
target_col = None
for col in df.columns:
    if "downtime" in col.lower() or "failure" in col.lower() or "status" in col.lower():
        target_col = col
        break

if target_col is None:
    raise Exception("Target column not found. Dataset should have Downtime/Failure/Status column.")

# Encode target if needed
label_encoder = LabelEncoder()
df[target_col] = label_encoder.fit_transform(df[target_col].astype(str))

# Select numeric features only
X = df.select_dtypes(include=[np.number])
y = df[target_col]

# Remove target from X
if target_col in X.columns:
    X = X.drop(columns=[target_col])

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Evaluation
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Save model
joblib.dump(model, "models/downtime_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(label_encoder, "models/label_encoder.pkl")

print("\n✅ Model saved successfully in models/ folder")

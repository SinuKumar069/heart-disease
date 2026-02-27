import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# 1. Load Dataset
print("Loading dataset...")
df = pd.read_csv('dataset/heart.csv')

# Display basic info
print(df.head())
print(df.info())

# 2. Data Preprocessing
print("Preprocessing data...")

# Check for missing values
if df.isnull().sum().sum() > 0:
    print("Found missing values, handling them...")
    df = df.dropna() # Simple drop for now, or use imputation

# Define features and target
# Assuming the last column is target, but let's be specific if possible
# Common columns: age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal,target
# Note: Renaming 'target' column if it has a different name to 'target' for consistency
if 'target' not in df.columns:
    # Try to find the target column, sometimes it's named 'num' or 'heart_disease_present'
    # For common datasets, it's usually the last one.
    target_col = df.columns[-1]
    print(f"Assuming '{target_col}' is the target variable.")
    df.rename(columns={target_col: 'target'}, inplace=True)

X = df.drop('target', axis=1)
y = df['target']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scaling (Important for some models, good practice generally)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Model Training
print("Training model...")
# Using RandomForest as it's robust and often performs well for this type of data
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

# 4. Evaluation
print("Evaluating model...")
y_pred = model.predict(X_test_scaled)

acc = accuracy_score(y_test, y_pred)
print(f"Accuracy: {acc:.4f}")
print("Classification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 5. Save Model and Scaler
# We need to save the scaler too because the app needs to scale inputs!
# However, the original app didn't seem to have a scaler load. 
# Code pattern check: The original app just loaded `SVC.joblib`. 
# If the original used SVC, it likely needed scaling. 
# If I use Random Forest, scaling is less critical but still good.
# To keep the "pattern" of just loading one model file if possible, 
# I can pipeline it, or just not scale if using RF (RF is invariant to scaling).
# Let's use Pipeline to wrap scaler and model, so we only save one object.
from sklearn.pipeline import Pipeline

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', RandomForestClassifier(n_estimators=100, random_state=42))
])

print("Retraining with Pipeline...")
pipeline.fit(X_train, y_train) # Note: X_train (unscaled) passed to pipeline

y_pred_pipe = pipeline.predict(X_test)
acc_pipe = accuracy_score(y_test, y_pred_pipe)
print(f"Pipeline Accuracy: {acc_pipe:.4f}")

output_file = 'heart_model.joblib'
joblib.dump(pipeline, output_file)
print(f"Model saved to {output_file}")

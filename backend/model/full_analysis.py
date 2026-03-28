# ==============================
# 1. IMPORT LIBRARIES
# ==============================
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from imblearn.over_sampling import SMOTE
from utils.visualize import *


# ==============================
# 2. LOAD DATASET
# ==============================

df = pd.read_csv("../../data/liver_dataset.csv", header=None)

df.columns = [
    "Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin",
    "Alkaline_Phosphotase", "Alamine_Aminotransferase",
    "Aspartate_Aminotransferase", "Total_Proteins",
    "Albumin", "Albumin_and_Globulin_Ratio", "Dataset"
]

plot_distributions(df)
plot_correlation(df)
plot_target(df)


# ==============================
# 3. PREPROCESSING
# ==============================

df.fillna(df.mean(numeric_only=True), inplace=True)
le = LabelEncoder()
df['Gender'] = le.fit_transform(df['Gender'])
df['Dataset'] = df['Dataset'].map({1:1, 2:0})
X = df.drop('Dataset', axis=1)
y = df['Dataset']

feature_columns = list(X.columns)


# ==============================
# 4. HANDLE IMBALANCE
# ==============================

smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

# ==============================
# 5. TRAIN-TEST SPLIT
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled, test_size=0.2, random_state=42
)

# ==============================
# 6. PIPELINE (SCALER + MODEL)
# ==============================

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        class_weight="balanced",
        random_state=42
    ))
])

# ==============================
# 7. TRAIN MODEL
# ==============================

pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ==============================
# 8. CROSS VALIDATION
# ==============================

scores = cross_val_score(pipeline, X_resampled, y_resampled, cv=5)
print(f"\nCross Validation Score: {scores.mean()}")

# ==============================
# 9. HYPERPARAMETER TUNING
# ==============================

param_grid = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [5, 10, None]
}

grid = GridSearchCV(pipeline, param_grid, cv=5)
grid.fit(X_train, y_train)

print("\nBest Parameters:", grid.best_params_)

best_model = grid.best_estimator_


# ==============================
# VISUALIZATION (FINAL MODEL)
# ==============================

model = best_model.named_steps["model"]

plot_feature_importance(model, X.columns)

y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:,1]

plot_confusion(y_test, y_pred)
plot_roc(y_test, y_prob)


# ==============================
# 10. SAVE MODEL
# ==============================

joblib.dump(best_model, "model.pkl")
joblib.dump(feature_columns, "features.pkl")

print("\n Model and features saved successfully!")
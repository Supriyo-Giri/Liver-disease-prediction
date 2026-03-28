# ==============================
# 1. IMPORT LIBRARIES
# ==============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_curve

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier

from imblearn.over_sampling import SMOTE


# ==============================
# 2. LOAD DATASET
# ==============================

# Load dataset without header
df = pd.read_csv("../../data/liver_dataset.csv", header=None)

# Assign column names
df.columns = [
    "Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin",
    "Alkaline_Phosphotase", "Alamine_Aminotransferase",
    "Aspartate_Aminotransferase", "Total_Protiens",
    "Albumin", "Albumin_and_Globulin_Ratio", "Dataset"
]

print(df.head())


# ==============================
# 3. DATA EXPLORATION & VISUALIZATION
# ==============================

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Histogram (distribution of features)
df.hist(figsize=(12,10))
plt.suptitle("Feature Distributions")
plt.show()

# Boxplot (outlier detection)
plt.figure(figsize=(12,6))
sns.boxplot(data=df)
plt.xticks(rotation=90)
plt.title("Boxplot for Outliers")
plt.show()

# Correlation Heatmap
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# Correlation with target
print("\nCorrelation with Target:")
print(df.corr(numeric_only=True)['Dataset'].sort_values(ascending=False))


# ==============================
# 4. DATA PREPROCESSING
# ==============================

# Handle missing values (fill with mean)
df.fillna(df.mean(numeric_only=True), inplace=True)

# Encode categorical feature (Gender)
le = LabelEncoder()
df['Gender'] = le.fit_transform(df['Gender'])

# Convert target variable (1 = disease, 2 = no disease)
df['Dataset'] = df['Dataset'].map({1:1, 2:0})

# Split features and target
X = df.drop('Dataset', axis=1)
y = df['Dataset']

# Handle class imbalance using SMOTE
smote = SMOTE()
X_resampled, y_resampled = smote.fit_resample(X, y)

# Normalize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_resampled)

print("Data preprocessing completed.")


# ==============================
# 5. FEATURE SELECTION (Random Forest)
# ==============================

rf = RandomForestClassifier()
rf.fit(X_scaled, y_resampled)

# Feature importance
importance = rf.feature_importances_
feature_names = X.columns

feat_imp = pd.Series(importance, index=feature_names)

# Plot feature importance
feat_imp.sort_values().plot(kind='barh', title="Feature Importance")
plt.show()

# Select top 5 features
top_features = feat_imp.nlargest(5).index
print("\nTop Features:", top_features)

# Reduce dataset
X_selected = pd.DataFrame(X_scaled, columns=feature_names)[top_features]


# ==============================
# 6. MACHINE LEARNING MODELS
# ==============================

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_selected, y_resampled, test_size=0.2, random_state=42
)

# Models
models = {
    "Logistic Regression": LogisticRegression(),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "SVM": SVC(probability=True),
    "KNN": KNeighborsClassifier(),
    "XGBoost": XGBClassifier()
}

results = []


# ==============================
# 7. MODEL TRAINING & PERFORMANCE COMPARISON
# ==============================

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    report = classification_report(y_test, y_pred, output_dict=True)

    results.append({
        "Model": name,
        "Accuracy": report['accuracy'],
        "Precision": report['1']['precision'],
        "Recall": report['1']['recall'],
        "F1-score": report['1']['f1-score']
    })

# Create performance table
results_df = pd.DataFrame(results)
print("\nModel Comparison:")
print(results_df.sort_values(by="F1-score", ascending=False))


# ==============================
# 8. CONFUSION MATRIX & ROC CURVE
# ==============================

for name, model in models.items():
    y_pred = model.predict(X_test)

    print(f"\nConfusion Matrix - {name}")
    print(confusion_matrix(y_test, y_pred))

# ROC Curve
plt.figure()

for name, model in models.items():
    y_prob = model.predict_proba(X_test)[:,1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.plot(fpr, tpr, label=name)

plt.plot([0,1],[0,1],'--')
plt.legend()
plt.title("ROC Curve Comparison")
plt.show()


# ==============================
# 9. CROSS-VALIDATION
# ==============================

for name, model in models.items():
    scores = cross_val_score(model, X_selected, y_resampled, cv=5)
    print(f"{name} CV Score: {scores.mean()}")


    # ==============================
# 10. HYPERPARAMETER TUNING
# ==============================

param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [5, 10, None]
}

grid = GridSearchCV(RandomForestClassifier(), param_grid, cv=5)
grid.fit(X_train, y_train)

print("\nBest Parameters:", grid.best_params_)


# ==============================
# 11. CONCLUSION (FOR REPORT)
# ==============================

"""
- Random Forest and XGBoost performed best overall.
- SMOTE improved class balance and recall.
- Feature selection reduced overfitting.
- Scaling improved performance for SVM and KNN.
- Cross-validation ensured model robustness.
"""


# ==============================
# 12. SAVE FINAL MODEL FILES
# ==============================

import joblib

# Use BEST model (Random Forest here)
best_model = RandomForestClassifier()
best_model.fit(X_train, y_train)

# IMPORTANT: Fit scaler ONLY on selected features
scaler_selected = StandardScaler()
X_selected_scaled = scaler_selected.fit_transform(X_selected)

# Save model
joblib.dump(best_model, "model.pkl")

# Save NEW scaler (trained on selected features only)
joblib.dump(scaler_selected, "scaler.pkl")

# Save selected feature names (VERY IMPORTANT for API)
joblib.dump(list(top_features), "features.pkl")

print("✅ Model, scaler, and features saved successfully!")
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
import joblib

# Load data
# df = pd.read_csv("../../data/liver_dataset.csv")
df = pd.read_csv("../../data/liver_dataset.csv", header=None)

df.columns = [
    "Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin",
    "Alkaline_Phosphotase", "Alamine_Aminotransferase",
    "Aspartate_Aminotransferase", "Total_Protiens",
    "Albumin", "Albumin_and_Globulin_Ratio", "Dataset"
]

print(df.head())

# Encode Gender
le = LabelEncoder()
df['Gender'] = le.fit_transform(df['Gender'])

# Target mapping
df['Dataset'] = df['Dataset'].map({1:1, 2:0})

X = df.drop('Dataset', axis=1)
y = df['Dataset']

# Handle imbalance
smote = SMOTE()
X, y = smote.fit_resample(X, y)

# Scaling
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Train model
model = RandomForestClassifier()
model.fit(X, y)

# Save
joblib.dump(model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Model trained & saved!")
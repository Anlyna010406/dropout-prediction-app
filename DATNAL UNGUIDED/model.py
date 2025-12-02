import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

# random seed
seed = 42

# Read dataset
df = pd.read_csv("dataset_dropout.csv")

# Features dari Tab1 (Data Akademik)
features = ['IPK', 'SKS_Lulus', 'Kehadiran', 'Nilai_Matematika', 
            'Nilai_Bahasa_Inggris', 'Semester', 'Umur']  # Tambah fitur lain jika perlu

# Pastikan fitur ada di dataset
available_features = [f for f in features if f in df.columns]

X = df[available_features]
y = df['Dropout']  # Target

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=seed, stratify=y)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create and train logistic regression
model = LogisticRegression(
    random_state=seed,
    max_iter=1000,
    class_weight='balanced'  # Untuk handle imbalance
)

model.fit(X_train_scaled, y_train)

# Prediksi dan evaluasi
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print(f"Features used: {available_features}")
print(f"Accuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save model and scaler
joblib.dump(model, "logreg_model.pkl")
joblib.dump(scaler, "logreg_scaler.pkl")
print("\nModel saved as 'logreg_model.pkl'")
print("Scaler saved as 'logreg_scaler.pkl'")
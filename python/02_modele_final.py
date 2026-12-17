
# ============================================================
# PROJET : CLASSIFICATEUR BIOMEDICAL EN VHDL
# Etape 4 : Entrainement du modele final et extraction
# des poids et du biais
# ============================================================

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

import numpy as np

# 1. Charger le dataset
data = load_breast_cancer()

X = data.data
y = data.target
feature_names = list(data.feature_names)

# 2. Choisir les 5 caracteristiques retenues
selected_features = [
    "worst radius",
    "worst texture",
    "worst perimeter",
    "worst concavity",
    "worst concave points"
]

indices = [
    feature_names.index(feature)
    for feature in selected_features
]

X_selected = X[:, indices]

# 3. Separer les donnees
X_train, X_test, y_train, y_test = train_test_split(
    X_selected,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 4. Normaliser les donnees
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Entrainer la regression logistique
model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model.fit(X_train_scaled, y_train)

# 6. Evaluer le modele
y_pred = model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)

print("=" * 55)
print("RESULTATS DU MODELE FINAL")
print("=" * 55)

print(f"\nAccuracy : {accuracy * 100:.2f} %")
print("\nMatrice de confusion :")
print(confusion_matrix(y_test, y_pred))

# 7. Extraire les poids et le biais
weights = model.coef_[0]
bias = model.intercept_[0]

print("\nCaracteristiques :")

for i, feature in enumerate(selected_features):
    print(f"X{i+1} : {feature}")

print("\nPoids du modele :")

for i, weight in enumerate(weights):
    print(f"W{i+1} = {weight:.10f}")

print(f"\nBiais B = {bias:.10f}")

# 8. Sauvegarder les parametres et les donnees utiles
np.savez(
    "results/modele_final.npz",
    weights=weights,
    bias=bias,
    mean=scaler.mean_,
    scale=scaler.scale_,
    selected_features=np.array(selected_features),
    accuracy=accuracy
)

print("\nParametres sauvegardes dans results/modele_final.npz")
print("Etape terminee.")
id="finalmodel"

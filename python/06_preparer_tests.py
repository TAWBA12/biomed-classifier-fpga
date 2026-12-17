
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

# 1. Definir les chemins
project_dir = Path(__file__).resolve().parent.parent
df = pd.read_csv(project_dir / "dataset" / "data.csv", sep=";")
params = np.load(project_dir / "results" / "modele_kaggle.npz")

# 2. Recuperer les parametres du modele entraine
features = params["selected_features"].tolist()
mean = params["mean"]
scale = params["scale"]
weights = params["weights"]
bias = float(params["bias"])

# 3. Reconstituer la separation train/test
X = df[features]
y = (df["diagnosis"] == "M").astype(int)

_, X_test, _, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 4. Standardiser les donnees de test
X_test_scaled = (X_test.to_numpy() - mean) / scale

# 5. Choisir 10 observations
X_examples = X_test_scaled[:10]
y_real = y_test.to_numpy()[:10]

# 6. Calculer les predictions du modele
z = X_examples @ weights + bias
y_pred = (z >= 0).astype(int)

# 7. Afficher les resultats
print("CARACTERISTIQUES UTILISEES :")
for i, feature in enumerate(features, start=1):
    print(f"X{i} : {feature}")

print("\n10 EXEMPLES DE TEST")
print("M = 1 (malin), B = 0 (benin)\n")

for i in range(len(X_examples)):
    print(f"Exemple {i + 1}")
    print("Entrees standardisees :", np.round(X_examples[i], 4))
    print(f"Score z : {z[i]:.6f}")
    print(f"Classe reelle : {y_real[i]}")
    print(f"Prediction Python : {y_pred[i]}")
    print("-" * 40)

# 8. Sauvegarder les exemples
np.savez(
    project_dir / "results" / "tests_vhdl.npz",
    X=X_examples,
    y_real=y_real,
    y_pred=y_pred,
    z=z
)

print("\nFichier cree : results/tests_vhdl.npz")

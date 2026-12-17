
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# ==================================================
# 1. CHARGEMENT DU DATASET
# ==================================================

project_dir = Path(__file__).resolve().parent.parent

df = pd.read_csv(
    project_dir / "dataset" / "data.csv",
    sep=";"
)

# ==================================================
# 2. SELECTION DES 5 CARACTERISTIQUES
# ==================================================

selected_features = [
    "radius_worst",
    "texture_worst",
    "perimeter_worst",
    "concavity_worst",
    "concave points_worst"
]

X = df[selected_features]

# M = 1 (malin), B = 0 (benin)
y = (df["diagnosis"] == "M").astype(int)

# ==================================================
# 3. SEPARATION DES DONNEES
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ==================================================
# 4. STANDARDISATION DES DONNEES
# ==================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==================================================
# 5. ENTRAINEMENT DU MODELE
# ==================================================

model = LogisticRegression(max_iter=1000)

model.fit(X_train_scaled, y_train)

# ==================================================
# 6. EVALUATION DU MODELE
# ==================================================

y_pred = model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)

print("=" * 50)
print("       RESULTATS DU MODELE KAGGLE")
print("=" * 50)

print(f"Nombre de donnees : {len(df)}")
print(f"Nombre de caracteristiques : {len(selected_features)}")

print(f"\nAccuracy : {accuracy * 100:.2f} %")

print("\nMatrice de confusion")
print("Ordre des classes : 0 = B, 1 = M")

print(confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
))

print("\nRapport de classification")

print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Benin (B)", "Malin (M)"]
))

# ==================================================
# 7. EXTRACTION DES PARAMETRES DU MODELE
# ==================================================

weights = model.coef_[0]
bias = model.intercept_[0]

print("\n" + "=" * 50)
print("       POIDS DU MODELE")
print("=" * 50)

for feature, weight in zip(selected_features, weights):
    print(f"{feature} : {weight:.8f}")

print(f"\nBiais : {bias:.8f}")

# ==================================================
# 8. PARAMETRES DE STANDARDISATION
# ==================================================

print("\n" + "=" * 50)
print("       STANDARDISATION")
print("=" * 50)

print("\nMean :")
for feature, value in zip(selected_features, scaler.mean_):
    print(f"{feature} : {value:.8f}")

print("\nScale :")
for feature, value in zip(selected_features, scaler.scale_):
    print(f"{feature} : {value:.8f}")

# ==================================================
# 9. SAUVEGARDE DES PARAMETRES
# ==================================================

results_dir = project_dir / "results"
results_dir.mkdir(parents=True, exist_ok=True)

np.savez(
    results_dir / "modele_kaggle.npz",
    weights=weights,
    bias=bias,
    mean=scaler.mean_,
    scale=scaler.scale_,
    selected_features=np.array(selected_features),
    accuracy=accuracy
)

print("\n" + "=" * 50)
print("Parametres sauvegardes avec succes !")
print("Fichier : results/modele_kaggle.npz")
print("=" * 50)

# ==================================================
# 10. PREPARATION D'UN EXEMPLE POUR LE TEST VHDL
# ==================================================

# Recuperer le premier exemple du jeu de test
sample = X_test_scaled[0]

# Conversion en entiers pour VHDL
x_vhdl = np.round(sample * 10000).astype(int)

# Coefficients entiers utilises dans VHDL
weights_vhdl = np.array([2307, 1384, 1649, 363, 1908])

bias_vhdl = -9911076

# Calcul du score entier
score_vhdl = np.dot(x_vhdl, weights_vhdl) + bias_vhdl

# Prediction VHDL
prediction_vhdl = 1 if score_vhdl >= 0 else 0

# Prediction Python
prediction_python = int(model.predict([sample])[0])

# Classe reelle
real_class = int(y_test.iloc[0])

print("\n" + "=" * 50)
print("       TEST DE VALIDATION PYTHON / VHDL")
print("=" * 50)

print("\nEntrees VHDL :")
for i, value in enumerate(x_vhdl, start=1):
    print(f"x{i} = {value}")

print("\nScore VHDL :", score_vhdl)
print("Prediction Python :", prediction_python)
print("Prediction VHDL :", prediction_vhdl)
print("Classe reelle :", real_class)

print("\nComparaison :")
if prediction_python == prediction_vhdl:
    print("SUCCES : Python et VHDL donnent la meme prediction.")
else:
    print("ATTENTION : Les predictions sont differentes.")

# ==================================================
# 11. VALIDATION SUR TOUT LE JEU DE TEST
# ==================================================

# Conversion de toutes les donnees standardisees
X_test_vhdl = np.round(X_test_scaled * 10000).astype(np.int64)

# Coefficients entiers
weights_vhdl = np.array(
    [2307, 1384, 1649, 363, 1908],
    dtype=np.int64
)

bias_vhdl = -9911076

# Calcul des scores avec les coefficients entiers
scores_vhdl = X_test_vhdl @ weights_vhdl + bias_vhdl

# Predictions selon la logique VHDL
predictions_vhdl = (scores_vhdl >= 0).astype(int)

# Predictions du modele Python
predictions_python = model.predict(X_test_scaled)

# Classes reelles
classes_reelles = y_test.to_numpy()

# Comparaison
nb_tests = len(y_test)

nb_identiques = np.sum(
    predictions_python == predictions_vhdl
)

nb_corrects_vhdl = np.sum(
    predictions_vhdl == classes_reelles
)

nb_differences = nb_tests - nb_identiques

print("\n" + "=" * 50)
print(" VALIDATION SUR LES 114 EXEMPLES")
print("=" * 50)

print(f"Nombre de tests : {nb_tests}")
print(f"Predictions identiques : {nb_identiques}")
print(f"Predictions differentes : {nb_differences}")

print(
    f"Accuracy apres quantification : "
    f"{nb_corrects_vhdl / nb_tests * 100:.2f} %"
)

print(
    f"Concordance Python / VHDL : "
    f"{nb_identiques / nb_tests * 100:.2f} %"
)

# Afficher les exemples differents
if nb_differences > 0:

    print("\nExemples avec des predictions differentes :")

    for i in np.where(
        predictions_python != predictions_vhdl
    )[0]:

        print(
            f"Test {i + 1} | "
            f"Python = {predictions_python[i]} | "
            f"VHDL = {predictions_vhdl[i]} | "
            f"Reel = {classes_reelles[i]} | "
            f"Score = {scores_vhdl[i]}"
        )

else:
    print("\nSUCCES : toutes les predictions concordent !")

# ==================================================
# GENERATION DU FICHIER DE TEST POUR LE VHDL
# ==================================================

from pathlib import Path

# Chemin du dossier results
dossier_projet = Path(__file__).resolve().parent.parent
dossier_results = dossier_projet / "results"

# Creation du dossier s'il n'existe pas
dossier_results.mkdir(exist_ok=True)

# Fichier de sortie
fichier_tests = dossier_results / "tests_vhdl.txt"

# Creation du fichier contenant les 114 exemples
with open(fichier_tests, "w") as f:

    for i in range(len(X_test_vhdl)):

        x1 = int(X_test_vhdl[i, 0])
        x2 = int(X_test_vhdl[i, 1])
        x3 = int(X_test_vhdl[i, 2])
        x4 = int(X_test_vhdl[i, 3])
        x5 = int(X_test_vhdl[i, 4])

        prediction_attendue = int(predictions_python[i])
        score_attendu = int(scores_vhdl[i])

        f.write(
            f"{x1} {x2} {x3} {x4} {x5} "
            f"{prediction_attendue} {score_attendu}\n"
        )

print("\n========================================")
print(" GENERATION DU FICHIER DE TEST VHDL")
print("========================================")
print("Nombre d'exemples :", len(X_test_vhdl))
print("Fichier cree :", fichier_tests)
print("Generation terminee avec succes !")
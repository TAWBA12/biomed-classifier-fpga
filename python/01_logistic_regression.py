
# ============================================================
# PROJET : CLASSIFICATEUR BIOMEDICAL BASE SUR LA REGRESSION
# LOGISTIQUE
# Etape 3 : Comparaison des caracteristiques
# ============================================================

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# ============================================================
# 1. CHARGEMENT DU DATASET
# ============================================================

data = load_breast_cancer()

X = data.data
y = data.target
feature_names = list(data.feature_names)

print("=" * 60)
print("CLASSIFICATEUR BIOMEDICAL - REGRESSION LOGISTIQUE")
print("=" * 60)

print("\nNombre d'observations :", X.shape[0])
print("Nombre de caracteristiques disponibles :", X.shape[1])

print("\nClasses :", data.target_names)
print("0 =", data.target_names[0])
print("1 =", data.target_names[1])

# ============================================================
# 2. SEPARATION DES DONNEES
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTaille des donnees d'entrainement :", len(X_train))
print("Taille des donnees de test :", len(X_test))

# ============================================================
# 3. DEFINITION DES ENSEMBLES DE CARACTERISTIQUES
# ============================================================

feature_sets = {
    "Ensemble 1": [
        "mean radius",
        "mean texture",
        "mean perimeter",
        "mean area",
        "mean smoothness"
    ],

    "Ensemble 2": [
        "mean radius",
        "mean texture",
        "mean concavity",
        "mean concave points",
        "mean symmetry"
    ],

    "Ensemble 3": [
        "worst radius",
        "worst texture",
        "worst perimeter",
        "worst concavity",
        "worst concave points"
    ]
}

# Pour conserver les resultats de chaque modele
results = []

# ============================================================
# 4. ENTRAINEMENT ET EVALUATION
# ============================================================

for name, features in feature_sets.items():

    print("\n" + "-" * 60)
    print(name)
    print("-" * 60)

    # Selection des caracteristiques
    indices = [
        feature_names.index(feature)
        for feature in features
    ]

    X_train_selected = X_train[:, indices]
    X_test_selected = X_test[:, indices]

    print("Caracteristiques utilisees :")

    for i, feature in enumerate(features, start=1):
        print(f"X{i} : {feature}")

    # Normalisation
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(
        X_train_selected
    )

    X_test_scaled = scaler.transform(
        X_test_selected
    )

    # Entrainement du modele
    model = LogisticRegression(
        max_iter=1000,
        random_state=42
    )

    model.fit(X_train_scaled, y_train)

    # Prediction
    y_pred = model.predict(X_test_scaled)

    # Calcul de l'accuracy
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\nAccuracy : {accuracy:.4f}")
    print(f"Pourcentage de bonnes predictions : {accuracy * 100:.2f} %")

    # Memorisation des resultats
    results.append({
        "nom": name,
        "features": features,
        "accuracy": accuracy
    })

# ============================================================
# 5. COMPARAISON FINALE
# ============================================================

print("\n" + "=" * 60)
print("COMPARAISON DES RESULTATS")
print("=" * 60)

for result in results:
    print(
        f"{result['nom']} : "
        f"{result['accuracy'] * 100:.2f} %"
    )

# Recherche du meilleur resultat sur ce test
best_result = max(
    results,
    key=lambda result: result["accuracy"]
)

print("\nMeilleur resultat sur le jeu de test :")
print("Ensemble :", best_result["nom"])
print(f"Accuracy : {best_result['accuracy'] * 100:.2f} %")

print("\nCaracteristiques correspondantes :")

for feature in best_result["features"]:
    print("-", feature)

print("\nComparaison terminee.")


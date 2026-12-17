
import pandas as pd
from pathlib import Path

# Chemin du fichier CSV
project_dir = Path(__file__).resolve().parent.parent
csv_file = project_dir / "dataset" / "data.csv"

# Charger le fichier en utilisant le point-virgule
df = pd.read_csv(csv_file, sep=";")

# Afficher les informations générales
print("Dimensions du dataset :", df.shape)

print("\nLes 5 premieres observations :")
print(df.head().to_string())

print("\nNoms des colonnes :")
print(df.columns.tolist())

print("\nRepartition des diagnostics :")
print(df["diagnosis"].value_counts())

print("\nValeurs manquantes :")
print(df.isnull().sum())

print("\nDataset charge correctement !")

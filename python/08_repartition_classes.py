
from collections import Counter

fichier = "results/tests_vhdl.txt"

classes = []

with open(fichier, "r") as f:
    for ligne in f:
        valeurs = ligne.split()

        if len(valeurs) == 7:
            classe = int(valeurs[5])
            classes.append(classe)

comptage = Counter(classes)

total = len(classes)

print("===================================")
print(" REPARTITION DES CLASSES")
print("===================================")
print("Nombre total de tests :", total)
print("Exemples benins (0) :", comptage[0])
print("Exemples malins (1) :", comptage[1])

print("Pourcentage benin :",
      round(comptage[0] / total * 100, 2), "%")

print("Pourcentage malin :",
      round(comptage[1] / total * 100, 2), "%")

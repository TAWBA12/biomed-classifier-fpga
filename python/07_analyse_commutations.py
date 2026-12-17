
import re
from collections import defaultdict

fichier = "results/simulation.vcd"

with open(fichier, "r") as f:
    lignes = f.readlines()

# Récupérer les déclarations VCD
signaux = {}

for ligne in lignes:
    match = re.match(
        r"\$var\s+(\S+)\s+(\d+)\s+(\S+)\s+(\S+)\s+\$end",
        ligne.strip()
    )
    if match:
        type_signal, largeur, identifiant, nom = match.groups()
        signaux[identifiant] = {
            "nom": nom,
            "largeur": int(largeur)
        }

# Garder uniquement le deuxième groupe :
# les signaux du classificateur
identifiants = list(signaux.keys())
signaux_internes = identifiants[7:]

precedentes = {}
commutations = defaultdict(int)

for ligne in lignes:
    ligne = ligne.strip()

    if not ligne or ligne.startswith(("$", "#")):
        continue

    if ligne.startswith(("b", "B")):
        elements = ligne.split()
        if len(elements) != 2:
            continue
        valeur, identifiant = elements
        valeur = valeur[1:]

    elif ligne[0] in "01":
        valeur = ligne[0]
        identifiant = ligne[1:]

    else:
        continue

    if identifiant not in signaux_internes:
        continue

    if identifiant in precedentes:
        ancienne = precedentes[identifiant]

        if set(ancienne + valeur) <= {"0", "1"}:
            longueur = max(len(ancienne), len(valeur))
            ancienne = ancienne.zfill(longueur)
            valeur = valeur.zfill(longueur)

            commutations[identifiant] += sum(
                a != b for a, b in zip(ancienne, valeur)
            )

    precedentes[identifiant] = valeur

print("\n===== COMMUTATIONS INTERNES =====")

for identifiant in signaux_internes:
    nom = signaux[identifiant]["nom"]
    print(f"{nom:20} : {commutations[identifiant]}")

print("--------------------------------")
print("Total :", sum(commutations.values()))

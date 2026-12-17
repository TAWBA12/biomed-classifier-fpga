
from pathlib import Path

# Fichiers utilisés
VCD_FILE = Path("results/simulation.vcd")
TEST_FILE = Path("results/tests_vhdl.txt")

# 1. Lire les classes des tests
tests = []

for ligne in TEST_FILE.read_text().splitlines():
    valeurs = ligne.split()

    if len(valeurs) == 7:
        tests.append(int(valeurs[5]))

# 2. Définir les signaux du module DUT
# z_score est exclu pour éviter le double comptage
signaux = {
    "(": "x1",
    ")": "x2",
    "*": "x3",
    "+": "x4",
    ",": "x5",
    ".": "prediction",
    "/": "score_internal"
}

# 3. Initialiser les compteurs
commutations = {0: 0, 1: 0}

commutations_signaux = {
    classe: {nom: 0 for nom in signaux.values()}
    for classe in (0, 1)
}

precedentes = {}

# Chaque test dure 10 ns
# Le fichier VCD utilise une unité de 1 fs
temps_par_test = 10_000_000

# 4. Analyser le fichier VCD
for ligne in VCD_FILE.read_text().splitlines():

    ligne = ligne.strip()

    # Lecture du temps
    if ligne.startswith("#"):
        temps = int(ligne[1:])
        continue

    # Signal vectoriel (exemple : b101010 !)
    if ligne.startswith("b"):
        morceaux = ligne.split()

        if len(morceaux) != 2:
            continue

        valeur, identifiant = morceaux

    # Signal scalaire (exemple : 0. ou 1.)
    elif len(ligne) >= 2 and ligne[0] in "01xXzZ":
        valeur = ligne[0]
        identifiant = ligne[1:]

    else:
        continue

    # Garder uniquement les signaux du DUT
    if identifiant not in signaux:
        continue

    # Déterminer le test correspondant
    if temps >= len(tests) * temps_par_test:
        continue

    indice_test = temps // temps_par_test
    classe = tests[indice_test]

    nom = signaux[identifiant]
    nouvelle_valeur = valeur.upper()

    ancienne_valeur = precedentes.get(identifiant)

    # 5. Compter les changements de bits
    if ancienne_valeur is not None:

        largeur = max(
            len(ancienne_valeur),
            len(nouvelle_valeur)
        )

        ancienne_valeur = ancienne_valeur.zfill(largeur)
        nouvelle_valeur = nouvelle_valeur.zfill(largeur)

        changements = sum(
            a != b
            for a, b in zip(ancienne_valeur, nouvelle_valeur)
            if a in "01" and b in "01"
        )

        commutations[classe] += changements
        commutations_signaux[classe][nom] += changements

    precedentes[identifiant] = nouvelle_valeur

# 6. Afficher les résultats
print("\n===== ANALYSE DES COMMUTATIONS =====")

for classe in (0, 1):

    nombre = tests.count(classe)
    total = commutations[classe]

    nom_classe = "Bénigne" if classe == 0 else "Maligne"

    print(f"\nClasse {classe} ({nom_classe})")
    print(f"Nombre de tests : {nombre}")
    print(f"Commutations totales : {total}")

    if nombre > 0:
        print(f"Moyenne par test : {total / nombre:.2f}")

    print("Détail par signal :")

    for nom, total_signal in commutations_signaux[classe].items():
        print(f"  {nom:16s} : {total_signal}")

# 7. Comparaison entre les deux classes
if commutations[0] > 0 and commutations[1] > 0:

    moyenne_0 = commutations[0] / tests.count(0)
    moyenne_1 = commutations[1] / tests.count(1)

    difference = (
        (moyenne_1 - moyenne_0) / moyenne_0
    ) * 100

    print("\n===== COMPARAISON =====")
    print(f"Différence relative : {difference:.2f} %")

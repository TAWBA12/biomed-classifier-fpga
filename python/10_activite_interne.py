
# ==========================================
# ANALYSE DE L'ACTIVITE INTERNE DU CLASSIFICATEUR
# Projet : Classification des tumeurs du sein
# FPGA cible : Artix-7 XC7A35T
# ==========================================

# Nombre de tests
tests_benins = 74
tests_malins = 40

# Commutations du score interne
score_benin = 1105
score_malin = 650

# Commutations de la prédiction
prediction_benin = 25
prediction_malin = 26

# Calcul des commutations internes
total_benin = score_benin + prediction_benin
total_malin = score_malin + prediction_malin

# Moyennes par test
moyenne_benin = total_benin / tests_benins
moyenne_malin = total_malin / tests_malins

# Moyenne globale
total_tests = tests_benins + tests_malins
moyenne_globale = (total_benin + total_malin) / total_tests

# Affichage
print("\n===== ACTIVITE INTERNE DU CLASSIFICATEUR =====")

print(f"\nClasse benigne : {moyenne_benin:.2f} commutations/test")
print(f"Classe maligne : {moyenne_malin:.2f} commutations/test")

print(f"\nTotal des commutations : {total_benin + total_malin}")
print(f"Nombre total de tests : {total_tests}")
print(f"Moyenne globale : {moyenne_globale:.2f} commutations/test")

# Ressources matérielles obtenues par Yosys
print("\n===== RESSOURCES FPGA =====")
print("LUT       : 174")
print("DSP48E1   : 10")
print("CARRY4    : 8")
print("Registres : 0")

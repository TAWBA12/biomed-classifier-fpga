
# =====================================================
# 11 - Estimation de puissance du FPGA Artix-7
# Projet : Classification des tumeurs du sein
# =====================================================

# 1. Paramètres du FPGA
fpga = "Artix-7 XC7A35T-1"
tension_coeur = 1.0       # Volt
frequence = 10e6           # Hz (hypothèse de fonctionnement)

# 2. Ressources issues de la synthèse Yosys
lut2 = 17
lut3 = 35
lut4 = 22
lut5 = 76
lut6 = 24

dsp48e1 = 10
carry4 = 8
ibuf = 160
obuf = 33
inv = 1

# 3. Calcul des ressources
total_lut = lut2 + lut3 + lut4 + lut5 + lut6
total_cellules = 386

# 4. Puissance statique de référence du cœur
courant_statique = 0.095  # A, valeur typique de référence
puissance_statique = tension_coeur * courant_statique

# 5. Affichage des résultats
print("========================================")
print(" ESTIMATION DE PUISSANCE DU FPGA")
print("========================================")

print("FPGA :", fpga)
print("Tension du coeur :", tension_coeur, "V")
print("Frequence d'etude :", frequence / 1e6, "MHz")

print("\n--- Ressources utilisees ---")
print("LUT :", total_lut)
print("DSP48E1 :", dsp48e1)
print("CARRY4 :", carry4)
print("IBUF :", ibuf)
print("OBUF :", obuf)
print("INV :", inv)
print("Total cellules :", total_cellules)

print("\n--- Puissance statique de reference ---")
print("Puissance du coeur :", puissance_statique * 1000, "mW")

print("\n========================================")

# 6. Activite observee dans la simulation VCD

transitions_entrees = {
    "x1": 1577,
    "x2": 1786,
    "x3": 1601,
    "x4": 1750,
    "x5": 1704
}

nombre_bits_entree = 5 * 32
nombre_classifications = 114
nombre_intervalles = nombre_classifications - 1

total_transitions = sum(transitions_entrees.values())

taux_activite = (
    total_transitions /
    (nombre_bits_entree * nombre_intervalles)
)

print("\n--- Activite des entrees ---")
print("Transitions :", total_transitions)
print("Bits d'entree :", nombre_bits_entree)
print("Classifications :", nombre_classifications)
print("Taux de commutation observe :",
      round(taux_activite * 100, 2), "%")

# 7. Preparation de l'estimation dynamique

# Ressources internes du circuit
ressources = {
    "LUT": 174,
    "DSP48E1": 10,
    "CARRY4": 8
}

# Hypotheses de fonctionnement
tension = 1.0          # Volt
frequence = 10e6       # Hz
activite_entrees = taux_activite

print("\n--- Parametres pour l'estimation dynamique ---")
print("Tension :", tension, "V")
print("Frequence :", frequence / 1e6, "MHz")
print("Activite moyenne des entrees :",
      round(activite_entrees * 100, 2), "%")

print("\n--- Ressources internes ---")
for nom, quantite in ressources.items():
    print(nom, ":", quantite)

print("\nDonnees preparees pour l'estimation dynamique.")


# 8. Taux de transitions des entrees

transitions_par_intervalle = (
    total_transitions / nombre_intervalles
)

taux_par_bit = (
    total_transitions /
    (nombre_bits_entree * nombre_intervalles)
)

frequence_mise_a_jour = frequence

taux_par_bit_seconde = taux_par_bit * frequence_mise_a_jour

taux_total_seconde = (
    transitions_par_intervalle * frequence_mise_a_jour
)

print("\n--- Activite des entrees ---")
print("Transitions par intervalle :",
      round(transitions_par_intervalle, 2))

print("Transitions par seconde et par bit :",
      round(taux_par_bit_seconde / 1e6, 3),
      "MHz")

print("Transitions totales par seconde :",
      round(taux_total_seconde / 1e6, 2),
      "millions/s")

# 9. Estimation statique des trois alimentations

VCCINT = 1.0
ICCINT = 0.095

VCCAUX = 1.8
ICCAUX = 0.022

VCCBRAM = 1.0
ICCBRAM = 0.002

P_INT = VCCINT * ICCINT
P_AUX = VCCAUX * ICCAUX
P_BRAM = VCCBRAM * ICCBRAM

P_statique = P_INT + P_AUX + P_BRAM

print("\n===== PUISSANCE STATIQUE DE REFERENCE =====")
print(f"VCCINT  : {P_INT * 1000:.2f} mW")
print(f"VCCAUX  : {P_AUX * 1000:.2f} mW")
print(f"VCCBRAM : {P_BRAM * 1000:.2f} mW")
print(f"Sous-total statique : {P_statique * 1000:.2f} mW")
# 10. Bilan de l'energie statique de reference

debit_classification = 10e6  # 10 millions de classifications/s

energie_statique = P_statique / debit_classification

print("\n===== ENERGIE STATIQUE DE REFERENCE (hypothese 10 MHz) =====")
print(f"Energie statique par classification : {energie_statique * 1e9:.2f} nJ")
# 11. Preparation du calcul de la puissance dynamique

capacite_reference = 1e-12  # 1 pF, valeur de reference uniquement

puissance_par_pF = (
    taux_activite
    * capacite_reference
    * tension**2
    * frequence
)

energie_par_pF = puissance_par_pF / frequence

print("\n===== PREPARATION PUISSANCE DYNAMIQUE =====")
print("Activite de commutation :", round(taux_activite * 100, 2), "%")
print("Capacite de reference : 1 pF")
print("Puissance par pF :", puissance_par_pF * 1000, "mW")
print("Energie par pF :", energie_par_pF * 1e12, "pJ")
print("Attention : coefficient de reference, pas puissance totale.")
# 12. Bilan final

print("\n========== BILAN FINAL ==========")
print("Ressources logiques : 174 LUT")
print("Blocs DSP : 10")
print("Blocs CARRY4 : 8")
print("Cellules totales : 386")
print("Activite des entrees : 46.56 %")
print("Puissance statique de reference : 136.60 mW")
print("Energie statique de reference : 13.66 nJ/classification")
print("Puissance dynamique totale : non determinee")
print("=================================")
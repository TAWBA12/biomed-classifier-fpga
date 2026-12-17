
# =====================================================
# 12 - BILAN FINAL DU PROJET
# Classification des tumeurs du sein sur FPGA
# =====================================================

print("=" * 55)
print("             BILAN FINAL DU PROJET")
print("=" * 55)

# 1. Performances Python
precision_python = 96.49

# 2. Validation VHDL
tests_total = 114
tests_reussis = 114
taux_validation = tests_reussis / tests_total * 100

# 3. Ressources FPGA Artix-7 XC7A35T
lut_utilisees = 174
lut_disponibles = 20800

dsp_utilises = 10
dsp_disponibles = 90

carry_utilises = 8
carry_disponibles = 260

taux_lut = lut_utilisees / lut_disponibles * 100
taux_dsp = dsp_utilises / dsp_disponibles * 100
taux_carry = carry_utilises / carry_disponibles * 100

# 4. Estimation energetique
puissance_statique = 136.6
energie_statique = 13.66
frequence_etude = 10

# 5. Affichage des resultats
print("\n--- PERFORMANCES PYTHON ---")
print(f"Precision : {precision_python:.2f} %")

print("\n--- VALIDATION VHDL ---")
print(f"Tests reussis : {tests_reussis}/{tests_total}")
print(f"Taux de validation : {taux_validation:.2f} %")

print("\n--- UTILISATION DES RESSOURCES FPGA ---")
print(f"LUT : {lut_utilisees}/{lut_disponibles} ({taux_lut:.2f} %)")
print(f"DSP48E1 : {dsp_utilises}/{dsp_disponibles} ({taux_dsp:.2f} %)")
print(f"CARRY4 : {carry_utilises}/{carry_disponibles} ({taux_carry:.2f} %)")

print("\n--- ESTIMATION ENERGETIQUE ---")
print(f"Puissance statique de reference : {puissance_statique:.2f} mW")
print(f"Energie statique de reference : {energie_statique:.2f} nJ/classification")
print(f"Frequence d'etude hypothetique : {frequence_etude} MHz")
print("Puissance dynamique totale : non determinee")

print("\n" + "=" * 55)
print("             FIN DU BILAN")
print("=" * 55)

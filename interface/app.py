
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np

# =========================================================
# 1. CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="BioMed Classifier",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
IMAGE_DIR = BASE_DIR / "images"


def get_image_path(filename: str):
    direct_path = IMAGE_DIR / filename
    if direct_path.exists():
        return direct_path

    if IMAGE_DIR.exists():
        target = filename.lower()
        for path in IMAGE_DIR.iterdir():
            if path.is_file() and path.name.lower() == target:
                return path

    return None


# =========================================================
# 2. STYLE GRAPHIQUE
# =========================================================

st.markdown("""
<style>

/* Fond général */
.stApp {
    background-color: #F5F8FC;
}

/* Zone principale */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Barre latérale */
section[data-testid="stSidebar"] {
    background-color: #102B46;
}

section[data-testid="stSidebar"] * {
    color: white !important;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background-color: transparent;
    padding: 10px;
    border-radius: 8px;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background-color: #244766;
}

/* Titres */
h1 {
    color: #153653 !important;
    font-weight: 750 !important;
}

h2, h3 {
    color: #244766 !important;
}

/* Cartes statistiques */
div[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #E2EAF2;
    padding: 18px;
    border-radius: 12px;
    box-shadow: 0 2px 8px rgba(20, 50, 80, 0.04);
}

div[data-testid="stMetricLabel"] {
    color: #62758A;
}

div[data-testid="stMetricValue"] {
    color: #153653;
}

/* Boutons */
.stButton button {
    background-color: #1D6FA5;
    color: white;
    border-radius: 8px;
    border: none;
}

/* Tableaux */
div[data-testid="stDataFrame"] {
    border: 1px solid #E2EAF2;
    border-radius: 10px;
}

/* Séparateurs */
hr {
    border-color: #DCE5EF;
}

/* Pied de page */
.footer {
    text-align: center;
    color: #8292A4;
    font-size: 13px;
    padding: 20px;
}

/* En-tête */
.hero {
    background: linear-gradient(110deg, #102B46, #1D6FA5);
    padding: 30px;
    border-radius: 15px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white !important;
    font-size: 35px;
    margin-bottom: 8px;
}

.hero p {
    color: #E3EDF7;
    font-size: 16px;
    margin-bottom: 0;
}

.section-label {
    color: #1D6FA5;
    font-size: 13px;
    font-weight: bold;
    text-transform: uppercase;
    letter-spacing: 1px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. DONNÉES INTÉGRÉES (INTERFACE AUTONOME)
# =========================================================

DATASET_TOTAL_SAMPLES = 569
DATASET_TOTAL_COLUMNS = 32
DATASET_CLASS_COUNTS = {
    "Bénigne": 357,
    "Maligne": 212
}

MODEL_DATA = {
    "selected_features": [
        "radius_worst",
        "texture_worst",
        "perimeter_worst",
        "concavity_worst",
        "concave points_worst"
    ],
    "weights": [
        2.3071821308244367,
        1.3839911922977604,
        1.6487233298886625,
        0.3630941021549731,
        1.907760057840398
    ],
    "mean": [
        16.351514285714288,
        25.90487912087912,
        107.86048351648353,
        0.275166367032967,
        0.1154907054945055
    ],
    "scale": [
        4.895648476314663,
        6.072847254508961,
        34.13844252141843,
        0.211833143682743,
        0.0667703567240114
    ],
    "bias": -0.9911075545496033
}


@st.cache_data
def get_dataset_preview():
    return pd.DataFrame({
        "id": [842302, 842517, 84300903, 84348301, 84358402, 843786, 844359, 84458202, 844981, 84501001],
        "diagnosis": ["M", "M", "M", "M", "M", "M", "M", "M", "M", "M"],
        "radius_mean": [17.99, 20.57, 19.69, 11.42, 20.29, 12.45, 18.25, 13.71, 13.0, 12.46],
        "texture_mean": [10.38, 17.77, 21.25, 20.38, 14.34, 15.7, 19.98, 20.83, 21.82, 24.04],
        "perimeter_mean": [122.8, 132.9, 130.0, 77.58, 135.1, 82.57, 119.6, 90.2, 87.5, 83.97],
        "area_mean": [1001.0, 1326.0, 1203.0, 386.1, 1297.0, 477.1, 1040.0, 577.9, 519.8, 475.9],
        "smoothness_mean": [0.1184, 0.08474, 0.1096, 0.1425, 0.1003, 0.1278, 0.09463, 0.1189, 0.1273, 0.1186],
        "compactness_mean": [0.2776, 0.07864, 0.1599, 0.2839, 0.1328, 0.17, 0.109, 0.1645, 0.1932, 0.2396],
        "concavity_mean": [0.3001, 0.0869, 0.1974, 0.2414, 0.198, 0.1578, 0.1127, 0.09366, 0.1859, 0.2273],
        "concave points_mean": [0.1471, 0.07017, 0.1279, 0.1052, 0.1043, 0.08089, 0.074, 0.05985, 0.09353, 0.08543],
        "symmetry_mean": [0.2419, 0.1812, 0.2069, 0.2597, 0.1809, 0.2087, 0.1794, 0.2196, 0.235, 0.203],
        "fractal_dimension_mean": [0.07871, 0.05667, 0.05999, 0.09744, 0.05883, 0.07613, 0.05742, 0.07451, 0.07389, 0.08243],
        "radius_se": [1.095, 0.5435, 0.7456, 0.4956, 0.7572, 0.3345, 0.4467, 0.5835, 0.3063, 0.2976],
        "texture_se": [0.9053, 0.7339, 0.7869, 1.156, 0.7813, 0.8902, 0.7732, 1.377, 1.002, 1.599],
        "perimeter_se": [8.589, 3.398, 4.585, 3.445, 5.438, 2.217, 3.18, 3.856, 2.406, 2.039],
        "area_se": [153.4, 74.08, 94.03, 27.23, 94.44, 27.19, 53.91, 50.96, 24.32, 23.94],
        "smoothness_se": [0.006399, 0.005225, 0.00615, 0.00911, 0.01149, 0.00751, 0.004314, 0.008805, 0.005731, 0.007149],
        "compactness_se": [0.04904, 0.01308, 0.04006, 0.07458, 0.02461, 0.03345, 0.01382, 0.03029, 0.03502, 0.07217],
        "concavity_se": [0.05373, 0.0186, 0.03832, 0.05661, 0.05688, 0.03672, 0.02254, 0.02488, 0.03553, 0.07743],
        "concave points_se": [0.01587, 0.0134, 0.02058, 0.01867, 0.01885, 0.01137, 0.01039, 0.01448, 0.01226, 0.01432],
        "symmetry_se": [0.03003, 0.01389, 0.0225, 0.05963, 0.01756, 0.02165, 0.01369, 0.01486, 0.02143, 0.01789],
        "fractal_dimension_se": [0.006193, 0.003532, 0.004571, 0.009208, 0.005115, 0.005082, 0.002179, 0.005412, 0.003749, 0.01008],
        "radius_worst": [25.38, 24.99, 23.57, 14.91, 22.54, 15.47, 22.88, 17.06, 15.49, 15.09],
        "texture_worst": [17.33, 23.41, 25.53, 26.5, 16.67, 23.75, 27.66, 28.14, 30.73, 40.68],
        "perimeter_worst": [184.6, 158.8, 152.5, 98.87, 152.2, 103.4, 153.2, 110.6, 106.2, 97.65],
        "area_worst": [2019.0, 1956.0, 1709.0, 567.7, 1575.0, 741.6, 1606.0, 897.0, 739.3, 711.4],
        "smoothness_worst": [0.1622, 0.1238, 0.1444, 0.2098, 0.1374, 0.1791, 0.1442, 0.1654, 0.1703, 0.1853],
        "compactness_worst": [0.6656, 0.1866, 0.4245, 0.8663, 0.205, 0.5249, 0.2576, 0.3682, 0.5401, 1.058],
        "concavity_worst": [0.7119, 0.2416, 0.4504, 0.6869, 0.4, 0.5355, 0.3784, 0.2678, 0.539, 1.105],
        "concave points_worst": [0.2654, 0.186, 0.243, 0.2575, 0.1625, 0.1741, 0.1932, 0.1556, 0.206, 0.221],
        "symmetry_worst": [0.4601, 0.275, 0.3613, 0.6638, 0.2364, 0.3985, 0.3063, 0.3196, 0.4378, 0.4366],
        "fractal_dimension_worst": [0.1189, 0.08902, 0.08758, 0.173, 0.07678, 0.1244, 0.08368, 0.1151, 0.1072, 0.2075]
    })


@st.cache_data
def get_tests_preview():
    return pd.DataFrame(
        [
            [-7214, -16360, -7065, -3067, -3881, 0, -69364468],
            [18850, 1803, 16825, 20013, 14229, 1, 98229302],
            [1263, -11140, 1535, -3010, 1439, 0, -18230898],
            [-44, 8159, 480, 2088, 6142, 1, 14547872],
            [-2659, 25861, -3272, -9684, -5670, 1, 17055],
            [-12851, -4125, -11495, 8768, -148, 0, -61322188],
            [-1678, 190, -164, 10755, 16521, 1, 21636435],
            [-309, -16755, -984, -6560, -5049, 0, -47450247],
            [-6723, -14400, -7294, -3917, -4643, 0, -67659158],
            [-5682, -7418, -6207, -4072, -4700, 0, -53967041]
        ],
        columns=[
            "x1",
            "x2",
            "x3",
            "x4",
            "x5",
            "Prédiction attendue",
            "Score attendu"
        ]
    )


dataset_preview = get_dataset_preview()
tests_preview = get_tests_preview()


# =========================================================
# 4. INFORMATIONS GENERALES
# =========================================================

ACCURACY = 96.49
TOTAL_TESTS = 114
SUCCESS_TESTS = 114
FAILED_TESTS = 0
CONCORDANCE = 100.00


# =========================================================
# 5. MENU LATERAL
# =========================================================

with st.sidebar:

    st.markdown(
        "<h2 style='color:white;'>🧬 BioMed Classifier</h2>",
        unsafe_allow_html=True
    )

    st.caption("BREAST CANCER CLASSIFICATION")

    st.divider()

    page = st.radio(
        "MENU PRINCIPAL",
        [
            "Accueil",
            "Dataset",
            "Modèle Python",
            "Résultats Python",
            "Validation GHDL",
            "Architecture RTL",
            "Comparaison",
            "Ressources FPGA & Énergie",
            "Limites et perspectives"
        ]
    )

    st.divider()

    st.markdown(
        """
        <div style='text-align:center; padding:10px;'>
            <p style='font-size:12px; color:#C5D6E5;'>
                Biomedical Engineering Project
            </p>
            <p style='font-size:11px; color:#91A9BE;'>
                Python • VHDL • GHDL • RapidRTL
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )



# =========================================================
# 6. PAGE ACCUEIL
# =========================================================

if page == "Accueil":

    # -----------------------------------------------------
    # EN-TETE
    # -----------------------------------------------------

    st.markdown(
        """
        <div class="hero">
            <h1>BioMed Classifier</h1>
            <p>
                Classification des tumeurs mammaires
                par régression logistique.
            </p>
            <p>
                Machine Learning | VHDL | Digital Hardware
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="section-label">Vue générale du projet</p>',
        unsafe_allow_html=True
    )

    st.title("Tableau de bord")

    # -----------------------------------------------------
    # INDICATEURS PRINCIPAUX
    # -----------------------------------------------------

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Dataset",
        "569",
        "Échantillons"
    )

    col2.metric(
        "Accuracy Python",
        "96,49 %"
    )

    col3.metric(
        "Tests GHDL",
        "114 / 114",
        "Réussis"
    )

    col4.metric(
        "Concordance",
        "100 %"
    )

    st.divider()

    # -----------------------------------------------------
    # PRESENTATION DU PROJET
    # -----------------------------------------------------

    st.subheader("Présentation du projet")

    st.write(
        """
        Ce projet consiste à développer un classificateur
        biomédical capable de distinguer les tumeurs mammaires
        bénignes et malignes à partir de caractéristiques
        extraites de données médicales.

        Le modèle est entraîné en Python à l'aide de la
        régression logistique. Ses paramètres sont ensuite
        extraits et implémentés en VHDL afin de réaliser
        la classification au niveau matériel.
        """
    )

    # -----------------------------------------------------
    # OBJECTIF DU PROJET
    # -----------------------------------------------------

    st.subheader("Objectif du projet")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Objectif logiciel**")

        st.write(
            """
            Développer et évaluer un modèle de Machine Learning
            capable de classifier les tumeurs mammaires
            avec de bonnes performances.
            """
        )

    with col2:

        st.markdown("**Objectif matériel**")

        st.write(
            """
            Transférer le modèle entraîné vers une architecture
            numérique en VHDL, puis vérifier son fonctionnement
            par simulation.
            """
        )

    st.divider()

    # -----------------------------------------------------
    # PIPELINE DU PROJET
    # -----------------------------------------------------

    st.subheader("Pipeline de réalisation")

    st.write(
        "Les différentes étapes suivies pour passer "
        "des données biomédicales à une implémentation matérielle."
    )

    steps = [
        "Dataset biomédical",
        "Prétraitement et sélection des caractéristiques",
        "Entraînement du modèle Python",
        "Évaluation des performances",
        "Extraction des poids et du biais",
        "Implémentation en VHDL",
        "Simulation avec GHDL",
        "Visualisation avec GTKWave",
        "Synthèse et architecture RTL",
        "Analyse des ressources et de l'énergie",
        "Comparaison Python / VHDL"
    ]

    for i, step in enumerate(steps, 1):

        col1, col2 = st.columns([0.08, 0.92])

        col1.markdown(
            f"""
            <div style="
                background:#1D6FA5;
                color:white;
                border-radius:50%;
                width:30px;
                height:30px;
                text-align:center;
                line-height:30px;
                font-weight:bold;">
                {i}
            </div>
            """,
            unsafe_allow_html=True
        )

        col2.write(f"**{step}**")

    st.divider()

    # -----------------------------------------------------
    # TECHNOLOGIES UTILISEES
    # -----------------------------------------------------

    st.subheader("Technologies et outils utilisés")

    technologies = pd.DataFrame({

        "Technologie": [
            "Python",
            "Scikit-learn",
            "VHDL",
            "GHDL",
            "GTKWave",
            "Yosys",
            "RapidRTL",
            "Streamlit"
        ],

        "Utilisation": [
            "Programmation et traitement des données",
            "Entraînement du modèle de classification",
            "Description du circuit numérique",
            "Simulation et validation fonctionnelle",
            "Visualisation des chronogrammes",
            "Synthèse logique",
            "Visualisation de l'architecture RTL",
            "Création de l'interface interactive"
        ]

    })

    st.dataframe(
        technologies,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # -----------------------------------------------------
    # BILAN DES RESULTATS
    # -----------------------------------------------------

    st.subheader("Résultats principaux")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Résultat du modèle Python**")

        st.success(
            "Le modèle de régression logistique "
            "a obtenu une accuracy de 96,49 % "
            "sur les données de test."
        )

    with col2:

        st.markdown("**Résultat de l'implémentation VHDL**")

        st.success(
            "Les 114 tests de simulation ont réussi, "
            "avec une concordance de 100 % "
            "entre Python et VHDL."
        )

    st.info(
        """
        Le projet a également permis d'étudier les ressources
        matérielles du FPGA Artix-7 XC7A35T et de réaliser
        une première estimation énergétique.
        """
    )

    st.caption(
        "Remarque : les 100 % représentent la concordance "
        "entre les prédictions Python et VHDL, et non "
        "la précision médicale du modèle."
    )



# =========================================================
# 7. PAGE DATASET
# =========================================================

elif page == "Dataset":

    st.title("Dataset biomédical")

    st.write(
        """
        Cette page présente le jeu de données utilisé pour
        développer notre modèle de classification des tumeurs
        mammaires bénignes et malignes.
        """
    )

    # -----------------------------------------------------
    # 1. PRESENTATION DU DATASET
    # -----------------------------------------------------

    st.subheader("1. Présentation du jeu de données")

    st.write(
        """
        Le projet utilise le Wisconsin Breast Cancer Dataset,
        un jeu de données contenant des observations associées
        à des tumeurs mammaires.

        Chaque observation comporte plusieurs caractéristiques
        numériques décrivant les propriétés des noyaux cellulaires.
        La variable diagnosis indique si la tumeur est bénigne
        ou maligne.
        """
    )

    # -------------------------------------------------
    # 2. STATISTIQUES GENERALES
    # -------------------------------------------------

    st.divider()

    st.subheader("2. Vue générale des données")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Nombre d'échantillons",
        DATASET_TOTAL_SAMPLES
    )

    col2.metric(
        "Nombre de colonnes",
        DATASET_TOTAL_COLUMNS
    )

    col3.metric(
        "Caractéristiques utilisées",
        "5"
    )

    st.caption(
        "Le dataset contient 569 observations et 32 colonnes "
        "dans sa version utilisée dans le projet."
    )

    # -------------------------------------------------
    # 3. APERCU DU DATASET
    # -------------------------------------------------

    st.divider()

    st.subheader("3. Aperçu des données")

    st.write(
        "Voici un aperçu des premières observations du dataset."
    )

    st.dataframe(
        dataset_preview,
        use_container_width=True
    )

    st.caption(
        "Chaque ligne représente une observation et chaque colonne "
        "correspond à une information ou une caractéristique."
    )

    # -------------------------------------------------
    # 4. DISTRIBUTION DES CLASSES
    # -------------------------------------------------

    st.divider()

    st.subheader("4. Distribution des classes")

    distribution = pd.Series(DATASET_CLASS_COUNTS)
    total = int(distribution.sum())

    col1, col2 = st.columns(2)

    with col1:

        st.write("**Répartition des observations**")

        st.dataframe(
            distribution.rename("Nombre"),
            use_container_width=True
        )

    with col2:

        st.write("**Visualisation graphique**")

        st.bar_chart(
            distribution,
            y_label="Nombre d'observations"
        )

    if total > 0:

        col1, col2 = st.columns(2)

        col1.metric(
            "Tumeurs bénignes",
            int(distribution["Bénigne"]),
            f"{distribution['Bénigne'] / total * 100:.1f} %"
        )

        col2.metric(
            "Tumeurs malignes",
            int(distribution["Maligne"]),
            f"{distribution['Maligne'] / total * 100:.1f} %"
        )

    st.caption(
        "B : bénigne | M : maligne"
    )

    # -------------------------------------------------
    # 5. CARACTERISTIQUES UTILISEES
    # -------------------------------------------------

    st.divider()

    st.subheader("5. Caractéristiques utilisées par le modèle")

    st.write(
        """
        Parmi les caractéristiques disponibles, notre modèle
        utilise cinq paramètres sélectionnés pour effectuer
        la classification.
        """
    )

    feature_descriptions = {
        "radius_worst":
            "Mesure du plus grand rayon observé.",

        "texture_worst":
            "Mesure de la variation de texture la plus élevée.",

        "perimeter_worst":
            "Mesure du plus grand périmètre observé.",

        "concavity_worst":
            "Mesure de la concavité la plus importante.",

        "concave points_worst":
            "Mesure des points concaves les plus importants."
    }

    selected_features = MODEL_DATA["selected_features"]

    feature_table = pd.DataFrame({

        "Caractéristique": selected_features,

        "Description": [
            feature_descriptions.get(
                feature,
                "Caractéristique utilisée par le modèle."
            )
            for feature in selected_features
        ]

    })

    st.dataframe(
        feature_table,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        """
        Ces cinq caractéristiques sont utilisées comme entrées
        du modèle de régression logistique. Elles sont ensuite
        standardisées avant le calcul du score de classification.
        """
    )

    # -------------------------------------------------
    # 6. PREPARATION POUR LE MODELE
    # -------------------------------------------------

    st.divider()

    st.subheader("6. Préparation des données")

    st.write(
        """
        Avant l'entraînement, les caractéristiques sont
        sélectionnées puis standardisées afin de les placer
        sur une échelle comparable.
        """
    )

    st.latex(
        r"x_{standardisé} = \frac{x-\mu}{\sigma}"
    )

    st.success(
        "Le dataset constitue la première étape de notre "
        "chaîne de classification biomédicale."
    )



elif page == "Modèle Python":

    st.title("Modèle de régression logistique")

    st.write("""
    Cette étape présente le modèle entraîné en Python.
    Il utilise cinq caractéristiques de la tumeur pour calculer
    un score permettant de déterminer si elle est bénigne ou maligne.
    """)

    features = MODEL_DATA["selected_features"]
    weights = MODEL_DATA["weights"]
    means = MODEL_DATA["mean"]
    scales = MODEL_DATA["scale"]
    bias = MODEL_DATA["bias"]

    # 1. Caractéristiques utilisées
    st.subheader("1. Caractéristiques utilisées")

    st.write("""
    Le modèle utilise cinq caractéristiques extraites des images
    des cellules tumorales. Chaque caractéristique possède un poids
    qui indique son influence dans le calcul.
    """)

    parameters = pd.DataFrame({
        "Caractéristique": features,
        "Poids": weights,
        "Moyenne": means,
        "Écart-type": scales
    })

    st.dataframe(parameters, use_container_width=True)

    st.metric("Biais du modèle", f"{bias:.6f}")

    st.divider()

    # 2. Standardisation
    st.subheader("2. Standardisation des données")

    st.write("""
    Avant la classification, les valeurs des caractéristiques
    sont standardisées. Cette opération permet de les ramener
    à une échelle comparable.
    """)

    st.latex(r"x_{standardisé} = \frac{x-\mu}{\sigma}")

    st.caption(
        "μ représente la moyenne et σ représente l'écart-type "
        "calculés pendant l'entraînement."
    )

    st.divider()

    # 3. Calcul du score
    st.subheader("3. Calcul du score de classification")

    st.write("""
    Après la standardisation, chaque caractéristique est multipliée
    par son poids. Les résultats sont additionnés au biais pour
    obtenir un score de décision.
    """)

    st.latex(r"z = w_1x_1+w_2x_2+w_3x_3+w_4x_4+w_5x_5+b")

    st.divider()

    # 4. Décision
    st.subheader("4. Règle de décision")

    col1, col2 = st.columns(2)

    with col1:
        st.info("""
        **Si le score est inférieur à 0**

        Classe 0 : tumeur bénigne.
        """)

    with col2:
        st.error("""
        **Si le score est supérieur ou égal à 0**

        Classe 1 : tumeur maligne.
        """)

    st.divider()

    # 5. Résumé du fonctionnement
    st.subheader("5. Fonctionnement général")

    steps = [
        ("Entrée", "Les cinq caractéristiques de la tumeur."),
        ("Standardisation", "Mise à l'échelle des valeurs."),
        ("Calcul", "Multiplication par les poids et addition du biais."),
        ("Décision", "Comparaison du score à zéro."),
        ("Résultat", "Classe bénigne ou maligne.")
    ]

    for i, (step, description) in enumerate(steps, 1):
        st.markdown(f"**{i}. {step}** — {description}")



elif page == "Résultats Python":

    st.title("Résultats de la classification Python")

    st.write("""
    Cette page présente les performances du modèle de régression
    logistique sur les données de test.
    """)

    # 1. Indicateurs principaux
    st.subheader("1. Performances générales")

    accuracy = 96.49
    total = 114
    correct = 110
    incorrect = total - correct

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Précision globale", f"{accuracy:.2f}%")
    col2.metric("Échantillons testés", total)
    col3.metric("Prédictions correctes", correct)
    col4.metric("Prédictions incorrectes", incorrect)

    st.divider()

    # 2. Matrice de confusion
    st.subheader("2. Matrice de confusion")

    st.write("""
    La matrice de confusion permet de comparer les classes réelles
    avec les classes prédites par le modèle.
    """)

    cm = np.array([
        [71, 1],
        [3, 39]
    ])

    cm_df = pd.DataFrame(
        cm,
        index=["Bénigne réelle", "Maligne réelle"],
        columns=["Prédite bénigne", "Prédite maligne"]
    )

    st.dataframe(cm_df, use_container_width=True)

    st.caption(
        "Les lignes représentent les classes réelles et les colonnes "
        "les classes prédites."
    )

    # 3. Analyse des résultats
    st.subheader("3. Analyse des prédictions")

    col1, col2 = st.columns(2)

    with col1:
        st.success("""
        **110 prédictions correctes**

        - 71 tumeurs bénignes correctement classées.
        - 39 tumeurs malignes correctement classées.
        """)

    with col2:
        st.warning("""
        **4 prédictions incorrectes**

        - 1 tumeur bénigne classée comme maligne.
        - 3 tumeurs malignes classées comme bénignes.
        """)

    st.divider()

    # 4. Indicateurs par classe
    st.subheader("4. Indicateurs détaillés")

    # Classe bénigne : 0
    precision_benigne = 71 / (71 + 3) * 100
    rappel_benigne = 71 / (71 + 1) * 100

    # Classe maligne : 1
    precision_maligne = 39 / (39 + 1) * 100
    rappel_maligne = 39 / (39 + 3) * 100

    metrics_df = pd.DataFrame({
        "Indicateur": ["Précision", "Rappel"],
        "Classe bénigne": [
            f"{precision_benigne:.2f}%",
            f"{rappel_benigne:.2f}%"
        ],
        "Classe maligne": [
            f"{precision_maligne:.2f}%",
            f"{rappel_maligne:.2f}%"
        ]
    })

    st.dataframe(metrics_df, use_container_width=True)

    st.write("""
    - **Précision :** proportion des prédictions d'une classe qui sont correctes.
    - **Rappel :** proportion des échantillons réels d'une classe qui sont correctement détectés.
    """)

    st.divider()

    # 5. Interprétation biomédicale
    st.subheader("5. Interprétation biomédicale")

    st.write("""
    Le modèle présente de bonnes performances globales avec une précision
    de 96,49 % sur les données de test.

    Cependant, trois tumeurs malignes ont été classées comme bénignes.
    Ce type d'erreur est particulièrement important en contexte biomédical,
    car il peut conduire à une sous-estimation du risque.

    Il est donc essentiel de chercher à améliorer la détection des cas
    malins et de rappeler que ce modèle constitue un outil expérimental
    de classification, et non un dispositif de diagnostic médical.
    """)

    st.info(
        "La précision de 96,49 % correspond aux performances du modèle "
        "Python sur les données de test. Elle ne représente pas la "
        "concordance entre Python et VHDL."
    )



elif page == "Validation GHDL":

    st.title("Validation fonctionnelle avec GHDL")

    st.write("""
    Après l'implémentation du modèle en VHDL, nous avons utilisé
    GHDL pour simuler son fonctionnement et vérifier les résultats
    obtenus pour les différents vecteurs de test.
    """)

    # 1. Résultats des tests
    st.subheader("1. Bilan de la validation")

    total_tests = 114
    successful_tests = 114
    failed_tests = 0
    concordance = successful_tests / total_tests * 100

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Tests réalisés", total_tests)
    col2.metric("Tests réussis", successful_tests)
    col3.metric("Tests échoués", failed_tests)
    col4.metric("Concordance", f"{concordance:.0f}%")

    st.success(
        "Tous les vecteurs de test ont donné des prédictions "
        "concordantes entre Python et VHDL."
    )

    st.divider()

    # 2. Principe de validation
    st.subheader("2. Principe de validation")

    st.write("""
    La validation consiste à appliquer au circuit VHDL les mêmes
    vecteurs de test préparés à partir du modèle Python, puis à
    comparer les prédictions obtenues.
    """)

    steps = [
        ("Préparation", "Génération des vecteurs de test à partir de Python."),
        ("Simulation", "Exécution du testbench avec GHDL."),
        ("Observation", "Récupération des résultats de la simulation."),
        ("Comparaison", "Vérification de la concordance des prédictions.")
    ]

    for i, (title, description) in enumerate(steps, 1):
        st.markdown(f"**Étape {i} – {title} :** {description}")

    st.divider()

    # 3. Résultats de validation
    st.subheader("3. Résultats obtenus")

    validation_df = pd.DataFrame({
        "Critère": [
            "Nombre total de vecteurs",
            "Prédictions concordantes",
            "Prédictions non concordantes",
            "Taux de concordance"
        ],
        "Résultat": [
            "114",
            "114",
            "0",
            "100 %"
        ]
    })

    st.dataframe(validation_df, use_container_width=True)

    st.divider()

    # 4. Vecteurs de test
    st.subheader("4. Exemples de vecteurs de test")

    st.write("""
    Le tableau suivant présente les premiers vecteurs utilisés
    pendant la validation.
    """)

    st.dataframe(
        tests_preview,
        use_container_width=True
    )

    st.caption(
        f"Affichage des {len(tests_preview)} premiers vecteurs sur "
        f"{TOTAL_TESTS} vecteurs utilisés lors de la validation."
    )

    st.divider()

    # 5. Interprétation
    st.subheader("5. Interprétation des résultats")

    st.write("""
    Les 114 tests ont présenté une concordance complète entre les
    prédictions de référence Python et celles obtenues avec
    l'implémentation VHDL.

    Ce résultat confirme le bon fonctionnement de notre implémentation
    pour les vecteurs testés.
    """)

    st.info("""
    **Attention :** les 100 % représentent la concordance entre Python
    et VHDL sur les 114 vecteurs de test. Cela ne signifie pas que le
    modèle atteint 100 % de précision médicale. Sa précision sur les
    données de test reste de 96,49 %.
    """)

    st.divider()

    # 6. Limites de la validation
    st.subheader("6. Limites de la validation")

    st.write("""
    Cette validation a été réalisée par simulation logicielle avec GHDL.
    Le circuit n'a pas encore été testé sur une carte FPGA physique.

    Des essais matériels seront nécessaires pour vérifier son
    comportement dans des conditions réelles de fonctionnement.
    """)



elif page == "Architecture RTL":

    st.title("Architecture matérielle RTL")

    st.write("""
    Après la validation du modèle avec GHDL, nous avons étudié
    sa traduction en une architecture matérielle numérique.
    Cette étape permet de représenter les opérations mathématiques
    du modèle sous forme de circuit logique.
    """)

    st.divider()

    # 1. Principe général
    st.subheader("1. Principe de l'architecture")

    st.write("""
    Le circuit reçoit cinq caractéristiques standardisées sous
    forme d'entiers. Il effectue ensuite une combinaison pondérée
    de ces valeurs, calcule un score et détermine la classe finale
    selon le signe de ce score.
    """)

    # 2. Chaîne de traitement
    st.subheader("2. Chaîne de traitement matérielle")

    steps = [
        ("Entrées", "Réception des cinq caractéristiques : x1, x2, x3, x4 et x5."),
        ("Multiplication", "Chaque entrée est multipliée par son coefficient."),
        ("Addition", "Les cinq résultats sont additionnés avec le biais."),
        ("Décision", "Le score est comparé à zéro."),
        ("Sortie", "Génération de la classe 0 ou 1.")
    ]

    for i, (name, description) in enumerate(steps, 1):
        st.markdown(f"**{i}. {name}** — {description}")

    st.divider()

    # 3. Équation matérielle
    st.subheader("3. Équation implémentée en VHDL")

    st.write("""
    Pour faciliter l'implémentation matérielle, les coefficients
    du modèle ont été représentés sous forme d'entiers.
    Le circuit utilise l'équation suivante :
    """)

    st.latex(
        r"\begin{aligned}"
        r"Score =\;&2307x_1+1384x_2+1649x_3\\"
        r"&+363x_4+1908x_5-9911076"
        r"\end{aligned}"
    )

    st.write("La décision est prise selon la règle suivante :")

    col1, col2 = st.columns(2)

    with col1:
        st.info("""
        **Score inférieur à 0**

        Sortie = 0

        Classe bénigne
        """)

    with col2:
        st.error("""
        **Score supérieur ou égal à 0**

        Sortie = 1

        Classe maligne
        """)

    st.caption(
        "Les entrées doivent respecter le format entier utilisé "
        "lors de la préparation des vecteurs de test."
    )

    st.divider()

    # 4. Schéma RTL
    st.subheader("4. Schéma RTL du circuit")

    rtl_image = get_image_path("schema_rtl.png")

    if rtl_image is not None:
        st.image(
            str(rtl_image),
            caption="Schéma RTL généré à partir de l'implémentation du classificateur.",
            use_container_width=True
        )
    else:
        st.warning(
            "Le fichier schema_rtl.png est introuvable dans le dossier images."
        )

    st.write("""
    Le schéma RTL permet de visualiser la structure matérielle
    obtenue après la traduction du code VHDL. Il donne une vue
    d'ensemble des entrées, des opérations de calcul et de la sortie.
    """)

    st.divider()

    # 5. Chronogrammes
    st.subheader("5. Simulation temporelle")

    wave_image = get_image_path("chronogrammes.png")

    if wave_image is not None:
        st.image(
            str(wave_image),
            caption="Chronogrammes obtenus lors de la simulation avec GHDL et GTKWave.",
            use_container_width=True
        )
    else:
        st.warning(
            "Le fichier chronogrammes.png est introuvable dans le dossier images."
        )

    st.write("""
    Les chronogrammes permettent d'observer l'évolution des signaux
    pendant la simulation. Ils montrent notamment les valeurs
    appliquées aux entrées et la réponse du circuit.
    """)

    st.divider()

    # 6. Outils utilisés
    st.subheader("6. Outils de conception et de vérification")

    tools_df = pd.DataFrame({
        "Outil": [
            "VHDL",
            "GHDL",
            "GTKWave",
            "Yosys",
            "RapidRTL"
        ],
        "Rôle dans le projet": [
            "Description du classificateur matériel.",
            "Compilation et simulation du code VHDL.",
            "Visualisation des signaux de simulation.",
            "Synthèse logique et estimation des ressources.",
            "Visualisation de la structure RTL."
        ]
    })

    st.dataframe(tools_df, use_container_width=True)

    st.divider()

    # 7. Interprétation
    st.subheader("7. Interprétation")

    st.write("""
    Cette étape montre que le modèle entraîné en Python peut être
    traduit en une architecture matérielle réalisant les mêmes
    opérations de classification sur les vecteurs testés.

    La représentation RTL facilite la compréhension du circuit
    et constitue une étape importante avant l'étude des ressources
    matérielles et de la consommation énergétique.
    """)

    st.info("""
    **Remarque :** le schéma RTL et les simulations représentent
    une validation logicielle de l'architecture. Aucun test n'a
    encore été réalisé sur une carte FPGA physique.
    """)



# =========================================================
# 12. PAGE COMPARAISON
# =========================================================

elif page == "Comparaison":

    st.title("Comparaison Python / VHDL")

    st.write(
        """
        Cette page présente la comparaison entre le modèle
        de régression logistique développé en Python et son
        implémentation matérielle en VHDL.

        L'objectif est de vérifier que le circuit VHDL
        reproduit correctement les prédictions du modèle Python.
        """
    )

    # -----------------------------------------------------
    # 1. INDICATEURS DE COMPARAISON
    # -----------------------------------------------------

    st.subheader("1. Résultats de la comparaison")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Nombre de tests",
        "114"
    )

    col2.metric(
        "Prédictions concordantes",
        "114"
    )

    col3.metric(
        "Taux de concordance",
        "100 %"
    )

    st.success(
        "Les 114 prédictions VHDL sont conformes "
        "aux prédictions attendues."
    )

    st.divider()

    # -----------------------------------------------------
    # 2. COMPARAISON DES DEUX APPROCHES
    # -----------------------------------------------------

    st.subheader("2. Python et VHDL : deux approches complémentaires")

    comparison_methods = pd.DataFrame({

        "Critère": [
            "Environnement",
            "Type de modèle",
            "Entrées",
            "Calcul",
            "Résultat",
            "Validation"
        ],

        "Python": [
            "Logiciel",
            "Régression logistique",
            "5 caractéristiques standardisées",
            "Calcul numérique",
            "Classe 0 ou 1",
            "Évaluation sur les données de test"
        ],

        "VHDL": [
            "Matériel numérique décrit en code",
            "Circuit de classification",
            "5 entrées entières",
            "Opérations arithmétiques",
            "Classe 0 ou 1",
            "Simulation avec GHDL"
        ]

    })

    st.dataframe(
        comparison_methods,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # -----------------------------------------------------
    # 3. COMPARAISON DES PERFORMANCES
    # -----------------------------------------------------

    st.subheader("3. Résultats obtenus")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Modèle Python**")

        st.metric(
            "Accuracy",
            "96,49 %"
        )

        st.write(
            """
            Le modèle a correctement classé 110 exemples
            parmi les 114 observations du jeu de test.
            """
        )

    with col2:

        st.markdown("**Implémentation VHDL**")

        st.metric(
            "Tests réussis",
            "114 / 114"
        )

        st.write(
            """
            Le circuit a reproduit les prédictions attendues
            pour les 114 vecteurs de test.
            """
        )

    st.divider()

    # -----------------------------------------------------
    # 4. BILAN DE LA VALIDATION
    # -----------------------------------------------------

    st.subheader("4. Bilan de la validation")

    validation = pd.DataFrame({

        "Indicateur": [
            "Échantillons de test",
            "Prédictions correctes du modèle Python",
            "Prédictions incorrectes du modèle Python",
            "Tests VHDL réussis",
            "Tests VHDL échoués",
            "Concordance Python / VHDL"
        ],

        "Résultat": [
            "114",
            "110",
            "4",
            "114",
            "0",
            "100 %"
        ]

    })

    st.dataframe(
        validation,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # -----------------------------------------------------
    # 5. INTERPRETATION
    # -----------------------------------------------------

    st.subheader("5. Interprétation des résultats")

    st.write(
        """
        Les résultats montrent que l'implémentation VHDL
        reproduit correctement le comportement attendu
        du modèle Python sur les 114 vecteurs de test.

        Les 100 % de concordance indiquent que les deux
        implémentations donnent les mêmes prédictions
        sur ces vecteurs.
        """
    )

    st.info(
        """
        Il est important de distinguer les deux indicateurs :

        • 96,49 % : performance de classification du modèle
        Python sur les données de test.

        • 100 % : concordance entre les prédictions Python
        et VHDL sur les 114 vecteurs de test.
        """
    )

    st.success(
        "Conclusion : la validation fonctionnelle confirme "
        "que l'implémentation VHDL reproduit les résultats "
        "attendus du modèle Python sur le jeu de test."
    )

    st.caption(
        "Cette validation concerne le fonctionnement numérique "
        "du circuit en simulation. Elle ne remplace pas un test "
        "sur une carte FPGA physique."
    )




elif page == "Ressources FPGA & Énergie":

    st.title("Ressources FPGA & Énergie")

    st.write("""
    Cette partie présente une étude matérielle du classificateur
    destiné à un FPGA Artix-7 XC7A35T-1.

    Elle porte sur les ressources logiques utilisées et sur une
    estimation de la consommation énergétique du circuit.
    """)

    st.divider()

    # 1. Cible matérielle
    st.subheader("1. FPGA ciblé")

    col1, col2, col3 = st.columns(3)

    col1.metric("Famille", "Artix-7")
    col2.metric("Référence", "XC7A35T-1")
    col3.metric("Fréquence étudiée", "10 MHz")

    st.caption(
        "La fréquence de 10 MHz est une hypothèse d'étude "
        "et non une fréquence maximale mesurée sur une carte."
    )

    st.divider()

    # 2. Ressources logiques
    st.subheader("2. Ressources matérielles utilisées")

    lut_used = 174
    lut_total = 20800

    dsp_used = 10
    dsp_total = 90

    carry_used = 8

    lut_percent = lut_used / lut_total * 100
    dsp_percent = dsp_used / dsp_total * 100

    col1, col2, col3 = st.columns(3)

    col1.metric("LUT utilisées", f"{lut_used}", f"{lut_percent:.2f}%")
    col2.metric("DSP48E1 utilisés", f"{dsp_used}", f"{dsp_percent:.2f}%")
    col3.metric("CARRY4 utilisés", f"{carry_used}")

    resources_df = pd.DataFrame({
        "Ressource": ["LUT", "DSP48E1"],
        "Utilisées": [lut_used, dsp_used],
        "Disponibles": [lut_total, dsp_total],
        "Taux d'utilisation (%)": [
            round(lut_percent, 2),
            round(dsp_percent, 2)
        ]
    })

    st.dataframe(resources_df, use_container_width=True)

    st.write("""
    - **LUT :** réalisent les fonctions logiques du circuit.
    - **DSP48E1 :** blocs spécialisés dans les opérations arithmétiques.
    - **CARRY4 :** éléments utilisés pour accélérer les opérations de retenue, notamment dans les additions.
    """)

    st.divider()

    # 3. Visualisation des ressources
    st.subheader("3. Taux d'utilisation des ressources")

    chart_df = pd.DataFrame({
        "Ressource": ["LUT", "DSP48E1"],
        "Taux utilisé (%)": [lut_percent, dsp_percent]
    })

    st.bar_chart(
        chart_df.set_index("Ressource"),
        y="Taux utilisé (%)"
    )

    st.caption(
        "Les pourcentages sont calculés par rapport aux capacités "
        "totales indiquées pour le FPGA XC7A35T."
    )

    st.divider()

    # 4. Estimation de puissance
    st.subheader("4. Estimation de la puissance")

    st.write("""
    L'étude utilise des valeurs de référence pour certaines
    alimentations du FPGA afin d'obtenir un premier bilan
    énergétique théorique.
    """)

    vccint = 95.0
    vccaux = 39.6
    vccbram = 2.0

    reference_power = vccint + vccaux + vccbram

    power_df = pd.DataFrame({
        "Alimentation": ["VCCINT", "VCCAUX", "VCCBRAM"],
        "Puissance de référence (mW)": [
            vccint, vccaux, vccbram
        ]
    })

    st.dataframe(power_df, use_container_width=True)

    st.metric(
        "Somme des puissances de référence",
        f"{reference_power:.1f} mW"
    )

    st.caption(
        "Cette somme correspond aux valeurs de référence utilisées "
        "dans l'étude. Elle ne représente pas une mesure réelle "
        "de la consommation du circuit implémenté."
    )

    st.divider()

    # 5. Estimation énergétique
    st.subheader("5. Estimation de l'énergie par classification")

    frequency = 10e6
    reference_power_w = reference_power / 1000

    # Hypothèse : une classification par période
    energy_joule = reference_power_w / frequency
    energy_nj = energy_joule * 1e9

    col1, col2 = st.columns(2)

    col1.metric("Fréquence supposée", "10 MHz")
    col2.metric("Énergie estimée", f"{energy_nj:.2f} nJ")

    st.latex(r"E = P \times t")

    st.write("""
    En supposant qu'une classification soit réalisée pendant
    une période à 10 MHz, la durée considérée est de 100 ns.

    L'énergie est alors calculée à partir de la puissance
    de référence et de cette durée.
    """)

    st.divider()

    # 6. Limites de l'estimation
    st.subheader("6. Limites de l'étude énergétique")

    st.warning("""
    Les résultats présentés sont des estimations théoriques.
    Ils ne proviennent pas d'une mesure effectuée sur une carte FPGA.
    """)

    st.write("""
    Plusieurs éléments ne sont pas encore pris en compte :

    - Les capacités électriques réelles des composants.
    - Le placement et le routage physiques du circuit.
    - Les conditions réelles de fonctionnement.
    - La puissance dynamique liée aux commutations internes.
    - La fréquence maximale réellement atteignable.
    """)

    st.write("""
    Une étude plus précise nécessiterait une implémentation physique
    et une analyse de puissance à partir des caractéristiques réelles
    du circuit et de son activité.
    """)

    st.divider()

    # 7. Bilan
    st.subheader("7. Bilan matériel")

    st.write(f"""
    L'étude indique une utilisation de {lut_used} LUT sur
    {lut_total} disponibles et de {dsp_used} DSP48E1 sur
    {dsp_total} disponibles.

    Ces résultats donnent une première idée des ressources
    nécessaires à l'implémentation du classificateur.

    L'estimation énergétique de {energy_nj:.2f} nJ par classification
    repose sur des hypothèses de calcul et doit être interprétée
    comme un ordre de grandeur théorique, et non comme une mesure réelle.
    """)


# =========================================================
# 14. PAGE LIMITES ET PERSPECTIVES
# =========================================================

elif page == "Limites et perspectives":

    st.title("Limites et perspectives du projet")

    st.write(
        """
        Cette page présente les principales limites rencontrées
        durant la réalisation du projet ainsi que les améliorations
        possibles pour poursuivre son développement.
        """
    )

    # -----------------------------------------------------
    # 1. LIMITES DU PROJET
    # -----------------------------------------------------

    st.subheader("1. Limites du projet")

    st.write(
        "Malgré les résultats obtenus, certaines limites "
        "doivent être prises en considération :"
    )

    limits = [
        (
            "Jeu de données",
            "Le modèle repose sur un dataset de 569 observations. "
            "Des données plus nombreuses et diversifiées permettraient "
            "d'étudier davantage sa capacité de généralisation."
        ),
        (
            "Sélection des caractéristiques",
            "La classification utilise seulement cinq caractéristiques "
            "parmi celles disponibles dans le dataset. D'autres "
            "combinaisons pourraient être étudiées afin d'améliorer "
            "les performances du modèle."
        ),
        (
            "Performances du modèle",
            "La précision de 96,49 % est obtenue sur notre jeu de test. "
            "Elle ne garantit pas les mêmes performances sur de nouvelles "
            "données ou dans un contexte clinique réel."
        ),
        (
            "Implémentation matérielle",
            "La conversion des paramètres en valeurs entières facilite "
            "l'implémentation VHDL, mais introduit une précision numérique "
            "limitée par rapport au modèle Python."
        ),
        (
            "Validation sur FPGA",
            "Le circuit a été synthétisé et simulé, mais il n'a pas encore "
            "été testé sur une carte FPGA physique."
        ),
        (
            "Estimation énergétique",
            "La puissance dynamique et la consommation réelle n'ont pas "
            "pu être déterminées en l'absence de données de placement, "
            "de routage et de mesures matérielles."
        )
    ]

    for title, description in limits:

        with st.expander(title):
            st.write(description)

    st.divider()

    # -----------------------------------------------------
    # 2. PERSPECTIVES D'AMELIORATION
    # -----------------------------------------------------

    st.subheader("2. Perspectives d'amélioration")

    st.write(
        "Plusieurs évolutions peuvent être envisagées pour "
        "améliorer le modèle et son implémentation matérielle :"
    )

    perspectives = [
        (
            "Améliorer le modèle Python",
            "Tester d'autres algorithmes de classification, "
            "effectuer une validation croisée et étudier "
            "d'autres sélections de caractéristiques."
        ),
        (
            "Optimiser l'implémentation VHDL",
            "Étudier différentes représentations numériques et "
            "optimiser les opérations arithmétiques afin de réduire "
            "les ressources matérielles utilisées."
        ),
        (
            "Approfondir la validation matérielle",
            "Réaliser le placement et le routage, puis analyser "
            "les délais de propagation et la fréquence maximale "
            "de fonctionnement."
        ),
        (
            "Tester sur une carte FPGA réelle",
            "Déployer le classificateur sur une carte compatible "
            "Artix-7 et vérifier son comportement en conditions réelles."
        ),
        (
            "Améliorer l'estimation énergétique",
            "Utiliser les outils d'analyse de puissance après "
            "l'implémentation physique et comparer les résultats "
            "avec les estimations réalisées dans ce projet."
        )
    ]

    for i, (title, description) in enumerate(perspectives, 1):

        col1, col2 = st.columns([0.08, 0.92])

        col1.markdown(
            f"""
            <div style="
                background:#1D6FA5;
                color:white;
                border-radius:50%;
                width:30px;
                height:30px;
                text-align:center;
                line-height:30px;
                font-weight:bold;">
                {i}
            </div>
            """,
            unsafe_allow_html=True
        )

        col2.markdown(f"**{title}**")
        col2.write(description)

    st.divider()

    # -----------------------------------------------------
    # 3. BILAN FINAL
    # -----------------------------------------------------

    st.subheader("3. Bilan final")

    st.write(
        """
        Ce projet a permis de réaliser une chaîne complète de
        classification biomédicale, depuis l'entraînement du modèle
        en Python jusqu'à son implémentation en VHDL et sa validation
        fonctionnelle avec GHDL.
        """
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Accuracy Python",
        "96,49 %"
    )

    col2.metric(
        "Tests VHDL réussis",
        "114 / 114"
    )

    col3.metric(
        "Concordance Python / VHDL",
        "100 %"
    )

    st.info(
        """
        Ce travail constitue une première étape vers le développement
        d'un système de classification biomédicale embarqué.

        Des validations supplémentaires, notamment sur une carte FPGA
        réelle et sur des données indépendantes, seront nécessaires
        avant d'envisager une utilisation dans un contexte clinique.
        """
    )


# =========================================================
# 15. PIED DE PAGE
# =========================================================


st.divider()

st.markdown(
    """
    <div class="footer">
        <b>BioMed Classifier</b><br>
        Biomedical Engineering Project<br>
        Python • Scikit-learn • VHDL • GHDL • GTKWave • RapidRTL
    </div>
    """,
    unsafe_allow_html=True
)

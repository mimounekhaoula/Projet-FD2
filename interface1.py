import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.cluster import KMeans
from kmedoids import KMedoids
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.neighbors import KernelDensity
from scipy.cluster.hierarchy import dendrogram, linkage as scipy_linkage
from scipy.spatial.distance import cdist


from supervise import render_supervised, load_dataset

st.title("🧪 Data Mining Pipeline")
st.markdown("""
<style>

 
.stApp {
    background: linear-gradient(135deg, #e3f2fd, #ffffff);
}

/* =========================
   📊 TABLE FIX (IMPORTANT)
========================= */
[data-testid="stDataFrame"] div {
    border-radius: 12px !important;
    overflow: hidden !important;
}

/* header */
[data-testid="stDataFrame"] thead th {
    background-color: #1976d2 !important;
    color: white !important;
    font-weight: bold !important;
}

/* rows */
[data-testid="stDataFrame"] tbody tr:nth-child(even) {
    background-color: #f1f8ff !important;
}

/* =========================
   🔘 BUTTON
========================= */
button[kind="primary"] {
    background: linear-gradient(90deg, #1976d2, #42a5f5) !important;
    color: white !important;
    border-radius: 10px !important;
}

/* =========================
   📦 SELECTBOX FIX
========================= */
div[data-baseweb="select"] > div {
    background-color: #ffffff !important;
    border-radius: 10px !important;
    border: 2px solid #1976d2 !important;
}

/* dropdown */
div[role="listbox"] {
    background-color: white !important;
}

/* =========================
   📑 TABS
========================= */
button[role="tab"][aria-selected="true"] {
    background: #1976d2 !important;
    color: white !important;
    border-radius: 10px;
}

/* =========================
   📌 SIDEBAR
========================= */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #ffffff, #e3f2fd);
}

</style>
""", unsafe_allow_html=True)

# ===============================
# 📂 UPLOAD DATA
# ===============================
file = st.sidebar.file_uploader("📂 Charger un fichier CSV", type=["csv", "arff"])
import glob
_local = sorted(glob.glob("*.csv") + glob.glob("*.arff"))
if file is None and _local:
    _choice = st.sidebar.selectbox("📁 Ou choisir un fichier du projet", ["—"] + _local)
    if _choice != "—":
        file = _choice

if file is not None:

    # 🧠 DATA STATES — نحفظ df_original مرة واحدة فقط في session_state
    file_id = str(getattr(file, "name", file))
    if st.session_state.get("file_id") != file_id:
        df_original = load_dataset(file).replace([np.inf, -np.inf], np.nan)
        st.session_state.df_original = df_original
        st.session_state.df_clean = df_original.copy()
        for key in ("df_scaled", "algo_results", "sup_results"):
            st.session_state.pop(key, None)
        st.session_state.file_id = file_id

    df_clean = st.session_state.df_clean

    # ===============================
    # 🧭 TABS
    # ===============================
    tab1, tab2, tab3 = st.tabs([
        "🧼 Prétraitement des données",
        "🤖 Clustering",
        "📊 Apprentissage Supervisé"
    ])

    # ===============================
    # 🧼 TAB 1 : PRETRAITEMENT
    # ===============================
    with tab1:
        df_clean = st.session_state.df_clean
        st.header("🧼 Prétraitement des données")

        # =========================
        # 🧠 RESUME EDUCATIF
        # =========================
        st.subheader("📌 Overview")

        st.info("""
🔹 Cette étape est la plus importante en Data Mining

✔️ Nettoyage des données (valeurs manquantes)  
✔️ Normalisation des variables numériques  
✔️ Compréhension de la distribution des données  
✔️ Préparation des données pour les modèles  

🎯 Objectif : améliorer la qualité des données avant toute analyse ou clustering
""")

        # =========================
        # 📊 DATA PREVIEW
        # =========================
        st.subheader("📊 Aperçu des données")
        st.write(df_clean.head())
        st.caption("👆 Voici les 5 premières lignes des données pour comprendre la structure générale")
        st.markdown(f"📏 **Dimensions du dataset :** {df_clean.shape[0]} lignes × {df_clean.shape[1]} colonnes")
        nan_total = df_clean.isna().sum().sum()
        st.markdown(f"❓ **Valeurs manquantes (NaN) :** {nan_total}")

        with st.expander("🧠 Mini-cours - Exploration"):
            st.markdown("🔍 Exploration statistique")
            st.markdown("📌 Principe")
            st.write("""
L'exploration statistique permet de comprendre la structure des données
avant tout traitement ou modèle.
On calcule des mesures de tendance centrale et de dispersion.
""")
            st.markdown("📐 Moyenne (Mean)")
            st.latex(r"\mu = \frac{1}{n} \sum_{i=1}^{n} x_i")
            st.code("df.mean()")
            st.write("""
La moyenne représente la valeur centrale des données.
Elle est sensible aux valeurs extrêmes (outliers).
""")
            st.markdown("📊 Médiane")
            st.latex(r"\tilde{x} = valeur\ centrale\ après\ tri")
            st.code("df.median()")
            st.write("""
La médiane est la valeur qui sépare les données en deux parties égales.
Elle est robuste aux outliers.
""")
            st.markdown(" 📈 Variance")
            st.latex(r"\sigma^2 = \frac{1}{n} \sum_{i=1}^{n}(x_i - \mu)^2")
            st.code("df.var()")
            st.write("""
La variance mesure la dispersion des données autour de la moyenne.
Plus elle est grande, plus les données sont dispersées.
""")
            st.markdown("📊 Minimum & Maximum")
            st.latex(r"x_{min} = min(x), \quad x_{max} = max(x)")
            st.code("""
df.min()
df.max()
""")
            st.write("""
- Le minimum = plus petite valeur  
- Le maximum = plus grande valeur  
Ils définissent l'étendue des données.
""")
            st.markdown("🔢 Count (Nombre de valeurs)")
            st.latex(r"count = nombre\ total\ d'observations")
            st.code("df.count()")
            st.write("""
Le count représente le nombre de valeurs non nulles dans chaque colonne.

✔ Permet de détecter les valeurs manquantes  
✔ Si count < nombre total → il existe des NaN
""")
            st.markdown("📏 Écart-type (Standard Deviation)")
            st.latex(r"\sigma = \sqrt{\frac{1}{n} \sum_{i=1}^{n}(x_i - \mu)^2}")
            st.code("df.std()")
            st.write("""
L'écart-type mesure la dispersion des données autour de la moyenne.

✔ Petit σ → données concentrées  
✔ Grand σ → données dispersées  
""")
            st.markdown("📊 25% (Q1 - Premier quartile)")
            st.latex(r"Q1 = valeur\ en\ dessous\ de\ laquelle\ 25\%\ des\ données\ se\ trouvent")
            st.code("df.quantile(0.25)")
            st.write("""
25% des données sont inférieures à Q1.

✔ Utilisé avec le boxplot  
✔ Aide à détecter les outliers
""")
            st.markdown("📊 75% (Q3 - Troisième quartile)")
            st.latex(r"Q3 = valeur\ en\ dessous\ de\ laquelle\ 75\%\ des\ données\ se\ trouvent")
            st.code("df.quantile(0.75)")
            st.write("""
75% des données sont inférieures à Q3.

✔ Utilisé pour calculer IQR  
✔ Important pour comprendre la dispersion
""")
            st.markdown("🔗 Lien avec Boxplot")
            st.latex(r"IQR = Q3 - Q1")
            st.write("""
✔ IQR mesure la dispersion centrale  
✔ utilisé pour détecter les valeurs aberrantes (outliers)

Formule outlier:
""")
            st.latex(r"x < Q1 - 1.5 \times IQR \quad ou \quad x > Q3 + 1.5 \times IQR")
            st.markdown("🧩 Types des données (dtypes)")
            st.markdown("📌 Principe")
            st.write("""
Chaque colonne dans un dataset possède un type de données (dtype)
qui détermine comment les valeurs sont stockées et traitées.
""")
            st.markdown("💻 Code")
            st.code("df.dtypes")
            st.markdown("🧠 Explication")
            st.write("""
Les types les plus courants sont :

✔ int → nombres entiers  
✔ float → nombres décimaux  
✔ object → texte (strings)  
✔ bool → vrai / faux  
✔ datetime → dates  

🎯 Le type de données influence :
- les calculs possibles  
- les méthodes de nettoyage  
- les modèles utilisés
""")

        # =========================
        # 🔍 EXPLORATION
        # =========================
        st.subheader("🔍 Exploration statistique")
        st.write(df_clean.dtypes)
        st.write(df_clean.describe())

        numeric = df_clean.select_dtypes(include=np.number)

        stats_table = pd.DataFrame({
            "Mean": numeric.mean().round(2),
            "Median": numeric.median().round(2),
            "Variance": numeric.var().round(2),
            "Mode": numeric.mode().iloc[0]
        })

        st.dataframe(stats_table)
        st.caption("📌 Ces statistiques nous aident à comprendre la distribution des données et à détecter les valeurs aberrantes")

        # =========================
        # 🧹 MISSING VALUES
        # =========================
        st.subheader("🧹 Gestion des valeurs manquantes")
        st.write("💡 Les valeurs manquantes peuvent affecter les résultats de l'analyse, il est donc nécessaire de les traiter.")

        with st.expander("🧠 Mini-cours - Missing Values"):
            st.markdown("📌 Principe")
            st.write("Nous remplaçons ou supprimons les valeurs manquantes afin qu'elles n'influencent pas le modèle.")
            st.markdown("📐 Mean Formula")
            st.latex(r"\mu = \frac{1}{n} \sum_{i=1}^{n} x_i")
            st.write("💻 Code")
            st.code("df.fillna(df.mean())")
            st.write("""
Nous calculons la moyenne puis nous l'utilisons pour remplacer les valeurs manquantes.  
Cette méthode est adaptée lorsque les données suivent une distribution normale.
""")
            st.markdown("📐 Median")
            st.latex(r"\tilde{x} = valeur\ centrale\ des\ données\ triées")
            st.code("df.fillna(df.median())")
            st.write("""
- On trie les valeurs  
- On prend la valeur centrale  
- Très utile en présence de valeurs aberrantes (outliers)
""")
            st.markdown("📐 Mode")
            st.latex(r"\tilde{x} = valeur\ la\ plus\ fréquente")
            st.code("df.fillna(df.mode())")
            st.markdown("🔁 Valeurs dupliquées")
            st.markdown("📌 Principe")
            st.write("""
Les valeurs dupliquées sont des lignes identiques qui apparaissent plusieurs fois dans le dataset.
Elles peuvent fausser les résultats et introduire un biais dans l'analyse.
""")
            st.latex(r"x_i = x_j \quad \text{avec} \quad i \ne j")
            st.markdown("💻 Code")
            st.code("""
df.duplicated()
df.drop_duplicates()
""")
            st.markdown("🧠 Explication")
            st.write("""
✔ duplicated() → détecte les lignes répétées  
✔ drop_duplicates() → supprime les doublons  
✔ Permet d'éviter la redondance et améliorer la qualité des données
""")

        missing_option = st.selectbox(
            "Choisir méthode",
            ["Aucune", "Supprimer lignes", "Mean", "Median"],
            key="missing"
        )

        numeric_cols = df_clean.select_dtypes(include=np.number).columns
        string_cols  = df_clean.select_dtypes(include="object").columns
        if len(string_cols) > 0:
            apply_mode_str = st.checkbox("✏️ Appliquer le Mode sur les colonnes texte (string)", value=False)
        else:
            apply_mode_str = False
        if missing_option == "Supprimer lignes":
            df_clean = df_clean.dropna()
            st.success("✔ Les lignes contenant des valeurs manquantes ont été supprimées avec succès.")

        elif missing_option == "Mean":
            df_clean[numeric_cols] = df_clean[numeric_cols].fillna(df_clean[numeric_cols].mean())
            if apply_mode_str:
                for col in string_cols:
                    if df_clean[col].isna().any():
                        df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])
                st.success("✔️ Colonnes numériques → Mean | Colonnes texte → Mode.")
            else:
                st.success("✔️ Colonnes numériques → Mean.")

        elif missing_option == "Median":
            df_clean[numeric_cols] = df_clean[numeric_cols].fillna(df_clean[numeric_cols].median())
            if apply_mode_str:
                for col in string_cols:
                    if df_clean[col].isna().any():
                        df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])
                st.success("✔️ Colonnes numériques → Median | Colonnes texte → Mode.")
            else:
                st.success("✔️ Colonnes numériques → Median.")
            
        # حفظ بعد معالجة القيم المفقودة
        st.session_state.df_clean = df_clean

        # ✅ عرض أول 5 أسطر بعد المعالجة
        if missing_option != "Aucune":
            st.markdown("#### 👁 Aperçu après traitement des valeurs manquantes")
            st.dataframe(df_clean.head())
            st.caption("📌 Voici les 5 premières lignes après le traitement — comparez avec l'aperçu initial")

        # =========================
        # 🔢 DOUBLONS
        # =========================
        nb_duplicates = df_clean.duplicated().sum()
        st.info(f"🔍 Nombre de doublons détectés : {nb_duplicates}")

        if st.button("🗑 Supprimer les doublons"):
            if nb_duplicates > 0:
                df_clean = df_clean.drop_duplicates()
                st.session_state.df_clean = df_clean
                st.success("✔ Doublons supprimés avec succès")
                st.write(f"📊 Nouveau nombre de lignes : {df_clean.shape[0]}")
            else:
                st.warning("⚠️ Aucun doublon à supprimer")

        # =========================
        # 📏 NORMALIZATION
        # =========================
        st.subheader("📏 Normalisation des données")

        with st.expander("🧠 Mini-cours - Normalisation"):
            st.write("Normalisation MinMax:")
            st.latex(r"x' = \frac{x - x_{min}}{x_{max} - x_{min}}")
            st.code("MinMaxScaler()")
            st.write("""
Nous transformons les données dans l'intervalle [0,1] afin de les mettre sur la même échelle.  
C'est très important pour les algorithmes comme KMeans et PCA.
""")
            st.write("Standardization:")
            st.latex(r"x' = \frac{x - \mu}{\sigma}")
            st.code("StandardScaler()")
            st.write("""
- Nous transformons les données de manière à ce que la moyenne = 0  
- et l'écart-type = 1  
- Cela aide beaucoup les algorithmes comme KMeans et PCA
""")

        st.write("""
🔹 La normalisation est importante pour mettre toutes les variables sur la même échelle  
🔹 Cela aide les algorithmes comme KMeans à fonctionner correctement
""")

        scaler_option = st.selectbox(
            "Choisir méthode",
            ["Aucune", "MinMax", "Standard"],
            key="norm"
        )

        numeric = df_clean.select_dtypes(include=np.number)

        # 📌 Choix des colonnes à normaliser
        sel_cols = list(numeric.columns)
        if scaler_option != "Aucune":
            if "norm_cols" in st.session_state:   # évite une erreur si les colonnes ont changé
                st.session_state["norm_cols"] = [c for c in st.session_state["norm_cols"] if c in numeric.columns]
            kw = {} if "norm_cols" in st.session_state else {"default": list(numeric.columns)}
            sel_cols = st.multiselect("📏 Colonnes à normaliser (les autres restent inchangées)",
                                      list(numeric.columns), key="norm_cols", **kw)
            if not sel_cols:
                st.warning("⚠️ Aucune colonne sélectionnée : aucune normalisation appliquée.")

        # ✅ نسختين منفصلتين: الأصلية والـ normalized
        df_raw = st.session_state.df_clean.copy()   # البيانات الأصلية (بعد التنظيف، قبل الـ scaling)
        df_scaled = df_raw.copy()                    # النسخة التي سيتم تطبيق الـ scaling عليها

        if scaler_option != "Aucune" and not sel_cols:
            st.session_state.df_scaled = df_raw.copy()
        elif scaler_option == "MinMax":
            scaler = MinMaxScaler()
            scaled_values = scaler.fit_transform(numeric[sel_cols])
            df_scaled[sel_cols] = scaled_values
            st.session_state.df_scaled = df_scaled
            st.success("✔️ MinMax Scaling : transforme les valeurs dans l'intervalle [0, 1] et sauvegardée.")
        elif scaler_option == "Standard":
            scaler = StandardScaler()
            scaled_values = scaler.fit_transform(numeric[sel_cols])
            df_scaled[sel_cols] = scaled_values
            st.session_state.df_scaled = df_scaled
            st.success("✔️ Standard Scaling: mean=0 و std=1")
        else:
            # "Aucune" — df_scaled = df_raw بدون تغيير
            st.session_state.df_scaled = df_raw.copy()

        # =========================
        # 📊 COMPARISON (Avant / Après)
        # =========================
        if scaler_option != "Aucune" and sel_cols:
            st.subheader("📊 Avant / Après Normalisation")
            col = st.selectbox("📌 Choisir la colonne pour la comparaison", sel_cols)
            st.markdown("""**Line Plot (graphique en ligne) 📈
            Il relie les valeurs de la colonne dans l'ordre des lignes du dataset 
            — l'axe X = l'index (numéro de la ligne), l'axe Y = la valeur de la colonne. **""")
            col_left, col_right = st.columns(2)
            with col_left:
                st.markdown("**📦 Données originales **")
                fig1, ax1 = plt.subplots()
                ax1.plot(df_raw[col].values, color="steelblue", label="Avant")
                ax1.set_title("Avant Normalisation")
                ax1.legend()
                st.pyplot(fig1)

            with col_right:
                st.markdown("**📦 Données normalisées **")
                fig2, ax2 = plt.subplots()
                ax2.plot(df_scaled[col].values, color="orange", label="Après")
                ax2.set_title("Après Normalisation")
                ax2.legend()
                st.pyplot(fig2)

            st.caption("📌 La forme générale reste la même, seule l'échelle change.")

            # جدول مقارنة إحصائية
            st.subheader("📊 Comparaison statistique")
            compare_table = pd.DataFrame({
                "Avant (df_raw)": df_raw[sel_cols].describe().loc[["mean", "std", "min", "max"]].round(3).T.apply(lambda r: f"mean={r['mean']} | std={r['std']} | min={r['min']} | max={r['max']}", axis=1),
                "Après (df_scaled)": df_scaled[sel_cols].describe().loc[["mean", "std", "min", "max"]].round(3).T.apply(lambda r: f"mean={r['mean']} | std={r['std']} | min={r['min']} | max={r['max']}", axis=1),
            })
            st.dataframe(compare_table)

        # =========================
        # 📈 VISUALISATION
        # =========================
        st.subheader("📈 Visualisation des données")
        st.write("🔹 Ici, nous pouvons observer la distribution des données et détecter les valeurs aberrantes (outliers).")

        with st.expander("🧠 Mini-cours - Visualisation"):
            st.markdown("📦 Boxplot:")
            st.markdown("📐 Principe")
            st.write("""
Le boxplot est une représentation graphique qui permet de résumer la distribution des données en montrant :
- la médiane
- le premier quartile (Q1)
- le troisième quartile (Q3)
- les valeurs aberrantes (outliers)
""")
            st.markdown("Composants")
            st.latex(r"IQR = Q3 - Q1")
            st.markdown("💻 Code")
            st.code("sns.boxplot(data=df)")
            st.write("""
- Permet de détecter rapidement les outliers  
- Montre la dispersion des données  
- Très utilisé en analyse exploratoire (EDA)
""")
            st.markdown("📊 Scatter Plot:")
            st.markdown("📐 Principe")
            st.write("""
Le scatter plot représente la relation entre deux variables numériques.
Chaque point correspond à une observation.
""")
            st.markdown("💻 Code")
            st.code("plt.scatter(x, y)")
            st.markdown("🧠 Explication")
            st.write("""
- Permet d'analyser la relation entre deux variables  
- Si les points suivent une ligne → forte corrélation  
- Si les points sont dispersés → faible ou aucune corrélation  
- Utile pour la sélection des variables (feature selection)
""")

        # إعادة حساب numeric بعد كل التعديلات
        numeric = st.session_state.df_clean.select_dtypes(include=np.number)

        if st.checkbox("📦 Boxplot"):
            col_box1 = st.selectbox("📌 Choisir la 1ère colonne", numeric.columns, key="box1")
            col_box2 = st.selectbox("📌 Choisir la 2ème colonne", numeric.columns, key="box2")
            fig, ax = plt.subplots()
            sns.boxplot(data=numeric[[col_box1, col_box2]], ax=ax)
            ax.set_title(f"Boxplot — {col_box1} vs {col_box2}")
            st.pyplot(fig)
            st.caption("📌 Le boxplot permet de comparer la distribution et les outliers entre les deux variables choisies.")

        if st.checkbox("📊 Scatter Plot"):
            col1 = st.selectbox("X", numeric.columns, key="x")
            col2 = st.selectbox("Y", numeric.columns, key="y")
            fig, ax = plt.subplots()
            ax.scatter(numeric[col1], numeric[col2])
            st.pyplot(fig)
            st.caption("📌 Cela nous aide à visualiser la relation entre les variables.")

        if st.checkbox("🔷 Scatter Plot Matrix (tous les attributs)"):
            st.subheader("🔷 Scatter Plot Matrix — Tous les attributs")
            st.write("📌 Cette visualisation montre la relation entre **toutes les paires de variables** simultanément.")
            num_cols = numeric.columns.tolist()
            if len(num_cols) < 2:
                st.warning("⚠️ Pas assez de colonnes numériques pour une scatter matrix.")
            else:
                # Limiter à 8 colonnes max pour lisibilité
                cols_to_plot = num_cols[:8]
                if len(num_cols) > 8:
                    st.info(f"ℹ️ Affichage limité aux 8 premières colonnes sur {len(num_cols)} pour la lisibilité.")
                n = len(cols_to_plot)
                fig_matrix, axes_matrix = plt.subplots(n, n, figsize=(3 * n, 3 * n))
                fig_matrix.suptitle("Scatter Plot Matrix — Tous les attributs", fontsize=14, fontweight='bold', y=1.01)
                for i, ci in enumerate(cols_to_plot):
                    for j, cj in enumerate(cols_to_plot):
                        ax_m = axes_matrix[i][j]
                        if i == j:
                            # Diagonale : histogramme
                            ax_m.hist(numeric[ci].dropna(), bins=20, color="#1976d2", alpha=0.75, edgecolor='white')
                            ax_m.set_facecolor("#f0f4ff")
                        else:
                            ax_m.scatter(numeric[cj], numeric[ci], s=8, alpha=0.5, color="#42a5f5")
                            ax_m.set_facecolor("#fafafa")
                        if i == n - 1:
                            ax_m.set_xlabel(cj, fontsize=8)
                        if j == 0:
                            ax_m.set_ylabel(ci, fontsize=8)
                        ax_m.tick_params(labelsize=6)
                plt.tight_layout()
                st.pyplot(fig_matrix)
                st.caption("📌 La diagonale montre la distribution de chaque variable (histogramme). Les autres cellules montrent la corrélation entre deux variables.")

        st.session_state.df_clean = df_clean

    # ===============================
    # 🤖 TAB 2 : CLUSTERING
    # ===============================
    with tab2:
        st.header("🤖 Clustering")

        if "df_clean" not in st.session_state:
            st.warning("⚠ Please complete preprocessing first")
            st.stop()

        # ✅ نستخدم df_scaled إذا موجود، وإلا df_clean
        source_df = st.session_state.get("df_scaled", st.session_state.df_clean)
        X = source_df.select_dtypes(include=np.number).dropna()

        if X.empty:
            st.error("❌ Aucune donnée numérique disponible après nettoyage.")
            st.stop()

        # ===============================
        # 🧠 INTRODUCTION
        # ===============================
        st.markdown("## 🧠 Introduction au Clustering")
        st.info("""
Le clustering est une technique d'apprentissage non supervisé
qui permet de regrouper les données similaires sans labels.

🎯 Objectif : trouver des groupes (clusters) dans les données.
""")

        # ===============================
        # 📚 MINI-COURS TOUS LES ALGOS
        # ===============================
        with st.expander("🧠 Mini-cours - Tous les algorithmes de Clustering"):

            st.markdown("---")
            st.markdown("### 🔵 KMeans")
            st.write("""
Algorithme de clustering partitionnel basé sur la **moyenne**.  
Il divise les données en k groupes en minimisant la distance intra-cluster.
""")
            st.latex(r"J = \sum_{i=1}^{k} \sum_{x \in C_i} \|x - \mu_i\|^2")
            st.write("""
✔ Rapide et scalable  
✔ Fonctionne bien sur des clusters sphériques  
❌ Sensible aux outliers  
❌ Nécessite de fixer k à l'avance
""")

            st.markdown("---")
            st.markdown("### 🟣 KMedoids")
            st.write("""
Variante de KMeans qui utilise un **point réel** (medoid) comme centre de cluster.
""")
            st.latex(r"J = \sum_{i=1}^{k} \sum_{x \in C_i} d(x,\ m_i)")
            st.write("""
✔ Plus robuste aux outliers que KMeans  
✔ Le centre est toujours un point réel du dataset  
❌ Plus lent (complexité plus élevée)
""")

            st.markdown("---")
            st.markdown("### 🟠 DBSCAN")
            st.write("""
**Density-Based Spatial Clustering of Applications with Noise.**  
Regroupe les points denses et identifie les outliers comme du bruit (label = -1).
""")
            st.markdown("**Paramètres clés :**")
            st.latex(r"\epsilon\ (eps)\ :\ rayon\ du\ voisinage")
            st.latex(r"MinPts\ :\ nombre\ minimum\ de\ points\ dans\ le\ voisinage")
            st.write("""
✔ Détecte automatiquement le nombre de clusters  
✔ Gère les formes arbitraires de clusters  
✔ Identifie les outliers (bruit)  
❌ Sensible au choix de eps et MinPts  
❌ Mal adapté aux données de haute dimension
""")

            st.markdown("---")
            st.markdown("### 🟢 AGNES (Agglomerative Clustering)")
            st.write("""
**AGglomerative NESting** — clustering hiérarchique **ascendant**.  
Commence par considérer chaque point comme un cluster, puis fusionne les plus proches.
""")
            st.latex(r"d(C_i,\ C_j)\ \rightarrow\ fusion\ des\ deux\ clusters\ les\ plus\ proches")
            st.markdown("**Linkages disponibles :**")
            st.write("""
- `ward` : minimise la variance intra-cluster (le plus utilisé)  
- `complete` : distance maximale entre points  
- `average` : distance moyenne  
- `single` : distance minimale
""")
            st.write("""
✔ Pas besoin de fixer k à l'avance  
✔ Produit un dendrogramme lisible  
✔ Fonctionne bien sur petits datasets  
❌ Lent sur grands datasets O(n²)
""")

            st.markdown("---")
            st.markdown("### 🔴 DIANA (Divisive Analysis)")
            st.write("""
**DIvisive ANAlysis** — clustering hiérarchique **descendant**.  
Commence par un seul cluster contenant tous les points, puis divise récursivement.
""")
            st.latex(r"C_{all}\ \rightarrow\ divise\ \rightarrow\ C_1,\ C_2,\ \ldots,\ C_k")
            st.write("""
✔ Vision globale avant locale (top-down)  
✔ Plus précis sur les grands clusters  
❌ Plus complexe computationnellement  
❌ Moins courant que AGNES
""")
            st.info("⚠️ DIANA est implémenté via AgglomerativeClustering avec coupure du dendrogramme (approche top-down simulée en sklearn).")

            st.markdown("---")
            st.markdown("### 🟡 DENCLUE (DENsity-based CLUstEring)")
            st.write("""
**DENCLUE** est un algorithme de clustering basé sur l'**estimation de densité par noyau gaussien**.  
Il modélise la distribution des données comme une somme de fonctions noyaux, puis identifie les clusters comme des régions de haute densité.
""")
            st.markdown("**📐 Fonction de densité (Kernel Density Estimation) :**")
            st.latex(r"\hat{f}(x) = \frac{1}{n \cdot h^d} \sum_{i=1}^{n} K\!\left(\frac{x - x_i}{h}\right)")
            st.write("""
- **n** : nombre de points  
- **h** : bandwidth (largeur du noyau) — contrôle le lissage  
- **d** : dimension des données  
- **K** : fonction noyau (souvent gaussienne)
""")
            st.markdown("**📐 Noyau Gaussien :**")
            st.latex(r"K(u) = \frac{1}{(2\pi)^{d/2}} e^{-\frac{\|u\|^2}{2}}")
            st.markdown("**⚙️ Paramètres clés :**")
            st.write("""
| Paramètre | Rôle |
|-----------|------|
| **h** (bandwidth) | Largeur du noyau. Grand h → densité lisse. Petit h → densité irrégulière |
| **ξ** (xi) | Seuil de densité. Seuls les points avec densité ≥ ξ forment des clusters |
""")
            st.markdown("**🔁 Étapes de l'algorithme :**")
            st.write("""
1. Calculer la densité de chaque point avec KDE  
2. Filtrer les points dont la densité ≥ ξ  
3. Relier les points denses proches (distance ≤ h) → former des clusters  
4. Les points sous le seuil → noise (bruit)
""")
            st.markdown("**✅ Avantages / ❌ Inconvénients :**")
            st.write("""
✔ Détecte des clusters de forme arbitraire  
✔ Gère les outliers naturellement  
✔ Basé sur une théorie mathématique solide  
❌ Sensible au choix de h et ξ  
❌ Coûteux en calcul pour grands datasets O(n²)  
❌ Difficile à utiliser en haute dimension
""")
            st.markdown("**💻 Code Python :**")
            st.code("""
from sklearn.neighbors import KernelDensity
import numpy as np

# Estimer la densité
kde = KernelDensity(kernel='gaussian', bandwidth=0.5)
kde.fit(X)
log_density = kde.score_samples(X)
density = np.exp(log_density)

# Filtrer les points denses (seuil ξ)
xi = 0.1
density_norm = (density - density.min()) / (density.max() - density.min())
mask = density_norm >= xi
X_dense = X[mask]
print(f"Points denses : {mask.sum()} / {len(X)}")
""")

            st.markdown("---")
            st.markdown("### 📊 Tableau comparatif")
            compare_algo = pd.DataFrame({
                "Algorithme": ["KMeans", "KMedoids", "DBSCAN", "AGNES", "DIANA", "DENCLUE"],
                "Type": ["Partitionnel", "Partitionnel", "Densité", "Hiérarchique ↑", "Hiérarchique ↓", "Densité"],
                "Fixe k ?": ["✔ Oui", "✔ Oui", "❌ Non", "Optionnel", "Optionnel", "❌ Non"],
                "Outliers": ["❌ Sensible", "✔ Robuste", "✔ Détecte", "❌ Sensible", "❌ Sensible", "✔ Détecte"],
                "Vitesse": ["⚡ Rapide", "🐢 Lent", "⚡ Moyen", "🐢 Lent", "🐢 Lent", "🐢 Lent"],
            })
            st.dataframe(compare_algo, use_container_width=True)

        # ===============================
        # 📊 ELBOW METHOD
        # ===============================
     
        with st.expander("🧠 Mini-cours - Méthode Elbow (Coude) et Calcule de Silhouette"):
            st.write("La méthode Elbow permet de déterminer le nombre optimal de clusters (k).")
            st.latex(r"Inertia = \sum_{i=1}^{k} \sum_{x \in C_i} \|x - \mu_i\|^2")
            st.write("""
✔ choisir le meilleur k  
✔ éviter sous-clustering ou sur-clustering
""")
            st.markdown("📌 Définition")
            st.write("""
Le Silhouette Score mesure la qualité du clustering.
Il indique si les points sont bien regroupés dans leurs clusters.
""")

            st.markdown("📐 Formule")
            st.latex(r"s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}")
            st.markdown("🧩 Interprétation")
            st.write("""
✔ proche de 1 → clusters bien séparés  
✔ proche de 0 → clusters chevauchés  
✔ négatif → mauvais clustering
""")

            st.markdown("💻 Code")
            st.code("""
from sklearn.metrics import silhouette_score

score = silhouette_score(X, labels)
print(score)
""")

        if st.button("📊 Afficher Elbow"):
            inertia = []
            K_range = range(1, 10)
            for k_val in K_range:
                km = KMeans(n_clusters=k_val, random_state=0, n_init=10)
                km.fit(X)
                inertia.append(km.inertia_)
            fig, ax = plt.subplots()
            ax.plot(K_range, inertia, marker='o', color="steelblue")
            ax.set_xlabel("k")
            ax.set_ylabel("Inertia")
            ax.set_title("Méthode Elbow")
            st.pyplot(fig)
            st.caption("📌 Le point du coude indique le meilleur k")

        # ===============================
        # ⚙️ PARAMETRES & LANCEMENT
        # ===============================
        st.markdown("## ⚙️ Configuration du Clustering")

        algo = st.selectbox(
            "Choisir l'algorithme",
            ["KMeans", "KMedoids", "DBSCAN", "AGNES", "DIANA", "DENCLUE"],
            key="algo_select"
        )

        # Paramètres selon l'algo
        if algo in ["KMeans", "KMedoids", "AGNES", "DIANA"]:
            k = st.slider("Nombre de clusters (k)", 2, 10, 3, key="k_slider")

        if algo == "DBSCAN":
            eps_val = st.slider("eps (rayon de voisinage)", 0.1, 5.0, 0.5, step=0.1, key="eps")
            min_samples_val = st.slider("MinPts (points minimum)", 2, 20, 5, key="minpts")

        if algo == "DENCLUE":
            h_val = st.slider("h (bandwidth - largeur du noyau)", 0.1, 5.0, 0.5, step=0.1, key="h_denclue")
            xi_val = st.slider("ξ (xi - seuil de densité)", 0.01, 1.0, 0.1, step=0.01, key="xi_denclue")

        if algo == "AGNES":
            linkage_val = st.selectbox("Linkage", ["ward", "complete", "average", "single"], key="linkage")

        # ===============================
        # 🚀 LANCER CLUSTERING
        # ===============================
        if st.button("🚀 Lancer Clustering"):
            from sklearn.cluster import AgglomerativeClustering, DBSCAN as SKDBSCAN

            pca = PCA(n_components=2)
            X_pca = pca.fit_transform(X)

            # ---- Construire le modèle ----
            if algo == "KMeans":
                model = KMeans(n_clusters=k, random_state=0, n_init=10)
                labels = model.fit_predict(X)

            elif algo == "KMedoids":
                model = KMedoids(n_clusters=k, random_state=0)
                labels = model.fit_predict(X)

            elif algo == "DBSCAN":
                model = SKDBSCAN(eps=eps_val, min_samples=min_samples_val)
                labels = model.fit_predict(X)
                n_clusters_found = len(set(labels)) - (1 if -1 in labels else 0)
                n_noise = list(labels).count(-1)
                st.info(f"🔍 Clusters trouvés : **{n_clusters_found}** | Points bruit (outliers) : **{n_noise}**")

            elif algo == "AGNES":
                model = AgglomerativeClustering(n_clusters=k, linkage=linkage_val)
                labels = model.fit_predict(X)

            elif algo == "DIANA":
                # DIANA simulé : AgglomerativeClustering top-down via ward
                model = AgglomerativeClustering(n_clusters=k, linkage="ward")
                labels = model.fit_predict(X)
                st.info("ℹ️ DIANA simulé via coupure hiérarchique descendante (ward).")

            elif algo == "DENCLUE":
                # ---- DENCLUE via Kernel Density Estimation ----
                st.info("ℹ️ DENCLUE : clustering basé sur l'estimation de densité par noyau gaussien.")
                # Étape 1 : estimer la densité
                kde = KernelDensity(kernel='gaussian', bandwidth=h_val)
                kde.fit(X)
                log_density = kde.score_samples(X)
                density = np.exp(log_density)

                # Étape 2 : filtrer les points au-dessus du seuil ξ
                density_norm = (density - density.min()) / (density.max() - density.min() + 1e-10)
                high_density_mask = density_norm >= xi_val
                n_high = high_density_mask.sum()
                st.write(f"🔍 Points au-dessus du seuil ξ={xi_val:.2f} : **{n_high}** sur {len(X)}")

                # Étape 3 : agglomérer les points denses avec DBSCAN sur les points filtrés
                from sklearn.cluster import DBSCAN as SKDBSCAN2
                if n_high < 2:
                    st.warning("⚠️ Seuil ξ trop élevé — aucun cluster trouvé. Essayez de réduire ξ ou augmenter h.")
                    labels = np.full(len(X), -1)
                else:
                    sub_labels = np.full(len(X), -1)
                    db_denclue = SKDBSCAN2(eps=h_val, min_samples=2)
                    sub_labels[high_density_mask] = db_denclue.fit_predict(X[high_density_mask])
                    labels = sub_labels

                n_clusters_found = len(set(labels)) - (1 if -1 in labels else 0)
                n_noise = list(labels).count(-1)
                st.info(f"🔍 Clusters trouvés : **{n_clusters_found}** | Points bruit : **{n_noise}**")

            # ---- Silhouette Score ----
            unique_labels = set(labels) - {-1}
            if len(unique_labels) >= 2:
                mask = labels != -1
                if mask.sum() >= 2 and len(set(labels[mask])) >= 2:
                    score = silhouette_score(X[mask], labels[mask])
                else:
                    score = silhouette_score(X, labels)
                st.success(f"✅ Silhouette Score ({algo}) : **{score:.3f}**")
                st.write("📌 Score proche de 1 = clusters bien séparés | Score proche de 0 = clusters qui se chevauchent")
            else:
                st.warning("⚠️ Silhouette Score non calculable (moins de 2 clusters valides).")
                score = None

            # ---- Inertia ----
            inertia_val = 0.0
            for cl in set(labels) - {-1}:
                pts = X[labels == cl]
                center = pts.mean(axis=0)
                inertia_val += ((pts - center) ** 2).sum().sum()
            if algo == "KMeans":
                inertia_val = model.inertia_
            st.info(f"📐 Inertia ({algo}) : **{round(inertia_val, 2)}**")
            st.caption("📌 Inertia faible = points proches de leur centre → meilleur clustering.")

            # ✅ حفظ نتائج الخوارزمية في session_state
            if "algo_results" not in st.session_state:
                st.session_state.algo_results = {}

            st.session_state.algo_results[algo] = {
                "Silhouette Score": round(score, 4) if score is not None else "N/A",
                "Inertia": round(inertia_val, 2),
                "Nb Clusters": len(set(labels) - {-1}),
                "Nb Outliers": list(labels).count(-1),
            }
            # ---- Répartition des données par cluster ----
            st.markdown("#### 📊 Répartition des données par cluster")
            cluster_counts = pd.Series(labels).value_counts().sort_index()
            cluster_df = pd.DataFrame({
    "Cluster": [f"Cluster {i}" if i != -1 else "🔴 Bruit (outliers)" for i in cluster_counts.index],
    "Nombre de points": cluster_counts.values,
    "Pourcentage": [f"{v / len(labels) * 100:.1f}%" for v in cluster_counts.values]
})
            st.dataframe(cluster_df, use_container_width=True) 
            # ---- Visualisation PCA ----
            st.subheader(f"📊 Visualisation des clusters — {algo}")
            fig, ax = plt.subplots(figsize=(8, 5))
            scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap="tab10", s=40, alpha=0.8)
            plt.colorbar(scatter, ax=ax, label="Cluster")
            ax.set_xlabel("PCA 1")
            ax.set_ylabel("PCA 2")
            ax.set_title(f"Clustering {algo}")
            st.pyplot(fig)
            st.caption("📌 Visualisation 2D après réduction PCA")

            # ---- Dendrogramme pour AGNES et DIANA ----
            if algo in ["AGNES", "DIANA"]:
                st.subheader(f"🌳 Dendrogramme — {algo}")
                st.write("📌 Le dendrogramme montre la hiérarchie des fusions (AGNES) ou divisions (DIANA) des clusters.")

                linkage_for_dendro = linkage_val if algo == "AGNES" else "ward"

                # Limiter à 200 échantillons max pour lisibilité
                X_dendro = X[:200] if len(X) > 200 else X
                if len(X) > 200:
                    st.info(f"ℹ️ Dendrogramme limité aux 200 premiers points sur {len(X)} pour la lisibilité.")

                Z = scipy_linkage(X_dendro, method=linkage_for_dendro)

                fig_dendro, ax_dendro = plt.subplots(figsize=(14, 5))
                dendrogram(
                    Z,
                    ax=ax_dendro,
                    truncate_mode='lastp',
                    p=30,
                    leaf_rotation=90,
                    leaf_font_size=9,
                    show_contracted=True,
                    color_threshold=Z[-k+1, 2] if k > 1 else None,
                )
                ax_dendro.set_title(
                    f"Dendrogramme — {algo} (linkage={linkage_for_dendro})",
                    fontsize=13, fontweight='bold'
                )
                ax_dendro.set_xlabel("Points / Clusters")
                ax_dendro.set_ylabel("Distance")
                if k > 1:
                    cut_threshold = Z[-k+1, 2]
                    ax_dendro.axhline(y=cut_threshold, color='red', linestyle='--', linewidth=1.5,
                                      label=f"Coupure à k={k} clusters")
                    ax_dendro.legend(fontsize=9)
                plt.tight_layout()
                st.pyplot(fig_dendro)
                st.caption(f"📌 La ligne rouge indique la coupure pour obtenir k={k} clusters. "
                           f"{'AGNES fusionne de bas en haut.' if algo == 'AGNES' else 'DIANA divise de haut en bas.'}")

        # ===============================
        # 📊 COMPARAISON ALGOS TESTÉS
        # ===============================
        st.markdown("---")
        st.markdown("## 📊 Comparaison des algorithmes testés")
        st.write("Ce tableau affiche uniquement les algorithmes que vous avez lancés.")

        if "algo_results" not in st.session_state or len(st.session_state.algo_results) == 0:
            st.warning("⚠️ Aucun algorithme lancé pour l'instant. Lancez au moins un algorithme ci-dessus.")
        else:
            res = st.session_state.algo_results
            score_df = pd.DataFrame({
                "Algorithme": list(res.keys()),
                "Silhouette Score": [res[n]["Silhouette Score"] for n in res],
                "Inertia": [res[n]["Inertia"] for n in res],
                "Nb Clusters": [res[n]["Nb Clusters"] for n in res],
                "Nb Outliers": [res[n]["Nb Outliers"] for n in res],
            })
            st.dataframe(score_df, use_container_width=True)

            # ---- Barplot Silhouette ----
            valid_scores = {n: res[n]["Silhouette Score"] for n in res if res[n]["Silhouette Score"] != "N/A"}
            if valid_scores:
                st.subheader("📊 Comparaison visuelle des Silhouette Scores")
                fig_bar, ax_bar = plt.subplots(figsize=(8, 4))
                colors = ["#1976d2", "#7b1fa2", "#f57c00", "#388e3c", "#d32f2f", "#00838f"]
                bars = ax_bar.bar(valid_scores.keys(), valid_scores.values(), color=colors[:len(valid_scores)])
                ax_bar.set_ylim(0, 1)
                ax_bar.set_ylabel("Silhouette Score")
                ax_bar.set_title("Comparaison des algorithmes testés")
                for bar, val in zip(bars, valid_scores.values()):
                    ax_bar.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                                f"{val:.3f}", ha="center", va="bottom", fontweight="bold")
                st.pyplot(fig_bar)

                best_algo = max(valid_scores, key=valid_scores.get)
                st.success(f"🏆 Meilleur algorithme : **{best_algo}** avec un score de **{valid_scores[best_algo]:.3f}**")

            if st.button("🗑️ Réinitialiser la comparaison"):
                st.session_state.algo_results = {}
                st.rerun()

    # ===============================
    # 📊 TAB 3 : APPRENTISSAGE SUPERVISÉ
    # ===============================
    with tab3:
        render_supervised(st.session_state.df_clean)
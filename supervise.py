"""
supervise.py — Onglet « Apprentissage supervisé » du Projet FD2
Classification : KNN, Naive Bayes (mixte), C4.5, CART, Réseau de neurones
Régression     : Linéaire simple, Linéaire multiple, Réseau de neurones
Gère les attributs NUMÉRIQUES et NOMINAUX.
"""
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from arbre_c45 import plot_c45, plot_cart_full, tree_stats
from reseau_neurones import plot_mlp, layers_table
from prepro_sup import render_prep_panel

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, r2_score, mean_squared_error,
                             mean_absolute_error)


# =====================================================================
# 🔧 OUTILS COMMUNS
# =====================================================================
def load_dataset(file):
    """Charge un CSV ou un ARFF (upload Streamlit ou chemin de fichier)."""
    import io
    name = str(getattr(file, "name", file)).lower()
    if name.endswith(".arff"):
        from scipy.io import arff
        if hasattr(file, "getvalue"):
            raw = file.getvalue().decode("utf-8", errors="ignore")
        else:
            with open(file, encoding="utf-8", errors="ignore") as f:
                raw = f.read()
        data, _ = arff.loadarff(io.StringIO(raw))
        df = pd.DataFrame(data)
        for c in df.columns:                      # attributs nominaux : bytes -> str
            if df[c].dtype == object:
                df[c] = df[c].apply(lambda v: v.decode("utf-8") if isinstance(v, bytes) else v)
        return df
    return pd.read_csv(file)


def _short(lst, n=8):
    return ", ".join(lst) if len(lst) <= n else ", ".join(lst[:n]) + f" … (+{len(lst) - n})"


def split_cols(df, feats):
    """Sépare les attributs en numériques et nominaux."""
    num = [c for c in feats
           if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    cat = [c for c in feats if c not in num]
    return num, cat


def build_prep(num_cols, cat_cols, scale=True):
    """Numériques -> StandardScaler (optionnel) | Nominaux -> One-Hot."""
    t = []
    if num_cols:
        t.append(("num", StandardScaler() if scale else "passthrough", num_cols))
    if cat_cols:
        t.append(("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols))
    return ColumnTransformer(t, verbose_feature_names_out=False)


def _png_download(fig, filename, key):
    import io
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    st.download_button("⬇️ Télécharger l'arbre (PNG)", buf.getvalue(), file_name=filename,
                       mime="image/png", key=key)


def entropy(y):
    _, c = np.unique(y, return_counts=True)
    p = c / c.sum()
    return -(p * np.log2(p)).sum()


# =====================================================================
# 🟣 NAIVE BAYES MIXTE (Gaussien pour numérique + Catégoriel pour nominal)
# =====================================================================
class MixedNaiveBayes:
    def __init__(self, num_cols, cat_cols, alpha=1.0):
        self.num_cols, self.cat_cols, self.alpha = num_cols, cat_cols, alpha

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.prior_, self.gauss_, self.cat_ = {}, {}, {}
        self.values_ = {c: X[c].astype(str).unique() for c in self.cat_cols}
        gvar = {c: X[c].var(ddof=0) for c in self.num_cols}
        for k in self.classes_:
            Xk = X[y == k]
            self.prior_[k] = len(Xk) / len(X)
            for c in self.num_cols:
                v = Xk[c].var(ddof=0) + 1e-6 * gvar[c] + 1e-9   # lissage de variance
                self.gauss_[(k, c)] = (Xk[c].mean(), v)
            for c in self.cat_cols:
                counts = Xk[c].astype(str).value_counts().to_dict()
                self.cat_[(k, c)] = (counts, len(Xk), len(self.values_[c]))
        return self

    def predict(self, X):
        scores = np.zeros((len(X), len(self.classes_)))
        for j, k in enumerate(self.classes_):
            s = np.full(len(X), np.log(self.prior_[k]))
            for c in self.num_cols:                               # numérique : gaussienne
                m, v = self.gauss_[(k, c)]
                s += -0.5 * np.log(2 * np.pi * v) - (X[c].values - m) ** 2 / (2 * v)
            for c in self.cat_cols:                               # nominal : Laplace
                counts, n, K = self.cat_[(k, c)]
                p = X[c].astype(str).map(lambda v: (counts.get(v, 0) + self.alpha) / (n + self.alpha * K))
                s += np.log(p.values.astype(float))
            scores[:, j] = s
        return self.classes_[scores.argmax(axis=1)]


# =====================================================================
# 🌳 C4.5 (gain ratio, branches multiples pour nominal, seuil pour numérique)
# =====================================================================
class C45:
    """C4.5 : gain ratio, branches multiples (nominal), seuil binaire (numérique).
    Version vectorisée : rapide même avec des centaines d'attributs (ex. MNIST)."""

    def __init__(self, num_cols, cat_cols, max_depth=None, min_samples=2):
        self.num_cols, self.cat_cols = num_cols, cat_cols
        self.max_depth = 10 ** 6 if max_depth is None else max_depth   # None = pas de limite
        self.min_samples = min_samples

    def fit(self, X, y):
        X = X.reset_index(drop=True)
        self.classes_, self.yi_ = np.unique(np.asarray(y), return_inverse=True)
        self.K_ = len(self.classes_)
        self.Xn_ = {c: X[c].values.astype(float) for c in self.num_cols}
        self.Xc_ = {c: X[c].values for c in self.cat_cols}
        self.tree_ = self._build(np.arange(len(X)), 0, set(self.cat_cols))
        return self

    @staticmethod
    def _ent(cnt):
        tot = cnt.sum(axis=-1, keepdims=True)
        p = cnt / np.maximum(tot, 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            lg = np.where(p > 0, np.log2(p), 0.0)
        return -(p * lg).sum(axis=-1)

    def _leaf(self, idx):
        cnt = np.bincount(self.yi_[idx], minlength=self.K_)
        return {"leaf": True, "cls": self.classes_[cnt.argmax()], "n": len(idx)}

    def _best_split(self, idx, avail):
        y, n, K = self.yi_[idx], len(idx), self.K_
        total = np.bincount(y, minlength=K).astype(float)
        H = self._ent(total)
        cands = []
        for col in self.num_cols:                       # --- numérique : meilleur seuil
            xv = self.Xn_[col][idx]
            order = np.argsort(xv, kind="stable")
            xs, ys = xv[order], y[order]
            valid = np.where(xs[:-1] != xs[1:])[0]
            if len(valid) == 0:
                continue
            onehot = np.zeros((n, K))
            onehot[np.arange(n), ys] = 1
            left = onehot.cumsum(axis=0)[valid]
            right = total - left
            wl = (valid + 1) / n
            wr = 1 - wl
            gain = H - wl * self._ent(left) - wr * self._ent(right)
            j = int(gain.argmax())
            si = -(wl[j] * np.log2(wl[j]) + wr[j] * np.log2(wr[j]))
            t = (xs[valid[j]] + xs[valid[j] + 1]) / 2
            cands.append((gain[j], gain[j] / si, col, t))
        for col in avail:                               # --- nominal : multi-branches
            xv = self.Xc_[col][idx]
            vals, inv = np.unique(xv, return_inverse=True)
            if len(vals) < 2:
                continue
            cnt = np.zeros((len(vals), K))
            np.add.at(cnt, (inv, y), 1)
            w = cnt.sum(axis=1) / n
            gain = H - (w * self._ent(cnt)).sum()
            si = -(w * np.log2(w)).sum()
            cands.append((gain, gain / si, col, None))
        cands = [c for c in cands if c[0] > 1e-12]
        if not cands:
            return None
        avg = np.mean([c[0] for c in cands])
        good = [c for c in cands if c[0] >= avg - 1e-12]    # règle C4.5
        return max(good, key=lambda c: c[1])                # meilleur gain ratio

    def _build(self, idx, depth, avail):
        y = self.yi_[idx]
        if len(np.unique(y)) == 1 or depth >= self.max_depth or len(idx) < self.min_samples:
            return self._leaf(idx)
        best = self._best_split(idx, avail)
        if best is None:
            return self._leaf(idx)
        gain, ratio, col, t = best
        node = self._leaf(idx)
        node.update({"leaf": False, "attr": col, "gain_ratio": float(ratio)})
        if t is not None:
            mask = self.Xn_[col][idx] <= t
            node["thr"] = float(t)
            node["children"] = {"<=": self._build(idx[mask], depth + 1, avail),
                                ">": self._build(idx[~mask], depth + 1, avail)}
        else:
            xv = self.Xc_[col][idx]
            node["children"] = {v: self._build(idx[xv == v], depth + 1, avail - {col})
                                for v in np.unique(xv)}
        return node

    def _predict_row(self, row):
        node = self.tree_
        while not node["leaf"]:
            col = node["attr"]
            key = ("<=" if row[col] <= node["thr"] else ">") if "thr" in node else row[col]
            if key not in node["children"]:
                return node["cls"]
            node = node["children"][key]
        return node["cls"]

    def predict(self, X):
        used = sorted(self._used_attrs(self.tree_))
        rows = X[used].to_dict("records") if used else [{}] * len(X)
        return np.array([self._predict_row(r) for r in rows])

    def _used_attrs(self, node):
        if node["leaf"]:
            return set()
        out = {node["attr"]}
        for ch in node["children"].values():
            out |= self._used_attrs(ch)
        return out

    def to_text(self, node=None, indent=0):
        node = node or self.tree_
        pad = "│   " * indent
        if node["leaf"]:
            return f"{pad}└── 🍃 Classe = {node['cls']}  (n={node['n']})\n"
        out = ""
        for key, child in node["children"].items():
            cond = f"{node['attr']} {key} {node['thr']:.3f}" if "thr" in node else f"{node['attr']} = {key}"
            out += f"{pad}├── [{cond}]\n" + self.to_text(child, indent + 1)
        return out


# =====================================================================
# 📚 MINI-COURS
# =====================================================================
def mini_cours(algo):
    with st.expander(f"🧠 Mini-cours - {algo}"):
        if algo == "KNN":
            st.write("Classe un point selon la classe majoritaire de ses **k plus proches voisins**.")
            st.latex(r"d(x,y)=\sqrt{\sum_i (x_i-y_i)^2}")
            st.write("✔ Numériques : normalisés (StandardScaler)  \n✔ Nominaux : encodage One-Hot (distance de Hamming implicite)")
        elif algo == "Naive Bayes":
            st.write("Applique le théorème de Bayes avec l'hypothèse d'**indépendance** des attributs.")
            st.latex(r"P(C|x)\propto P(C)\prod_i P(x_i|C)")
            st.write("✔ Numérique → loi **gaussienne** : ")
            st.latex(r"P(x_i|C)=\frac{1}{\sqrt{2\pi\sigma^2}}e^{-\frac{(x_i-\mu)^2}{2\sigma^2}}")
            st.write("✔ Nominal → fréquences avec **lissage de Laplace** : ")
            st.latex(r"P(x_i=v|C)=\frac{n_{v,C}+\alpha}{n_C+\alpha K}")
        elif algo == "C4.5":
            st.write("Arbre de décision basé sur le **Gain Ratio**.")
            st.latex(r"Gain(A)=H(S)-\sum_v \frac{|S_v|}{|S|}H(S_v)")
            st.latex(r"GainRatio(A)=\frac{Gain(A)}{SplitInfo(A)},\quad SplitInfo=-\sum_v\frac{|S_v|}{|S|}\log_2\frac{|S_v|}{|S|}")
            st.write("✔ Nominal → une branche par valeur  \n✔ Numérique → seuil binaire (≤ t / > t) testé sur les points médians")
        elif algo == "CART":
            st.write("Arbre binaire basé sur l'**indice de Gini**.")
            st.latex(r"Gini(S)=1-\sum_k p_k^2")
            st.write("✔ Découpages toujours binaires  \n✔ Nominaux encodés en One-Hot")
        elif algo == "Réseau de neurones":
            st.write("Perceptron multicouche (MLP) entraîné par **rétropropagation du gradient**.")
            st.latex(r"a^{(l)}=f\left(W^{(l)}a^{(l-1)}+b^{(l)}\right)")
            st.write("✔ Numériques normalisés, nominaux One-Hot (indispensable pour un réseau de neurones)")
        elif algo in ("Linéaire simple", "Linéaire multiple"):
            st.write("Modèle linéaire estimé par les **moindres carrés**.")
            st.latex(r"\hat y=\beta_0+\beta_1x_1+\dots+\beta_px_p")
            st.latex(r"R^2=1-\frac{\sum(y-\hat y)^2}{\sum(y-\bar y)^2}")
            st.write("✔ Simple : 1 attribut  \n✔ Multiple : plusieurs attributs (nominaux → One-Hot)")


# =====================================================================
# 📊 AFFICHAGE DES MÉTRIQUES
# =====================================================================
def show_confusion(y_true, y_pred):
    labels = np.unique(np.concatenate([y_true, y_pred]))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    ax.set_title("Matrice de confusion")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.tight_layout()
    st.pyplot(fig)


def eval_clf(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    return {"Accuracy": round(accuracy_score(y_true, y_pred), 4), "Precision": round(p, 4),
            "Recall": round(r, 4), "F1": round(f, 4)}


def eval_reg(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {"R²": round(r2_score(y_true, y_pred), 4), "MSE": round(mse, 4),
            "RMSE": round(np.sqrt(mse), 4), "MAE": round(mean_absolute_error(y_true, y_pred), 4)}


# =====================================================================
# 🚀 FONCTION PRINCIPALE À APPELER DANS L'ONGLET 3
# =====================================================================
def render_supervised(df):
    st.header("📊 Apprentissage Supervisé")
    st.info("""
🎯 On apprend un modèle à partir d'exemples **étiquetés** (variable cible connue).

✔️ **Classification** : KNN, Naive Bayes, C4.5, CART, Réseau de neurones  
✔️ **Régression** : Linéaire simple, Linéaire multiple, Réseau de neurones  
✔️ Gère les attributs **numériques** et **nominaux**
""")

    st.caption("ℹ️ Par défaut, les données sont celles de l'onglet Prétraitement et chaque modèle fait lui-même "
               "sa normalisation et son encodage One-Hot. Cochez « Personnaliser le prétraitement » ci-dessous "
               "pour choisir vous-même les traitements (dont les colonnes à normaliser) : le résultat est "
               "enregistré et appliqué à tous les algorithmes.")

    # ---------- 1. Configuration des données ----------
    st.subheader("⚙️ 1. Configuration des données")
    mode = st.radio("Type de tâche", ["Classification", "Régression"], horizontal=True, key="sup_mode")
    cols = df.columns.tolist()
    target = st.selectbox("🎯 Variable cible", cols, index=len(cols) - 1, key="sup_target")
    feats_all = [c for c in cols if c != target]
    if len(feats_all) > 15:
        use_all = st.checkbox(f"Utiliser tous les attributs ({len(feats_all)})", value=True,
                              key=f"sup_all_{target}")
    else:
        use_all = False
    if use_all:
        feats = feats_all
    else:
        feats = st.multiselect("📌 Attributs (features)", feats_all, default=feats_all,
                               key=f"sup_feats_{target}")
    if not feats:
        st.warning("⚠️ Choisissez au moins un attribut.")
        return

    if mode == "Régression" and not pd.api.types.is_numeric_dtype(df[target]):
        st.error("❌ La régression nécessite une variable cible numérique.")
        return
    if mode == "Classification" and pd.api.types.is_numeric_dtype(df[target]) and df[target].nunique() > 20:
        st.warning("⚠️ Cible numérique avec beaucoup de valeurs distinctes : choisissez plutôt la Régression.")

    # ---------- Prétraitement : automatique (par défaut) ou personnalisé ----------
    custom = st.checkbox("🧪 Personnaliser le prétraitement (analyser les étapes)", value=False, key="sup_custom")
    test_size = st.slider("Taille du jeu de test", 0.1, 0.5, 0.3, 0.05, key="sup_test")
    raw = df[feats + [target]].replace([np.inf, -np.inf], np.nan)
    prep = None
    if custom:
        prep = render_prep_panel(raw, mode, target, feats, test_size)
        if prep is None:
            return
        X_tr, X_te, y_tr, y_te = prep["X_train"], prep["X_test"], prep["y_train"], prep["y_test"]
        X_tr_s, X_te_s = prep["X_train_scaled"], prep["X_test_scaled"]
        feats = prep["feats"]
        num_cols, cat_cols = prep["num_cols"], prep["cat_cols"]
        d = pd.concat([X_tr, X_te])
    else:
        d = raw.dropna()
        removed = len(raw) - len(d)
        if removed > 0:
            st.caption(f"ℹ️ {removed} ligne(s) avec valeurs manquantes ignorée(s) (traitez-les dans l'onglet Prétraitement "
                       "ou cochez « Personnaliser le prétraitement »).")
        if len(d) < 10:
            st.error("❌ Pas assez de données.")
            return
        num_cols, cat_cols = split_cols(d, feats)
        X = d[feats].copy()
        for c in cat_cols:
            X[c] = X[c].astype(str)
        y = d[target].astype(str) if mode == "Classification" else d[target].astype(float)
        stratify = None
        if mode == "Classification" and y.value_counts().min() >= 2:
            stratify = y
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=42, stratify=stratify)

    c1, c2 = st.columns(2)
    c1.markdown(f"🔢 **Numériques ({len(num_cols)})** : {_short(num_cols) or '—'}")
    c2.markdown(f"🔤 **Nominaux ({len(cat_cols)})** : {_short(cat_cols) or '—'}")
    st.caption(f"📦 Entraînement : {len(X_tr)} lignes | Test : {len(X_te)} lignes")

    # ---------- 2. Algorithme ----------
    st.subheader("🤖 2. Algorithme")
    if mode == "Classification":
        algo = st.selectbox("Choisir l'algorithme", ["KNN", "Naive Bayes", "C4.5", "CART", "Réseau de neurones"],
                            key="sup_algo_clf")
    else:
        algo = st.selectbox("Choisir l'algorithme", ["Linéaire simple", "Linéaire multiple", "Réseau de neurones"],
                            key="sup_algo_reg")
    mini_cours(algo)

    # ---------- Données utilisées par l'algorithme ----------
    SC = True   # True : le modèle normalise lui-même (mode par défaut)
    if prep is not None:
        SC = False
        X_tr, X_te = X_tr_s, X_te_s      # le prétraitement enregistré s'applique à TOUS les algorithmes
        sc_cols = list(prep["scalers"])
        if sc_cols:
            st.caption(f"📏 Prétraitement enregistré appliqué à cet algorithme — colonnes normalisées : "
                       f"{_short(sc_cols)}.")
        else:
            st.caption("📏 Prétraitement enregistré appliqué à cet algorithme (aucune colonne normalisée).")
            if algo in ("KNN", "Réseau de neurones"):
                st.warning("⚠️ Aucune normalisation choisie : KNN et le réseau de neurones peuvent être moins précis.")

    # ---------- Paramètres ----------
    if algo == "KNN":
        k = st.slider("k (nombre de voisins)", 1, 25, 5, key="sup_k")
        metric = st.selectbox("Distance", ["euclidean", "manhattan"], key="sup_metric")
    elif algo == "Naive Bayes":
        alpha = st.slider("α (lissage de Laplace)", 0.1, 5.0, 1.0, 0.1, key="sup_alpha")
    elif algo == "C4.5":
        ms = st.slider("Nb minimum d'exemples pour diviser", 2, 30, 2, key="sup_ms45")
        show_d = st.slider("Profondeur affichée dans le dessin (jusqu'à 10)", 1, 10, 5, key="sup_show45")
        st.caption("🌳 L'arbre est construit entièrement ; ce curseur limite seulement le dessin.")
    elif algo == "CART":
        msl = st.slider("Nb minimum d'exemples par feuille", 1, 30, 1, key="sup_msl")
        show_d = st.slider("Profondeur affichée dans le dessin (jusqu'à 10)", 1, 10, 5, key="sup_showcart")
        st.caption("🌳 L'arbre est construit entièrement ; ce curseur limite seulement le dessin.")
    elif algo == "Réseau de neurones":
        hid = st.text_input("Couches cachées (ex : 64,32)", "64,32", key="sup_hid")
        act = st.selectbox("Fonction d'activation", ["relu", "tanh", "logistic"], key="sup_act")
        it = st.slider("Itérations max", 100, 2000, 500, 100, key="sup_it")
        lr = st.select_slider("Learning rate", [0.0001, 0.001, 0.01, 0.1], value=0.001, key="sup_lr")
        max_h = st.slider("Couches cachées affichées dans le dessin", 1, 6, 2, key="sup_maxh")
    elif algo == "Linéaire simple":
        simple_feat = st.selectbox("Attribut unique", feats, key="sup_simple_feat")

    # ---------- 3. Lancement ----------
    if st.button("🚀 Lancer l'apprentissage", key="sup_run", type="primary"):
        try:
            # ===== CLASSIFICATION =====
            if mode == "Classification":
                if algo == "KNN":
                    model = Pipeline([("prep", build_prep(num_cols, cat_cols, scale=SC)),
                                      ("m", KNeighborsClassifier(n_neighbors=min(k, len(X_tr)), metric=metric))])
                    model.fit(X_tr, y_tr)
                elif algo == "Naive Bayes":
                    model = MixedNaiveBayes(num_cols, cat_cols, alpha).fit(X_tr, y_tr)
                elif algo == "C4.5":
                    model = C45(num_cols, cat_cols, None, ms).fit(X_tr, y_tr)
                elif algo == "CART":
                    model = Pipeline([("prep", build_prep(num_cols, cat_cols, scale=False)),
                                      ("m", DecisionTreeClassifier(criterion="gini", max_depth=None,
                                                                   min_samples_leaf=msl, random_state=0))])
                    model.fit(X_tr, y_tr)
                else:  # Réseau de neurones
                    layers = tuple(int(v) for v in hid.replace(" ", "").split(",") if v)
                    model = Pipeline([("prep", build_prep(num_cols, cat_cols, scale=SC)),
                                      ("m", MLPClassifier(hidden_layer_sizes=layers, activation=act, max_iter=it,
                                                          learning_rate_init=lr, random_state=0))])
                    model.fit(X_tr, y_tr)

                y_pred = model.predict(X_te)
                m = eval_clf(y_te.values, y_pred)
                train_acc = accuracy_score(y_tr, model.predict(X_tr))

                st.success(f"✅ {algo} — Accuracy test : **{m['Accuracy']:.3f}** (train : {train_acc:.3f})")
                st.dataframe(pd.DataFrame([m]), use_container_width=True)
                show_confusion(y_te.values, y_pred)

                if algo == "C4.5":
                    depth, n_nodes, n_leaves = tree_stats(model.tree_)
                    st.markdown(f"#### 🌳 Arbre C4.5 appris (dessin : {show_d} niveaux max)")
                    a, b, c = st.columns(3)
                    a.metric("📏 Profondeur de l'arbre", depth)
                    b.metric("🔵 Nombre de nœuds", n_nodes)
                    c.metric("🍃 Nombre de feuilles", n_leaves)
                    fig_t = plot_c45(model.tree_, show_d)
                    st.pyplot(fig_t, use_container_width=False)
                    _png_download(fig_t, "arbre_c45.png", "sup_dl_c45")
                    with st.expander("📄 Voir l'arbre en texte"):
                        st.code(model.to_text(), language="text")
                elif algo == "CART":
                    prep, tree = model.named_steps["prep"], model.named_steps["m"]
                    names = prep.get_feature_names_out()
                    st.markdown(f"#### 🌳 Arbre CART appris (dessin : {show_d} niveaux max)")
                    a, b, c = st.columns(3)
                    a.metric("📏 Profondeur de l'arbre", tree.get_depth())
                    b.metric("🔵 Nombre de nœuds", tree.tree_.node_count)
                    c.metric("🍃 Nombre de feuilles", tree.get_n_leaves())
                    fig = plot_cart_full(tree, names, [str(c) for c in tree.classes_], show_d)
                    st.pyplot(fig, use_container_width=False)
                    _png_download(fig, "arbre_cart.png", "sup_dl_cart")
                    imp = pd.Series(tree.feature_importances_, index=names).sort_values(ascending=False).head(10)
                    st.markdown("#### 📌 Importance des attributs")
                    st.bar_chart(imp)
                elif algo == "Réseau de neurones":
                    fig, ax = plt.subplots(figsize=(6, 3))
                    ax.plot(model.named_steps["m"].loss_curve_)
                    ax.set_xlabel("Itération")
                    ax.set_ylabel("Loss")
                    ax.set_title("Courbe de loss (rétropropagation)")
                    st.pyplot(fig)
                    mlp, pre = model.named_steps["m"], model.named_steps["prep"]
                    in_names = list(pre.get_feature_names_out())
                    out_names = ([f"P({mlp.classes_[1]})"] if mlp.n_outputs_ == 1
                                 else [str(c) for c in mlp.classes_])
                    st.markdown("#### 🧠 Architecture du réseau de neurones")
                    st.pyplot(plot_mlp(mlp, in_names, out_names, max_hidden=max_h))
                    st.dataframe(layers_table(mlp, len(in_names)), use_container_width=True, hide_index=True)

            # ===== RÉGRESSION =====
            else:
                use = [simple_feat] if algo == "Linéaire simple" else feats
                n_u, c_u = split_cols(d, use)
                Xtr_u, Xte_u = X_tr[use], X_te[use]
                if algo in ("Linéaire simple", "Linéaire multiple"):
                    model = Pipeline([("prep", build_prep(n_u, c_u, scale=False)), ("m", LinearRegression())])
                else:
                    layers = tuple(int(v) for v in hid.replace(" ", "").split(",") if v)
                    reg = Pipeline([("prep", build_prep(n_u, c_u, scale=SC)),
                                    ("m", MLPRegressor(hidden_layer_sizes=layers, activation=act, max_iter=it,
                                                       learning_rate_init=lr, random_state=0))])
                    model = TransformedTargetRegressor(regressor=reg, transformer=StandardScaler())
                model.fit(Xtr_u, y_tr)
                y_pred = model.predict(Xte_u)
                m = eval_reg(y_te.values, y_pred)
                r2_train = r2_score(y_tr, model.predict(Xtr_u))

                st.success(f"✅ {algo} — R² test : **{m['R²']:.3f}** (train : {r2_train:.3f})")
                st.dataframe(pd.DataFrame([m]), use_container_width=True)

                if algo in ("Linéaire simple", "Linéaire multiple"):
                    names = model.named_steps["prep"].get_feature_names_out()
                    coefs = np.ravel(model.named_steps["m"].coef_)
                    st.markdown("#### 📐 Équation / coefficients")
                    st.write(f"Intercept (β₀) = **{float(np.ravel(model.named_steps['m'].intercept_)[0]):.4f}**")
                    st.dataframe(pd.DataFrame({"Attribut": names, "Coefficient": coefs.round(4)}),
                                 use_container_width=True)

                fig, ax = plt.subplots(figsize=(6, 4))
                if algo == "Linéaire simple" and n_u:
                    xs = Xte_u[simple_feat].values
                    order = np.argsort(xs)
                    ax.scatter(xs, y_te.values, alpha=0.6, label="Réel")
                    ax.plot(xs[order], y_pred[order], color="red", label="Droite de régression")
                    ax.set_xlabel(simple_feat)
                    ax.set_ylabel(target)
                    ax.legend()
                else:
                    ax.scatter(y_te.values, y_pred, alpha=0.6)
                    lo, hi = min(y_te.min(), y_pred.min()), max(y_te.max(), y_pred.max())
                    ax.plot([lo, hi], [lo, hi], "r--")
                    ax.set_xlabel("Valeur réelle")
                    ax.set_ylabel("Valeur prédite")
                    ax.set_title("Réel vs Prédit")
                st.pyplot(fig)

                if algo == "Réseau de neurones":
                    pipe = model.regressor_
                    mlp, pre = pipe.named_steps["m"], pipe.named_steps["prep"]
                    in_names = list(pre.get_feature_names_out())
                    st.markdown("#### 🧠 Architecture du réseau de neurones")
                    st.pyplot(plot_mlp(mlp, in_names, [str(target)], max_hidden=max_h))
                    st.dataframe(layers_table(mlp, len(in_names)), use_container_width=True, hide_index=True)

            # ---- sauvegarde pour la comparaison ----
            st.session_state.setdefault("sup_results", {})
            st.session_state.sup_results[(mode, algo, target)] = {"Algorithme": algo, **m}

        except Exception as e:
            st.error(f"❌ Erreur pendant l'apprentissage : {e}")

    # ---------- 4. Comparaison ----------
    st.markdown("---")
    st.subheader("📊 Comparaison des modèles testés")
    res = [v for (mo, al, ta), v in st.session_state.get("sup_results", {}).items()
           if mo == mode and ta == target]
    if not res:
        st.warning("⚠️ Aucun modèle lancé pour cette tâche et cette cible.")
    else:
        rdf = pd.DataFrame(res)
        st.dataframe(rdf, use_container_width=True)
        metric_col = "Accuracy" if mode == "Classification" else "R²"
        fig, ax = plt.subplots(figsize=(7, 3.5))
        bars = ax.bar(rdf["Algorithme"], rdf[metric_col], color="#1976d2")
        ax.set_ylabel(metric_col)
        ax.set_title(f"Comparaison ({metric_col})")
        for b, v in zip(bars, rdf[metric_col]):
            ax.text(b.get_x() + b.get_width() / 2, max(v, 0) + 0.01, f"{v:.3f}", ha="center")
        plt.xticks(rotation=20)
        st.pyplot(fig)
        best = rdf.loc[rdf[metric_col].idxmax()]
        st.success(f"🏆 Meilleur modèle : **{best['Algorithme']}** ({metric_col} = {best[metric_col]:.3f})")
        if st.button("🗑️ Réinitialiser la comparaison", key="sup_reset"):
            st.session_state.sup_results = {}
            st.rerun()
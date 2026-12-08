"""
prepro_sup.py — Panneau « Analyser le prétraitement » de l'onglet Apprentissage supervisé.

Adapté de preprocessing.py (classification) et étendu à la régression.
Étapes : chargement -> nettoyage de la cible -> conversion texte->nombre -> colonnes inutiles
         -> doublons -> encodage de la cible -> séparation train/test -> valeurs manquantes
         -> One-Hot -> normalisation -> vérifications finales.

Le prétraitement est appris sur le TRAIN uniquement puis appliqué au TEST.
Le résultat est enregistré dans st.session_state["sup_prep"] pour les algorithmes.
"""
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

NUM_STRATS = ["Médiane", "Moyenne", "Zéro", "Supprimer les lignes"]
CAT_STRATS = ["Mode (valeur la plus fréquente)", "Valeur « Inconnu »", "Supprimer les lignes"]
SCALERS = ["Automatique (par colonne)", "StandardScaler", "MinMaxScaler", "RobustScaler", "Aucune"]
SEED = 42


def _is_num(s):
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def _fmt(v):
    return f"{v:.3g}" if isinstance(v, (int, float, np.floating, np.integer)) else str(v)


def run_prep(raw, mode, target, feats, test_size, opts):
    """Exécute tout le prétraitement. Retourne (résultat, rapport).
    rapport = liste d'étapes {"title", "summary", "items":[("text"|"df"|"warn", contenu)]}.
    Lève ValueError avec un message clair si les données sont inutilisables."""
    report = []

    def step(title, summary, items):
        report.append({"title": title, "summary": summary, "items": items})

    df = raw[feats + [target]].copy()
    df = df.replace([np.inf, -np.inf], np.nan)
    df.columns = [str(c).strip() for c in df.columns]
    feats = [str(c).strip() for c in feats]
    target = str(target).strip()

    # ---------- 1. Chargement ----------
    n_nan = int(df[feats].isna().sum().sum())
    step("1. Chargement",
         f"{df.shape[0]} lignes × {df.shape[1]} colonnes, {n_nan} valeur(s) manquante(s) dans les attributs",
         [("text", f"Tâche : **{mode}** | Cible : **{target}** | Attributs : **{len(feats)}**"),
          ("text", f"Dimensions : **{df.shape[0]} lignes × {df.shape[1]} colonnes** | "
                   f"Valeurs manquantes dans les attributs : **{n_nan}**")])

    # ---------- 2. Nettoyage de la cible ----------
    n_sans_cible = int(df[target].isna().sum())
    df = df.dropna(subset=[target]).copy()
    if mode == "Régression":
        conv = pd.to_numeric(df[target], errors="coerce")
        n_bad = int(conv.isna().sum())
        df = df[conv.notna()].copy()
        df[target] = conv[conv.notna()].astype(float)
        n_sans_cible += n_bad
    elif not _is_num(df[target]):
        df[target] = df[target].astype(str).str.strip()
    if df.empty:
        raise ValueError("Aucune ligne ne possède une valeur cible valide.")
    step("2. Nettoyage de la cible",
         f"{n_sans_cible} ligne(s) sans cible valide supprimée(s)",
         [("text", "Une ligne sans valeur cible ne peut pas servir à apprendre : elle est supprimée."),
          ("text", f"Lignes supprimées : **{n_sans_cible}** | Lignes restantes : **{len(df)}**")])

    # ---------- 3. Conversion texte -> nombre ----------
    converted = []
    if opts["convert_text"]:
        for col in feats:
            if _is_num(df[col]) or pd.api.types.is_bool_dtype(df[col]):
                continue
            s = df[col].astype("string").str.strip().str.replace(",", ".", regex=False)
            s = s.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
            conv = pd.to_numeric(s, errors="coerce")
            n_non_null = int(df[col].notna().sum())
            if n_non_null > 0 and conv.notna().sum() >= 0.9 * n_non_null:
                df[col] = conv.astype(float)
                converted.append(col)
    step("3. Conversion texte → nombre",
         f"{len(converted)} colonne(s) convertie(s)" if opts["convert_text"] else "désactivée",
         [("text", "Une colonne écrite en texte (ex. « 12,5 ») est convertie en nombre si au moins 90 % "
                   "de ses valeurs sont convertibles."),
          ("text", "Colonnes converties : " + (", ".join(converted) if converted else "aucune"))])

    # ---------- 4. Colonnes inutiles ----------
    useless = []
    for col in feats:
        nun = df[col].nunique(dropna=True)
        if nun <= 1:
            useless.append((col, "constante"))
        elif df[col].isna().mean() > opts["max_missing"]:
            useless.append((col, f"> {opts['max_missing']:.0%} de valeurs manquantes"))
        elif nun == len(df) and (not _is_num(df[col]) or pd.api.types.is_integer_dtype(df[col])):
            useless.append((col, "identifiant (valeurs toutes différentes)"))
    items = [("text", "Sont détectées : colonnes constantes, colonnes avec trop de valeurs manquantes "
                      "et colonnes « identifiant » (toutes les valeurs sont différentes).")]
    if useless:
        items.append(("df", pd.DataFrame(useless, columns=["Colonne", "Raison"])))
    if opts["drop_useless"] and useless:
        df = df.drop(columns=[c for c, _ in useless])
        feats = [c for c in feats if c not in {c2 for c2, _ in useless}]
        items.append(("text", "➡️ Ces colonnes ont été **supprimées**."))
    elif useless:
        items.append(("warn", "Détectées mais conservées (suppression désactivée)."))
    else:
        items.append(("text", "Aucune colonne inutile détectée."))
    if not feats:
        raise ValueError("Aucun attribut exploitable après nettoyage.")
    step("4. Colonnes inutiles",
         (f"{len(useless)} détectée(s), {'supprimée(s)' if opts['drop_useless'] else 'conservée(s)'}"
          if useless else "aucune"), items)

    # ---------- 5. Doublons ----------
    n_avant = len(df)
    if opts["drop_dups"]:
        df = df.drop_duplicates().reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)
    n_dup = n_avant - len(df)
    if len(df) < 10:
        raise ValueError("Pas assez de lignes après nettoyage (minimum 10).")
    step("5. Doublons",
         f"{n_dup} doublon(s) supprimé(s)" if opts["drop_dups"] else "désactivée",
         [("text", "Deux lignes identiques (attributs + cible) faussent l'apprentissage et le test."),
          ("text", f"Doublons supprimés : **{n_dup}** | Lignes après nettoyage : **{len(df)}**")])

    # ---------- 6. Encodage / vérification de la cible ----------
    if mode == "Classification":
        if _is_num(df[target]):
            classes = sorted(df[target].unique())
        else:
            classes = sorted(df[target].unique(), key=str)
        mapping = {str(c): i for i, c in enumerate(classes)}
        df[target] = df[target].astype(str)
        rep = df[target].value_counts().rename("Effectif").reset_index()
        rep.columns = ["Classe", "Effectif"]
        rep["Code"] = [mapping[c] for c in rep["Classe"]]
        rep = rep.sort_values("Code").reset_index(drop=True)
        items = [("text", "Les classes sont codées par des entiers (A→0, B→1, …). Les modèles gardent "
                          "les étiquettes d'origine pour que les résultats restent lisibles."),
                 ("df", rep)]
        if len(classes) > 20:
            items.append(("warn", "Plus de 20 valeurs différentes dans la cible : vérifiez qu'il s'agit bien "
                                  "d'une classification (sinon choisissez la Régression)."))
        step("6. Encodage de la cible", f"{len(classes)} classe(s)", items)
    else:
        classes, mapping = None, None
        desc = df[target].describe().round(3).to_frame().T
        step("6. Cible numérique", "régression : pas d'encodage",
             [("text", "La cible est numérique : elle n'est pas encodée."), ("df", desc)])

    # ---------- 7. Séparation train / test ----------
    X = df[feats].copy()
    y = df[target].copy()
    for c in feats:   # bool -> texte ; texte : NaN conservés pour l'imputation
        if pd.api.types.is_bool_dtype(X[c]):
            X[c] = X[c].astype(str)
        elif not _is_num(X[c]):
            X[c] = X[c].where(X[c].isna(), X[c].astype(str))
    strat, strat_msg = None, "non (régression)"
    if mode == "Classification":
        counts = y.value_counts()
        n_test = int(np.ceil(len(y) * test_size))
        if len(counts) >= 2 and counts.min() >= 2 and n_test >= len(counts) and len(y) - n_test >= len(counts):
            strat, strat_msg = y, "oui"
        else:
            strat_msg = "non (une classe a moins de 2 exemples ou le test est trop petit)"
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=SEED, stratify=strat)
    X_tr, X_te = X_tr.copy(), X_te.copy()
    num_cols = [c for c in feats if _is_num(X_tr[c])]
    cat_cols = [c for c in feats if c not in num_cols]
    step("7. Séparation train / test",
         f"train {len(X_tr)} | test {len(X_te)}",
         [("text", "La séparation se fait **avant** les transformations : tout est appris sur le train "
                   "puis appliqué au test (pas de fuite d'information)."),
          ("text", f"Entraînement : **{len(X_tr)}** lignes | Test : **{len(X_te)}** lignes | "
                   f"Stratification : **{strat_msg}** | graine : {SEED}"),
          ("text", f"🔢 Numériques ({len(num_cols)}) : {', '.join(num_cols) or '—'}  \n"
                   f"🔤 Nominaux ({len(cat_cols)}) : {', '.join(cat_cols) or '—'}")])

    # ---------- 8. Valeurs manquantes ----------
    miss = pd.concat([X_tr, X_te]).isna().sum()
    miss_df = pd.DataFrame({"Manquantes": miss[miss > 0].astype(int)})
    miss_df["% du total"] = (miss_df["Manquantes"] / (len(X_tr) + len(X_te)) * 100).round(1)
    miss_df["Type"] = ["numérique" if c in num_cols else "nominal" for c in miss_df.index]
    n_before = len(X_tr) + len(X_te)

    num_strat, cat_strat = opts["num_strat"], opts["cat_strat"]
    drop_tr = pd.Series(False, index=X_tr.index)
    drop_te = pd.Series(False, index=X_te.index)
    if num_strat == "Supprimer les lignes" and num_cols:
        drop_tr |= X_tr[num_cols].isna().any(axis=1)
        drop_te |= X_te[num_cols].isna().any(axis=1)
    if cat_strat == "Supprimer les lignes" and cat_cols:
        drop_tr |= X_tr[cat_cols].isna().any(axis=1)
        drop_te |= X_te[cat_cols].isna().any(axis=1)
    X_tr, y_tr = X_tr[~drop_tr], y_tr[~drop_tr]
    X_te, y_te = X_te[~drop_te], y_te[~drop_te]

    fills = {}
    for col in num_cols:
        if num_strat == "Médiane":
            v = X_tr[col].median()
        elif num_strat == "Moyenne":
            v = X_tr[col].mean()
        elif num_strat == "Zéro":
            v = 0.0
        else:
            v = None
        if v is not None:
            v = 0.0 if pd.isna(v) else float(v)
            X_tr[col] = X_tr[col].fillna(v)
            X_te[col] = X_te[col].fillna(v)
            if miss.get(col, 0) > 0:
                fills[col] = f"{num_strat.lower()} = {_fmt(v)}"
    for col in cat_cols:
        if cat_strat.startswith("Mode"):
            modes = X_tr[col].mode(dropna=True)
            v = str(modes.iloc[0]) if not modes.empty else "Inconnu"
        elif cat_strat.startswith("Valeur"):
            v = "Inconnu"
        else:
            v = None
        if v is not None:
            X_tr[col] = X_tr[col].fillna(v)
            X_te[col] = X_te[col].fillna(v)
            if miss.get(col, 0) > 0:
                fills[col] = f"remplacé par « {v} »"
        X_tr[col] = X_tr[col].astype(str)
        X_te[col] = X_te[col].astype(str)
    n_removed = n_before - (len(X_tr) + len(X_te))
    if X_tr.isna().any().any() or X_te.isna().any().any():
        raise ValueError("Des valeurs manquantes persistent après le traitement choisi.")
    if len(X_tr) < 5 or len(X_te) < 2:
        raise ValueError("Pas assez de lignes après suppression des valeurs manquantes.")
    items = [("text", f"Numériques → **{num_strat}** | Nominaux → **{cat_strat}** "
                      "(les valeurs de remplacement sont calculées sur le train).")]
    if len(miss_df):
        items.append(("df", miss_df))
    else:
        items.append(("text", "Aucune valeur manquante."))
    if fills:
        items.append(("df", pd.DataFrame({"Colonne": list(fills), "Traitement": list(fills.values())})))
    if n_removed:
        items.append(("text", f"Lignes supprimées : **{n_removed}**"))
    step("8. Valeurs manquantes",
         f"{int(miss.sum())} manquante(s) traitée(s)" + (f", {n_removed} ligne(s) supprimée(s)" if n_removed else ""),
         items)

    # ---------- 9. One-Hot ----------
    oh_rows = []
    total_dummies = 0
    for c in cat_cols:
        k = int(X_tr[c].nunique())
        oh_rows.append({"Attribut nominal": c, "Valeurs distinctes": k, "Colonnes binaires créées": k})
        total_dummies += k
    items = [("text", "Les attributs nominaux sont encodés en One-Hot (une colonne 0/1 par valeur) pour KNN, CART, "
                      "réseau de neurones et régression linéaire. **Naive Bayes et C4.5 gardent les valeurs "
                      "nominales telles quelles.**")]
    if oh_rows:
        items.append(("df", pd.DataFrame(oh_rows)))
        prev = pd.get_dummies(X_tr[cat_cols], dtype=float)
        items.append(("text", f"Aperçu du One-Hot (train) — {prev.shape[1]} colonnes au total, "
                              f"{len(num_cols) + prev.shape[1]} attributs numériques après encodage :"))
        items.append(("df", prev.iloc[:5, :12]))
        if any(r["Valeurs distinctes"] > 30 for r in oh_rows):
            items.append(("warn", "Un attribut nominal a plus de 30 valeurs : le One-Hot crée beaucoup de colonnes."))
    else:
        items.append(("text", "Aucun attribut nominal."))
    step("9. Encodage One-Hot",
         f"{len(cat_cols)} attribut(s) nominal(aux) → {total_dummies} colonne(s) binaire(s)", items)

    # ---------- 10. Normalisation ----------
    method = opts["scaler"]
    scale_cols = opts.get("scale_cols")
    if scale_cols is None:
        scale_set = set(num_cols)
    else:
        scale_set = {str(c).strip() for c in scale_cols} & set(num_cols)
    Xs_tr, Xs_te = X_tr.copy(), X_te.copy()
    scalers, scaler_objs, rows = {}, {}, []
    for col in num_cols:
        s = X_tr[col]
        out_ratio, skew = np.nan, np.nan
        if col not in scale_set:
            name = "non sélectionnée (inchangée)"
        elif s.nunique() <= 1:
            name = "aucune (constante)"
        elif method == "Aucune":
            name = "aucune"
        elif method.startswith("Automatique"):
            if s.nunique() <= 2 or (s.min() >= 0 and s.max() <= 1):
                name = "aucune (binaire ou déjà dans [0,1])"
            else:
                q1, q3 = s.quantile(0.25), s.quantile(0.75)
                iqr = q3 - q1
                out_ratio = 0.0 if iqr == 0 else float(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).mean())
                skew = float(s.skew())
                if out_ratio > 0.05:
                    name = "RobustScaler"
                elif abs(skew) < 0.5:
                    name = "StandardScaler"
                else:
                    name = "MinMaxScaler"
        else:
            name = method
        if name in ("StandardScaler", "MinMaxScaler", "RobustScaler"):
            sc = {"StandardScaler": StandardScaler, "MinMaxScaler": MinMaxScaler, "RobustScaler": RobustScaler}[name]()
            Xs_tr[[col]] = sc.fit_transform(X_tr[[col]])
            Xs_te[[col]] = sc.transform(X_te[[col]])
            scalers[col] = name
            scaler_objs[col] = sc
        rows.append({"Colonne": col, "Normaliseur": name,
                     "Outliers": "" if np.isnan(out_ratio) else f"{out_ratio:.1%}",
                     "Skewness": "" if np.isnan(skew) else f"{skew:+.2f}",
                     "Avant (min → max)": f"{s.min():.3g} → {s.max():.3g}",
                     "Après (min → max)": f"{Xs_tr[col].min():.3g} → {Xs_tr[col].max():.3g}"})
    items = [("text", f"Méthode choisie : **{method}** — appris sur le train, appliqué au test.  \n"
                      f"Colonnes normalisées : **{len(scalers)}** sur {len(num_cols)} numérique(s) "
                      f"({', '.join(scalers) or 'aucune'}).  \n"
                      "Ce prétraitement est **enregistré** et utilisé par **tous les algorithmes** choisis ensuite "
                      "(KNN, Naive Bayes, C4.5, CART, réseau de neurones, régressions).")]
    if rows:
        items.append(("df", pd.DataFrame(rows)))
    else:
        items.append(("text", "Aucun attribut numérique à normaliser."))
    step("10. Normalisation", f"{method} — {len(scalers)} colonne(s) transformée(s)", items)

    # ---------- 11. Vérifications finales ----------
    for name, frame in (("X_train", X_tr), ("X_test", X_te), ("X_train normalisé", Xs_tr), ("X_test normalisé", Xs_te)):
        if frame.isna().any().any():
            raise ValueError(f"Des valeurs manquantes persistent dans {name}.")
    step("11. Vérifications finales",
         f"train {X_tr.shape} | test {X_te.shape}, aucune valeur manquante",
         [("text", f"X_train : {X_tr.shape} | X_test : {X_te.shape} | y_train : {y_tr.shape} | "
                   f"y_test : {y_te.shape}  \nAucune valeur manquante restante ✔"),
          ("text", "Aperçu des 5 premières lignes d'entraînement (après prétraitement, normalisé) :"),
          ("df", Xs_tr.head())])

    res = {"X_train": X_tr, "X_test": X_te, "y_train": y_tr, "y_test": y_te,
           "X_train_scaled": Xs_tr, "X_test_scaled": Xs_te,
           "num_cols": num_cols, "cat_cols": cat_cols, "feats": list(X_tr.columns),
           "scalers": scalers, "scaler_objs": scaler_objs, "classes": mapping, "opts": dict(opts), "mode": mode, "target": target}
    return res, report


def _signature(raw, mode, target, feats, test_size, opts):
    fp = int(pd.util.hash_pandas_object(raw[feats + [target]], index=False).sum() % (2 ** 61))
    return (fp, raw.shape, mode, target, tuple(feats), float(test_size), tuple(sorted(opts.items())))


def _render_report(report):
    st.dataframe(pd.DataFrame({"Étape": [r["title"] for r in report],
                               "Résultat": [r["summary"] for r in report]}),
                 use_container_width=True, hide_index=True)
    for r in report:
        with st.expander(f"{r['title']} — {r['summary']}"):
            for kind, content in r["items"]:
                if kind == "text":
                    st.markdown(content)
                elif kind == "warn":
                    st.warning(content)
                else:
                    st.dataframe(content, use_container_width=True)


def _scalable_candidates(raw, feats, convert_text):
    """Colonnes que l'on peut normaliser : numériques, ou texte convertible en nombre (≥ 90 %)."""
    out = []
    for c in feats:
        s = raw[c]
        if pd.api.types.is_bool_dtype(s):
            continue
        if _is_num(s):
            out.append(c)
        elif convert_text:
            t = s.astype("string").str.strip().str.replace(",", ".", regex=False)
            t = t.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
            conv = pd.to_numeric(t, errors="coerce")
            nn = int(s.notna().sum())
            if nn > 0 and conv.notna().sum() >= 0.9 * nn:
                out.append(c)
    return out


def render_prep_panel(raw, mode, target, feats, test_size):
    """Affiche les choix + le bouton « Analyser ». Retourne le résultat enregistré (à jour) ou None."""
    st.markdown("#### 🧪 Prétraitement personnalisé")
    st.caption("Choisissez vos traitements puis cliquez sur « Analyser le prétraitement » : toutes les étapes "
               "s'affichent et le résultat est enregistré : il sera appliqué à tous les algorithmes ci-dessous.")
    c1, c2 = st.columns(2)
    num_strat = c1.selectbox("Valeurs manquantes — attributs numériques", NUM_STRATS, key="pp_num")
    cat_strat = c2.selectbox("Valeurs manquantes — attributs nominaux", CAT_STRATS, key="pp_cat")
    c3, c4, c5 = st.columns(3)
    convert_text = c3.checkbox("Convertir les colonnes « texte » numériques", value=True, key="pp_conv")
    drop_dups = c4.checkbox("Supprimer les doublons", value=True, key="pp_dups")
    drop_useless = c5.checkbox("Supprimer les colonnes inutiles", value=True, key="pp_useless")
    scaler = st.selectbox("Normalisation des attributs numériques", SCALERS, key="pp_scaler")
    scale_cols = ()
    if scaler != "Aucune":
        cands = _scalable_candidates(raw, feats, convert_text)
        ck = f"pp_scale_cols_{target}"
        if ck in st.session_state:   # évite une erreur si la liste des colonnes a changé
            st.session_state[ck] = [c for c in st.session_state[ck] if c in cands]
        kw = {} if ck in st.session_state else {"default": cands}
        chosen = st.multiselect("📏 Colonnes à normaliser (les autres restent inchangées)", cands, key=ck, **kw)
        scale_cols = tuple(sorted(chosen))
        if not scale_cols:
            st.warning("⚠️ Aucune colonne sélectionnée : aucune normalisation ne sera appliquée.")
    max_missing = 0.5
    if drop_useless:
        max_missing = st.slider("Seuil de valeurs manquantes pour supprimer une colonne", 0.1, 0.9, 0.5, 0.05,
                                key="pp_maxmiss")
    opts = {"num_strat": num_strat, "cat_strat": cat_strat, "scaler": scaler, "scale_cols": scale_cols, "convert_text": convert_text,
            "drop_dups": drop_dups, "drop_useless": drop_useless, "max_missing": float(max_missing)}
    sig = _signature(raw, mode, target, feats, test_size, opts)

    if st.button("🔍 Analyser le prétraitement", key="pp_run", type="primary"):
        try:
            res, report = run_prep(raw, mode, target, feats, test_size, opts)
            res["sig"] = sig
            st.session_state["sup_prep"] = res
            st.session_state["sup_prep_report"] = report
        except ValueError as e:
            st.session_state.pop("sup_prep", None)
            st.session_state.pop("sup_prep_report", None)
            st.error(f"❌ Prétraitement impossible : {e}")
            return None

    saved = st.session_state.get("sup_prep")
    report = st.session_state.get("sup_prep_report")
    if saved is None:
        st.info("👆 Cliquez sur « Analyser le prétraitement » pour continuer.")
        return None
    if saved["sig"] != sig:
        st.warning("⚠️ Les options, la cible, les attributs ou les données ont changé depuis la dernière analyse : "
                   "cliquez à nouveau sur « Analyser le prétraitement ».")
        return None
    _render_report(report)
    st.success("✅ Prétraitement enregistré : TOUS les algorithmes ci-dessous utilisent ces données "
               f"({len(saved['X_train'])} lignes d'entraînement, {len(saved['X_test'])} de test).")
    return saved
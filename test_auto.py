import time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, r2_score
from supervise import MixedNaiveBayes, C45, build_prep, split_cols

CLF = [("test_titanic.csv", "survived"), ("test_penguins.csv", "species"),
       ("test_gros_classif_20000.csv", "classe"), ("test_stress.csv", "classe")]
REG = [("test_tips.csv", "tip"), ("test_mpg.csv", "mpg"), ("test_diabetes.csv", "target"),
       ("test_diamonds_8000.csv", "price"), ("test_gros_regression_10000.csv", "y")]

def prepare(path, target, clf):
    df = pd.read_csv(path)
    feats = [c for c in df.columns if c != target]
    d = df[feats + [target]].replace([np.inf, -np.inf], np.nan).dropna()
    num, cat = split_cols(d, feats)
    X = d[feats].copy()
    for c in cat:
        X[c] = X[c].astype(str)
    y = d[target].astype(str) if clf else d[target].astype(float)
    strat = y if clf and y.value_counts().min() >= 2 else None
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42, stratify=strat)
    return feats, num, cat, Xtr, Xte, ytr, yte

def run(name, fn):
    t = time.time()
    try:
        score = fn()
        print(f"   OK      {name:<22} score={score:.3f}  ({time.time()-t:.1f}s)")
    except Exception as e:
        print(f"   ERREUR  {name:<22} {type(e).__name__}: {str(e)[:150]}")

print("========== CLASSIFICATION ==========")
for path, target in CLF:
    feats, num, cat, Xtr, Xte, ytr, yte = prepare(path, target, True)
    base = yte.value_counts(normalize=True).max()
    print(f"\n{path}  (cible={target}, {len(Xtr)} lignes train, num={len(num)}, nom={len(cat)}, "
          f"référence 'toujours la classe majoritaire' = {base:.3f})")
    models = {
        "KNN": lambda: Pipeline([("p", build_prep(num, cat)), ("m", KNeighborsClassifier(5))]).fit(Xtr, ytr),
        "Naive Bayes": lambda: MixedNaiveBayes(num, cat, 1.0).fit(Xtr, ytr),
        "C4.5": lambda: C45(num, cat, 5, 2).fit(Xtr, ytr),
        "CART": lambda: Pipeline([("p", build_prep(num, cat, scale=False)),
                                  ("m", DecisionTreeClassifier(max_depth=5, random_state=0))]).fit(Xtr, ytr),
        "Reseau de neurones": lambda: Pipeline([("p", build_prep(num, cat)),
                                  ("m", MLPClassifier((64, 32), max_iter=500, random_state=0))]).fit(Xtr, ytr),
    }
    for name, make in models.items():
        run(name, lambda: accuracy_score(yte, make().predict(Xte)))

print("\n========== REGRESSION ==========")
for path, target in REG:
    feats, num, cat, Xtr, Xte, ytr, yte = prepare(path, target, False)
    print(f"\n{path}  (cible={target}, {len(Xtr)} lignes train, num={len(num)}, nom={len(cat)})")

    def lin(use):
        n, c = split_cols(Xtr, use)
        m = Pipeline([("p", build_prep(n, c, scale=False)), ("m", LinearRegression())]).fit(Xtr[use], ytr)
        return r2_score(yte, m.predict(Xte[use]))
    def nn():
        reg = Pipeline([("p", build_prep(num, cat)), ("m", MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, random_state=0))])
        m = TransformedTargetRegressor(regressor=reg, transformer=StandardScaler()).fit(Xtr, ytr)
        return r2_score(yte, m.predict(Xte))

    if num:
        run(f"Lin. simple ({num[0]})", lambda: lin([num[0]]))
    if cat:
        run(f"Lin. simple ({cat[0]})", lambda: lin([cat[0]]))
    run("Lineaire multiple", lambda: lin(feats))
    run("Reseau de neurones", nn)
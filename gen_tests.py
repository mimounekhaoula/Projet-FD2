import numpy as np, pandas as pd, seaborn as sns
from sklearn.datasets import load_diabetes, make_classification, make_regression

rng = np.random.default_rng(0)
def cible_en_dernier(df, t): return df[[c for c in df.columns if c != t] + [t]]

# --- Petits datasets réels (mixtes) ---
t = sns.load_dataset("titanic").drop(columns=["deck","alive","embark_town","class","who","adult_male"]).dropna()
cible_en_dernier(t, "survived").to_csv("test_titanic.csv", index=False)

p = sns.load_dataset("penguins").dropna()
cible_en_dernier(p, "species").to_csv("test_penguins.csv", index=False)

tips = sns.load_dataset("tips")
cible_en_dernier(tips, "tip").to_csv("test_tips.csv", index=False)

mpg = sns.load_dataset("mpg").dropna().drop(columns=["name"])
cible_en_dernier(mpg, "mpg").to_csv("test_mpg.csv", index=False)

d = load_diabetes(as_frame=True).frame
d.to_csv("test_diabetes.csv", index=False)

# --- Gros datasets ---
diam = sns.load_dataset("diamonds").sample(8000, random_state=0)
cible_en_dernier(diam, "price").to_csv("test_diamonds_8000.csv", index=False)

X, y = make_classification(n_samples=20000, n_features=10, n_informative=6, n_classes=3, random_state=0)
big = pd.DataFrame(X, columns=[f"x{i}" for i in range(10)])
big["niveau"] = pd.cut(big["x0"], 4, labels=["bas","moyen","haut","tres_haut"]).astype(str)
big["ville"] = rng.choice(["Alger","Oran","Blida","Setif","Annaba"], len(big))
big["bool"] = rng.choice([True, False], len(big))
big["classe"] = y
big.to_csv("test_gros_classif_20000.csv", index=False)

Xr, yr = make_regression(n_samples=10000, n_features=8, noise=10, random_state=0)
reg = pd.DataFrame(Xr, columns=[f"x{i}" for i in range(8)])
reg["groupe"] = rng.choice(["A","B","C"], len(reg))
reg["y"] = yr + reg["groupe"].map({"A": 0, "B": 50, "C": -50})
reg.to_csv("test_gros_regression_10000.csv", index=False)

# --- Test de stress : cas piégeux ---
n = 3000
s = pd.DataFrame(rng.normal(size=(n, 5)), columns=[f"n{i}" for i in range(5)])
s["id_client"] = [f"C{i:05d}" for i in range(n)]      # 3000 valeurs distinctes
s["constante"] = 1                                      # colonne constante
s["couleur"] = rng.choice(["rouge","bleu","vert"], n)
s["classe"] = np.where(s["n0"] + rng.normal(size=n) > 0, "A", "B")
s.loc[0, "classe"] = "Z"                                # classe à 1 seul exemple
s.to_csv("test_stress.csv", index=False)
print("OK")
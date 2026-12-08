"""reseau_neurones.py — Dessin de l'architecture d'un réseau de neurones (MLP scikit-learn)."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def _shown_indices(n, max_show):
    """Indices de neurones dessinés : tous si n <= max_show, sinon début + fin (avec « ⋮ » au milieu)."""
    if n <= max_show:
        return list(range(n)), False
    h = max_show // 2
    return list(range(h)) + list(range(n - h, n)), True


def layers_table(mlp, n_in):
    sizes = [n_in] + [w.shape[1] for w in mlp.coefs_]
    rows = []
    for i, s in enumerate(sizes):
        if i == 0:
            nom, act, params = "Entrée", "—", 0
        else:
            last = i == len(sizes) - 1
            nom = "Sortie" if last else f"Cachée {i}"
            act = mlp.out_activation_ if last else mlp.activation
            params = mlp.coefs_[i - 1].size + mlp.intercepts_[i - 1].size
        rows.append({"Couche": nom, "Neurones": s, "Activation": act, "Paramètres (poids + biais)": params})
    return pd.DataFrame(rows)


def plot_mlp(mlp, input_names, output_names, max_show=12, max_hidden=2):
    """Dessine le réseau : entrée + sortie + au plus `max_hidden` couches cachées (début et fin),
    les couches masquées sont résumées par « ⋯ ». Connexions colorées selon le poids appris
    (rouge = positif, bleu = négatif, épaisseur = |poids|). Une couche de plus de `max_show`
    neurones est abrégée (début … fin)."""
    sizes = [mlp.coefs_[0].shape[0]] + [w.shape[1] for w in mlp.coefs_]
    L = len(sizes)
    hidden = list(range(1, L - 1))
    if len(hidden) > max_hidden:
        a = (max_hidden + 1) // 2
        b = max_hidden - a
        keep = hidden[:a] + (hidden[-b:] if b > 0 else [])
    else:
        keep = hidden
    layers = [0] + keep + [L - 1]            # indices réels des couches dessinées
    n = len(layers)
    shown = {l: _shown_indices(sizes[l], max_show) for l in layers}
    slots = max(len(ix) + (1 if cut else 0) for ix, cut in shown.values())

    pos = {}
    for l in layers:
        ix, cut = shown[l]
        n_slots = len(ix) + (1 if cut else 0)
        off = (slots - n_slots) / 2
        ys = np.linspace(slots - 1 - off, off, n_slots) if n_slots > 1 else np.array([(slots - 1) / 2])
        if cut:
            h = len(ix) // 2
            pos[l] = {"y": list(ys[:h]) + list(ys[h + 1:]), "gap": ys[h]}
        else:
            pos[l] = {"y": list(ys), "gap": None}

    fig, ax = plt.subplots(figsize=(max(8, 2.8 * n + 3), max(5, 0.5 * slots + 2.5)))
    ax.axis("off")

    for k in range(n - 1):
        la, lb = layers[k], layers[k + 1]
        if lb == la + 1:                                   # couches voisines : poids réels
            W = mlp.coefs_[la]
            ia, ib = shown[la][0], shown[lb][0]
            sub = W[np.ix_(ia, ib)]
            mx = np.abs(sub).max() or 1.0
            for a_, ya in enumerate(pos[la]["y"]):
                for b_, yb in enumerate(pos[lb]["y"]):
                    w = sub[a_, b_]
                    ax.plot([k, k + 1], [ya, yb], color="#d32f2f" if w >= 0 else "#1976d2",
                            alpha=0.12 + 0.6 * abs(w) / mx, lw=0.3 + 1.6 * abs(w) / mx, zorder=1)
        else:                                              # couches masquées entre les deux
            ym = -0.4
            ax.plot([k + 0.12, k + 0.88], [ym, ym], color="#888", ls="--", lw=1.5, zorder=1)
            nb = lb - la - 1
            ax.text(k + 0.5, ym + 0.25, f"⋯ {nb} couche(s)\ncachée(s) masquée(s) ⋯",
                    ha="center", va="bottom", fontsize=8, color="#555", zorder=4)

    colors = {l: ("#fff59d" if l == 0 else "#ffcc80" if l == L - 1 else "#a5d6a7") for l in layers}
    for k, l in enumerate(layers):
        ix, cut = shown[l]
        ax.scatter([k] * len(ix), pos[l]["y"], s=330, c=colors[l], edgecolors="#444", zorder=3)
        if cut:
            ax.text(k, pos[l]["gap"], "⋮", ha="center", va="center", fontsize=16, zorder=3)
        if l == 0:
            for i, y in zip(ix, pos[l]["y"]):
                nm = str(input_names[i]) if i < len(input_names) else f"x{i}"
                ax.text(k - 0.12, y, nm[:22], ha="right", va="center", fontsize=7)
            title = f"Entrée\n{sizes[l]} neurone(s)"
        elif l == L - 1:
            for i, y in zip(ix, pos[l]["y"]):
                nm = str(output_names[i]) if i < len(output_names) else f"y{i}"
                ax.text(k + 0.12, y, nm[:22], ha="left", va="center", fontsize=8)
            title = f"Sortie\n{sizes[l]} neurone(s)\n({mlp.out_activation_})"
        else:
            title = f"Cachée {l}\n{sizes[l]} neurone(s)\n({mlp.activation})"
        ax.text(k, slots - 0.2 + 0.9, title, ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.legend(handles=[Line2D([0], [0], color="#d32f2f", lw=2, label="poids positif"),
                       Line2D([0], [0], color="#1976d2", lw=2, label="poids négatif")],
              loc="lower center", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.04))
    ax.set_xlim(-1.6, n - 1 + 1.6)
    ax.set_ylim(-1, slots + 1.8)
    plt.tight_layout()
    return fig
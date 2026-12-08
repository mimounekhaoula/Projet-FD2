import matplotlib.pyplot as plt
from matplotlib.patches import Patch


def tree_stats(tree):
    """Profondeur (nb d'arêtes du plus long chemin), nb de nœuds, nb de feuilles d'un arbre C4.5."""
    if tree["leaf"]:
        return 0, 1, 1
    depth, nodes, leaves = 0, 1, 0
    for ch in tree["children"].values():
        d, n, l = tree_stats(ch)
        depth, nodes, leaves = max(depth, d + 1), nodes + n, leaves + l
    return depth, nodes, leaves


def _fig_size(n_leaves, depth):
    w = min(160, max(8, 2.4 * n_leaves))
    h = min(80, 2.3 * (depth + 1))
    dpi = int(max(30, min(100, 30000 / max(w, h))))   # reste sous la limite d'image de matplotlib
    return w, h, dpi


def plot_c45(tree, max_display_depth=None):
    """Dessine l'arbre C4.5. max_display_depth=None -> arbre COMPLET."""
    if max_display_depth is None:
        max_display_depth = 10 ** 9
    found = set()

    def _collect(node):
        found.add(str(node["cls"]))
        if not node["leaf"]:
            for ch in node["children"].values():
                _collect(ch)

    _collect(tree)
    classes = sorted(found)
    cmap = plt.cm.Pastel2
    color = {c: cmap(i % 8) for i, c in enumerate(classes)}

    pos, counter = {}, [0]

    def _layout(node, depth):
        collapsed = (not node["leaf"]) and depth >= max_display_depth
        if node["leaf"] or collapsed:
            x = counter[0]
            counter[0] += 1
        else:
            xs = [_layout(ch, depth + 1) for ch in node["children"].values()]
            x = (min(xs) + max(xs)) / 2
        pos[id(node)] = (x, -depth)
        return x

    _layout(tree, 0)
    n_leaves = counter[0]
    depth_shown = -min(y for _, y in pos.values())

    w, h, dpi = _fig_size(n_leaves, depth_shown)
    fig, ax = plt.subplots(figsize=(w, h), dpi=dpi)
    ax.axis("off")

    def _draw(node, depth):
        x, y = pos[id(node)]
        collapsed = (not node["leaf"]) and depth >= max_display_depth
        if collapsed:
            txt, face = f"(...)\nn = {node['n']}", "#e0e0e0"
        elif node["leaf"]:
            txt, face = f"Classe = {node['cls']}\nn = {node['n']}", color[str(node["cls"])]
        else:
            head = f"{node['attr']} ≤ {node['thr']:.3g} ?" if "thr" in node else f"{node['attr']} ?"
            txt = f"{head}\ngain ratio = {node['gain_ratio']:.3f}\nn = {node['n']}"
            face = color[str(node["cls"])]
        if not collapsed and not node["leaf"]:
            for key, ch in node["children"].items():
                cx, cy = pos[id(ch)]
                ax.plot([x, cx], [y, cy], color="gray", lw=1, zorder=1)
                if "thr" in node:
                    lab = ("≤ " if key == "<=" else "> ") + f"{node['thr']:.3g}"
                else:
                    lab = str(key)
                ax.text((x + cx) / 2, (y + cy) / 2, lab, ha="center", va="center", fontsize=8,
                        zorder=2, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
                _draw(ch, depth + 1)
        ax.text(x, y, txt, ha="center", va="center", fontsize=9, zorder=3,
                bbox=dict(boxstyle="round,pad=0.4", fc=face, ec="#555555"))

    _draw(tree, 0)

    ax.set_xlim(-0.8, max(n_leaves - 0.2, 1))
    ax.set_ylim(-depth_shown - 0.6, 0.6)
    ax.legend(handles=[Patch(fc=color[c], ec="#555555", label=c) for c in classes],
              title="Classe majoritaire", loc="upper left", fontsize=8)
    plt.tight_layout()
    return fig


def plot_cart_full(tree, feature_names, class_names, max_display_depth=None):
    """Dessine l'arbre CART (sklearn) ; max_display_depth=None -> complet."""
    from sklearn.tree import plot_tree
    depth, n_leaves = tree.get_depth(), tree.get_n_leaves()
    if max_display_depth is not None and max_display_depth < depth:
        depth = max_display_depth
        n_leaves = min(n_leaves, 2 ** max_display_depth)
    w, h, dpi = _fig_size(n_leaves, depth)
    fig, ax = plt.subplots(figsize=(w, h), dpi=dpi)
    fs = 9 if n_leaves <= 40 else (7 if n_leaves <= 150 else 5)
    plot_tree(tree, feature_names=list(feature_names), class_names=class_names,
              filled=True, impurity=True, fontsize=fs, max_depth=max_display_depth, ax=ax)
    plt.tight_layout()
    return fig
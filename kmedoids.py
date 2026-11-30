"""kmedoids.py — KMedoids (PAM, itération de Voronoi) sans dépendance à scikit-learn-extra."""
import numpy as np
from sklearn.metrics import pairwise_distances


class KMedoids:
    def __init__(self, n_clusters=3, random_state=None, max_iter=300, metric="euclidean"):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.max_iter = max_iter
        self.metric = metric

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        n, k = len(X), self.n_clusters
        D = pairwise_distances(X, metric=self.metric)
        rng = np.random.default_rng(self.random_state)

        # Initialisation de type k-means++ (medoids éloignés les uns des autres)
        medoids = [int(rng.integers(n))]
        while len(medoids) < k:
            d2 = D[:, medoids].min(axis=1) ** 2
            if d2.sum() == 0:
                cand = [i for i in range(n) if i not in medoids]
                medoids.append(int(rng.choice(cand)))
            else:
                medoids.append(int(rng.choice(n, p=d2 / d2.sum())))
        medoids = np.array(medoids)

        for _ in range(self.max_iter):
            labels = D[:, medoids].argmin(axis=1)
            new = medoids.copy()
            for j in range(k):
                idx = np.where(labels == j)[0]
                if len(idx) == 0:
                    continue
                # nouveau medoid = point du cluster qui minimise la somme des distances
                new[j] = idx[D[np.ix_(idx, idx)].sum(axis=1).argmin()]
            if np.array_equal(new, medoids):
                break
            medoids = new

        self.medoid_indices_ = medoids
        self.cluster_centers_ = X[medoids]
        self.labels_ = D[:, medoids].argmin(axis=1)
        self.inertia_ = D[np.arange(n), medoids[self.labels_]].sum()
        return self

    def fit_predict(self, X):
        return self.fit(X).labels_
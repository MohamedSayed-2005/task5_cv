"""
eigenfaces.py - PCA / eigenface recognition (Turk & Pentland, 1991), written from scratch on numpy.

Training
    1. mean face  m = average of the N training vectors
    2. A = X - m                                   (N x D, D = number of pixels, usually N << D)
    3. snapshot trick: eigen-decompose the small N x N matrix  L = A A^T / N   instead of the D x D covariance
       If L v = lambda v   then   u = A^T v / ||A^T v||   is an eigenvector of the covariance with the same lambda.
    4. keep the top K eigenfaces u_1..u_K (K chosen to retain a fraction of the total variance)

Recognition
    project a (preprocessed) face:  w = U^T (x - m)
    identity = label of the nearest training face in K-dimensional space (Euclidean distance)
    distance too large -> "unknown person"

The only linear-algebra primitive used is numpy.linalg.eigh (symmetric eigen-solver) for the small N x N matrix.
"""
import numpy as np


class EigenfaceModel:
    def __init__(self, variance=0.95, max_components=None):
        self.variance = variance
        self.max_components = max_components
        self.mean = None          # (D,)
        self.components = None    # (K, D) rows are eigenfaces
        self.eigvals = None       # (K_all,) all eigenvalues, descending
        self.gallery = None       # (N, K) projections of the training faces
        self.labels = None        # (N,) person index per gallery row
        self.size = None          # (H, W) of one face

    # ------------------------------------------------------------------ training
    def fit(self, X, y, size):
        X = np.asarray(X, dtype=np.float64)
        n, d = X.shape
        self.size = tuple(size)
        self.mean = X.mean(axis=0)
        A = X - self.mean
        L = (A @ A.T) / n                                  # N x N surrogate matrix
        vals, vecs = np.linalg.eigh(L)                     # ascending order
        order = np.argsort(vals)[::-1]
        vals, vecs = vals[order], vecs[:, order]
        keep = vals > vals[0] * 1e-10                      # drop numerically-zero directions (rank <= N-1)
        vals, vecs = vals[keep], vecs[:, keep]
        U = A.T @ vecs                                     # D x m  (un-normalised eigenfaces)
        U /= np.linalg.norm(U, axis=0, keepdims=True)
        self.eigvals = vals
        ratio = np.cumsum(vals) / vals.sum()
        k = int(np.searchsorted(ratio, self.variance) + 1)
        if self.max_components:
            k = min(k, self.max_components)
        k = max(1, min(k, U.shape[1]))
        self.components = U[:, :k].T.copy()
        self.labels = np.asarray(y)
        self.people = np.unique(self.labels)
        self.gallery = self.project(X)
        return self

    @property
    def k(self):
        return self.components.shape[0]

    def variance_ratio(self):
        """Cumulative fraction of variance explained by the first k eigenfaces, k = 1..len(eigvals)."""
        return (np.cumsum(self.eigvals) / self.eigvals.sum())

    # ------------------------------------------------------------------ projection
    def project(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        return (X - self.mean) @ self.components.T

    def reconstruct(self, w):
        return self.mean + np.asarray(w) @ self.components

    def distance_from_face_space(self, x):
        """DFFS: how much of the face is NOT explained by the eigenfaces (a face-ness measure)."""
        x = np.asarray(x, dtype=np.float64) - self.mean
        w = self.components @ x
        return float(np.linalg.norm(x - self.components.T @ w))

    # ------------------------------------------------------------------ recognition
    def person_distances(self, x):
        """
        Distance from one face vector to the closest gallery face of every person.
        Returns (dist_per_person (P,), nearest_gallery_index_per_person (P,)).
        """
        w = self.project(x)[0]
        d = np.linalg.norm(self.gallery - w, axis=1)
        people = self.people
        best = np.full(len(people), np.inf)
        arg = np.zeros(len(people), dtype=int)
        for j, p in enumerate(people):
            idx = np.flatnonzero(self.labels == p)
            if len(idx):
                m = idx[np.argmin(d[idx])]
                best[j], arg[j] = d[m], m
        return best, arg

    def predict(self, x, threshold=None, top=3):
        """
        Identify one face vector. Returns dict:
          label (person index or -1 if rejected), distance (to the best match), matches [(person, dist, gallery_idx)...]
        """
        dist, arg = self.person_distances(x)
        order = np.argsort(dist)[:top]
        matches = [(int(self.people[j]), float(dist[j]), int(arg[j])) for j in order]
        best_person, best_d = matches[0][0], matches[0][1]
        known = threshold is None or best_d <= threshold
        return {"label": best_person if known else -1, "person": best_person, "distance": best_d,
                "known": bool(known), "matches": matches}

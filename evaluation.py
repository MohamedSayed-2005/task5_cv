"""
evaluation.py - recognition accuracy and ROC curve, from scratch.

Protocol (face verification on the test split)
    For every test face and every person, score = distance to that person's closest training face.
      genuine   score: the person is the true identity of the test face     (smaller = better)
      impostor  score: the person is somebody else                          (should be larger)
    Accept "this is person p" when score <= t. Sweeping t gives
      TPR(t) = fraction of genuine scores accepted        FPR(t) = fraction of impostor scores accepted
    The ROC curve plots TPR against FPR; AUC is the area under it (trapezoid rule).
Identification accuracy (rank-1) = test faces whose closest person is the true one.
"""
import numpy as np


def score_matrix(model, X_test):
    """(T, P) distance from each test face to the closest training face of each person."""
    W = model.project(X_test)                                                    # T x K
    G = model.gallery                                                            # N x K
    d2 = (W ** 2).sum(1)[:, None] + (G ** 2).sum(1)[None, :] - 2 * W @ G.T      # T x N
    D = np.sqrt(np.maximum(d2, 0))
    out = np.full((len(W), len(model.people)), np.inf)
    for j, p in enumerate(model.people):
        out[:, j] = D[:, model.labels == p].min(axis=1)
    return out


def roc_curve(genuine, impostor):
    """Return (fpr, tpr, thresholds) sweeping every distinct score, starting at (0, 0) and ending at (1, 1)."""
    genuine, impostor = np.sort(genuine), np.sort(impostor)
    thr = np.unique(np.concatenate([genuine, impostor]))
    thr = np.concatenate([[thr[0] - 1e-9], thr])
    tpr = np.searchsorted(genuine, thr, side="right") / len(genuine)
    fpr = np.searchsorted(impostor, thr, side="right") / len(impostor)
    return fpr, tpr, thr


def auc(fpr, tpr):
    return float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2))


def genuine_impostor(model, X, y):
    """Genuine and impostor distance scores (see module docstring) for any labelled set."""
    S = score_matrix(model, X)
    people = list(model.people)
    true_col = np.array([people.index(t) for t in y])
    genuine = S[np.arange(len(S)), true_col]
    mask = np.ones_like(S, dtype=bool)
    mask[np.arange(len(S)), true_col] = False
    return S, true_col, genuine, S[mask]


def choose_threshold(model, X_val, y_val):
    """
    Pick the decision threshold on the VALIDATION set only: the distance where false-accept and false-reject rates
    are equal (equal error rate). The test set is never looked at here.
    Returns {"threshold", "eer", "max_distance"}.
    """
    S, _, genuine, impostor = genuine_impostor(model, X_val, y_val)
    fpr, tpr, thr = roc_curve(genuine, impostor)
    i = int(np.argmin(np.abs(fpr - (1 - tpr))))
    return {"threshold": float(thr[i]), "eer": float((fpr[i] + 1 - tpr[i]) / 2),
            "max_distance": float(np.percentile(S[np.isfinite(S)], 99))}


def evaluate(model, X_test, y_test, threshold=None):
    """
    Final test-set report. `threshold` must come from choose_threshold on the VALIDATION set; it is applied
    unchanged to the test scores ("operating point"). ROC / AUC / EER describe the test scores themselves and are
    not used to pick anything.
    """
    S, true_col, genuine, impostor = genuine_impostor(model, X_test, y_test)
    fpr, tpr, thr = roc_curve(genuine, impostor)
    fnr = 1 - tpr
    eer_i = int(np.argmin(np.abs(fpr - fnr)))
    pred = S.argmin(axis=1)
    P = S.shape[1]
    confusion = np.zeros((P, P), dtype=int)                 # rows = true person, columns = predicted person
    np.add.at(confusion, (true_col, pred), 1)
    out = {
        "accuracy": float((pred == true_col).mean()),
        "auc": auc(fpr, tpr),
        "eer": float((fpr[eer_i] + fnr[eer_i]) / 2),
        "fpr": fpr, "tpr": tpr, "thresholds": thr,
        "n_genuine": int(len(genuine)), "n_impostor": int(len(impostor)),
        "genuine": genuine, "impostor": impostor,
        "confusion": confusion, "people": [int(p) for p in model.people],
        "predictions": pred, "true": true_col,
        "operating": None,
    }
    if threshold is not None:
        out["operating"] = {"threshold": float(threshold),
                            "tpr": float((genuine <= threshold).mean()),     # genuine faces accepted
                            "fpr": float((impostor <= threshold).mean())}    # impostor faces wrongly accepted
    return out

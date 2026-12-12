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


def _match_boxes(truth, dets, thr=0.5):
    """One-to-one matching of detections to ground-truth boxes by IoU (greedy, highest IoU first).
    truth/dets: lists of (y,x,h,w). Returns (pairs [(truth_i, det_j)], unmatched_dets)."""
    from detection import iou
    cand = sorted(((iou(t, d), i, j) for i, t in enumerate(truth) for j, d in enumerate(dets)), reverse=True)
    used_t, used_d, pairs = set(), set(), []
    for v, i, j in cand:
        if v < thr:
            break
        if i not in used_t and j not in used_d:
            pairs.append((i, j))
            used_t.add(i)
            used_d.add(j)
    return pairs, [j for j in range(len(dets)) if j not in used_d]


def evaluate_end_to_end(detector, model, ds, threshold, n_scenes=30, n_empty=10, seed=0):
    """
    Whole system on photos it has never seen: held-out TEST faces are pasted on random backgrounds (scene
    generator = detection.make_scene; the detector and the gallery only ever saw training faces).
    For each scene: detect -> crop -> preprocess -> eigenface match, then compare with the ground truth.
      detection recall / precision : one-to-one box matching at IoU >= 0.5
      identification accuracy      : among faces that were detected, the right person was returned (and not "unknown")
      end-to-end accuracy          : correct identity / ALL ground-truth faces (a missed face counts as wrong)
      id accuracy with true boxes  : same scenes, but cropped with the ground-truth box (no detector, no
                                     threshold): shows how much accuracy is lost to the pasted-scene look itself
    n_empty extra scenes contain no face at all and measure false alarms per image.
    """
    from detection import make_scene
    from pipeline import recognize_image
    rng = np.random.default_rng(seed)
    pool = [int(i) for i in ds.test_idx]
    faces = [ds.image(i) for i in pool]
    from preprocessing import preprocess_face
    gt = tp = fp = id_ok = id_unknown = oracle_ok = 0
    for _ in range(n_scenes):
        scene, boxes, ids = make_scene(faces, rng, n_faces=int(rng.integers(1, 4)), height_range=(50, 130), return_ids=True)
        r = recognize_image(scene.astype(np.uint8), detector, model, ds, threshold, mode="full")
        dets = [(f["y"], f["x"], f["h"], f["w"]) for f in r["faces"]]
        pairs, extra = _match_boxes(boxes, dets)
        gt += len(boxes)
        g = scene.astype(np.uint8)
        for (y, x, h, w), i in zip(boxes, ids):                  # same scene, perfect (ground-truth) boxes
            _, v = preprocess_face(g[y:y + h, x:x + w], size=ds.size, equalize=ds.equalize)
            oracle_ok += int(model.predict(v)["person"] == int(ds.y[pool[i]]))
        tp += len(pairs)
        fp += len(extra)
        for i, j in pairs:
            f = r["faces"][j]
            true_person = int(ds.y[pool[ids[i]]])
            id_ok += int(f["known"] and f["person"] == true_person)
            id_unknown += int(not f["known"])
    empty_fp = 0
    for _ in range(n_empty):
        scene, _b = make_scene(faces, rng, n_faces=0)
        empty_fp += len(recognize_image(scene.astype(np.uint8), detector, model, ds, threshold, mode="full")["faces"])
    return {
        "n_scenes": n_scenes, "n_faces": gt, "detected": tp, "false_alarms": fp,
        "recall": tp / max(gt, 1), "precision": tp / max(tp + fp, 1),
        "id_accuracy_of_detected": id_ok / max(tp, 1), "rejected_as_unknown": id_unknown,
        "end_to_end_accuracy": id_ok / max(gt, 1),
        "id_accuracy_with_true_boxes": oracle_ok / max(gt, 1),
        "n_empty_scenes": n_empty, "false_alarms_per_empty_scene": empty_fp / max(n_empty, 1),
    }


def downsample_curve(fpr, tpr, n=200):
    """Keep at most n evenly spaced points (JSON payload size)."""
    if len(fpr) <= n:
        return fpr, tpr
    idx = np.unique(np.linspace(0, len(fpr) - 1, n).astype(int))
    return fpr[idx], tpr[idx]

"""
pipeline.py - the whole system in one function:

    photo -> SCRFD finds the faces -> square box -> eyes levelled + cropped -> same preprocessing as training
          -> project on the eigenfaces (PCA) -> nearest person in the gallery (or "unknown" if too far)
"""
from detector import align_crop
from preprocessing import preprocess_face


def analyze(rgb, detector, model, ds, threshold=None, top=3):
    """rgb: (H, W, 3) uint8. Returns a list of faces: square box (x, y, size), detector score, who it is, distances."""
    out = []
    for f in detector.detect(rgb):
        crop = align_crop(rgb, f, 160)
        _, vec = preprocess_face(crop, size=ds.size, equalize=ds.equalize)
        r = model.predict(vec, threshold=threshold, top=top)
        out.append({
            "x": f["x"], "y": f["y"], "size": f["size"], "score": f["score"],
            "crop": crop, "known": r["known"], "person": r["person"],
            "label": ds.names[r["person"]], "distance": r["distance"],
            "matches": [(ds.names[p], d, int(ds.train_idx[g])) for p, d, g in r["matches"]],
        })
    return out

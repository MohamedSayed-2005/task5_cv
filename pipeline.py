"""
pipeline.py - the full system in one function, shared by the website and by the end-to-end evaluation.

    image -> [detect faces] -> crop -> same preprocessing as training -> project on eigenfaces -> nearest person

Two explicit modes (no silent fallback):
    "full"     the image is a normal photo: faces must be DETECTED first. No face found -> empty result.
    "cropped"  the image already is one face (e.g. an ORL picture): detection is skipped.
"""
import numpy as np

from preprocessing import preprocess_face


def _crop(img, x, y, w, h):
    H, W = img.shape[:2]
    x0, y0 = int(max(0, round(x))), int(max(0, round(y)))
    x1, y1 = int(min(W, round(x + w))), int(min(H, round(y + h)))
    return (x0, y0, x1 - x0, y1 - y0) if x1 - x0 > 4 and y1 - y0 > 4 else None


def refine_box(img, box, model, ds, shifts=(-0.08, -0.04, 0.0, 0.04, 0.08), scales=(0.93, 1.0, 1.07)):
    """
    Eigenface alignment: nudge the detected box by small shifts / scales and keep the crop that fits face space
    best (smallest distance-from-face-space, which does not depend on who the person is).
    """
    best, best_d = box, np.inf
    cx, cy = box["x"] + box["w"] / 2, box["y"] + box["h"] / 2
    for s in scales:
        w, h = box["w"] * s, box["h"] * s
        for dy in shifts:
            for dx in shifts:
                c = _crop(img, cx + dx * box["w"] - w / 2, cy + dy * box["h"] - h / 2, w, h)
                if c is None:
                    continue
                x, y, cw, ch = c
                _, v = preprocess_face(img[y:y + ch, x:x + cw], size=ds.size, equalize=ds.equalize)
                dist = model.distance_from_face_space(v)
                if dist < best_d:
                    best, best_d = {**box, "x": x, "y": y, "w": cw, "h": ch}, dist
    return best


def recognize_image(img, detector, model, ds, threshold=None, mode="full", top=3, refine=True):
    """
    img: (H, W) gray or (H, W, 3/4) uint8. Returns {"faces": [...], "skin_used": bool, "mode": mode}.
    Every face: x, y, w, h, score, person (index), label (name), distance, known, matches [(person, dist, gallery_row)].
    """
    H, W = img.shape[:2]
    skin_used = False
    if mode == "cropped":
        boxes = [{"x": 0, "y": 0, "w": W, "h": H, "score": 1.0}]
    elif mode == "full":
        found = detector.detect(img)
        boxes, skin_used = found["faces"], found["skin_used"]
    else:
        raise ValueError("mode must be 'full' or 'cropped'")
    faces = []
    for b in boxes:
        if mode == "full" and refine:
            b = refine_box(img, b, model, ds)
        crop = img[b["y"]:b["y"] + b["h"], b["x"]:b["x"] + b["w"]]
        _, vec = preprocess_face(crop, size=ds.size, equalize=ds.equalize)
        r = model.predict(vec, threshold=threshold, top=top)
        faces.append({**b, "person": r["person"], "label": ds.names[r["person"]], "distance": r["distance"],
                      "known": r["known"], "matches": r["matches"]})
    return {"faces": faces, "skin_used": skin_used, "mode": mode}

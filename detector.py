"""
detector.py - face detection with a READY-MADE library: SCRFD through InsightFace.

    FaceDetector().detect(rgb)  ->  [{"x","y","size","score","kps"}, ...]   (square boxes, biggest face first)
    align_crop(rgb, face, out)  ->  square, eye-levelled crop of that face (this is what the PCA model sees)

SCRFD ("buffalo_sc" pack, det_500m) is downloaded automatically by InsightFace the first time (about 15 MB).
Use MODEL = "buffalo_l" for the bigger/more accurate det_10g (about 280 MB), nothing else changes.
"""
import cv2
import numpy as np

MODEL = "buffalo_sc"
MARGIN = 1.15          # the drawn square is 15% larger than SCRFD's tight box, so hair/chin are inside


class FaceDetector:
    def __init__(self, model=MODEL, det_size=(640, 640), det_thresh=0.5):
        from insightface.app import FaceAnalysis      # imported here so the rest of the project works without it
        self.app = FaceAnalysis(name=model, allowed_modules=["detection"], providers=["CPUExecutionProvider"])
        self.app.prepare(ctx_id=-1, det_size=det_size, det_thresh=det_thresh)

    def detect(self, rgb, min_score=0.5):
        """rgb: (H, W, 3) uint8. Returns square boxes sorted by size (largest first)."""
        bgr = cv2.cvtColor(np.ascontiguousarray(rgb[..., :3]), cv2.COLOR_RGB2BGR)
        out = self._detect(bgr, min_score, 0, 0)
        if not out:                      # tight face crops (e.g. ORL): SCRFD needs some border, so pad and retry
            py, px = bgr.shape[0] // 2, bgr.shape[1] // 2
            padded = cv2.copyMakeBorder(bgr, py, py, px, px, cv2.BORDER_CONSTANT)
            out = self._detect(padded, min_score, px, py)
        return sorted(out, key=lambda d: -d["size"])

    def _detect(self, bgr, min_score, dx, dy):
        """Run SCRFD; (dx, dy) is the added border, removed from the returned coordinates."""
        out = []
        for f in self.app.get(bgr):
            if float(f.det_score) < min_score:
                continue
            x0, y0, x1, y1 = [float(v) for v in f.bbox]
            side = max(x1 - x0, y1 - y0) * MARGIN
            cx, cy = (x0 + x1) / 2 - dx, (y0 + y1) / 2 - dy
            out.append({"x": cx - side / 2, "y": cy - side / 2, "size": side, "score": float(f.det_score),
                        "kps": np.asarray(f.kps, dtype=np.float64) - (dx, dy)})
        return out


def align_crop(rgb, face, out=160):
    """
    Level the eyes (rotate about the eye midpoint, so the face stands upright), then cut the square box and resize it.
    Pure geometry on top of the detector's 5 landmarks; the box itself is the one drawn on screen.
    """
    h, w = rgb.shape[:2]
    left, right = face["kps"][0], face["kps"][1]                 # SCRFD order: left eye, right eye, nose, mouth x2
    angle = np.degrees(np.arctan2(right[1] - left[1], right[0] - left[0]))
    mid = (left + right) / 2
    M = cv2.getRotationMatrix2D((float(mid[0]), float(mid[1])), float(angle), 1.0)
    rot = cv2.warpAffine(rgb, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    cx, cy = face["x"] + face["size"] / 2, face["y"] + face["size"] / 2
    cx, cy = (M @ np.array([cx, cy, 1.0]))                         # where the box centre ended up after rotating
    s = face["size"]
    src = np.float32([[cx - s / 2, cy - s / 2], [cx + s / 2, cy - s / 2], [cx - s / 2, cy + s / 2]])
    dst = np.float32([[0, 0], [out, 0], [0, out]])
    return cv2.warpAffine(rot, cv2.getAffineTransform(src, dst), (out, out), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
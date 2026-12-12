"""
detection.py - face detection from scratch (no OpenCV).

Method: "face detection in PCA space" (lecture, slide on detection) + sliding window.

  Training (FaceDetector.fit)
    * Build synthetic training scenes: the dataset's training faces are pasted at random sizes/positions onto
      random textured backgrounds. Windows that cover a face are positives; windows that do not are negatives.
    * Every window is resized to a small fixed size and standardised (zero mean, unit variance) so brightness and
      contrast do not matter.
    * PCA ("face space") is fitted on the positive windows. Each window is described by its projection
      coefficients plus its distance from face space (DFFS).
    * A logistic-regression classifier on those features separates face from non-face (Newton / IRLS, written here).
    * Hard-negative mining: the detector is run on face-free scenes and its false alarms are added as negatives,
      then the classifier is re-trained.

  Detection (FaceDetector.detect)
    * Image pyramid x sliding window (vectorised with strided views), score every window,
      then non-maximum suppression. For colour images a rule-based skin-colour mask (YCbCr) rejects boxes that
      contain almost no skin.

Limits to be honest about: it is trained on the faces it is given (frontal, tightly cropped such as ORL), so it
works best on frontal faces of similar appearance; it is not a general-purpose detector for crowds or profiles.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from eigenfaces import EigenfaceModel
from preprocessing import box_blur, equalize_hist, resize_bilinear, to_grayscale

DET_H = 36  # window height used by the detector (width follows the face aspect ratio)


# ============================================================================ geometry helpers
def iou(a, b):
    """Boxes are (y, x, h, w)."""
    y0, x0 = max(a[0], b[0]), max(a[1], b[1])
    y1, x1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0.0, y1 - y0) * max(0.0, x1 - x0)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def nms(boxes, scores, iou_thr=0.3, contain_thr=0.6):
    """Greedy non-maximum suppression; also drops boxes mostly contained in a better one."""
    order = np.argsort(scores)[::-1]
    keep = []
    for i in order:
        ok = True
        for j in keep:
            a, b = boxes[i], boxes[j]
            y0, x0 = max(a[0], b[0]), max(a[1], b[1])
            y1, x1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
            inter = max(0.0, y1 - y0) * max(0.0, x1 - x0)
            if iou(a, b) > iou_thr or inter / (min(a[2] * a[3], b[2] * b[3]) + 1e-9) > contain_thr:
                ok = False
                break
        if ok:
            keep.append(i)
    return keep


def crop_resize(img, y, x, h, w, out_h, out_w, _cache=None):
    """Bilinear sample of the (possibly fractional, possibly out-of-image) window (y,x,h,w) into out_h x out_w."""
    r = max(h / out_h, w / out_w)
    if r > 1.5:
        k = int(round(r)) | 1
        if _cache is not None:
            if k not in _cache:
                _cache[k] = box_blur(img, k)
            img = _cache[k]
        else:
            img = box_blur(img, k)
    H, W = img.shape
    ys = np.clip(y + (np.arange(out_h) + 0.5) * h / out_h - 0.5, 0, H - 1)
    xs = np.clip(x + (np.arange(out_w) + 0.5) * w / out_w - 0.5, 0, W - 1)
    y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
    y1, x1 = np.minimum(y0 + 1, H - 1), np.minimum(x0 + 1, W - 1)
    wy, wx = (ys - y0)[:, None], (xs - x0)[None, :]
    top = img[np.ix_(y0, x0)] * (1 - wx) + img[np.ix_(y0, x1)] * wx
    bot = img[np.ix_(y1, x0)] * (1 - wx) + img[np.ix_(y1, x1)] * wx
    return top * (1 - wy) + bot * wy


def standardize_rows(W, min_std=1e-3):
    """Per-window zero mean / unit variance. Returns (z, std)."""
    W = W.astype(np.float32, copy=False)
    mu = W.mean(axis=1, keepdims=True)
    sd = W.std(axis=1, keepdims=True)
    return (W - mu) / np.maximum(sd, min_std), sd[:, 0]


# ============================================================================ skin colour
def skin_mask(rgb):
    """Rule-based skin pixels in YCbCr (Chai & Ngan style thresholds). rgb: (H,W,3+) -> bool mask."""
    a = np.asarray(rgb[..., :3], dtype=np.float64)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return (cb >= 77) & (cb <= 127) & (cr >= 133) & (cr <= 173) & (y > 40)


def is_color(rgba, tol=6.0):
    a = np.asarray(rgba[..., :3], dtype=np.float64)
    return float(np.abs(a[..., 0] - a[..., 1]).mean() + np.abs(a[..., 1] - a[..., 2]).mean()) > tol


# ============================================================================ synthetic scenes
def _smooth_noise(rng, h, w):
    out = np.zeros((h, w))
    for s, amp in ((6, 0.5), (16, 1.0), (48, 1.4)):
        g = rng.normal(size=(h // s + 2, w // s + 2))
        out += resize_bilinear(g, h, w) * amp
    out = (out - out.mean()) / (out.std() + 1e-9)
    return out


def make_background(rng, h, w):
    bg = rng.uniform(50, 200) + _smooth_noise(rng, h, w) * rng.uniform(10, 45)
    yy, xx = np.mgrid[0:h, 0:w]
    for _ in range(rng.integers(0, 6)):                       # random rectangles / ellipses create edges
        cy, cx = rng.uniform(0, h), rng.uniform(0, w)
        ry, rx = rng.uniform(8, h / 2), rng.uniform(8, w / 2)
        val = rng.uniform(20, 235)
        if rng.random() < 0.5:
            m = (np.abs(yy - cy) < ry) & (np.abs(xx - cx) < rx)
        else:
            m = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 < 1
        bg[m] = val + _smooth_noise(rng, h, w)[m] * 6
    return bg + rng.normal(0, rng.uniform(0, 5), (h, w))


def make_scene(faces, rng, shape=(220, 260), n_faces=None, height_range=(40, 130), return_ids=False):
    """Paste faces (list of (H,W) arrays) onto a random background.
    Returns (image float, boxes [(y,x,h,w)]); with return_ids=True also the index into `faces` of every box."""
    H, W = shape
    img = make_background(rng, H, W)
    boxes, ids = [], []
    n_faces = rng.integers(0, 4) if n_faces is None else n_faces
    for _ in range(n_faces):
        fid = int(rng.integers(len(faces)))
        f = faces[fid].astype(np.float64)
        if rng.random() < 0.5:
            f = f[:, ::-1]
        h = int(rng.integers(height_range[0], min(height_range[1], H - 4) + 1))
        w = max(8, int(round(h * f.shape[1] / f.shape[0])))
        for _try in range(15):
            y, x = int(rng.integers(0, H - h + 1)), int(rng.integers(0, W - w + 1))
            if all(iou((y, x, h, w), b) < 0.02 for b in boxes):
                break
        else:
            continue
        patch = resize_bilinear(f, h, w) * rng.uniform(0.8, 1.2) + rng.uniform(-20, 20)
        yy, xx = np.mgrid[0:h, 0:w]
        edge = np.minimum(np.minimum(yy, h - 1 - yy), np.minimum(xx, w - 1 - xx)) / (0.08 * h + 1e-9)
        a = np.clip(edge, 0, 1)
        img[y:y + h, x:x + w] = a * patch + (1 - a) * img[y:y + h, x:x + w]
        boxes.append((y, x, h, w))
        ids.append(fid)
    out = np.clip(img, 0, 255)
    return (out, boxes, ids) if return_ids else (out, boxes)


# ============================================================================ detector
class FaceDetector:
    def __init__(self, n_components=40, equalize=True, seed=0):
        self.n_components = n_components
        self.equalize = equalize
        self.seed = seed
        self.win = None          # (h, w) of the detector window
        self.pca = None
        self.mu = self.sd = self.w = None   # feature standardisation + logistic weights
        self.aspect = 0.82

    # ---------------------------------------------------------------- features / scoring
    def _features(self, z):
        d = z - self.pca.mean
        c = d @ self.pca.components.T
        tot = (d * d).sum(axis=1)
        resid = np.sqrt(np.maximum(tot - (c * c).sum(axis=1), 0))
        return np.concatenate([c, c * c, resid[:, None], np.sqrt((c * c).sum(axis=1))[:, None]], axis=1)

    def _logit(self, z):
        f = (self._features(z) - self.mu) / self.sd
        return f @ self.w[:-1] + self.w[-1]

    @staticmethod
    def _fit_lr(F, y, sw, l2=2.0, iters=25):
        mu, sd = F.mean(0), F.std(0) + 1e-8
        Z = np.concatenate([(F - mu) / sd, np.ones((len(F), 1))], axis=1)
        w = np.zeros(Z.shape[1])
        reg = l2 * np.eye(len(w))
        reg[-1, -1] = 0
        for _ in range(iters):
            p = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30)))
            s = p * (1 - p) * sw + 1e-6
            g = Z.T @ ((p - y) * sw) + reg @ w
            Hm = (Z * s[:, None]).T @ Z + reg
            step = np.linalg.solve(Hm, g)
            w -= step
            if np.abs(step).max() < 1e-6:
                break
        return mu, sd, w

    def _prep_gray(self, gray):
        return equalize_hist(gray).astype(np.float64) if self.equalize else gray.astype(np.float64)

    # ---------------------------------------------------------------- training
    def fit(self, faces, n_scenes=70, mining_rounds=3, verbose=False):
        """faces: sequence of (H,W) uint8 training face images (frontal, tightly cropped)."""
        rng = np.random.default_rng(self.seed)
        faces = [np.asarray(f) for f in faces]
        self.aspect = faces[0].shape[1] / faces[0].shape[0]
        wh = DET_H
        ww = max(8, int(round(wh * self.aspect)))
        self.win = (wh, ww)
        pos, neg = [], []
        for _ in range(n_scenes):
            scene, boxes = make_scene(faces, rng, n_faces=int(rng.integers(0, 4)))
            scene = self._prep_gray(scene)
            cache = {}
            for (y, x, h, w) in boxes:                                  # jittered positives
                for _j in range(10):
                    s = rng.uniform(0.9, 1.12)
                    hh, wwin = h * s, w * s
                    yy = y + h / 2 - hh / 2 + rng.uniform(-0.06, 0.06) * h
                    xx = x + w / 2 - wwin / 2 + rng.uniform(-0.06, 0.06) * w
                    pos.append(crop_resize(scene, yy, xx, hh, wwin, wh, ww, cache).ravel())
            for (y, x, h, w) in boxes:                                  # near-miss negatives (bad scale / shifted)
                for _j in range(14):
                    s = rng.choice([rng.uniform(0.45, 0.7), rng.uniform(1.35, 2.2)])
                    hh, wwin = h * s, w * s
                    ang = rng.uniform(0, 2 * np.pi)
                    off = rng.uniform(0.0, 0.5) if s > 1.2 or s < 0.7 else rng.uniform(0.3, 0.7)
                    yy = y + h / 2 - hh / 2 + np.sin(ang) * off * h
                    xx = x + w / 2 - wwin / 2 + np.cos(ang) * off * w
                    if all(iou((yy, xx, hh, wwin), b) < 0.4 for b in boxes):
                        neg.append(crop_resize(scene, yy, xx, hh, wwin, wh, ww, cache).ravel())
            for _j in range(160):                                       # random windows -> negatives
                h = rng.uniform(26, 150)
                w = h * self.aspect
                y, x = rng.uniform(-0.2 * h, scene.shape[0] - 0.8 * h), rng.uniform(-0.2 * w, scene.shape[1] - 0.8 * w)
                if all(iou((y, x, h, w), b) < 0.2 for b in boxes):
                    neg.append(crop_resize(scene, y, x, h, w, wh, ww, cache).ravel())
        P, _ = standardize_rows(np.array(pos))
        N, nsd = standardize_rows(np.array(neg))
        N = N[nsd > 1.0]
        self.pca = EigenfaceModel(variance=0.99, max_components=self.n_components).fit(
            P.astype(np.float64), np.zeros(len(P), int), (wh, ww))
        self.pca.mean = self.pca.mean.astype(np.float32)
        self.pca.components = self.pca.components.astype(np.float32)
        self._train_classifier(P, N)
        if verbose:
            print(f"  detector: {len(P)} positives, {len(N)} negatives, {self.pca.k} PCA components")
        for r in range(mining_rounds):                                   # hard-negative mining
            hard = []
            for _ in range(24):
                scene, _b = make_scene(faces, rng, n_faces=0)
                sc = self._prep_gray(scene)
                for b in self._scan(sc, min_face=26, max_face=140, thr_logit=0.0, scale_step=1.25, stride=4):
                    hard.append(crop_resize(sc, b[0], b[1], b[2], b[3], wh, ww).ravel())
            if not hard:
                break
            H_, _ = standardize_rows(np.array(hard))
            N = np.concatenate([N] + [H_] * 3)                           # up-weight the hard ones
            self._train_classifier(P, N)
            if verbose:
                print(f"  mining round {r + 1}: {len(hard)} false alarms added")
        return self

    def _train_classifier(self, P, N):
        F = np.concatenate([self._features(P), self._features(N)]).astype(np.float64)
        y = np.concatenate([np.ones(len(P)), np.zeros(len(N))])
        sw = np.where(y == 1, 0.5 * len(N) / len(P), 1.0)
        self.mu, self.sd, self.w = self._fit_lr(F, y, sw)

    # ---------------------------------------------------------------- scanning
    def _scan(self, g, min_face, max_face, thr_logit, scale_step=1.2, stride=2, min_contrast=4.0):
        """Return list of (y, x, h, w, logit) in the coordinates of g (already prepared gray)."""
        H, W = g.shape
        wh, ww = self.win
        out = []
        fh = float(min_face)
        while fh <= max_face:
            s = wh / fh
            lh, lw = int(round(H * s)), int(round(W * s))
            if lh < wh or lw < ww:
                break
            level = resize_bilinear(g, lh, lw).astype(np.float32) if abs(s - 1) > 1e-6 else g.astype(np.float32)
            view = sliding_window_view(level, (wh, ww))[::stride, ::stride]
            ny, nx = view.shape[:2]
            rows_per_chunk = max(1, 4000 // max(nx, 1))
            for r0 in range(0, ny, rows_per_chunk):
                chunk = view[r0:r0 + rows_per_chunk].reshape(-1, wh * ww)
                z, sd = standardize_rows(chunk)
                ok = np.flatnonzero(sd > min_contrast)
                if ok.size == 0:
                    continue
                lg = self._logit(z[ok])
                for idx, v in zip(ok[lg > thr_logit], lg[lg > thr_logit]):
                    ry, rx = divmod(int(idx), nx)
                    y = (r0 + ry) * stride / s
                    x = rx * stride / s
                    out.append((y, x, wh / s, ww / s, float(v)))
            fh *= scale_step
        return out

    def detect(self, rgba, threshold=0.97, min_neighbors=3, min_face=None, max_face=None, use_skin=True, stride=2):
        """
        rgba: (H,W) gray or (H,W,3/4) uint8. Returns {"faces": [{x,y,w,h,score}], "skin_used": bool}.
        threshold: face probability (0..1) a window must reach.
        min_neighbors: a real face fires on many neighbouring positions/scales, a false alarm usually on few;
                       a candidate needs this many overlapping candidates (itself included) to survive.
        """
        a = np.asarray(rgba)
        H0, W0 = a.shape[:2]
        gray = to_grayscale(a)
        pad = int(round(0.12 * max(H0, W0)))                  # lets a face that fills the image still fit a window
        g = np.pad(gray, pad, mode="edge")
        g = self._prep_gray(g)
        short = min(H0, W0)
        min_face = min_face or max(26, int(0.12 * short))
        max_face = max_face or min(short * 1.15, (W0 * 1.15) / self.aspect)
        thr_logit = float(np.log(threshold / (1 - threshold)))
        cands = self._scan(g, min_face, max_face, thr_logit, stride=stride)
        boxes = [(y - pad, x - pad, h, w) for (y, x, h, w, _l) in cands]
        scores = np.array([1 / (1 + np.exp(-c[4])) for c in cands])
        if min_neighbors > 1 and len(boxes) > 1:
            order = np.argsort(scores)[::-1][:4000]
            boxes, scores = [boxes[i] for i in order], scores[order]
            B = np.array(boxes)
            y0, x0, y1, x1 = B[:, 0], B[:, 1], B[:, 0] + B[:, 2], B[:, 1] + B[:, 3]
            ih = np.maximum(0, np.minimum(y1[:, None], y1[None]) - np.maximum(y0[:, None], y0[None]))
            iw = np.maximum(0, np.minimum(x1[:, None], x1[None]) - np.maximum(x0[:, None], x0[None]))
            inter = ih * iw
            area = B[:, 2] * B[:, 3]
            counts = ((inter / (area[:, None] + area[None] - inter + 1e-9)) > 0.3).sum(axis=1)
            keep = np.flatnonzero(counts >= min_neighbors)
            boxes, scores = [boxes[i] for i in keep], scores[keep]
        elif min_neighbors > 1:
            boxes, scores = [], scores[:0]
        skin_used = bool(use_skin and a.ndim == 3 and a.shape[2] >= 3 and is_color(a))
        if skin_used and boxes:
            ii = np.pad(np.cumsum(np.cumsum(skin_mask(a).astype(np.float64), 0), 1), ((1, 0), (1, 0)))
            keep = []
            for k, (y, x, h, w) in enumerate(boxes):
                y0, x0 = int(max(0, y)), int(max(0, x))
                y1, x1 = int(min(H0, y + h)), int(min(W0, x + w))
                if y1 <= y0 or x1 <= x0:
                    continue
                frac = (ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]) / ((y1 - y0) * (x1 - x0))
                if frac >= 0.2:
                    keep.append(k)
            boxes, scores = [boxes[k] for k in keep], scores[keep]
        faces = []
        allb, alls = np.array(boxes, dtype=np.float64).reshape(-1, 4), np.asarray(scores, dtype=np.float64)
        for k in (nms(boxes, scores) if boxes else []):
            # refine: a real face fires on many shifted/scaled windows -> average them (score-weighted)
            near = np.array([iou(boxes[k], b) > 0.5 for b in boxes])
            wgt = alls[near] ** 4
            y, x, h, w = (allb[near] * wgt[:, None]).sum(axis=0) / wgt.sum()
            x0, y0 = max(0, int(round(x))), max(0, int(round(y)))
            x1, y1 = min(W0, int(round(x + w))), min(H0, int(round(y + h)))
            if x1 - x0 > 4 and y1 - y0 > 4:
                faces.append({"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0, "score": float(scores[k])})
        return {"faces": faces, "skin_used": skin_used}

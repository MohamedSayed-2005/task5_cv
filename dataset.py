"""
dataset.py - load a face dataset from disk, preprocess it, and split it per person.

Expected folder layout (ORL / AT&T from http://www.face-rec.org/databases/ already looks like this):

    data/orl/
        s1/1.pgm  s1/2.pgm ... s1/10.pgm
        s2/1.pgm  ...
        ...

One sub-folder per person, one image per file. Folder names become the labels.
Any dataset can be used if it is arranged the same way (Yale, Extended Yale B, ...).
"""
import os
import re
from dataclasses import dataclass, field

import numpy as np

from imgio import load_image, write_pgm
from preprocessing import DEFAULT_SIZE, preprocess_face

IMG_EXT = {".pgm", ".png", ".jpg", ".jpeg", ".bmp"}


def _natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


@dataclass
class Dataset:
    X: np.ndarray                 # (N, H*W) float32 in [0, 1]  - rows are preprocessed face vectors
    y: np.ndarray                 # (N,) int person index
    names: list                   # names[i] = folder name of person i
    paths: list                   # file path of every row
    size: tuple                   # (H, W)
    root: str = ""
    synthetic: bool = False
    equalize: bool = True
    train_idx: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    val_idx: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    test_idx: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))

    def image(self, i):
        """Row i as a (H, W) uint8 image."""
        return np.clip(np.rint(self.X[i].reshape(self.size) * 255), 0, 255).astype(np.uint8)

    @property
    def n_people(self):
        return len(self.names)


def scan_dataset(root):
    """-> (names, {name: [file paths]}) using natural sort (s2 before s10)."""
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Dataset folder not found: {root}")
    names, files = [], {}
    for d in sorted(os.listdir(root), key=_natural_key):
        p = os.path.join(root, d)
        if not os.path.isdir(p):
            continue
        imgs = [os.path.join(p, f) for f in sorted(os.listdir(p), key=_natural_key)
                if os.path.splitext(f)[1].lower() in IMG_EXT]
        if imgs:
            names.append(d)
            files[d] = imgs
    if not names:
        raise FileNotFoundError(f"No person folders with images found in {root}")
    return names, files


def load_dataset(root, size=DEFAULT_SIZE, equalize=True, zscore=False, synthetic=False):
    names, files = scan_dataset(root)
    rows, labels, paths = [], [], []
    for pid, name in enumerate(names):
        for path in files[name]:
            _, vec = preprocess_face(load_image(path), size=size, equalize=equalize, zscore=zscore)
            rows.append(vec.astype(np.float32))
            labels.append(pid)
            paths.append(path)
    return Dataset(X=np.stack(rows), y=np.array(labels), names=names, paths=paths,
                   size=tuple(size), root=root, synthetic=synthetic, equalize=equalize)


def split_train_val_test(y, n_train=5, n_val=2, seed=0):
    """
    Stratified three-way split, per person:
        train       -> fits the eigenfaces and forms the gallery
        validation  -> used ONLY to choose the decision threshold (and other settings)
        test        -> used ONLY for the final report numbers; never used to pick anything
    Needs at least 3 images per person when n_val >= 1. Returns (train_idx, val_idx, test_idx).
    """
    rng = np.random.default_rng(seed)
    train, val, test = [], [], []
    for pid in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == pid))
        n = len(idx)
        if n_val >= 1 and n < 3:
            raise ValueError(f"Person {pid} has only {n} images; a train/validation/test split needs at least 3.")
        k_val = 0 if n_val < 1 else min(n_val, n - 2)
        k_tr = max(1, min(n_train, n - k_val - 1))
        train.extend(idx[:k_tr])
        val.extend(idx[k_tr:k_tr + k_val])
        test.extend(idx[k_tr + k_val:])
    srt = lambda a: np.sort(np.array(a, dtype=int))
    return srt(train), srt(val), srt(test)


def split_per_person(y, n_train=5, seed=0):
    """Two-way split (train, test); same train images as split_train_val_test with n_val=0."""
    tr, _, te = split_train_val_test(y, n_train, 0, seed)
    return tr, te


# --------------------------------------------------------------------------- demo data
def make_synthetic_dataset(root, people=12, per_person=10, size=DEFAULT_SIZE, seed=0):
    """
    Writes procedurally drawn 'faces' (ellipse head, eyes, nose, mouth) as PGM files so the UI and the
    pipeline can be tested before the real ORL download. NOT a substitute for a real dataset.
    """
    rng = np.random.default_rng(seed)
    h, w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    for p in range(1, people + 1):
        # identity-specific geometry
        face_rx, face_ry = rng.uniform(0.30, 0.40) * w, rng.uniform(0.38, 0.46) * h
        eye_dx, eye_y = rng.uniform(0.12, 0.2) * w, rng.uniform(0.36, 0.44) * h
        eye_r = rng.uniform(0.035, 0.06) * w
        nose_len = rng.uniform(0.08, 0.16) * h
        mouth_y, mouth_w = rng.uniform(0.70, 0.78) * h, rng.uniform(0.10, 0.2) * w
        skin = rng.uniform(150, 215)
        hair = rng.uniform(20, 90)
        bg = rng.uniform(30, 70)
        folder = os.path.join(root, f"s{p}")
        os.makedirs(folder, exist_ok=True)
        for k in range(1, per_person + 1):
            cx, cy = w / 2 + rng.normal(0, 1.5), h / 2 + rng.normal(0, 1.5)   # small pose shift
            light = rng.uniform(-0.25, 0.25)                                   # illumination direction
            smile = rng.uniform(-2, 3)                                         # expression
            img = np.full((h, w), bg)
            head = ((xx - cx) / face_rx) ** 2 + ((yy - cy) / face_ry) ** 2 <= 1
            hairline = head & (yy < cy - face_ry * 0.55)
            img[head] = skin
            img[hairline] = hair
            for sx in (-1, 1):
                ex = cx + sx * eye_dx
                img[(xx - ex) ** 2 + (yy - eye_y) ** 2 <= eye_r ** 2] = 25
            img[(np.abs(xx - cx) <= 1) & (yy > eye_y) & (yy < eye_y + nose_len)] = skin * 0.75
            curve = mouth_y + smile * ((xx - cx) / max(mouth_w, 1)) ** 2
            img[(np.abs(xx - cx) <= mouth_w) & (np.abs(yy - curve) <= 1.2)] = 40
            img = img * (1 + light * (xx - cx) / w * 2) + rng.normal(0, 4, img.shape)
            write_pgm(os.path.join(folder, f"{k}.pgm"), img)
    return root


def native_size(root, default=DEFAULT_SIZE, cap=256):
    """(height, width) of the first image found in the dataset folder (so ORL 112x92 or Olivetti 64x64 just work)."""
    try:
        names, files = scan_dataset(root)
        h, w = load_image(files[names[0]][0]).shape[:2]
        return (min(h, cap), min(w, cap))
    except (FileNotFoundError, RuntimeError, OSError):
        return default

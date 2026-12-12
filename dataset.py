"""
dataset.py - load the detected-face folders (data/faces/<person>/*.png), preprocess them and split per person.

    train       fits the eigenfaces and forms the gallery
    validation  used ONLY to choose the unknown-person threshold
    test        used ONLY for the final report numbers
"""
import os
import re
from dataclasses import dataclass, field

import numpy as np

from imgio import load_image
from preprocessing import DEFAULT_SIZE, preprocess_face

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".pgm"}


def _natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


@dataclass
class Dataset:
    X: np.ndarray                 # (N, H*W) float32 in [0, 1]: preprocessed face vectors
    y: np.ndarray                 # (N,) person index
    names: list                   # names[i] = folder name of person i
    paths: list
    size: tuple                   # (H, W)
    root: str = ""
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


def load_dataset(root, size=DEFAULT_SIZE, equalize=True, min_images=4):
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Face folder not found: {root}")
    rows, labels, paths, names = [], [], [], []
    for d in sorted(os.listdir(root), key=_natural_key):
        folder = os.path.join(root, d)
        if not os.path.isdir(folder):
            continue
        files = [os.path.join(folder, f) for f in sorted(os.listdir(folder), key=_natural_key)
                 if os.path.splitext(f)[1].lower() in IMG_EXT]
        if len(files) < min_images:                    # too few faces to split into train / validation / test
            continue
        pid = len(names)
        names.append(d)
        for p in files:
            _, vec = preprocess_face(load_image(p), size=size, equalize=equalize)
            rows.append(vec.astype(np.float32))
            labels.append(pid)
            paths.append(p)
    if not names:
        raise FileNotFoundError(f"No person folders with at least {min_images} faces in {root}")
    return Dataset(X=np.stack(rows), y=np.array(labels), names=names, paths=paths, size=tuple(size),
                   root=root, equalize=equalize)


def split_train_val_test(y, n_train=9, n_val=2, seed=0):
    """Stratified per-person split (every person appears in all three sets). Returns (train_idx, val_idx, test_idx)."""
    rng = np.random.default_rng(seed)
    train, val, test = [], [], []
    for pid in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == pid))
        n = len(idx)
        k_val = min(n_val, n - 2)
        k_tr = max(1, min(n_train, n - k_val - 1))
        train.extend(idx[:k_tr])
        val.extend(idx[k_tr:k_tr + k_val])
        test.extend(idx[k_tr + k_val:])
    srt = lambda a: np.sort(np.array(a, dtype=int))
    return srt(train), srt(val), srt(test)

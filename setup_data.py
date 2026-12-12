"""
setup_data.py - first-run preparation, no manual steps.

    ensure_dataset()      download + unzip the Georgia Tech face database (once)        -> data/gt_db/
    build_face_folders()  run SCRFD on every photo, save the detected face (square, eyes levelled)
                          into one folder per person (once)                              -> data/faces/<person>/<n>.png

Both steps are resumable and skipped when their output already exists. Delete data/ to start over.
"""
import json
import os
import re
import shutil
import urllib.request
import zipfile

import cv2
import numpy as np

DATASET_URL = os.environ.get("GT_DB_URL", "https://www.anefian.com/research/gt_db.zip")
DATA = "data"
RAW = os.path.join(DATA, "gt_db")
FACES = os.path.join(DATA, "faces")
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".pgm"}
FACE_PX = 160                         # saved face crops are FACE_PX x FACE_PX (the PCA model shrinks them further)


def _natural(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def list_photos(root):
    """-> {person: [photo paths]}. One sub-folder per person; if the photos are all in one folder, the person is
    the part of the file name before the trailing number (e.g. 's01_03.jpg' -> 's01')."""
    found = []
    for d, _, files in os.walk(root):
        for f in files:
            if os.path.splitext(f)[1].lower() in IMG_EXT and not f.startswith("."):
                found.append(os.path.join(d, f))
    groups = {}
    for p in found:
        groups.setdefault(os.path.basename(os.path.dirname(p)), []).append(p)
    if len(groups) == 1 and len(found) > 20:                     # flat folder: group by file-name prefix
        groups = {}
        for p in found:
            stem = os.path.splitext(os.path.basename(p))[0]
            groups.setdefault(re.sub(r"[_\-\s]*\d+$", "", stem) or stem, []).append(p)
    return {k: sorted(v, key=_natural) for k, v in sorted(groups.items(), key=lambda kv: _natural(kv[0]))}


# ------------------------------------------------------------------------------------------- step 1: download
def ensure_dataset(status=lambda msg, frac=None: None):
    if os.path.isdir(RAW) and list_photos(RAW):
        return RAW
    os.makedirs(DATA, exist_ok=True)
    zpath = os.path.join(DATA, "gt_db.zip")
    if not (os.path.isfile(zpath) and zipfile.is_zipfile(zpath)):
        req = urllib.request.Request(DATASET_URL, headers={"User-Agent": "Mozilla/5.0 face-app"})
        with urllib.request.urlopen(req, timeout=60) as r, open(zpath + ".part", "wb") as out:
            total, done = int(r.headers.get("Content-Length") or 0), 0
            while True:
                block = r.read(1 << 16)
                if not block:
                    break
                out.write(block)
                done += len(block)
                status(f"Downloading the dataset ({done / 1e6:.0f}" + (f" / {total / 1e6:.0f}" if total else "") + " MB)",
                       done / total if total else None)
        os.replace(zpath + ".part", zpath)
    status("Unzipping the dataset", None)
    shutil.rmtree(RAW, ignore_errors=True)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(RAW)
    if not list_photos(RAW):
        raise RuntimeError(f"No photos found after unzipping {zpath}.")
    return RAW


# ------------------------------------------------------------------------------------------- step 2: faces
def _read_rgb(path):
    buf = np.fromfile(path, dtype=np.uint8)                       # np.fromfile + imdecode also works with unicode paths
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def build_face_folders(detector, status=lambda msg, frac=None: None):
    """Detect the face in every dataset photo and save it to data/faces/<person>/<photo name>.png."""
    from detector import align_crop
    done_flag = os.path.join(FACES, "_done.json")
    if os.path.isfile(done_flag):
        return json.load(open(done_flag))
    people = list_photos(RAW)
    total = sum(len(v) for v in people.values())
    n, ok, failed = 0, 0, []
    for person, photos in people.items():
        os.makedirs(os.path.join(FACES, person), exist_ok=True)
        for p in photos:
            n += 1
            out = os.path.join(FACES, person, os.path.splitext(os.path.basename(p))[0] + ".png")
            status(f"Detecting faces in the dataset ({n}/{total})", n / total)
            if os.path.isfile(out):
                ok += 1
                continue
            rgb = _read_rgb(p)
            faces = detector.detect(rgb) if rgb is not None else []
            if not faces:
                failed.append(os.path.relpath(p, RAW))
                continue
            crop = align_crop(rgb, faces[0], FACE_PX)             # one face per photo in this dataset: keep the biggest
            cv2.imencode(".png", cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))[1].tofile(out)
            ok += 1
    summary = {"photos": total, "faces_saved": ok, "no_face_found": failed, "people": len(people)}
    with open(done_flag, "w") as f:
        json.dump(summary, f, indent=1)
    return summary

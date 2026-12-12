"""
frontend_api.py - Flask blueprint that serves the website and the dataset / preprocessing endpoints.

app.py only needs:

    from frontend_api import bp as frontend_bp, get_state, read_rgba_request
    app.register_blueprint(frontend_bp)

Helpers for the PCA / detection code:
    get_state()          -> dict with "dataset" (dataset.Dataset or None); dataset.train_idx / test_idx hold the split
    read_rgba_request()  -> (H, W, 4) uint8 array of the image the browser just posted
"""
import os
import threading

import numpy as np
from flask import Blueprint, abort, current_app, jsonify, render_template, request

from dataset import load_dataset, make_synthetic_dataset, native_size, split_train_val_test
from imgio import to_data_uri
from preprocessing import DEFAULT_SIZE, histogram, preprocess_face

bp = Blueprint("frontend", __name__, template_folder="templates", static_folder="static",
               static_url_path="/static")

_lock = threading.Lock()
_state = {"dataset": None, "model": None, "detector": None, "eval": None, "choice": None}


def get_state():
    return _state


def read_rgba_request():
    """The browser posts raw canvas pixels: body = RGBA bytes, headers X-Width / X-Height."""
    try:
        w, h = int(request.headers["X-Width"]), int(request.headers["X-Height"])
    except (KeyError, ValueError):
        abort(400, "Missing or invalid X-Width / X-Height header")
    buf = np.frombuffer(request.get_data(), dtype=np.uint8)
    if w < 1 or h < 1 or buf.size != w * h * 4:
        abort(400, f"Body has {buf.size} bytes, expected {w}*{h}*4")
    return buf.reshape(h, w, 4)


def _flag(name, default=True):
    v = request.args.get(name)
    return default if v is None else v.lower() in ("1", "true", "yes", "on")


def _size_from_args():
    h = int(request.args.get("h", DEFAULT_SIZE[0]))
    w = int(request.args.get("w", DEFAULT_SIZE[1]))
    if not (16 <= h <= 256 and 16 <= w <= 256):
        abort(400, "Image height and width must be between 16 and 256")
    return h, w


def _summary(ds):
    counts = np.bincount(ds.y, minlength=ds.n_people)
    people = []
    for pid, name in enumerate(ds.names):
        first = int(np.flatnonzero(ds.y == pid)[0])
        people.append({"id": pid, "name": name, "count": int(counts[pid]), "thumb": to_data_uri(ds.image(first))})
    return {
        "loaded": True, "root": ds.root, "synthetic": ds.synthetic, "equalize": ds.equalize,
        "n_people": ds.n_people, "n_images": int(len(ds.y)),
        "height": ds.size[0], "width": ds.size[1], "dim": int(ds.size[0] * ds.size[1]),
        "n_train": int(len(ds.train_idx)), "n_val": int(len(ds.val_idx)), "n_test": int(len(ds.test_idx)),
        "people": people,
    }


# --------------------------------------------------------------------------- page
@bp.route("/")
def index():
    root = current_app.config.get("DATASET_ROOT", "data/orl")
    h, w = native_size(root)
    return render_template("index.html", default_root=root, default_h=h, default_w=w)


# --------------------------------------------------------------------------- dataset
@bp.get("/api/dataset/summary")
def dataset_summary():
    ds = _state["dataset"]
    return jsonify(_summary(ds) if ds is not None else {"loaded": False})


@bp.post("/api/dataset/load")
def dataset_load():
    body = request.get_json(silent=True) or {}
    root = (body.get("root") or current_app.config.get("DATASET_ROOT", "data/orl")).strip()
    h, w = int(body.get("height", DEFAULT_SIZE[0])), int(body.get("width", DEFAULT_SIZE[1]))
    if not (16 <= h <= 256 and 16 <= w <= 256):
        return jsonify(error="Image height and width must be between 16 and 256."), 400
    synthetic = False
    if not os.path.isdir(root):
        if not body.get("demo"):
            return jsonify(error=f"Folder '{root}' does not exist. Download ORL from face-rec.org/databases, "
                                 "unzip it there, or tick 'Generate demo faces'."), 404
        root, synthetic = os.path.join("data", "demo"), True
        if not os.path.isdir(root):
            make_synthetic_dataset(root, size=(h, w))
    try:
        ds = load_dataset(root, size=(h, w), equalize=bool(body.get("equalize", True)),
                          synthetic=synthetic or os.path.basename(root.rstrip("/\\")) == "demo")
    except (FileNotFoundError, RuntimeError) as e:
        return jsonify(error=str(e)), 400
    try:
        ds.train_idx, ds.val_idx, ds.test_idx = split_train_val_test(
            ds.y, int(body.get("n_train", 5)), max(1, int(body.get("n_val", 2))), int(body.get("seed", 0)))
    except ValueError as e:
        return jsonify(error=str(e)), 400
    with _lock:
        _state.update(dataset=ds, model=None, detector=None, eval=None, choice=None)
    return jsonify(_summary(ds))


@bp.get("/api/dataset/person/<int:pid>")
def dataset_person(pid):
    ds = _state["dataset"]
    if ds is None:
        return jsonify(error="Load a dataset first."), 409
    if not 0 <= pid < ds.n_people:
        return jsonify(error="Unknown person."), 404
    train, val = set(ds.train_idx.tolist()), set(ds.val_idx.tolist())
    images = [{"uri": to_data_uri(ds.image(int(i))),
               "split": "train" if int(i) in train else "val" if int(i) in val else "test",
               "file": os.path.basename(ds.paths[int(i)])}
              for i in np.flatnonzero(ds.y == pid)]
    return jsonify({"name": ds.names[pid], "images": images})


# --------------------------------------------------------------------------- preprocessing
@bp.post("/api/preprocess")
def preprocess():
    rgba = read_rgba_request()
    size = _size_from_args()
    equalize = _flag("equalize", True)
    face, vec, stages = preprocess_face(rgba, size=size, equalize=equalize, return_stages=True)
    order = ["grayscale", "cropped", "resized"] + (["equalized"] if equalize else [])
    return jsonify({
        "stages": [{"name": n, "height": int(stages[n].shape[0]), "width": int(stages[n].shape[1]),
                    "uri": to_data_uri(stages[n])} for n in order],
        "hist_before": histogram(stages["resized"]).tolist(),
        "hist_after": histogram(face).tolist(),
        "vector": {"length": int(vec.size), "min": float(vec.min()), "max": float(vec.max()),
                   "mean": float(vec.mean()), "std": float(vec.std())},
    })

"""
app.py - one-page website:   python app.py   ->   http://127.0.0.1:5000

On the first run a background thread prepares everything (the page shows the progress):
    1. download + unzip the Georgia Tech face database          (data/gt_db/)
    2. SCRFD detects the face in every photo and saves it       (data/faces/<person>/<n>.png)
    3. PCA (eigenfaces) is trained on the saved faces; the unknown-person threshold is chosen on validation
Next runs skip 1 and 2 and only retrain PCA (a few seconds).

API:  GET /api/status    GET /api/model    POST /api/analyze   (body = raw RGBA pixels, headers X-Width / X-Height)
"""
import threading
import traceback

import numpy as np
from flask import Flask, abort, jsonify, render_template, request

import setup_data
from dataset import load_dataset, split_train_val_test
from detector import FaceDetector
from eigenfaces import EigenfaceModel
from evaluation import choose_threshold, evaluate
from imgio import stretch_to_uint8, to_data_uri
from pipeline import analyze

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024

S = {"stage": "starting", "message": "Starting...", "progress": None, "error": None,
     "detector": None, "model": None, "ds": None, "threshold": None, "info": None}
_detect_lock = threading.Lock()


def _status(message, frac=None, stage=None):
    S["message"], S["progress"] = message, frac
    if stage:
        S["stage"] = stage


def bootstrap(variance=0.95):
    try:
        _status("Loading the SCRFD face detector (the first time it downloads about 15 MB)", None, "detector")
        S["detector"] = FaceDetector()
        _status("Downloading the dataset", 0.0, "download")
        setup_data.ensure_dataset(lambda m, f=None: _status(m, f))
        _status("Detecting faces in the dataset", 0.0, "faces")
        summary = setup_data.build_face_folders(S["detector"], lambda m, f=None: _status(m, f))
        _status("Training the eigenfaces (PCA)", None, "train")
        ds = load_dataset(setup_data.FACES)
        ds.train_idx, ds.val_idx, ds.test_idx = split_train_val_test(ds.y)
        model = EigenfaceModel(variance=variance).fit(ds.X[ds.train_idx], ds.y[ds.train_idx], ds.size)
        choice = choose_threshold(model, ds.X[ds.val_idx], ds.y[ds.val_idx])          # threshold: validation only
        ev = evaluate(model, ds.X[ds.test_idx], ds.y[ds.test_idx], choice["threshold"])  # report: test only
        roc_fpr, roc_tpr = _thin(ev["fpr"], ev["tpr"])
        S["info"] = {
            "people": ds.n_people, "faces": int(len(ds.y)), "train": int(len(ds.train_idx)),
            "val": int(len(ds.val_idx)), "test": int(len(ds.test_idx)), "k": model.k,
            "size": f"{ds.size[0]}x{ds.size[1]}", "accuracy": ev["accuracy"], "auc": ev["auc"], "eer": ev["eer"],
            "operating": ev["operating"], "photos": summary["photos"], "no_face": len(summary["no_face_found"]),
            "mean_face": to_data_uri(stretch_to_uint8(model.mean.reshape(ds.size))),
            "eigenfaces": [to_data_uri(stretch_to_uint8(c.reshape(ds.size))) for c in model.components[:8]],
            "threshold_max": choice["max_distance"],
            "roc_fpr": roc_fpr, "roc_tpr": roc_tpr, "n_genuine": ev["n_genuine"], "n_impostor": ev["n_impostor"],
            "variance_target": variance, "cumulative": model.variance_ratio().tolist(),
        }
        S["ds"], S["model"], S["threshold"] = ds, model, choice["threshold"]
        _status("Ready", 1.0, "ready")
    except Exception as e:                                           # shown on the page; full traceback in the console
        traceback.print_exc()
        S["error"] = f"{type(e).__name__}: {e}"
        _status("Setup failed", None, "error")


def _thin(fpr, tpr, n=400):
    """Keep at most n points of the ROC curve (evenly spaced along it) so the page payload stays small."""
    i = np.unique(np.linspace(0, len(fpr) - 1, min(n, len(fpr))).astype(int))
    return fpr[i].tolist(), tpr[i].tolist()


def read_rgb_request():
    """The browser posts raw canvas pixels: body = RGBA bytes, headers X-Width / X-Height."""
    try:
        w, h = int(request.headers["X-Width"]), int(request.headers["X-Height"])
    except (KeyError, ValueError):
        abort(400, "Missing or invalid X-Width / X-Height header")
    buf = np.frombuffer(request.get_data(), dtype=np.uint8)
    if w < 1 or h < 1 or buf.size != w * h * 4:
        abort(400, f"Body has {buf.size} bytes, expected {w}*{h}*4")
    return np.ascontiguousarray(buf.reshape(h, w, 4)[..., :3])


@app.route("/")
def index():
    return render_template("index.html")


@app.get("/api/status")
def status():
    return jsonify(stage=S["stage"], message=S["message"], progress=S["progress"], error=S["error"],
                   ready=S["stage"] == "ready", threshold=S["threshold"])


@app.get("/api/model")
def model_info():
    if S["stage"] != "ready":
        return jsonify(error="Not ready yet."), 409
    return jsonify(S["info"] | {"threshold": S["threshold"]})


@app.post("/api/analyze")
def analyze_route():
    if S["stage"] != "ready":
        return jsonify(error="Still preparing, see the progress bar."), 409
    rgb = read_rgb_request()
    thr = float(request.args["threshold"]) if "threshold" in request.args else S["threshold"]
    ds = S["ds"]
    with _detect_lock:
        faces = analyze(rgb, S["detector"], S["model"], ds, thr)
    return jsonify(faces=[{
        "x": f["x"], "y": f["y"], "size": f["size"], "score": f["score"], "known": f["known"],
        "label": f["label"], "distance": f["distance"], "crop": to_data_uri(f["crop"]),
        "matches": [{"label": n, "distance": d, "uri": to_data_uri(ds.image(g))} for n, d, g in f["matches"]],
    } for f in faces], threshold=thr)


if __name__ == "__main__":
    threading.Thread(target=bootstrap, daemon=True).start()
    app.run(debug=False, threaded=True)

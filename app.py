"""
app.py - the real server. Run:  python app.py   ->  http://127.0.0.1:5000

Dataset + preprocessing endpoints live in frontend_api.py; this file adds the model endpoints:
    POST /api/train      fit eigenfaces (PCA) + the face detector on the training split
    POST /api/detect     find faces in an uploaded image
    POST /api/recognize  identify faces (mode=full: detect first; mode=cropped: the image is one face)
    GET  /api/evaluate   test-split accuracy, ROC, confusion matrix; threshold was chosen on the validation split
    POST /api/evaluate_system  whole system (detect + identify) on held-out scenes
"""
import numpy as np
from flask import Flask, jsonify, request

from detection import FaceDetector
from eigenfaces import EigenfaceModel
from evaluation import choose_threshold, downsample_curve, evaluate, evaluate_end_to_end
from frontend_api import bp as frontend_bp, get_state, read_rgba_request, _lock
from imgio import stretch_to_uint8, to_data_uri
from pipeline import recognize_image

app = Flask(__name__)
app.config["DATASET_ROOT"] = "data/orl"
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024
app.register_blueprint(frontend_bp)


def _need_dataset():
    ds = get_state()["dataset"]
    if ds is None:
        return None, (jsonify(error="Load a dataset first (Dataset tab)."), 409)
    return ds, None


def _need_model():
    st = get_state()
    if st["model"] is None:
        return None, None, (jsonify(error="Train the eigenfaces first (Performance tab)."), 409)
    return st["dataset"], st["model"], None


@app.post("/api/train")
def train():
    ds, err = _need_dataset()
    if err:
        return err
    st = get_state()
    variance = float((request.get_json(silent=True) or {}).get("variance", 0.95))
    variance = min(max(variance, 0.5), 0.999)
    with _lock:
        model = EigenfaceModel(variance=variance).fit(ds.X[ds.train_idx], ds.y[ds.train_idx], ds.size)
        st["model"] = model
        if st["detector"] is None:                       # the detector does not depend on the variance setting
            st["detector"] = FaceDetector(equalize=ds.equalize).fit([ds.image(i) for i in ds.train_idx])
        # the decision threshold is chosen on the VALIDATION split; the test split is only used for reporting
        st["choice"] = choose_threshold(model, ds.X[ds.val_idx], ds.y[ds.val_idx])
        st["eval"] = evaluate(model, ds.X[ds.test_idx], ds.y[ds.test_idx], st["choice"]["threshold"])
    ch = st["choice"]
    show = min(len(model.eigvals), max(model.k + 20, 100))
    return jsonify(
        k=model.k, train_size=int(len(ds.train_idx)), val_size=int(len(ds.val_idx)),
        mean_face=to_data_uri(stretch_to_uint8(model.mean.reshape(ds.size))),
        eigenfaces=[to_data_uri(stretch_to_uint8(c.reshape(ds.size))) for c in model.components[:16]],
        variance_ratio=model.variance_ratio()[:show].tolist(),
        threshold={"default": ch["threshold"], "max": ch["max_distance"], "chosen_on": "validation"},
    )


@app.post("/api/detect")
def detect():
    ds, model, err = _need_model()
    if err:
        return err
    img = read_rgba_request()
    thr = float(request.args.get("threshold", 0.97))
    return jsonify(get_state()["detector"].detect(img, threshold=thr))


@app.post("/api/recognize")
def recognize():
    ds, model, err = _need_model()
    if err:
        return err
    img = read_rgba_request()
    thr = float(request.args["threshold"]) if "threshold" in request.args else None
    mode = request.args.get("mode", "full")
    if mode not in ("full", "cropped"):
        return jsonify(error="mode must be 'full' or 'cropped'"), 400
    res = recognize_image(img, get_state()["detector"], model, ds, thr, mode)
    for f in res["faces"]:
        f["matches"] = [{"label": ds.names[p], "distance": d, "uri": to_data_uri(ds.image(int(ds.train_idx[g])))}
                        for p, d, g in f["matches"]]
    return jsonify(faces=res["faces"], mode=mode, skin_used=res["skin_used"])


@app.get("/api/evaluate")
def evaluate_route():
    ds, model, err = _need_model()
    if err:
        return err
    st = get_state()
    ev = st["eval"]
    fpr, tpr = downsample_curve(ev["fpr"], ev["tpr"])
    return jsonify(accuracy=ev["accuracy"], auc=ev["auc"], eer=ev["eer"], operating=ev["operating"],
                   fpr=fpr.tolist(), tpr=tpr.tolist(), n_genuine=ev["n_genuine"], n_impostor=ev["n_impostor"],
                   confusion=ev["confusion"].tolist(), people=[ds.names[p] for p in ev["people"]],
                   k=model.k, test_size=int(len(ds.test_idx)))


@app.post("/api/evaluate_system")
def evaluate_system():
    ds, model, err = _need_model()
    if err:
        return err
    st = get_state()
    n = min(max(int((request.get_json(silent=True) or {}).get("scenes", 25)), 5), 60)
    return jsonify(evaluate_end_to_end(st["detector"], model, ds, st["choice"]["threshold"], n_scenes=n))


if __name__ == "__main__":
    app.run(debug=False, threaded=True)

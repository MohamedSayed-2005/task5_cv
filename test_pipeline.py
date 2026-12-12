"""End-to-end test of the REAL app (needs data/orl, see prepare_data.py).  python test_pipeline.py"""
import time
import numpy as np
from app import app
from dataset import load_dataset, split_train_val_test
from detection import make_scene
from frontend_api import get_state
from evaluation import choose_threshold, evaluate

c = app.test_client()
assert c.post("/api/train", json={}).status_code == 409                       # no dataset yet
r = c.post("/api/dataset/load", json={"root": "data/orl", "height": 64, "width": 64, "n_train": 5, "n_val": 2, "seed": 0}).json
assert (r["n_people"], r["n_train"], r["n_val"], r["n_test"]) == (40, 200, 80, 120) and not r["synthetic"], r
ds = get_state()["dataset"]
sets = [set(ds.train_idx), set(ds.val_idx), set(ds.test_idx)]
assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]), "splits overlap"
assert c.post("/api/recognize", data=b"", headers={"X-Width": "1", "X-Height": "1"}).status_code in (400, 409)

t = time.time(); j = c.post("/api/train", json={"variance": 0.95}).json
assert 50 < j["k"] < 150 and len(j["eigenfaces"]) == 16 and j["threshold"]["chosen_on"] == "validation", j
print(f"train ok ({time.time()-t:.1f}s), k={j['k']}")

# the threshold must equal what the VALIDATION set gives, independent of the test set
model = get_state()["model"]
ch = choose_threshold(model, ds.X[ds.val_idx], ds.y[ds.val_idx])
assert abs(ch["threshold"] - j["threshold"]["default"]) < 1e-9
ev = c.get("/api/evaluate").json
assert 0.8 < ev["accuracy"] <= 1 and ev["auc"] > 0.95 and ev["fpr"][0] == 0 and ev["tpr"][-1] == 1, ev
conf = np.array(ev["confusion"]); assert conf.shape == (40, 40) and conf.sum() == 120 and np.trace(conf) / 120 == ev["accuracy"]
assert abs(ev["operating"]["threshold"] - ch["threshold"]) < 1e-9
print(f"evaluate ok: accuracy={ev['accuracy']:.3f} auc={ev['auc']:.3f} eer={ev['eer']:.3f} "
      f"at val threshold: TPR={ev['operating']['tpr']:.3f} FPR={ev['operating']['fpr']:.3f}")

def rgba(gray):
    g = gray.astype(np.uint8); return np.dstack([g, g, g, np.full_like(g, 255)])
def post(url, img, **q):
    a = rgba(img); h, w = a.shape[:2]
    return c.post(url, query_string=q, data=a.tobytes(), headers={"X-Width": str(w), "X-Height": str(h)})

thr = j["threshold"]["default"]
# pre-cropped mode on HELD-OUT test faces only
hits = sum(post("/api/recognize", ds.image(int(i)), threshold=thr, mode="cropped").json["faces"][0]["person"] == int(ds.y[i])
           for i in ds.test_idx[:60])
print(f"cropped mode, 60 held-out test faces: {hits}/60 correct")
assert hits >= 40

# no face -> no result in full mode (no silent fallback), but the cropped mode still answers
blank = np.full((120, 120), 128)
assert post("/api/recognize", blank, threshold=thr, mode="full").json["faces"] == []
assert len(post("/api/recognize", blank, threshold=thr, mode="cropped").json["faces"]) == 1
assert post("/api/recognize", blank, mode="bogus").status_code == 400

# a scene built ONLY from held-out test faces
rng = np.random.default_rng(5)
pool = [int(i) for i in ds.test_idx]
scene, boxes, ids = make_scene([ds.image(i) for i in pool], rng, n_faces=1, height_range=(80, 120), return_ids=True)
d = post("/api/detect", scene).json
print("detections:", len(d["faces"]), "truth box (y,x,h,w):", boxes)
assert len(d["faces"]) >= 1
r = post("/api/recognize", scene, threshold=thr, mode="full").json
print("recognize on held-out scene:", [(f["label"], round(f["distance"], 1), f["known"]) for f in r["faces"]], "truth:", ds.names[ds.y[pool[ids[0]]]])

s = c.post("/api/evaluate_system", json={"scenes": 8}).json
assert 0 <= s["recall"] <= 1 and s["n_faces"] > 0 and "end_to_end_accuracy" in s
print("system test:", {k: round(v, 3) for k, v in s.items() if isinstance(v, float)})
print("ALL OK")

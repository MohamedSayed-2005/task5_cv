"""Run: python test_frontend.py  (creates data/demo)"""
import json, numpy as np
from app import app
from imgio import encode_png, write_pgm, read_pgm
from preprocessing import *

# ---- preprocessing unit checks
g = to_grayscale(np.array([[[255,0,0],[0,255,0],[0,0,255]]], np.uint8))
assert np.allclose(g, [[76.245, 149.685, 29.07]]), g
r = resize_bilinear(np.arange(16.).reshape(4,4), 8, 8); assert r.shape == (8,8)
assert np.allclose(resize_bilinear(np.full((50,40), 7.0), 10, 8), 7.0)
low = (np.random.default_rng(0).random((60,60))*40+80)
eq = equalize_hist(low); assert eq.min()==0 and eq.max()==255
assert abs(standardize(low.ravel()).mean()) < 1e-9
c = center_crop_to_aspect(np.zeros((100,300)), 1.0); assert c.shape == (100,100)
write_pgm("/tmp/t.pgm", low); assert np.array_equal(read_pgm("/tmp/t.pgm"), np.clip(np.rint(low),0,255).astype(np.uint8))
# PNG encoder is valid: decode with Pillow just for verification
from PIL import Image; import io
im = np.asarray(Image.open(io.BytesIO(encode_png(eq)))); assert np.array_equal(im, eq)
print("preprocessing + io OK")

# ---- API
c = app.test_client()
assert c.get("/").status_code == 200
assert c.get("/static/app.js").status_code == 200 and c.get("/static/style.css").status_code == 200
r = c.post("/api/dataset/load", json={"root":"data/nope","demo":False,"height":112,"width":92}); assert r.status_code == 404, r.json
r = c.post("/api/dataset/load", json={"root":"data/none","demo":True,"height":56,"width":46,"n_train":5,"n_val":2,"seed":1}); j = r.json
assert r.status_code == 200 and j["n_people"]==12 and j["n_images"]==120 and j["n_train"]==60 and j["n_val"]==24 and j["n_test"]==36 and j["synthetic"], j
assert c.get("/api/dataset/person/3").json["images"][0]["uri"].startswith("data:image/png")
rgba = (np.random.default_rng(1).random((90,120,4))*255).astype(np.uint8)
r = c.post("/api/preprocess?h=56&w=46&equalize=true", data=rgba.tobytes(), headers={"X-Width":"120","X-Height":"90"}); j = r.json
assert r.status_code==200 and [s["name"] for s in j["stages"]]==["grayscale","cropped","resized","equalized"] and j["vector"]["length"]==56*46, j
assert sum(j["hist_after"]) == 56*46
assert c.post("/api/preprocess", data=b"abc", headers={"X-Width":"5","X-Height":"5"}).status_code == 400
print("API OK")

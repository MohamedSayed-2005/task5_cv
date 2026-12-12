# Face recognition: SCRFD detection + PCA (eigenfaces), one page

    pip install -r requirements.txt
    python app.py            # then open http://127.0.0.1:5000

**First run (automatic, the page shows a progress bar):**
1. downloads `gt_db.zip` (Georgia Tech face database) into `data/gt_db/`
2. SCRFD (InsightFace, ready-made) detects the face in every photo, levels the eyes and saves a square crop to
   `data/faces/<person>/<photo>.png`  (one folder per person; photos with no face are listed in `data/faces/_done.json`)
3. trains PCA (eigenfaces) on those folders; the "unknown person" threshold is chosen on a validation split

Next runs skip 1 and 2 (delete `data/` to redo them) and retrain PCA in a few seconds.

**Using it:** choose or drop a photo. Each detected face gets a square and a name (teal = recognised, amber = unknown).
"Model details" shows the split sizes, test accuracy / ROC AUC / EER (measured on images the model never trained or tuned on),
the eigenfaces, and the threshold slider.

| file | role |
|---|---|
| `detector.py` | SCRFD via InsightFace + square box + eye-levelled crop |
| `setup_data.py` | download, unzip, build the per-person face folders |
| `dataset.py` | load the folders, preprocess, train / validation / test split per person |
| `eigenfaces.py`, `preprocessing.py`, `imgio.py`, `evaluation.py` | PCA, preprocessing, PNG output, metrics (own code) |
| `pipeline.py`, `app.py`, `templates/`, `static/` | the one-page app |

Knobs: `detector.MODEL = "buffalo_l"` (bigger, more accurate SCRFD, ~280 MB), `preprocessing.DEFAULT_SIZE`,
`dataset.split_train_val_test(n_train=9, n_val=2)`, `app.bootstrap(variance=0.95)`.

If `pip install insightface` fails on Windows (it needs the C++ Build Tools), install those or use `pip install insightface --only-binary :all:`
with a Python version that has a wheel (3.10/3.11 are safest).

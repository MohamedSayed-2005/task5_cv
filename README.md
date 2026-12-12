# Final Project 5: face detection + eigenface recognition + ROC (no OpenCV)

Everything is numpy + the Python standard library. Pillow appears only in `prepare_data.py` / `imgio.load_image` to
*decode* non-PGM image files; no image processing is done with it. The one linear-algebra primitive used is
`numpy.linalg.eigh` (symmetric eigen-solver on the small N x N matrix of the snapshot trick).

## Run it
    pip install -r requirements.txt
    python prepare_data.py     # or unzip ORL from face-rec.org/databases into data/orl/ (folders s1..s40)
    python app.py              # website: http://127.0.0.1:5000
    python main.py --detector  # same pipeline without the website; writes report/ (numbers + figures)
    python test_frontend.py && python test_pipeline.py

Website order: Dataset -> Load, then Performance -> Train eigenfaces (about 15 s: it also trains the detector),
then Detect / Recognize / Run evaluation / Test whole system. Preprocessing works right after loading.

## Data splits (no test-set peeking)
Per person: **train** (default 5 images) fits the eigenfaces, the gallery and the detector; **validation** (2) is used only
to choose the decision threshold (the distance where false-accept = false-reject); **test** (the rest) is used only to
report numbers. The threshold in the website, `main.py` and the tests comes from validation; the ROC/AUC/EER are
descriptions of the test scores and choose nothing.

## Files
| file | part |
|---|---|
| `imgio.py` | PGM reader/writer, PNG encoder, data URIs |
| `preprocessing.py` | grayscale, crop, bilinear resize, histogram equalization, z-score, `preprocess_face()` |
| `dataset.py` | dataset loading, train/validation/test split, synthetic demo faces |
| `eigenfaces.py` | PCA with the snapshot trick, projection, nearest-neighbour recognition, unknown-person threshold |
| `detection.py` | face detector: PCA face space + logistic regression, window pyramid, neighbour voting, NMS, skin gate |
| `pipeline.py` | the whole system: detect (or pre-cropped) -> alignment -> preprocess -> eigenface match |
| `evaluation.py` | accuracy, ROC/AUC/EER, confusion matrix, validation threshold, whole-system evaluation |
| `frontend_api.py`, `app.py` | Flask server |
| `main.py` | headless runner for the report numbers (`report/summary.txt`, `roc.csv/png`, `confusion_matrix.csv/png`, `eigenfaces.png`, `accuracy_vs_k.csv`) |
| `templates/`, `static/` | the website (no JS libraries; charts drawn on canvas) |

## How each requirement is met
1. **Standard face dataset**: ORL / AT&T (face-rec.org), folder-per-person, PGM read by our own reader.
2. **Detect faces (color or grayscale)**: `detection.FaceDetector`; colour images also get a YCbCr skin-colour check.
3. **Recognize by PCA/Eigen analysis**: `eigenfaces.EigenfaceModel` (Turk & Pentland): project, nearest training face,
   farther than the threshold = unknown. Two explicit modes: *photo* (faces must be detected first; none found = "No face
   found") and *already a cropped face* (ORL-style images, detection skipped).
4. **Performance + ROC**: `evaluation.evaluate`. For each test face and each person, score = distance to that person's
   closest training face; genuine vs impostor scores give TPR/FPR over all thresholds. Also rank-1 accuracy and a confusion matrix.

## Results (Olivetti copy of ORL, 64x64; 5 train / 2 validation / 3 test per person; seed 0; 95% variance = 101 eigenfaces)
Recognition on cropped test faces (120 test images): rank-1 accuracy 0.883, ROC AUC 0.983, EER 0.058.
Threshold 12.78 chosen on validation: accepts 95.8% of genuine and 9.7% of impostor test comparisons.

Whole system (`python main.py --detector`: 30 scenes of held-out test faces pasted on random backgrounds + 10 empty scenes):
faces found 40/52 (recall 0.77, precision 0.85); 0.70 false boxes per empty scene; of found faces 42.5% named correctly;
33% of all faces found AND named. With perfect boxes on the same scenes naming is only 69%, so most of the drop comes from the
artificial look of the pasted scenes (rescaling, brightness changes, blending), not only from the detector.
Your numbers will differ slightly by seed and split; re-run and quote your own.

## Honest limits (say these in the report)
* The detector is trained on the training faces pasted on synthetic backgrounds and has **not** been validated on real
  photographs with ground truth. A quick check on one real colour portrait (scikit-image's `astronaut`, test input only) found
  **no face**: it does not generalise to real photos yet. Use "Already a cropped face" mode for ORL-style pictures, and say so in the report. It suits frontal faces like ORL; it is not a crowd/profile detector.
* The whole-system test uses synthetic scenes, not real photos. The only fully real-data results are the cropped-face
  recognition numbers.
* Eigenfaces are sensitive to lighting, pose and alignment; accuracy at 5 training images/person is typical, not state of the art.

## Explaining the two models (analogies for the oral exam)
* **Eigenfaces**: imagine describing a face to a police sketch artist using a small kit of "ingredient faces" (the
  eigenfaces): "40% of ingredient 1, minus 10% of ingredient 2...". The recipe (K numbers) is the face's code; two photos of the
  same person should have similar recipes, so recognition = finding the closest recipe in the gallery.
* **Detector**: the same ingredient kit is a *face stencil*. A window that can be rebuilt well from the kit (small
  distance-from-face-space) and has a face-like recipe is probably a face. Logistic regression is just the referee that
  weighs those numbers into one probability; neighbour voting means one lone hit is ignored, but a face lights up many
  overlapping windows.
* **Validation vs test**: validation is the practice exam used to set the pass mark (threshold); test is the final exam
  that is graded only once.

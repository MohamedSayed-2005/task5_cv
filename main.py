"""
main.py - run the whole project without the website and write the numbers/figures for the report.

    python main.py                         # evaluate on data/orl, write report/
    python main.py --data data/orl --train 5 --variance 0.95 --seed 0
    python main.py --detector              # also measure the face detector on synthetic scenes
    python main.py --serve                 # start the website instead

Outputs in report/:  summary.txt, roc.csv, roc.png (curve drawn by our own rasteriser), eigenfaces.png,
                     mean_face.png, accuracy_vs_k.csv, confusion_matrix.csv/.png
"""
import argparse
import os

import numpy as np

from dataset import load_dataset, native_size, split_train_val_test
from detection import FaceDetector
from eigenfaces import EigenfaceModel
from evaluation import choose_threshold, evaluate, evaluate_end_to_end
from imgio import encode_png, stretch_to_uint8


def draw_curve_png(x, y, size=400, diagonal=True):
    """Tiny rasteriser: unit-square plot with grid and a thick curve. No text (add axis labels in the report)."""
    m = 30
    img = np.full((size, size, 3), 255, np.uint8)
    p = size - 2 * m

    def px(a, b):
        return int(round(m + a * p)), int(round(size - m - b * p))

    for t in np.linspace(0, 1, 5):                         # grid
        x0, y0 = px(t, 0)
        img[m:size - m, x0] = (215, 220, 226)
        x0, y0 = px(0, t)
        img[y0, m:size - m] = (215, 220, 226)
    img[size - m, m:size - m + 1] = 0
    img[m:size - m + 1, m] = 0

    def line(a, b, c, d, color, w=1):
        n = max(abs(c - a), abs(d - b), 1)
        for t in np.linspace(0, 1, n + 1):
            xx, yy = int(round(a + (c - a) * t)), int(round(b + (d - b) * t))
            img[max(0, yy - w):yy + w + 1, max(0, xx - w):xx + w + 1] = color

    if diagonal:
        a, b = px(0, 0)
        c, d = px(1, 1)
        line(a, b, c, d, (150, 150, 150))
    pts = [px(a, b) for a, b in zip(x, y)]
    for (a, b), (c, d) in zip(pts[:-1], pts[1:]):
        line(a, b, c, d, (11, 143, 140), 1)
    return encode_png(img)


def montage(images, cols):
    h, w = images[0].shape
    rows = int(np.ceil(len(images) / cols))
    canvas = np.zeros((rows * (h + 2), cols * (w + 2)), np.uint8)
    for i, im in enumerate(images):
        r, c = divmod(i, cols)
        canvas[r * (h + 2):r * (h + 2) + h, c * (w + 2):c * (w + 2) + w] = im
    return canvas


def run(args):
    os.makedirs(args.out, exist_ok=True)
    size = native_size(args.data) if args.size is None else tuple(args.size)
    ds = load_dataset(args.data, size=size, equalize=not args.no_equalize)
    tr, va, te = split_train_val_test(ds.y, args.train, args.val, args.seed)
    model = EigenfaceModel(args.variance).fit(ds.X[tr], ds.y[tr], ds.size)
    choice = choose_threshold(model, ds.X[va], ds.y[va])             # threshold chosen on VALIDATION only
    ev = evaluate(model, ds.X[te], ds.y[te], choice["threshold"])    # test split used only for the report
    op = ev["operating"]
    lines = [
        f"dataset            : {args.data}  ({ds.n_people} people, {len(ds.y)} images, {ds.size[0]}x{ds.size[1]} px)",
        f"split              : {len(tr)} train / {len(va)} validation / {len(te)} test  (seed {args.seed})",
        f"eigenfaces kept    : {model.k}  (>= {args.variance:.0%} variance)",
        f"rank-1 accuracy    : {ev['accuracy']:.4f}",
        f"ROC AUC            : {ev['auc']:.4f}",
        f"equal error rate   : {ev['eer']:.4f}  (test scores)",
        f"threshold          : {choice['threshold']:.3f}  (chosen on validation, EER there {choice['eer']:.4f})",
        f"at that threshold  : genuine accepted {op['tpr']:.4f}, impostors wrongly accepted {op['fpr']:.4f}  (test)",
        f"comparisons        : {ev['n_genuine']} genuine, {ev['n_impostor']} impostor",
    ]
    with open(os.path.join(args.out, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    np.savetxt(os.path.join(args.out, "roc.csv"), np.c_[ev["fpr"], ev["tpr"], ev["thresholds"]],
               delimiter=",", header="fpr,tpr,threshold", comments="")
    with open(os.path.join(args.out, "roc.png"), "wb") as f:
        f.write(draw_curve_png(ev["fpr"], ev["tpr"]))
    with open(os.path.join(args.out, "eigenfaces.png"), "wb") as f:
        f.write(encode_png(montage([stretch_to_uint8(c.reshape(ds.size)) for c in model.components[:20]], 5)))
    np.savetxt(os.path.join(args.out, "confusion_matrix.csv"), ev["confusion"], delimiter=",", fmt="%d",
               header=",".join(ds.names[p] for p in ev["people"]), comments="")
    with open(os.path.join(args.out, "confusion_matrix.png"), "wb") as f:
        c = ev["confusion"].astype(float)
        f.write(encode_png(np.kron(255 - np.rint(255 * c / max(c.max(), 1)).astype(np.uint8), np.ones((8, 8), np.uint8))))
    with open(os.path.join(args.out, "mean_face.png"), "wb") as f:
        f.write(encode_png(stretch_to_uint8(model.mean.reshape(ds.size))))
    # accuracy as a function of the number of eigenfaces
    rows = []
    full = EigenfaceModel(0.9999).fit(ds.X[tr], ds.y[tr], ds.size)
    for k in sorted({1, 2, 5, 10, 20, 40, 60, 80, 100, full.k}):
        if k > full.k:
            continue
        m = EigenfaceModel(0.9999, max_components=k).fit(ds.X[tr], ds.y[tr], ds.size)
        r = evaluate(m, ds.X[te], ds.y[te])
        rows.append((k, r["accuracy"], r["auc"]))
    np.savetxt(os.path.join(args.out, "accuracy_vs_k.csv"), np.array(rows), delimiter=",",
               header="k,accuracy,auc", comments="", fmt=["%d", "%.4f", "%.4f"])
    print("\n".join(lines))
    print("\n k   accuracy   auc")
    for k, a, u in rows:
        print(f"{k:3d}   {a:.4f}   {u:.4f}")

    if args.detector:
        det = FaceDetector(equalize=not args.no_equalize).fit([ds.image(i) for i in tr], verbose=True)
        ds.train_idx, ds.val_idx, ds.test_idx = tr, va, te
        s = evaluate_end_to_end(det, model, ds, choice["threshold"], n_scenes=args.scenes, seed=args.seed + 1)
        msg = [
            f"--- whole system on {s['n_scenes']} synthetic scenes of held-out test faces (+{s['n_empty_scenes']} face-free scenes) ---",
            f"detection          : {s['detected']}/{s['n_faces']} faces found (recall {s['recall']:.3f}), "
            f"precision {s['precision']:.3f}, {s['false_alarms']} false boxes",
            f"false alarms       : {s['false_alarms_per_empty_scene']:.2f} per face-free scene",
            f"identity           : {s['id_accuracy_of_detected']:.3f} correct among detected faces "
            f"({s['rejected_as_unknown']} rejected as unknown)",
            f"end-to-end         : {s['end_to_end_accuracy']:.3f} of ALL faces correctly found and named",
            f"reference          : {s['id_accuracy_with_true_boxes']:.3f} identity accuracy if the true boxes were given (scene look alone)",
        ]
        print("\n".join(msg))
        with open(os.path.join(args.out, "summary.txt"), "a") as f:
            f.write("\n".join(msg) + "\n")
    print(f"\nFiles written to {args.out}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/orl")
    ap.add_argument("--train", type=int, default=5, help="training images per person")
    ap.add_argument("--val", type=int, default=2, help="validation images per person (used only to pick the threshold)")
    ap.add_argument("--scenes", type=int, default=30, help="scenes for the end-to-end test")
    ap.add_argument("--variance", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, nargs=2, metavar=("H", "W"))
    ap.add_argument("--no-equalize", action="store_true")
    ap.add_argument("--detector", action="store_true")
    ap.add_argument("--out", default="report")
    ap.add_argument("--serve", action="store_true")
    a = ap.parse_args()
    if a.serve:
        from app import app
        app.run(threaded=True)
    else:
        run(a)

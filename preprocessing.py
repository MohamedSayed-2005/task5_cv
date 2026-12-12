"""
preprocessing.py - every operation here is plain numpy; no OpenCV, no skimage, no PIL processing.

Pipeline used for every face (dataset images AND uploaded images):

    RGB/gray -> grayscale -> center-crop to aspect -> resize (area-aware bilinear)
             -> histogram equalization -> [0,1] float vector (optionally z-scored)

The vector returned by `preprocess_face` is what PCA / eigenfaces should be trained on.
"""
import numpy as np

DEFAULT_SIZE = (80, 80)  # (height, width): detected faces are square crops


# --------------------------------------------------------------------------- basics
def to_grayscale(img):
    """ITU-R BT.601 luminance: 0.299 R + 0.587 G + 0.114 B. Gray input passes through. Returns float64."""
    a = np.asarray(img)
    if a.ndim == 2:
        return a.astype(np.float64)
    rgb = a[..., :3].astype(np.float64)
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def center_crop_to_aspect(img, aspect):
    """Crop the largest centered window with width/height == aspect (no stretching of faces)."""
    h, w = img.shape
    if w / h > aspect:          # too wide -> trim columns
        new_w = int(round(h * aspect))
        x0 = (w - new_w) // 2
        return img[:, x0:x0 + new_w]
    new_h = int(round(w / aspect))  # too tall -> trim rows
    y0 = (h - new_h) // 2
    return img[y0:y0 + new_h, :]


def box_blur(img, k):
    """k x k mean filter via a summed-area table (edge-replicated). k is forced odd."""
    k = int(k) | 1
    if k <= 1:
        return img
    pad = k // 2
    p = np.pad(img, pad, mode="edge")
    c = np.pad(np.cumsum(np.cumsum(p, axis=0), axis=1), ((1, 0), (1, 0)))
    s = c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]
    return s / (k * k)


def resize_bilinear(img, out_h, out_w):
    """Bilinear resize (pixel-center aligned). When shrinking a lot, a box pre-filter avoids aliasing."""
    img = np.asarray(img, dtype=np.float64)
    h, w = img.shape
    if (h, w) == (out_h, out_w):
        return img.copy()
    scale = max(h / out_h, w / out_w)
    if scale > 1.5:
        img = box_blur(img, int(round(scale)))
    ys = np.clip((np.arange(out_h) + 0.5) * h / out_h - 0.5, 0, h - 1)
    xs = np.clip((np.arange(out_w) + 0.5) * w / out_w - 0.5, 0, w - 1)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    top = img[np.ix_(y0, x0)] * (1 - wx) + img[np.ix_(y0, x1)] * wx
    bot = img[np.ix_(y1, x0)] * (1 - wx) + img[np.ix_(y1, x1)] * wx
    return top * (1 - wy) + bot * wy


def histogram(img, bins=256):
    g = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    return np.bincount(g.ravel(), minlength=bins)


def equalize_hist(img):
    """Classic histogram equalization: map gray levels through the normalised CDF. Returns uint8."""
    g = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    cdf = np.cumsum(np.bincount(g.ravel(), minlength=256))
    cdf_min = cdf[cdf > 0][0]
    n = g.size
    if n == cdf_min:            # flat image: nothing to equalize
        return g
    lut = np.clip(np.rint((cdf - cdf_min) / (n - cdf_min) * 255), 0, 255).astype(np.uint8)
    return lut[g]


def standardize(vec, eps=1e-8):
    """Zero mean / unit variance for one image vector (cancels global brightness and contrast)."""
    v = np.asarray(vec, dtype=np.float64)
    return (v - v.mean()) / (v.std() + eps)


# --------------------------------------------------------------------------- pipeline
def preprocess_face(img, size=DEFAULT_SIZE, equalize=True, zscore=False, return_stages=False):
    """
    Full pipeline. `size` is (height, width).

    Returns (face_uint8, vector) or, with return_stages=True, (face_uint8, vector, stages) where
    stages is an ordered dict of the intermediate uint8 images - the frontend shows these.
      face_uint8  (H, W) uint8 image after equalization
      vector      (H*W,) float64 in [0, 1] (or z-scored if zscore=True)
    """
    out_h, out_w = size
    stages = {}
    gray = to_grayscale(img)
    stages["grayscale"] = np.clip(np.rint(gray), 0, 255).astype(np.uint8)
    cropped = center_crop_to_aspect(gray, out_w / out_h)
    stages["cropped"] = np.clip(np.rint(cropped), 0, 255).astype(np.uint8)
    resized = resize_bilinear(cropped, out_h, out_w)
    stages["resized"] = np.clip(np.rint(resized), 0, 255).astype(np.uint8)
    face = equalize_hist(resized) if equalize else stages["resized"]
    if equalize:
        stages["equalized"] = face
    vec = face.astype(np.float64).ravel() / 255.0
    if zscore:
        vec = standardize(vec)
    return (face, vec, stages) if return_stages else (face, vec)

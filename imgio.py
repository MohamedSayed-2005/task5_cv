"""
imgio.py - image input/output written from scratch (numpy + Python stdlib only).

  read_pgm / write_pgm   ORL / AT&T faces ship as binary PGM (P5)
  encode_png             PNG writer (zlib + struct + crc32) used to send images to the browser
  to_data_uri            PNG as a base64 data: URI, ready for <img src="...">
  load_image             PGM natively; PNG/JPG/BMP only through Pillow, if it is installed
                         (Pillow is used purely as a file *decoder*; no image processing is done with it)
"""
import base64
import os
import struct
import zlib

import numpy as np


# --------------------------------------------------------------------------- PGM
def _pgm_tokens(data, count, pos=0):
    """Read `count` whitespace-separated header tokens, skipping # comments."""
    tokens = []
    n = len(data)
    while len(tokens) < count:
        while pos < n and data[pos:pos + 1].isspace():
            pos += 1
        if pos < n and data[pos:pos + 1] == b"#":
            while pos < n and data[pos:pos + 1] != b"\n":
                pos += 1
            continue
        start = pos
        while pos < n and not data[pos:pos + 1].isspace():
            pos += 1
        tokens.append(data[start:pos])
    return tokens, pos


def read_pgm(path):
    """Read a P2 (ascii) or P5 (binary) PGM file -> 2-D uint8 array (16-bit files are scaled to 8-bit)."""
    with open(path, "rb") as f:
        data = f.read()
    (magic, w, h, maxval), pos = _pgm_tokens(data, 4)
    w, h, maxval = int(w), int(h), int(maxval)
    if magic == b"P5":
        pos += 1  # exactly one whitespace byte after maxval
        if maxval < 256:
            img = np.frombuffer(data, dtype=np.uint8, count=w * h, offset=pos)
        else:
            img = np.frombuffer(data, dtype=">u2", count=w * h, offset=pos).astype(np.float64)
            img = np.rint(img * 255.0 / maxval).astype(np.uint8)
    elif magic == b"P2":
        vals = np.array(data[pos:].split(), dtype=np.float64)[: w * h]
        img = np.rint(vals * 255.0 / maxval).astype(np.uint8)
    else:
        raise ValueError(f"{path}: not a PGM file (magic {magic!r})")
    return img.reshape(h, w).copy()


def write_pgm(path, img):
    img = _to_uint8(img)
    h, w = img.shape
    with open(path, "wb") as f:
        f.write(f"P5\n{w} {h}\n255\n".encode("ascii"))
        f.write(img.tobytes())


# --------------------------------------------------------------------------- PNG out
def _to_uint8(arr):
    a = np.asarray(arr)
    if a.dtype == np.uint8:
        return a
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


def encode_png(arr):
    """uint8 (or float 0..255) array, shape (H,W) / (H,W,3) / (H,W,4) -> PNG bytes."""
    a = _to_uint8(arr)
    if a.ndim == 2:
        ctype, ch = 0, 1
    elif a.ndim == 3 and a.shape[2] in (3, 4):
        ch = a.shape[2]
        ctype = 2 if ch == 3 else 6
    else:
        raise ValueError("encode_png expects (H,W), (H,W,3) or (H,W,4)")
    h, w = a.shape[:2]
    rows = a.reshape(h, w * ch)
    raw = np.concatenate([np.zeros((h, 1), np.uint8), rows], axis=1).tobytes()  # filter byte 0 per row

    def chunk(tag, body):
        return (struct.pack(">I", len(body)) + tag + body
                + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF))

    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6))
            + chunk(b"IEND", b""))


def to_data_uri(arr):
    return "data:image/png;base64," + base64.b64encode(encode_png(arr)).decode("ascii")


def stretch_to_uint8(v):
    """Min-max stretch any float array to 0..255 (for showing eigenfaces, difference images, ...)."""
    v = np.asarray(v, dtype=np.float64)
    lo, hi = v.min(), v.max()
    if hi - lo < 1e-12:
        return np.zeros(v.shape, np.uint8)
    return np.rint((v - lo) / (hi - lo) * 255).astype(np.uint8)


# --------------------------------------------------------------------------- generic loader
def load_image(path):
    """Load a dataset image. PGM is decoded by our own reader; other formats need Pillow."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".pgm",):
        return read_pgm(path)
    try:
        from PIL import Image  # decoder only
    except ImportError as e:
        raise RuntimeError(
            f"{os.path.basename(path)}: only .pgm can be read without Pillow. "
            "Run `pip install pillow` (decoding only) or convert the dataset to PGM."
        ) from e
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB" if im.mode not in ("L", "I;16") else "L"))

"""
prepare_data.py - get a copy of the ORL / Olivetti faces into data/orl/s1..s40/1..10.pgm.

The official ORL (AT&T) download is listed at http://www.face-rec.org/databases/ - if you use that, just unzip it to
data/orl (it already has this layout) and skip this script. For convenience this script downloads the public
"Olivetti-PNG" copy (the same 400 images, 64x64 px, ordered by person) from GitHub and converts it to PGM.
Pillow is used here only to DECODE the PNG files; all processing in the project is our own code.

    python prepare_data.py
"""
import io
import os
import urllib.request
import zipfile

import numpy as np
from PIL import Image

from imgio import write_pgm

URL = "https://codeload.github.com/lloydmeta/Olivetti-PNG/zip/refs/heads/master"
OUT = "data/orl"

print("Downloading Olivetti faces ...")
with urllib.request.urlopen(URL, timeout=60) as r:
    z = zipfile.ZipFile(io.BytesIO(r.read()))
n = 0
for i in range(400):
    name = f"Olivetti-PNG-master/images/image-{i}.png"
    img = np.asarray(Image.open(io.BytesIO(z.read(name))).convert("L"))
    folder = os.path.join(OUT, f"s{i // 10 + 1}")
    os.makedirs(folder, exist_ok=True)
    write_pgm(os.path.join(folder, f"{i % 10 + 1}.pgm"), img)
    n += 1
print(f"Wrote {n} images to {OUT}/ (40 people x 10 images)")

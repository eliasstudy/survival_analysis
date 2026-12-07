#!/usr/bin/env python3
"""Image assets for bidirectional_mcat.tex: a real TCGA-KIRC slide (open access, loaded from the public GDC tile service),
three of its patches, and the k-means clusters that the trained model (v5, fold in which this patient is a test patient)
assigns to its patches.  Needs torch, h5py, Pillow.   Run once:  python make_bidirectional_assets.py
"""
import glob
import io
import json
import math
import urllib.request
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = HERE / "bidirectional_assets"
COHORT = REPO.parent / "Datensatz/data-transfer-student/TCGA-KIRC"
RUN = Path(glob.glob(str(REPO / "models_training_notebooks/mcat_bidirectional_families_g2p/runs/*KIRC*both*20261205_183627"))[0])
SLIDE, UUID, FOLD = "TCGA-A3-3347-01Z-00-DX1.a06c9ca5-97d5-46a8-95e5-7bf9570a6dc7", "81710f13-5cdb-4634-ab2a-1ccd0e3963f1", 1
COLORS = ["#E58BB0", "#4BB3A6", "#8CC152", "#F4A259", "#5D8AA8", "#EDC948", "#9B8FD4", "#B07A5F"]
URL = "https://api.gdc.cancer.gov/tile/"


def get(url):
    return urllib.request.urlopen(url, timeout=120).read()


META = json.loads(get(f"{URL}metadata/{UUID}"))
W, H, T, OV = (int(META[k]) for k in ("Width", "Height", "TileSize", "Overlap"))
MAX = math.ceil(math.log2(max(W, H)))


def region(level, x0, y0, x1, y1):
    """Region in pixel coordinates of the given deep-zoom level."""
    im = Image.new("RGB", (x1 - x0, y1 - y0), "white")
    for i in range(x0 // T, (x1 - 1) // T + 1):
        for j in range(y0 // T, (y1 - 1) // T + 1):
            t = Image.open(io.BytesIO(get(f"{URL}{UUID}?level={level}&x={i}&y={j}"))).convert("RGB")
            im.paste(t, (i * T - (OV if i else 0) - x0, j * T - (OV if j else 0) - y0))
    return im


OUT.mkdir(exist_ok=True)
with h5py.File(COHORT / f"wsi_features/conch_v15/{SLIDE}.h5") as f:
    feats, xy, ps = torch.tensor(f["features"][:]).float(), f["coords"][:], int(f["coords"].attrs["patch_size_level0"])
proto = torch.load(RUN / f"checkpoints/last_model_fold_{FOLD}.pt", map_location="cpu")["cluster_queries.prototypes"]
sim = F.normalize(feats, dim=-1) @ proto.T
k = sim.argmax(1).numpy()
n = np.bincount(k, minlength=8)
print("patches", len(k), "cluster sizes", n, "patch size", ps)

# slide overview, cropped to the tissue
lv = 11
s = 2 ** (MAX - lv)
pad = 2 * ps
x0, y0 = np.maximum(xy.min(0) - pad, 0)
x1, y1 = np.minimum(xy.max(0) + ps + pad, (W, H))
box = [int(v / s) for v in (x0, y0, x1, y1)]
im = region(lv, *box)
im.resize((900, round(900 * im.height / im.width)), Image.LANCZOS).save(OUT / "slide.jpg", quality=92)
print("slide", box[2] - box[0], box[3] - box[1])

# cluster map (one pixel per patch, transparent background), same crop
g = np.round((xy - xy.min(0)) / ps).astype(int)
m = np.zeros((g[:, 1].max() + 1, g[:, 0].max() + 1, 4), np.uint8)
rank = np.argsort(np.argsort(-n))              # largest cluster gets the first colour
for (i, j), z in zip(g, k):
    m[j, i] = [int(COLORS[rank[z]][q:q + 2], 16) for q in (1, 3, 5)] + [255]
Image.fromarray(m).resize((m.shape[1] * 12, m.shape[0] * 12), Image.NEAREST).save(OUT / "clusters.png")
print("clusters", m.shape[1], m.shape[0])

# the most typical patch of the three largest clusters
for q, z in enumerate(np.argsort(-n)[:3]):
    x, y = xy[np.where(k == z)[0][sim[k == z, z].argmax()]]
    f_ = 2 if ps > 512 else 1
    p = region(MAX - (f_ - 1), x // f_, y // f_, (x + ps) // f_, (y + ps) // f_)
    p.resize((320, 320), Image.LANCZOS).save(OUT / f"patch{q + 1}.jpg", quality=92)

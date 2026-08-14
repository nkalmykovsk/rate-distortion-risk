#!/usr/bin/env python3
"""Round-8: per-image license/attribution for the public gallery.

Downloads the official COCO val2017 image-info annotations (~1 MB zip
'image_info' variant is not public; we use the captions zip's images block
via the annotations_trainval2017 zip already popular, but to stay light we
fetch the per-image metadata from the COCO API mirror JSON). Simplest robust
route: the val2017 'instances' JSON inside annotations_trainval2017.zip.
Extracts flickr_url, coco_url, and license for the gallery image ids.
"""
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

AN = Path("/app/fc-pilot/analysis")
GALLERY_COCO = [315492, 170191, 90284, 370813, 288062, 541634]
LIC_NAMES = {
    1: "Attribution-NonCommercial-ShareAlike (CC BY-NC-SA 2.0)",
    2: "Attribution-NonCommercial (CC BY-NC 2.0)",
    3: "Attribution-NonCommercial-NoDerivs (CC BY-NC-ND 2.0)",
    4: "Attribution (CC BY 2.0)",
    5: "Attribution-ShareAlike (CC BY-SA 2.0)",
    6: "Attribution-NoDerivs (CC BY-ND 2.0)",
    7: "No known copyright restrictions (Flickr commons)",
    8: "United States Government Work",
}
URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"

cache = Path("/app/fc-pilot/data/annotations_trainval2017.zip")
if not cache.exists():
    print("downloading COCO annotations (~241 MB)...", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(URL, cache)
with zipfile.ZipFile(cache) as z:
    with z.open("annotations/captions_val2017.json") as f:
        images = json.load(f)["images"]
idx = {im["id"]: im for im in images}
rows = []
for gid in GALLERY_COCO:
    im = idx.get(gid)
    if im is None:
        rows.append({"image_id": gid, "error": "not in val2017"})
        continue
    rows.append({
        "image_id": gid,
        "file_name": im["file_name"],
        "flickr_url": im.get("flickr_url", ""),
        "coco_url": im.get("coco_url", ""),
        "license_id": im.get("license", ""),
        "license": LIC_NAMES.get(im.get("license"), "unknown"),
    })
t = pd.DataFrame(rows)
t.to_csv(AN / "gallery_attribution.csv", index=False)
print(t.to_string(index=False))

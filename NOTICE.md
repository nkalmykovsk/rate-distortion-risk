# Attributions and data licensing

The MIT LICENSE in this repository covers the harness/analysis **code**.
The measurement tables (`data/analysis/`, `data/runs/`, `data/legacy/` CSVs and NPZ files)
are released under **CC BY 4.0**; cite the paper when reusing them.

Everything listed below belongs to its respective owners and is covered by
neither license above.

## Datasets (inputs and the gallery strips derived from them)
- **Kodak PhotoCD test set** (kodim01-24): unrestricted research use.
- **DIV2K** (Agustsson & Timofte, CVPRW 2017): academic use per the DIV2K
  license.
- **COCO val2017** (Lin et al., ECCV 2014): images originate from Flickr
  under various CC licenses; annotations CC-BY 4.0. Gallery strips that
  show COCO images (file names `000000*`) are derivative visualizations for
  scientific commentary; consult the per-image Flickr license before any
  other reuse.

## Model weights (hashes in data/analysis/checkpoint_hashes_v4.txt)
- CoD-Lite (Jia et al.), StableCodec + ELIC (Zhang et al. / He et al.),
  SD-Turbo (Stability AI, non-commercial license), MS-ILLM (Muckley et al.,
  Meta), mbt2018-mean via CompressAI (InterDigital), DINOv2 and DETR (Meta),
  facenet-pytorch VGGFace2 weights. Each is subject to its own license; this
  repository redistributes none of them, only sha256 hashes and download
  provenance.

## Per-image gallery attribution

| strip | source image | dataset | license |
|---|---|---|---|
| 01_scene_invention | COCO val2017 id 315492 | COCO / Flickr | CC BY 2.0 |
| 02_identity_change | COCO val2017 id 170191 | COCO / Flickr | CC BY-NC-SA 2.0 (this strip inherits BY-NC-SA) |
| 03_text_pseudoglyphs | COCO val2017 id 90284 | COCO / Flickr | CC BY 2.0 |
| 04_crowd_dissolves | DIV2K 0505 | DIV2K | academic research use |
| 05_object_morph | COCO val2017 id 370813 | COCO / Flickr | CC BY-NC-SA 2.0 (this strip inherits BY-NC-SA) |
| 06_people_reinvented | DIV2K 0425 | DIV2K | academic research use |
| 07_dish_reinvented | COCO val2017 id 541634 | COCO / Flickr | CC BY 2.0 |

Flickr source URLs and license ids: `data/analysis/gallery_attribution.csv`
(author attribution is via the linked source pages). License deeds:
[CC BY 2.0](https://creativecommons.org/licenses/by/2.0/),
[CC BY-NC-SA 2.0](https://creativecommons.org/licenses/by-nc-sa/2.0/),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (our data tables).
Strips are derivative scientific visualizations (codec reconstructions of
the source image). COCO val2017 id 288062 (CC BY-NC-ND 2.0) was considered
for the StableCodec strip and **excluded**: ND forbids derivatives.

The human panel data in `study/` (labels, key, reports) are our own data,
released under CC BY 4.0. Raters are identified only by opaque pre-issued
tokens; no personal information was collected or is contained in this
repository.

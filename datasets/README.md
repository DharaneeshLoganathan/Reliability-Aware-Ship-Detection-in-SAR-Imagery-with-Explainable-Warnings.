# Datasets Directory

Place the authentic downloaded archives here (do **not** commit large raw images to Git):

1. `SSDD/` — Official SAR Ship Detection Dataset (1,160 images, 2,456 ship instances).
   - Release paper: https://www.mdpi.com/2072-4292/13/18/3690
   - Inspect structure after extraction with `python scripts/inspect_datasets.py`.
2. `HRSID/` — High-Resolution SAR Images Dataset (5,604 images, 16,951 ship instances, COCO JSON).
   - Repository: https://github.com/chaozhong2010/HRSID
   - Kept strictly separate for external generalization testing.
3. `background/` — 400 verified ship-free SAR background images from HRSID authors.
   - Kept strictly separate for independent false-alarm evaluation.
4. `processed/` — Created automatically by `scripts/prepare_datasets.py` with leakage-safe splits and manifests.

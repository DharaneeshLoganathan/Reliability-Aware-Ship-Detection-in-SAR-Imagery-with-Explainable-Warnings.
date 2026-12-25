
from pathlib import Path
from collections import defaultdict
from PIL import Image

import hashlib
import json
import shutil
import math
import yaml


ROOT = Path(__file__).resolve().parents[1]

SOURCE = (

    ROOT / "dataset"

    / "HRSID_jpg"

    / "HRSID_JPG"
)

SSDD = (

    ROOT / "processed_dataset"

    / "SSDD_YOLO_v2"
)

OUTPUT = (

    ROOT / "processed_dataset"

    / "HRSID_YOLO_external"
)


def image_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def main():

    if OUTPUT.exists() and any(OUTPUT.iterdir()):

        raise FileExistsError(
            f"Output folder already exists: {OUTPUT}. "
            "Rename it before rerunning."
        )

    annotation_path = (

        SOURCE / "annotations"

        / "test2017.json"
    )

    with open(
        annotation_path,
        encoding="utf-8-sig"
    ) as f:

        data = json.load(f)

    print(
        "Original HRSID test images:",
        len(data["images"])
    )

    print(
        "Original HRSID ship annotations:",
        len(data["annotations"])
    )

    ship_ids = {

        category["id"]

        for category in data["categories"]

        if category["name"].lower() == "ship"
    }

    if len(ship_ids) != 1:

        raise ValueError(
            "Invalid ship category"
        )

    # =============================================
    # CHECK OVERLAP WITH SSDD
    # =============================================

    print("\nChecking overlap with SSDD...")

    ssdd_hashes = set()

    for path in (
        SSDD / "images"
    ).rglob("*.jpg"):

        ssdd_hashes.add(
            image_hash(path)
        )

    annotations = defaultdict(list)

    for ann in data["annotations"]:

        annotations[
            ann["image_id"]
        ].append(ann)

    image_dir = OUTPUT / "images" / "test"

    label_dir = OUTPUT / "labels" / "test"

    image_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    label_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    seen_hashes = set()

    used_stems = set()

    excluded_overlap = []

    excluded_duplicates = []

    saved_images = 0

    saved_ships = 0

    clipped_boxes = 0

    manifest = []

    # =============================================
    # CONVERT COCO ANNOTATIONS TO YOLO
    # =============================================

    for img in sorted(

        data["images"],

        key=lambda item: item["file_name"]
    ):

        filename = Path(
            img["file_name"]
        ).name

        source_image = (

            SOURCE / "JPEGImages"

            / filename
        )

        if not source_image.exists():

            raise FileNotFoundError(
                source_image
            )

        digest = image_hash(
            source_image
        )

        if digest in ssdd_hashes:

            excluded_overlap.append(
                filename
            )

            continue

        if digest in seen_hashes:

            excluded_duplicates.append(
                filename
            )

            continue

        seen_hashes.add(digest)

        with Image.open(source_image) as picture:

            width, height = picture.size

            picture.verify()

        if (width, height) != (

            img["width"],

            img["height"]
        ):

            raise ValueError(
                f"Image size mismatch: {filename}"
            )

        stem = Path(filename).stem

        if stem in used_stems:

            raise ValueError(
                f"Duplicate filename: {filename}"
            )

        used_stems.add(stem)

        labels = []

        for ann in annotations[img["id"]]:

            if ann["category_id"] not in ship_ids:

                raise ValueError(
                    "Unexpected category"
                )

            if ann.get("iscrowd", 0):

                raise ValueError(
                    f"Crowd annotation needs review: {filename}"
                )

            x, y, w, h = map(
                float,
                ann["bbox"]
            )

            if not all(

                math.isfinite(v)

                for v in (x, y, w, h)
            ):

                raise ValueError(
                    f"Invalid coordinates: {filename}"
                )

            if w <= 0 or h <= 0:

                raise ValueError(
                    f"Invalid bounding box: {filename}"
                )

            x1 = max(0, x)

            y1 = max(0, y)

            x2 = min(width, x + w)

            y2 = min(height, y + h)

            if (

                x1 != x or y1 != y

                or x2 != x + w

                or y2 != y + h
            ):

                clipped_boxes += 1

            if x2 <= x1 or y2 <= y1:

                raise ValueError(
                    f"Bounding box outside image: {filename}"
                )

            xc = (
                (x1 + x2) / 2
            ) / width

            yc = (
                (y1 + y2) / 2
            ) / height

            bw = (x2 - x1) / width

            bh = (y2 - y1) / height

            labels.append(

                f"0 {xc:.8f} {yc:.8f} "

                f"{bw:.8f} {bh:.8f}"
            )

            saved_ships += 1

        if source_image.suffix.lower() not in {
            ".jpg", ".jpeg"
        }:

            raise ValueError(
                f"Unexpected image format: {filename}"
            )

        output_name = f"{stem}.jpg"

        shutil.copy2(

            source_image,

            image_dir / output_name
        )

        (label_dir / f"{stem}.txt").write_text(

            "\n".join(labels),

            encoding="utf-8"
        )

        manifest.append({

            "source": filename,

            "output": output_name
        })

        saved_images += 1

        if saved_images % 100 == 0:

            print(
                f"{saved_images} images prepared"
            )

    # =============================================
    # VERIFY GENERATED FILES
    # =============================================

    image_stems = {

        path.stem

        for path in image_dir.glob("*.jpg")
    }

    label_stems = {

        path.stem

        for path in label_dir.glob("*.txt")
    }

    if image_stems != label_stems:

        raise ValueError(
            "Image-label mismatch"
        )

    # =============================================
    # EXTERNAL EVALUATION CONFIGURATION
    # =============================================

    config = {

        "path": OUTPUT.as_posix(),

        "train": (
            SSDD / "images" / "train"
        ).as_posix(),

        "val": (
            SSDD / "images" / "val"
        ).as_posix(),

        "test": "images/test",

        "nc": 1,

        "names": {
            0: "ship"
        }
    }

    with open(

        OUTPUT / "data.yaml",

        "w",

        encoding="utf-8"

    ) as f:

        yaml.safe_dump(
            config,
            f,
            sort_keys=False
        )

    report = {

        "original_test_images": len(
            data["images"]
        ),

        "original_ship_annotations": len(
            data["annotations"]
        ),

        "prepared_test_images": saved_images,

        "prepared_ship_annotations": saved_ships,

        "excluded_ssdd_overlap":
            excluded_overlap,

        "excluded_internal_duplicates":
            excluded_duplicates,

        "clipped_boxes": clipped_boxes
    }

    with open(

        OUTPUT / "preparation_report.json",

        "w",

        encoding="utf-8"

    ) as f:

        json.dump(
            report,
            f,
            indent=4
        )

    with open(

        OUTPUT / "manifest.json",

        "w",

        encoding="utf-8"

    ) as f:

        json.dump(
            manifest,
            f,
            indent=4
        )

    print("\nHRSID PREPARATION RESULTS")

    print(
        json.dumps(
            report,
            indent=4
        )
    )

    print("\nHRSID PREPARATION COMPLETED")

    print("Output folder:", OUTPUT)


if __name__ == "__main__":

    main()

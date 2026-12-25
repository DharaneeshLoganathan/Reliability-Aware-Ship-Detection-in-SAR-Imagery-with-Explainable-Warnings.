
from pathlib import Path
from collections import defaultdict
from PIL import Image
import hashlib
import json
import random
import shutil
import math
import yaml

# =====================================================
# CONFIGURATION
# =====================================================

ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    ROOT / "dataset"
    / "Official-SSDD-OPEN"
    / "Official-SSDD-OPEN"
    / "BBox_SSDD"
    / "coco_style"
)

OUTPUT = ROOT / "processed_dataset" / "SSDD_YOLO_v2"

SEED = 42

random.seed(SEED)

# =====================================================
# LOAD COCO ANNOTATIONS
# =====================================================

print("Loading SSDD dataset...")

with open(
    SOURCE / "annotations" / "train.json",
    encoding="utf-8-sig"
) as f:
    train_data = json.load(f)

with open(
    SOURCE / "annotations" / "test.json",
    encoding="utf-8-sig"
) as f:
    test_data = json.load(f)

print("Original training images:", len(train_data["images"]))
print("Original testing images:", len(test_data["images"]))

assert len(train_data["images"]) == 928
assert len(test_data["images"]) == 232

# =====================================================
# IMAGE HASH FUNCTION
# =====================================================

def image_hash(img, partition):

    filename = Path(img["file_name"]).name

    image_path = (
        SOURCE / "images" / partition / filename
    )

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    return hashlib.sha256(
        image_path.read_bytes()
    ).hexdigest()


# =====================================================
# IDENTIFY DUPLICATE IMAGES
# =====================================================

print("\nChecking duplicate images...")

test_hashes = {
    image_hash(img, "test")
    for img in test_data["images"]
}

groups = defaultdict(list)
excluded = []

for img in sorted(
    train_data["images"],
    key=lambda item: item["file_name"]
):

    digest = image_hash(img, "train")

    if digest in test_hashes:

        excluded.append(img["file_name"])

    else:

        groups[digest].append(img)

duplicate_groups = [
    group for group in groups.values()
    if len(group) > 1
]

print(
    "Duplicate training image groups:",
    len(duplicate_groups)
)

print(
    "Images excluded due to test overlap:",
    len(excluded)
)

print(
    "Duplicate files within official test:",
    len(test_data["images"]) - len(test_hashes)
)

# =====================================================
# CREATE DATASET PARTITIONS
# =====================================================

all_groups = list(groups.values())

random.Random(SEED).shuffle(all_groups)

targets = {
    "train": 650,
    "val": 92,
    "reliability": 116,
    "calibration": 70
}

partitions = {
    name: []
    for name in targets
}

for group in all_groups:

    selected_split = max(
        targets,
        key=lambda name: (
            targets[name] - len(partitions[name])
        ) / targets[name]
    )

    partitions[selected_split].extend(group)

splits = {
    name: (items, train_data, "train")
    for name, items in partitions.items()
}

splits["test"] = (
    test_data["images"],
    test_data,
    "test"
)

# =====================================================
# CHECK OUTPUT DIRECTORY
# =====================================================

if OUTPUT.exists() and any(OUTPUT.iterdir()):

    raise FileExistsError(
        f"Output already exists: {OUTPUT}\n"
        "Rename the existing output folder before rerunning."
    )

# =====================================================
# COCO TO YOLO CONVERSION
# =====================================================

seen_hashes = {}
manifest = {}
summary = {}

print("\nPreparing YOLO dataset...")

for split, (items, data, source_split) in splits.items():

    image_dir = OUTPUT / "images" / split
    label_dir = OUTPUT / "labels" / split

    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    annotations = defaultdict(list)

    for annotation in data["annotations"]:

        annotations[
            annotation["image_id"]
        ].append(annotation)

    ship_count = 0
    manifest[split] = []
    used_stems = set()

    # Identify ship category

    ship_ids = {
        category["id"]
        for category in data["categories"]
        if category["name"].lower() == "ship"
    }

    if len(ship_ids) != 1:
        raise ValueError("Invalid ship category definition")

    for img in items:

        filename = Path(img["file_name"]).name
        stem = Path(filename).stem

        if stem in used_stems:

            raise ValueError(
                f"Duplicate output filename: {filename}"
            )

        used_stems.add(stem)

        source_image = (
            SOURCE / "images"
            / source_split / filename
        )

        if not source_image.exists():
            raise FileNotFoundError(source_image)

        # Verify image validity and dimensions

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

        if width <= 0 or height <= 0:

            raise ValueError(
                f"Invalid image dimensions: {filename}"
            )

        # Verify duplicate leakage

        digest = image_hash(img, source_split)

        if digest in seen_hashes:

            previous_split = seen_hashes[digest]

            if previous_split != split:

                raise ValueError(
                    f"Duplicate across splits: {filename}"
                )

        seen_hashes[digest] = split

        labels = []

        # Convert COCO bounding boxes to YOLO format

        for ann in annotations[img["id"]]:

            if ann["category_id"] not in ship_ids:

                raise ValueError(
                    "Unexpected object category"
                )

            x, y, w, h = map(float, ann["bbox"])

            if not all(
                math.isfinite(value)
                for value in (x, y, w, h)
            ):

                raise ValueError(
                    f"Invalid coordinates: {filename}"
                )

            if w <= 0 or h <= 0:

                raise ValueError(
                    f"Invalid bounding box: {filename}"
                )

            # Clip bounding boxes to image boundaries

            x1 = max(0, x)
            y1 = max(0, y)

            x2 = min(width, x + w)
            y2 = min(height, y + h)

            if x2 <= x1 or y2 <= y1:

                raise ValueError(
                    f"Bounding box outside image: {filename}"
                )

            # Normalize bounding box coordinates

            x_center = ((x1 + x2) / 2) / width
            y_center = ((y1 + y2) / 2) / height

            box_width = (x2 - x1) / width
            box_height = (y2 - y1) / height

            labels.append(
                f"0 {x_center:.8f} "
                f"{y_center:.8f} "
                f"{box_width:.8f} "
                f"{box_height:.8f}"
            )

            ship_count += 1

        # Copy original image

        shutil.copy2(
            source_image,
            image_dir / filename
        )

        # Save YOLO annotation

        label_file = label_dir / f"{stem}.txt"

        label_file.write_text(
            "\n".join(labels),
            encoding="utf-8"
        )

        manifest[split].append(filename)

    summary[split] = {
        "images": len(items),
        "ships": ship_count
    }

    print(
        f"{split}: "
        f"{len(items)} images, "
        f"{ship_count} ships"
    )

# =====================================================
# CREATE YOLO DATA.YAML
# =====================================================

config = {
    "path": OUTPUT.as_posix(),
    "train": "images/train",
    "val": "images/val",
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

# =====================================================
# SAVE DATASET MANIFEST
# =====================================================

with open(
    OUTPUT / "split_manifest.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        manifest,
        f,
        indent=4
    )

# =====================================================
# SAVE DATASET SUMMARY
# =====================================================

with open(
    OUTPUT / "dataset_summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=4
    )

# =====================================================
# SAVE DUPLICATE REPORT
# =====================================================

duplicate_report = {
    "random_seed": SEED,
    "duplicate_training_groups": [
        [img["file_name"] for img in group]
        for group in duplicate_groups
    ],
    "excluded_training_images": excluded,
    "duplicate_test_file_count": (
        len(test_data["images"]) - len(test_hashes)
    )
}

with open(
    OUTPUT / "duplicate_report.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        duplicate_report,
        f,
        indent=4
    )

# =====================================================
# FINAL VERIFICATION
# =====================================================

print("\n" + "=" * 60)
print("FINAL DATASET VERIFICATION")
print("=" * 60)

for split in splits:

    image_files = list(
        (OUTPUT / "images" / split).glob("*")
    )

    label_files = list(
        (OUTPUT / "labels" / split).glob("*.txt")
    )

    image_stems = {
        file.stem for file in image_files
    }

    label_stems = {
        file.stem for file in label_files
    }

    if (
        image_stems != label_stems
        or len(image_files) != len(label_files)
    ):

        raise ValueError(
            f"Image-label mismatch in {split}"
        )

    print(
        f"{split}: "
        f"{len(image_files)} images | "
        f"{len(label_files)} labels | VERIFIED"
    )

print("\n" + "=" * 60)
print("DATASET PREPARATION COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nDataset location:", OUTPUT)

print(
    "YOLO configuration:",
    OUTPUT / "data.yaml"
)

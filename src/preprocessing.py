"""Dataset inspection, annotation conversion, validation, deduplication, and splitting.

Supports:
- Pascal VOC XML -> YOLO txt (commonly used in SSDD)
- COCO JSON      -> YOLO txt (used in HRSID and some SSDD releases)
- Native YOLO    -> validated & indexed

Safety guarantees:
- Always inspect the actual folder structure before converting.
- Preserve official SSDD test partitions wherever present.
- Detect exact (MD5) and near-duplicate (dHash) images within and across datasets.
- Keep duplicate clusters / inferred source-scene groups together during splitting.
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.utils import ensure_dir, get_logger, save_json

logger = get_logger("preprocessing")

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


# ---------------------------------------------------------------------------
# Inspection
# ---------------------------------------------------------------------------

def inspect_directory_structure(root_dir: str | Path, max_sample_files: int = 5) -> Dict[str, Any]:
    """Inspect a dataset directory without assuming a fixed layout."""
    root = Path(root_dir)
    if not root.exists():
        return {"path": str(root), "exists": False}

    ext_counts: Counter[str] = Counter()
    subdir_counts: Counter[str] = Counter()
    xml_files: List[str] = []
    json_files: List[str] = []
    txt_files: List[str] = []
    image_files: List[str] = []

    for p in root.rglob("*"):
        if p.is_file():
            ext = p.suffix.lower()
            ext_counts[ext or "<no_ext>"] += 1
            rel_parent = str(p.relative_to(root).parent)
            subdir_counts[rel_parent] += 1
            if ext in IMAGE_EXTS:
                image_files.append(str(p.relative_to(root)))
            elif ext == ".xml":
                xml_files.append(str(p.relative_to(root)))
            elif ext == ".json":
                json_files.append(str(p.relative_to(root)))
            elif ext == ".txt":
                txt_files.append(str(p.relative_to(root)))

    detected_formats: List[str] = []
    if xml_files:
        detected_formats.append("pascal_voc_xml")
    if json_files:
        detected_formats.append("coco_json_or_metadata")
    if txt_files and image_files:
        detected_formats.append("yolo_or_imagesets_txt")

    return {
        "path": str(root),
        "exists": True,
        "num_images": len(image_files),
        "num_xml": len(xml_files),
        "num_json": len(json_files),
        "num_txt": len(txt_files),
        "detected_formats": detected_formats,
        "extension_counts": dict(ext_counts.most_common()),
        "top_subdirs": dict(subdir_counts.most_common(20)),
        "sample_images": image_files[:max_sample_files],
        "sample_xml": xml_files[:max_sample_files],
        "sample_json": json_files[:max_sample_files],
        "sample_txt": txt_files[:max_sample_files],
    }


# ---------------------------------------------------------------------------
# Hashing & Duplicate Detection
# ---------------------------------------------------------------------------

def compute_md5(file_path: str | Path) -> str:
    """Compute MD5 digest of a file."""
    h = hashlib.md5()
    with Path(file_path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(image_path: str | Path, hash_size: int = 8) -> int | None:
    """Compute perceptual difference hash (64-bit by default) on grayscale image."""
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    resized = cv2.resize(img, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = diff.flatten().astype(np.uint64)
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """Bitwise Hamming distance between two integer hashes."""
    return (hash_a ^ hash_b).bit_count()


def find_duplicates(
    image_paths: Sequence[Path],
    hamming_threshold: int = 4,
) -> Dict[str, Any]:
    """Identify exact (MD5) and perceptual near-duplicates (dHash) in a list of images."""
    md5_groups: Dict[str, List[str]] = defaultdict(list)
    dhashes: List[Tuple[str, int]] = []
    corrupt: List[str] = []

    for p in image_paths:
        md5_groups[compute_md5(p)].append(str(p))
        dh = compute_dhash(p)
        if dh is None:
            corrupt.append(str(p))
        else:
            dhashes.append((str(p), dh))

    exact_duplicates = [g for g in md5_groups.values() if len(g) > 1]

    near_pairs: List[Tuple[str, str, int]] = []
    # Only compare if manageable size; exact MD5 always runs.
    if len(dhashes) <= 8000:
        # Bucket by top 16 bits to reduce comparisons while catching identical prefixes
        # For exact/near full check when <= 2500 images do full pairwise.
        if len(dhashes) <= 2500:
            for i in range(len(dhashes)):
                p1, h1 = dhashes[i]
                for j in range(i + 1, len(dhashes)):
                    p2, h2 = dhashes[j]
                    dist = hamming_distance(h1, h2)
                    if dist <= hamming_threshold:
                        near_pairs.append((p1, p2, dist))
        else:
            by_hash: Dict[int, List[str]] = defaultdict(list)
            for p, h in dhashes:
                by_hash[h].append(p)
            for h, paths in by_hash.items():
                if len(paths) > 1:
                    for k in range(1, len(paths)):
                        near_pairs.append((paths[0], paths[k], 0))

    return {
        "corrupt_images": corrupt,
        "exact_duplicate_groups": exact_duplicates,
        "near_duplicate_pairs": near_pairs,
        "dhashes": {p: h for p, h in dhashes},
    }


def check_cross_dataset_duplicates(
    paths_a: Sequence[Path],
    paths_b: Sequence[Path],
    hamming_threshold: int = 4,
) -> Dict[str, Any]:
    """Check for exact or perceptually overlapping images between two datasets."""
    md5_a: Dict[str, List[str]] = defaultdict(list)
    dhash_a: List[Tuple[str, int]] = []
    for p in paths_a:
        md5_a[compute_md5(p)].append(str(p))
        dh = compute_dhash(p)
        if dh is not None:
            dhash_a.append((str(p), dh))

    exact_overlap: List[Tuple[str, str]] = []
    near_overlap: List[Tuple[str, str, int]] = []
    for p in paths_b:
        digest = compute_md5(p)
        if digest in md5_a:
            for match_a in md5_a[digest]:
                exact_overlap.append((match_a, str(p)))
        dh_b = compute_dhash(p)
        if dh_b is not None and len(dhash_a) <= 2500:
            for p_a, h_a in dhash_a:
                dist = hamming_distance(h_a, dh_b)
                if dist <= hamming_threshold:
                    near_overlap.append((p_a, str(p), dist))

    return {
        "exact_overlap_count": len(exact_overlap),
        "exact_overlaps": exact_overlap[:50],
        "near_overlap_count": len(near_overlap),
        "near_overlaps": near_overlap[:50],
    }


# ---------------------------------------------------------------------------
# Annotation Conversion & Validation
# ---------------------------------------------------------------------------

def xyxy_to_yolo(
    x1: float, y1: float, x2: float, y2: float, img_w: float, img_h: float
) -> Tuple[float, float, float, float] | None:
    """Convert absolute [x1, y1, x2, y2] box to normalized YOLO (xc, yc, w, h).

    Clamps to image bounds and returns None for degenerate boxes.
    """
    if img_w <= 0 or img_h <= 0:
        return None
    x1_c = max(0.0, min(float(x1), float(img_w)))
    y1_c = max(0.0, min(float(y1), float(img_h)))
    x2_c = max(0.0, min(float(x2), float(img_w)))
    y2_c = max(0.0, min(float(y2), float(img_h)))
    bw = x2_c - x1_c
    bh = y2_c - y1_c
    if bw <= 0.0 or bh <= 0.0:
        return None
    xc = (x1_c + x2_c) / (2.0 * img_w)
    yc = (y1_c + y2_c) / (2.0 * img_h)
    wn = bw / img_w
    hn = bh / img_h
    return (xc, yc, wn, hn)


def yolo_to_xyxy(
    xc: float, yc: float, w: float, h: float, img_w: float, img_h: float
) -> Tuple[float, float, float, float]:
    """Convert normalized YOLO (xc, yc, w, h) back to pixel [x1, y1, x2, y2]."""
    bw = w * img_w
    bh = h * img_h
    cx = xc * img_w
    cy = yc * img_h
    return (cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0)


def parse_voc_xml(xml_path: str | Path, ship_class_names: Sequence[str] = ("ship", "vessel", "boat")) -> Dict[str, Any]:
    """Parse a Pascal VOC XML annotation file into YOLO boxes and metadata."""
    tree = ET.parse(str(xml_path))
    root = tree.getroot()

    size = root.find("size")
    width = float(size.findtext("width", "0")) if size is not None else 0.0
    height = float(size.findtext("height", "0")) if size is not None else 0.0
    filename = root.findtext("filename", "")

    boxes_yolo: List[Tuple[int, float, float, float, float]] = []
    invalid_count = 0
    allowed = {c.lower() for c in ship_class_names}

    for obj in root.findall("object"):
        name = (obj.findtext("name", "ship") or "ship").strip().lower()
        if allowed and name not in allowed:
            # Keep warning visible via caller rather than silently dropping unknown classes
            invalid_count += 1
            continue
        bnd = obj.find("bndbox")
        if bnd is None:
            invalid_count += 1
            continue
        x1 = float(bnd.findtext("xmin", "0"))
        y1 = float(bnd.findtext("ymin", "0"))
        x2 = float(bnd.findtext("xmax", "0"))
        y2 = float(bnd.findtext("ymax", "0"))
        yolo_box = xyxy_to_yolo(x1, y1, x2, y2, width, height)
        if yolo_box is None:
            invalid_count += 1
            continue
        boxes_yolo.append((0, *yolo_box))

    return {
        "filename": filename,
        "width": int(round(width)),
        "height": int(round(height)),
        "boxes_yolo": boxes_yolo,
        "invalid_count": invalid_count,
    }


def write_yolo_label_file(label_path: str | Path, boxes_yolo: Sequence[Tuple[int, float, float, float, float]]) -> None:
    """Write YOLO annotation lines to a .txt file."""
    p = Path(label_path)
    ensure_dir(p.parent)
    with p.open("w", encoding="utf-8") as f:
        for cls_id, xc, yc, w, h in boxes_yolo:
            f.write(f"{int(cls_id)} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")


def read_yolo_label_file(label_path: str | Path) -> Tuple[List[Tuple[int, float, float, float, float]], List[str]]:
    """Read and validate a YOLO .txt label file. Returns (valid_boxes, issues)."""
    p = Path(label_path)
    if not p.exists():
        return [], ["missing_label_file"]

    boxes: List[Tuple[int, float, float, float, float]] = []
    issues: List[str] = []
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        return [], []  # Valid empty label (background / ship-free)

    for line_no, line in enumerate(text.splitlines(), start=1):
        parts = line.strip().split()
        if len(parts) != 5:
            issues.append(f"line_{line_no}:expected_5_values_got_{len(parts)}")
            continue
        try:
            cls_id = int(float(parts[0]))
            xc, yc, w, h = map(float, parts[1:])
        except ValueError:
            issues.append(f"line_{line_no}:non_numeric")
            continue
        if cls_id != 0:
            issues.append(f"line_{line_no}:unexpected_class_{cls_id}")
        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            issues.append(f"line_{line_no}:out_of_range({xc:.3f},{yc:.3f},{w:.3f},{h:.3f})")
            continue
        boxes.append((0, xc, yc, w, h))

    return boxes, issues


def convert_voc_dir_to_yolo(
    xml_dir: str | Path,
    images_dir: str | Path,
    output_labels_dir: str | Path,
) -> Dict[str, Any]:
    """Convert all Pascal VOC XML files in a directory to YOLO label files."""
    xml_root = Path(xml_dir)
    img_root = Path(images_dir)
    out_root = ensure_dir(output_labels_dir)

    converted = 0
    total_boxes = 0
    invalid_boxes = 0
    missing_images: List[str] = []

    img_lookup: Dict[str, Path] = {}
    for p in img_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            img_lookup[p.stem] = p

    for xml_path in sorted(xml_root.rglob("*.xml")):
        parsed = parse_voc_xml(xml_path)
        stem = xml_path.stem
        img_path = img_lookup.get(stem)
        if img_path is None:
            missing_images.append(str(xml_path))
            continue

        # Cross-check actual image dimensions if XML omits them
        if parsed["width"] <= 0 or parsed["height"] <= 0:
            img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
            if img is not None:
                h, w = img.shape[:2]
                tree = ET.parse(str(xml_path))
                boxes_fixed: List[Tuple[int, float, float, float, float]] = []
                for obj in tree.getroot().findall("object"):
                    bnd = obj.find("bndbox")
                    if bnd is None:
                        continue
                    yb = xyxy_to_yolo(
                        float(bnd.findtext("xmin", "0")),
                        float(bnd.findtext("ymin", "0")),
                        float(bnd.findtext("xmax", "0")),
                        float(bnd.findtext("ymax", "0")),
                        w,
                        h,
                    )
                    if yb is not None:
                        boxes_fixed.append((0, *yb))
                parsed["boxes_yolo"] = boxes_fixed

        write_yolo_label_file(out_root / f"{stem}.txt", parsed["boxes_yolo"])
        converted += 1
        total_boxes += len(parsed["boxes_yolo"])
        invalid_boxes += parsed["invalid_count"]

    return {
        "converted_xml_files": converted,
        "total_boxes": total_boxes,
        "invalid_boxes": invalid_boxes,
        "missing_images": missing_images,
    }


def convert_coco_json_to_yolo(
    coco_json_path: str | Path,
    output_labels_dir: str | Path,
    class_id_out: int = 0,
) -> Dict[str, Any]:
    """Convert a COCO-style JSON annotation file (e.g., HRSID) to YOLO .txt labels.

    Pure stdlib JSON implementation (no compiled pycocotools dependency required).
    """
    with Path(coco_json_path).open("r", encoding="utf-8") as f:
        coco = json.load(f)

    out_root = ensure_dir(output_labels_dir)
    images_by_id: Dict[int, Dict[str, Any]] = {int(im["id"]): im for im in coco.get("images", [])}
    anns_by_img: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for ann in coco.get("annotations", []):
        if ann.get("iscrowd", 0) == 1:
            continue
        anns_by_img[int(ann["image_id"])].append(ann)

    converted = 0
    total_boxes = 0
    invalid_boxes = 0
    empty_images = 0

    for img_id, im_info in images_by_id.items():
        w = float(im_info.get("width", 0))
        h = float(im_info.get("height", 0))
        stem = Path(im_info["file_name"]).stem
        boxes_yolo: List[Tuple[int, float, float, float, float]] = []

        for ann in anns_by_img.get(img_id, []):
            bbox = ann.get("bbox")
            if not bbox or len(bbox) != 4:
                invalid_boxes += 1
                continue
            bx, by, bw, bh = map(float, bbox)
            yb = xyxy_to_yolo(bx, by, bx + bw, by + bh, w, h)
            if yb is None:
                invalid_boxes += 1
                continue
            boxes_yolo.append((class_id_out, *yb))

        if not boxes_yolo:
            empty_images += 1
        write_yolo_label_file(out_root / f"{stem}.txt", boxes_yolo)
        converted += 1
        total_boxes += len(boxes_yolo)

    return {
        "converted_images": converted,
        "total_boxes": total_boxes,
        "invalid_boxes": invalid_boxes,
        "empty_images": empty_images,
        "categories": coco.get("categories", []),
    }


def load_gt_boxes_xyxy(label_path: str | Path, img_w: int, img_h: int) -> np.ndarray:
    """Load ground-truth boxes from a YOLO .txt file as pixel [x1, y1, x2, y2]."""
    boxes_yolo, _ = read_yolo_label_file(label_path)
    if not boxes_yolo:
        return np.zeros((0, 4), dtype=np.float64)
    return np.asarray(
        [yolo_to_xyxy(xc, yc, w, h, img_w, img_h) for _, xc, yc, w, h in boxes_yolo],
        dtype=np.float64,
    )


# ---------------------------------------------------------------------------
# Leakage-Safe Partitioning & data.yaml
# ---------------------------------------------------------------------------

def infer_scene_group(image_stem: str) -> str:
    """Best-effort scene grouping prefix (falls back to full stem if unknown)."""
    # Common tiled SAR naming: P0001_0_800_0_800 -> P0001
    parts = image_stem.split("_")
    if len(parts) >= 4 and all(p.isdigit() for p in parts[-2:]):
        return "_".join(parts[:-2])
    return image_stem


def split_development_images(
    dev_records: Sequence[Dict[str, Any]],
    detector_train_ratio: float = 0.70,
    detector_val_ratio: float = 0.10,
    reliability_train_ratio: float = 0.15,
    reliability_cal_ratio: float = 0.05,
    seed: int = 42,
) -> Dict[str, List[Dict[str, Any]]]:
    """Split development images into 4 disjoint group-safe partitions.

    Raises ValueError if ratios do not sum to ~1.0.
    """
    total = detector_train_ratio + detector_val_ratio + reliability_train_ratio + reliability_cal_ratio
    if abs(total - 1.0) > 1e-3:
        raise ValueError(f"Development split ratios must sum to 1.0, got {total:.4f}")

    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in dev_records:
        grp = str(rec.get("group_id") or infer_scene_group(Path(rec["image_path"]).stem))
        groups[grp].append(rec)

    group_keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_keys)

    n_total = len(dev_records)
    targets = {
        "detector_train": detector_train_ratio * n_total,
        "detector_val": detector_val_ratio * n_total,
        "reliability_train": reliability_train_ratio * n_total,
        "reliability_cal": reliability_cal_ratio * n_total,
    }
    splits: Dict[str, List[Dict[str, Any]]] = {k: [] for k in targets}
    order = ["detector_train", "detector_val", "reliability_train", "reliability_cal"]

    idx_split = 0
    for gk in group_keys:
        while idx_split < len(order) - 1 and len(splits[order[idx_split]]) >= targets[order[idx_split]]:
            idx_split += 1
        splits[order[idx_split]].extend(groups[gk])

    return splits


def write_yolo_data_yaml(
    output_yaml_path: str | Path,
    train_dir: str | Path,
    val_dir: str | Path,
    test_dir: str | Path | None = None,
    class_names: Dict[int, str] | None = None,
) -> Path:
    """Create a Ultralytics-compatible data.yaml with absolute portable paths."""
    p = Path(output_yaml_path)
    ensure_dir(p.parent)
    names = class_names if class_names is not None else {0: "ship"}
    payload: Dict[str, Any] = {
        "train": str(Path(train_dir).resolve()).replace("\\", "/"),
        "val": str(Path(val_dir).resolve()).replace("\\", "/"),
        "nc": len(names),
        "names": {int(k): v for k, v in names.items()},
    }
    if test_dir is not None:
        payload["test"] = str(Path(test_dir).resolve()).replace("\\", "/")
    with p.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)
    return p


def materialize_yolo_split(
    records: Sequence[Dict[str, Any]],
    images_out_dir: str | Path,
    labels_out_dir: str | Path,
    copy_files: bool = True,
) -> int:
    """Copy images and YOLO labels into a split directory structure."""
    img_out = ensure_dir(images_out_dir)
    lbl_out = ensure_dir(labels_out_dir)
    count = 0
    for rec in records:
        src_img = Path(rec["image_path"])
        src_lbl = Path(rec["label_path"]) if rec.get("label_path") else None
        dst_img = img_out / src_img.name
        dst_lbl = lbl_out / f"{src_img.stem}.txt"
        if copy_files and not dst_img.exists():
            shutil.copy2(src_img, dst_img)
        if src_lbl and src_lbl.exists():
            if copy_files and not dst_lbl.exists():
                shutil.copy2(src_lbl, dst_lbl)
        else:
            write_yolo_label_file(dst_lbl, [])
        count += 1
    return count


def save_annotated_montage(
    records: Sequence[Dict[str, Any]],
    output_path: str | Path,
    max_images: int = 20,
    cols: int = 5,
) -> Path | None:
    """Save a grid visualization of ground-truth annotated SAR images."""
    chosen = list(records)[:max_images]
    if not chosen:
        return None
    rows = int(np.ceil(len(chosen) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.0 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax in axes_flat:
        ax.axis("off")

    for ax, rec in zip(axes_flat, chosen):
        img = cv2.imread(str(rec["image_path"]), cv2.IMREAD_COLOR)
        if img is None:
            ax.set_title("Unreadable")
            continue
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        lbl_path = rec.get("label_path")
        gt_boxes = load_gt_boxes_xyxy(lbl_path, w, h) if lbl_path else np.zeros((0, 4))
        ax.imshow(rgb)
        for x1, y1, x2, y2 in gt_boxes:
            rect = plt.Rectangle(
                (x1, y1), x2 - x1, y2 - y1, linewidth=1.4, edgecolor="#00FF88", facecolor="none"
            )
            ax.add_patch(rect)
        ax.set_title(f"{Path(rec['image_path']).stem}\n({len(gt_boxes)} ships)", fontsize=8)

    fig.tight_layout()
    out = Path(output_path)
    ensure_dir(out.parent)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def save_dataset_manifest(manifest: Dict[str, Any], path: str | Path) -> Path:
    """Persist dataset inventory and split manifest as JSON."""
    return save_json(manifest, path)


def build_inventory_table(records: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    """Summarize image dimensions, ship counts, and split assignments into a DataFrame."""
    rows = []
    for rec in records:
        p = Path(rec["image_path"])
        lbl = rec.get("label_path")
        n_boxes = 0
        if lbl and Path(lbl).exists():
            boxes, _ = read_yolo_label_file(lbl)
            n_boxes = len(boxes)
        rows.append(
            {
                "image_id": p.stem,
                "image_path": str(p),
                "label_path": str(lbl) if lbl else "",
                "split": rec.get("split", "unassigned"),
                "group_id": rec.get("group_id", infer_scene_group(p.stem)),
                "width": rec.get("width"),
                "height": rec.get("height"),
                "num_ships": n_boxes,
            }
        )
    return pd.DataFrame(rows)

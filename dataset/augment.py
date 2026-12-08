"""
Synthetic Data Augmentation Pipeline  (Phase 5B)
==================================================

Retail-specific augmentations designed for YOLO-format training data.

Augmentations applied:
    • Perspective / affine warp  — simulates camera angle variation
    • Motion blur               — simulates camera shake / moving shelves
    • Specular glare             — simulates overhead lighting reflections
    • Random occlusion patches   — simulates hands/bodies blocking products
    • Hue/saturation/value shift — colour variation across lighting conditions
    • Gaussian noise             — sensor noise simulation
    • Random shadow              — simulates uneven store lighting

Usage::

    python dataset/augment.py \\
        --input-dir  dataset/images/train \\
        --output-dir dataset/images/train_augmented \\
        --multiplier 3

The script expects YOLO-format label files (``.txt``) alongside the images
in a sibling ``labels/`` directory (mirroring the standard YOLO dataset
layout).  Augmented images and labels are written to ``--output-dir`` and
its corresponding ``labels/`` sibling.
"""

import argparse
import csv
import glob
import logging
import os
import sys
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import albumentations as A
import cv2
import numpy as np

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
)

# ──────────────────────────────────────────────
# YOLO label I/O
# ──────────────────────────────────────────────

def _read_yolo_labels(label_path: str) -> List[List[float]]:
    """Read a YOLO-format label file.

    Each line: ``<class_id> <x_center> <y_center> <width> <height>``

    Returns:
        List of ``[class_id, x_center, y_center, width, height]`` rows.
        Returns an empty list when the file is missing or empty.
    """
    if not os.path.isfile(label_path):
        return []
    rows: List[List[float]] = []
    with open(label_path, "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            rows.append([float(p) for p in parts[:5]])
    return rows


def _write_yolo_labels(label_path: str, rows: List[List[float]]) -> None:
    """Write YOLO-format labels back to disk.

    Class IDs are written as integers; bbox values use 6 decimal places.
    """
    os.makedirs(os.path.dirname(label_path), exist_ok=True)
    with open(label_path, "w", encoding="utf-8") as fh:
        for row in rows:
            cls_id = int(row[0])
            coords = " ".join(f"{v:.6f}" for v in row[1:5])
            fh.write(f"{cls_id} {coords}\n")


def _labels_dir_for_images_dir(images_dir: str) -> str:
    """Derive the YOLO labels directory from an images directory.

    Standard YOLO layout:
        dataset/images/train/  →  dataset/labels/train/
    """
    parts = os.path.normpath(images_dir).split(os.sep)
    # Replace the first occurrence of 'images' with 'labels'
    try:
        idx = parts.index("images")
        parts[idx] = "labels"
    except ValueError:
        # Fallback: sibling directory named 'labels'
        parts[-1] = "labels"
    return os.sep.join(parts)


# ──────────────────────────────────────────────
# Augmentation pipeline
# ──────────────────────────────────────────────

def build_augmentation_pipeline() -> A.Compose:
    """Build an albumentations pipeline tailored for retail shelf imagery.

    The pipeline uses YOLO-format bounding boxes (``x_center, y_center,
    width, height`` in [0, 1]).

    Returns:
        An :class:`albumentations.Compose` transform.
    """
    transform = A.Compose(
        [
            # -- Geometric --
            A.Perspective(scale=(0.02, 0.08), p=0.4),
            A.Affine(
                rotate=(-5, 5),
                shear=(-5, 5),
                scale=(0.9, 1.1),
                p=0.3,
            ),

            # -- Blur & noise --
            A.MotionBlur(blur_limit=(3, 9), p=0.3),
            A.GaussNoise(p=0.3),

            # -- Colour / lighting --
            A.HueSaturationValue(
                hue_shift_limit=15,
                sat_shift_limit=25,
                val_shift_limit=20,
                p=0.5,
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.25,
                contrast_limit=0.25,
                p=0.4,
            ),

            # -- Specular glare simulation --
            # RandomSunFlare simulates overhead retail lighting glare
            A.RandomSunFlare(
                src_radius=80,
                num_flare_circles_lower=1,
                num_flare_circles_upper=3,
                p=0.2,
            ),

            # -- Shadows --
            A.RandomShadow(
                shadow_roi=(0, 0, 1, 1),
                num_shadows_limit=(1, 3),
                shadow_dimension=5,
                p=0.3,
            ),

            # -- Occlusion (simulates hands / bodies blocking products) --
            A.CoarseDropout(
                max_holes=4,
                max_height=0.12,
                max_width=0.12,
                min_holes=1,
                min_height=0.03,
                min_width=0.03,
                fill_value=0,
                p=0.35,
            ),
        ],
        bbox_params=A.BboxParams(
            format="yolo",
            label_fields=["class_ids"],
            min_visibility=0.2,   # Drop bboxes that lose >80 % of area
        ),
    )
    return transform


# ──────────────────────────────────────────────
# Image discovery
# ──────────────────────────────────────────────

_IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"}


def _discover_images(input_dir: str) -> List[str]:
    """Find all image files in *input_dir* (non-recursive).

    Returns:
        Sorted list of absolute image paths.
    """
    images: List[str] = []
    for entry in os.scandir(input_dir):
        if entry.is_file() and entry.name.rsplit(".", 1)[-1].lower() in _IMAGE_EXTENSIONS:
            images.append(entry.path)
    images.sort()
    return images


# ──────────────────────────────────────────────
# Class distribution helpers
# ──────────────────────────────────────────────

def _count_classes(label_rows_map: Dict[str, List[List[float]]]) -> Counter:
    """Count occurrences of each class across all label files.

    Args:
        label_rows_map: ``{stem: [[cls, x, y, w, h], …], …}``

    Returns:
        A :class:`Counter` mapping ``class_id (int) → count``.
    """
    counter: Counter = Counter()
    for rows in label_rows_map.values():
        for row in rows:
            counter[int(row[0])] += 1
    return counter


def _write_stats_csv(
    csv_path: str,
    before: Counter,
    after: Counter,
) -> None:
    """Write class distribution before/after augmentation to a CSV.

    Columns: ``class_id, count_before, count_after, change_pct``
    """
    all_classes = sorted(set(before.keys()) | set(after.keys()))
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)

    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["class_id", "count_before", "count_after", "change_pct"])
        for cls_id in all_classes:
            b = before.get(cls_id, 0)
            a = after.get(cls_id, 0)
            pct = ((a - b) / b * 100) if b > 0 else float("inf") if a > 0 else 0.0
            writer.writerow([cls_id, b, a, f"{pct:.1f}"])

    logger.info("Class distribution stats written to %s", csv_path)


# ──────────────────────────────────────────────
# Core augmentation loop
# ──────────────────────────────────────────────

def augment_dataset(
    input_dir: str,
    output_dir: str,
    multiplier: int = 3,
) -> str:
    """Augment an entire YOLO-format image + label dataset.

    For each source image, *multiplier* augmented copies are generated.
    Original images are **not** copied to *output_dir* — only augmented
    variants are written.

    Args:
        input_dir:  Directory containing source images.
        output_dir: Directory for augmented images.
        multiplier: Number of augmented copies per source image.

    Returns:
        Path to the CSV file with class distribution statistics.
    """
    images = _discover_images(input_dir)
    if not images:
        logger.error("No images found in %s — nothing to augment.", input_dir)
        return ""

    logger.info(
        "Found %d source images in %s.  Generating %d× augmented copies.",
        len(images),
        input_dir,
        multiplier,
    )

    labels_input_dir = _labels_dir_for_images_dir(input_dir)
    labels_output_dir = _labels_dir_for_images_dir(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(labels_output_dir, exist_ok=True)

    transform = build_augmentation_pipeline()

    # Collect label data for stats (before)
    before_labels: Dict[str, List[List[float]]] = {}
    for img_path in images:
        stem = os.path.splitext(os.path.basename(img_path))[0]
        label_path = os.path.join(labels_input_dir, stem + ".txt")
        before_labels[stem] = _read_yolo_labels(label_path)

    before_counts = _count_classes(before_labels)

    # Augment
    after_labels: Dict[str, List[List[float]]] = {}
    generated = 0
    skipped = 0

    for img_idx, img_path in enumerate(images):
        stem = os.path.splitext(os.path.basename(img_path))[0]
        ext = os.path.splitext(img_path)[1]

        image = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if image is None:
            logger.warning("Could not read image %s — skipping.", img_path)
            skipped += 1
            continue

        label_rows = before_labels.get(stem, [])
        bboxes = [row[1:5] for row in label_rows]
        class_ids = [int(row[0]) for row in label_rows]

        for aug_idx in range(multiplier):
            aug_stem = f"{stem}_aug{aug_idx:03d}"
            try:
                transformed = transform(
                    image=image,
                    bboxes=bboxes,
                    class_ids=class_ids,
                )
            except Exception as exc:
                logger.warning(
                    "Augmentation failed for %s (aug %d): %s — skipping.",
                    stem,
                    aug_idx,
                    exc,
                )
                skipped += 1
                continue

            aug_image = transformed["image"]
            aug_bboxes = transformed["bboxes"]
            aug_class_ids = transformed["class_ids"]

            # Write augmented image
            out_img_path = os.path.join(output_dir, aug_stem + ext)
            cv2.imwrite(out_img_path, aug_image)

            # Write augmented labels
            aug_rows = [
                [float(cid)] + list(bbox)
                for cid, bbox in zip(aug_class_ids, aug_bboxes)
            ]
            out_lbl_path = os.path.join(labels_output_dir, aug_stem + ".txt")
            _write_yolo_labels(out_lbl_path, aug_rows)

            after_labels[aug_stem] = aug_rows
            generated += 1

        if (img_idx + 1) % 50 == 0 or img_idx == len(images) - 1:
            logger.info(
                "Progress: %d / %d source images processed  (%d augmented so far)",
                img_idx + 1,
                len(images),
                generated,
            )

    logger.info(
        "Augmentation complete — %d augmented images generated, %d skipped.",
        generated,
        skipped,
    )

    # Combine before_labels (originals) with after_labels for "after" stats
    combined_after: Dict[str, List[List[float]]] = {}
    combined_after.update(before_labels)
    combined_after.update(after_labels)
    after_counts = _count_classes(combined_after)

    # Write CSV stats
    csv_path = os.path.join(output_dir, "augmentation_stats.csv")
    _write_stats_csv(csv_path, before_counts, after_counts)

    return csv_path


# ──────────────────────────────────────────────
# CLI entry-point
# ──────────────────────────────────────────────

def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Retail-specific data augmentation for YOLO-format datasets.  "
            "Reads images + YOLO labels, applies diverse augmentations, and "
            "writes augmented copies to the output directory."
        ),
    )
    parser.add_argument(
        "--input-dir",
        required=True,
        help="Directory containing source images (jpg/png).",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory to write augmented images into.",
    )
    parser.add_argument(
        "--multiplier",
        type=int,
        default=3,
        help="Number of augmented copies per source image (default: 3).",
    )
    parser.add_argument(
        "--augmented",
        action="store_true",
        default=False,
        help=(
            "Flag indicating this run is producing augmented data.  "
            "Currently informational — logged but does not change behaviour."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    """CLI entry-point for the augmentation pipeline."""
    args = _parse_args(argv)

    if args.augmented:
        logger.info("--augmented flag set: producing augmented training data.")

    if not os.path.isdir(args.input_dir):
        logger.error("Input directory does not exist: %s", args.input_dir)
        sys.exit(1)

    csv_path = augment_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        multiplier=args.multiplier,
    )

    if csv_path:
        logger.info("Done.  Stats saved to %s", csv_path)
    else:
        logger.error("Augmentation produced no output.")
        sys.exit(1)


if __name__ == "__main__":
    main()

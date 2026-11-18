"""
Evaluate SKU110K test-set product-count accuracy with a confusion matrix.

This script compares, for each test image:
- ground-truth count: number of label rows in labels/test/<image>.txt
- predicted count: number of YOLO detections above confidence threshold

Outputs:
- count_confusion_matrix.csv
- per_image_count_results.csv
- count_metrics_summary.txt
- count_confusion_matrix.png (if matplotlib is installed)

Usage examples:
    python dataset/evaluate_sku110k_counts.py
    python dataset/evaluate_sku110k_counts.py --weights "models/inventory_yolo (1).pt"
    python dataset/evaluate_sku110k_counts.py --conf 0.2 --imgsz 1280 --limit 200
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from ultralytics import YOLO


def resolve_dataset_root() -> Path:
    candidates = [Path("dataset/SKU-110K"), Path("dataset/SKU110K")]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def resolve_default_weights() -> Path:
    preferred = Path("models/inventory_yolo.pt")
    if preferred.exists():
        return preferred

    model_dir = Path("models")
    if model_dir.exists():
        model_files = sorted(model_dir.glob("*.pt"))
        if model_files:
            return model_files[0]

    return Path("models/inventory_yolo.pt")


def iter_images(images_dir: Path) -> list[Path]:
    suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    return sorted([p for p in images_dir.glob("*") if p.suffix.lower() in suffixes])


def count_gt_boxes(label_file: Path) -> int:
    if not label_file.exists():
        return 0
    with open(label_file, "r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def write_confusion_csv(confusion: dict[int, dict[int, int]], out_file: Path) -> None:
    values = sorted({*confusion.keys(), *(pred for row in confusion.values() for pred in row.keys())})
    out_file.parent.mkdir(parents=True, exist_ok=True)

    with open(out_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["actual\\predicted", *values])
        for actual in values:
            row = [actual]
            preds = confusion.get(actual, {})
            row.extend(preds.get(pred, 0) for pred in values)
            writer.writerow(row)


def write_per_image_csv(rows: list[tuple[str, int, int, int]], out_file: Path) -> None:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "actual_count", "predicted_count", "count_error"])
        writer.writerows(rows)


def maybe_write_heatmap(confusion: dict[int, dict[int, int]], out_file: Path) -> bool:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return False

    values = sorted({*confusion.keys(), *(pred for row in confusion.values() for pred in row.keys())})
    if not values:
        return False

    matrix = []
    for actual in values:
        row = []
        preds = confusion.get(actual, {})
        for predicted in values:
            row.append(preds.get(predicted, 0))
        matrix.append(row)

    size = max(8, min(22, len(values) * 0.35))
    fig, ax = plt.subplots(figsize=(size, size))
    im = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    tick_step = max(1, len(values) // 25)
    tick_positions = list(range(0, len(values), tick_step))
    tick_labels = [str(values[i]) for i in tick_positions]

    ax.set_xticks(tick_positions)
    ax.set_yticks(tick_positions)
    ax.set_xticklabels(tick_labels, rotation=90)
    ax.set_yticklabels(tick_labels)
    ax.set_xlabel("Predicted product count")
    ax.set_ylabel("Actual product count")
    ax.set_title("SKU110K Test Count Confusion Matrix")

    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_file, dpi=220)
    plt.close(fig)
    return True


def evaluate(
    weights: Path,
    images_dir: Path,
    labels_dir: Path,
    output_dir: Path,
    conf: float,
    imgsz: int,
    max_det: int,
    limit: int,
) -> None:
    if not weights.exists():
        raise FileNotFoundError(f"Weights not found: {weights}")
    if not images_dir.exists():
        raise FileNotFoundError(f"Test images directory not found: {images_dir}")
    if not labels_dir.exists():
        raise FileNotFoundError(f"Test labels directory not found: {labels_dir}")

    images = iter_images(images_dir)
    if limit > 0:
        images = images[:limit]

    if not images:
        raise RuntimeError(f"No test images found in: {images_dir}")

    model = YOLO(str(weights))

    confusion: dict[int, dict[int, int]] = {}
    per_image_rows: list[tuple[str, int, int, int]] = []
    abs_errors: list[int] = []
    sq_errors: list[int] = []
    exact_matches = 0

    print("=" * 60)
    print(f"Evaluating count confusion matrix on {len(images)} images")
    print(f"weights={weights} conf={conf} imgsz={imgsz} max_det={max_det}")
    print("=" * 60)

    for index, image_path in enumerate(images, start=1):
        label_file = labels_dir / f"{image_path.stem}.txt"
        actual = count_gt_boxes(label_file)

        result = model.predict(
            source=str(image_path),
            conf=conf,
            imgsz=imgsz,
            max_det=max_det,
            verbose=False,
        )
        predicted = len(result[0].boxes) if result else 0

        confusion.setdefault(actual, {})
        confusion[actual][predicted] = confusion[actual].get(predicted, 0) + 1

        error = predicted - actual
        per_image_rows.append((image_path.name, actual, predicted, error))
        abs_errors.append(abs(error))
        sq_errors.append(error * error)
        if error == 0:
            exact_matches += 1

        if index % 250 == 0 or index == len(images):
            print(f"  processed {index}/{len(images)}")

    total = len(images)
    exact_match_acc = exact_matches / total
    mae = sum(abs_errors) / total
    rmse = math.sqrt(sum(sq_errors) / total)

    output_dir.mkdir(parents=True, exist_ok=True)
    confusion_csv = output_dir / "count_confusion_matrix.csv"
    per_image_csv = output_dir / "per_image_count_results.csv"
    summary_txt = output_dir / "count_metrics_summary.txt"
    heatmap_png = output_dir / "count_confusion_matrix.png"

    write_confusion_csv(confusion, confusion_csv)
    write_per_image_csv(per_image_rows, per_image_csv)
    heatmap_created = maybe_write_heatmap(confusion, heatmap_png)

    with open(summary_txt, "w", encoding="utf-8") as f:
        f.write("SKU110K test-set count metrics\n")
        f.write(f"weights: {weights}\n")
        f.write(f"images: {images_dir}\n")
        f.write(f"labels: {labels_dir}\n")
        f.write(f"confidence_threshold: {conf}\n")
        f.write(f"imgsz: {imgsz}\n")
        f.write(f"max_det: {max_det}\n")
        f.write(f"num_images: {total}\n")
        f.write(f"exact_match_accuracy: {exact_match_acc:.4f}\n")
        f.write(f"mean_absolute_error: {mae:.4f}\n")
        f.write(f"root_mean_squared_error: {rmse:.4f}\n")

    print("\nDone.")
    print(f"Exact-match accuracy: {exact_match_acc:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"Saved confusion matrix CSV: {confusion_csv}")
    print(f"Saved per-image counts CSV: {per_image_csv}")
    print(f"Saved metrics summary: {summary_txt}")
    if heatmap_created:
        print(f"Saved confusion matrix heatmap: {heatmap_png}")
    else:
        print("Heatmap skipped (matplotlib not available).")


def main() -> None:
    dataset_root = resolve_dataset_root()
    default_images = dataset_root / "images" / "test"
    default_labels = dataset_root / "labels" / "test"

    parser = argparse.ArgumentParser(
        description="Evaluate SKU110K model count confusion matrix on test set"
    )
    parser.add_argument("--weights", type=Path, default=resolve_default_weights())
    parser.add_argument("--images", type=Path, default=default_images)
    parser.add_argument("--labels", type=Path, default=default_labels)
    parser.add_argument("--output", type=Path, default=Path("runs/eval/sku110k_counts"))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--max-det", type=int, default=1000)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional debug limit for number of test images; 0 means all images.",
    )

    args = parser.parse_args()

    evaluate(
        weights=args.weights,
        images_dir=args.images,
        labels_dir=args.labels,
        output_dir=args.output,
        conf=args.conf,
        imgsz=args.imgsz,
        max_det=args.max_det,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()

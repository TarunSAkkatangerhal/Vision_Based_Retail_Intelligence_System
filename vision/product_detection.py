import logging
import os
from pathlib import Path
from typing import List, Dict, Any

import cv2
import numpy as np
from ultralytics import YOLO

from shared.config import (
    MODEL_PATHS,
    PRODUCT_CONFIDENCE_THRESHOLD,
    PRODUCT_CLASSES,
    PRODUCT_ENABLE_TILING,
    PRODUCT_INFER_SIZE,
)

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Model loading (lazy singleton)
# ──────────────────────────────────────────────

_product_model: YOLO | None = None
_model_is_trained: bool = False   # True when using the custom inventory model.

# Path to the trained model produced by dataset/train_sku110k.py
_TRAINED_MODEL_PATH = Path("models/inventory_yolo.pt")


def _resolve_trained_model_path() -> Path | None:
    """Resolve the best available trained inventory model path.

    Priority:
      1. MODEL_INVENTORY_TRAINED env override (absolute or relative path)
      2. Exact default path: models/inventory_yolo.pt
      3. Any models/inventory_yolo*.pt (handles names like "inventory_yolo (1).pt")
      4. Any .pt file inside models/ as last-resort convenience
    """
    env_override = os.getenv("MODEL_INVENTORY_TRAINED", "").strip()
    if env_override:
        p = Path(env_override).expanduser()
        if p.exists():
            return p
        logger.warning("MODEL_INVENTORY_TRAINED set but file not found: %s", p)

    if _TRAINED_MODEL_PATH.exists():
        return _TRAINED_MODEL_PATH

    models_dir = Path("models")
    if models_dir.exists():
        candidates = sorted(models_dir.glob("inventory_yolo*.pt"))
        if candidates:
            return candidates[0]

        any_pt = sorted(models_dir.glob("*.pt"))
        if any_pt:
            logger.warning(
                "No inventory_yolo*.pt found; using first model candidate: %s",
                any_pt[0],
            )
            return any_pt[0]

    return None

# Inference image size — configurable so CPU deployments can run faster.
# If PRODUCT_INFER_SIZE is unset and a trained checkpoint is loaded, we use the
# checkpoint's own imgsz (often better for dense shelf products).
_INFER_SIZE_ENV = os.getenv("PRODUCT_INFER_SIZE", "").strip()
_INFER_SIZE = int(_INFER_SIZE_ENV) if _INFER_SIZE_ENV else 960

# If a frame is smaller than this width, upscale it for better detection
_MIN_WIDTH_FOR_DETECTION = 640
_MAX_UPSCALE = 3.0  # allow up to 3x for very low-res feeds

# SAHI-style tiled detection settings
# PRODUCT_TILE_ENABLED supports: auto | true | false
#  - auto  : enable only for YOLOWorld fallback (faster for trained models)
#  - true  : always enable tiling
#  - false : disable tiled pass
_TILE_MODE = os.getenv("PRODUCT_TILE_ENABLED", "auto").strip().lower()
_TILE_OVERLAP_RATIO = float(os.getenv("PRODUCT_TILE_OVERLAP", "0.25"))
_TILE_IMGSZ = int(os.getenv("PRODUCT_TILE_IMGSZ", "512"))
_NMS_IOU_THRESHOLD = 0.45     # IoU threshold for merging duplicate detections

# PRODUCT_SHARPEN supports: auto | true | false
_SHARPEN_MODE = os.getenv("PRODUCT_SHARPEN", "auto").strip().lower()

# Use half-precision (FP16) if a CUDA GPU is available
_USE_HALF = False
_DEVICE = "cpu"
try:
    import torch
    _USE_HALF = torch.cuda.is_available()
    _DEVICE = 0 if _USE_HALF else "cpu"
except ImportError:
    pass


def _load_model() -> YOLO:
    """
    Load the best available product detection model (once).

    Priority:
      1. MODEL_INVENTORY / configured default (fast path defaults to yolov8n.pt).
      2. Custom trained model (models/inventory_yolo.pt) if the configured
         model is missing.
    """
    global _product_model, _model_is_trained

    if _product_model is not None:
        return _product_model

    trained_path = _resolve_trained_model_path()
    if trained_path is not None:
        logger.info("Loading TRAINED product model from: %s", trained_path)
        _product_model = YOLO(str(trained_path))
        _model_is_trained = True
        logger.info("Trained model ready — single-class dense product detector.")
    else:
        model_name = model_path.name.lower()
        if "world" in model_name and hasattr(_product_model, "set_classes"):
            _product_model.set_classes(PRODUCT_CLASSES)
            logger.info("YOLOWorld ready - detecting classes: %s", PRODUCT_CLASSES)
        else:
            logger.info(
                "Generic YOLO model ready. Set MODEL_INVENTORY to a trained product model "
                "for better product labels."
            )

    return _product_model


def _is_truthy(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _should_use_tiling() -> bool:
    """Decide whether to run the expensive tiled pass."""
    if _TILE_MODE == "auto":
        # The trained SKU model is usually strong enough without a tiled pass.
        return not _model_is_trained
    return _is_truthy(_TILE_MODE)


def _should_sharpen() -> bool:
    """Decide whether to apply the pre-sharpen filter before detection."""
    if _SHARPEN_MODE == "auto":
        # Sharpen helps YOLOWorld in low-contrast scenes but can hurt trained models.
        return not _model_is_trained
    return _is_truthy(_SHARPEN_MODE)


def _effective_infer_size(model: YOLO) -> int:
    """Return runtime imgsz with a quality-first default for trained models."""
    if _INFER_SIZE_ENV:
        return _INFER_SIZE

    if _model_is_trained:
        ckpt_imgsz = model.overrides.get("imgsz")
        if isinstance(ckpt_imgsz, int) and ckpt_imgsz > 0:
            return ckpt_imgsz

    return _INFER_SIZE


# ──────────────────────────────────────────────
# Detection function
# ──────────────────────────────────────────────

def detect_products(frame: np.ndarray, *, confidence: float = PRODUCT_CONFIDENCE_THRESHOLD,
                    tiling: bool = _TILE_ENABLED) -> List[Dict[str, Any]]:
    """
    Detect products in a single frame using YOLOWorld open-vocabulary detection.

    Uses a two-pass approach for reliability:
      1. Full-frame detection at high resolution (catches large/medium items).
      2. SAHI-style tiled detection (catches small items on distant shelves).

    Duplicate detections from overlapping tiles are merged via NMS.

    Args:
        frame: A BGR image as a numpy array.

    Returns:
        List of dicts, each containing:
            - product_name (str)
            - bbox (list[float]): [x1, y1, x2, y2]
            - confidence (float)
    """
    model = _load_model()

    conf_threshold = confidence

    # Upscale low-resolution frames so small products on shelves are visible
    h, w = frame.shape[:2]
    scale = 1.0
    detect_frame = frame
    if w < _MIN_WIDTH_FOR_DETECTION:
        scale = min(_MIN_WIDTH_FOR_DETECTION / w, _MAX_UPSCALE)
        detect_frame = cv2.resize(
            frame, (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_CUBIC,
        )
        logger.debug("Upscaled frame %.1fx for product detection.", scale)

    # Enhance contrast — helps with glass-door refrigerators / dim shelves
    # Only apply mild sharpening; avoid CLAHE as it can distort colours
    # and hurt open-vocabulary text-image matching.
    if _should_sharpen():
        detect_frame = _sharpen(detect_frame)

    dh, dw = detect_frame.shape[:2]

    all_detections: List[Dict[str, Any]] = []

    # ── Pass 1: Full-frame detection ──
    infer_size = _effective_infer_size(model)
    results = model(detect_frame, verbose=False, imgsz=infer_size, half=_USE_HALF)
    for result in results:
        for box in result.boxes:
            confidence = float(box.conf[0])
            if confidence < conf_threshold:
                continue
            class_id = int(box.cls[0])
            product_name = model.names[class_id]
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            all_detections.append({
                "product_name": product_name,
                "bbox": [x1, y1, x2, y2],
                "confidence": confidence,
            })

    # ── Pass 2: Tiled detection (SAHI approach) ──
    if _should_use_tiling():
        # Use a 3x3-ish grid: tiles are ~1/3 of each dimension
        tile_h = max(dh // 3, 320)
        tile_w = max(dw // 2, 320)
        step_h = int(tile_h * (1 - _TILE_OVERLAP_RATIO))
        step_w = int(tile_w * (1 - _TILE_OVERLAP_RATIO))

        for y in _tile_starts(dh, tile_h, step_h):
            y_end = min(y + tile_h, dh)
            for x in _tile_starts(dw, tile_w, step_w):
                x_end = min(x + tile_w, dw)
                tile = detect_frame[y:y_end, x:x_end]
                if tile.size == 0:
                    continue

                tile_results = model(tile, verbose=False, imgsz=_TILE_IMGSZ, half=_USE_HALF)
                for result in tile_results:
                    for box in result.boxes:
                        confidence = float(box.conf[0])
                        if confidence < conf_threshold:
                            continue
                        class_id = int(box.cls[0])
                        product_name = model.names[class_id]
                        tx1, ty1, tx2, ty2 = box.xyxy[0].tolist()
                        # Map tile coords back to full (upscaled) frame
                        all_detections.append({
                            "product_name": product_name,
                            "bbox": [tx1 + x, ty1 + y, tx2 + x, ty2 + y],
                            "confidence": confidence,
                        })

    # ── NMS to merge duplicates from overlapping tiles ──
    if len(all_detections) > 1:
        all_detections = _nms_merge(all_detections, _NMS_IOU_THRESHOLD)

    # ── Scale coordinates back to original frame ──
    if scale != 1.0:
        for det in all_detections:
            det["bbox"] = [c / scale for c in det["bbox"]]

    if all_detections:
        from vision.product_catalog import identify_products_batch
        for det in identify_products_batch(frame, all_detections):
            if det["identified_name"]:
                det["product_name"] = det["identified_name"]

    logger.info("Detected %d products in frame.", len(all_detections))
    return all_detections


def _tile_starts(length: int, size: int, step: int) -> list[int]:
    last = max(0, length - size)
    starts = list(range(0, last + 1, step))
    if starts[-1] != last:
        starts.append(last)
    return starts


def _sharpen(image: np.ndarray) -> np.ndarray:
    """Mild sharpening to bring out shelf product edges without distorting colours."""
    kernel = np.array([[0, -0.5, 0],
                       [-0.5, 3, -0.5],
                       [0, -0.5, 0]], dtype=np.float32)
    return cv2.filter2D(image, -1, kernel)


def _enhance_contrast(image: np.ndarray) -> np.ndarray:
    """Apply CLAHE contrast enhancement to help detect items behind glass / dim shelves."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def _nms_merge(
    detections: List[Dict[str, Any]],
    iou_threshold: float,
) -> List[Dict[str, Any]]:
    """
    Non-maximum suppression to remove duplicate detections from tiled passes.

    Keeps the higher-confidence detection when two boxes overlap significantly.
    """
    if not detections:
        return detections

    # Sort by confidence descending
    detections = sorted(detections, key=lambda d: d["confidence"], reverse=True)
    keep = []

    while detections:
        best = detections.pop(0)
        keep.append(best)
        remaining = []
        for det in detections:
            if _iou(best["bbox"], det["bbox"]) < iou_threshold:
                remaining.append(det)
        detections = remaining

    return keep


def _iou(box_a: list, box_b: list) -> float:
    """Compute Intersection over Union between two [x1,y1,x2,y2] boxes."""
    xa = max(box_a[0], box_b[0])
    ya = max(box_a[1], box_b[1])
    xb = min(box_a[2], box_b[2])
    yb = min(box_a[3], box_b[3])

    inter = max(0, xb - xa) * max(0, yb - ya)
    if inter == 0:
        return 0.0

    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0

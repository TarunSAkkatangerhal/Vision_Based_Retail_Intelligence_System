import logging
from typing import Dict, Any, List, Tuple

import numpy as np

from shared.config import (
    CAMERA_ID,
    MOCK_MODE,
    MODEL_PATHS,
    PERSON_CONFIDENCE_THRESHOLD,
)
from shared.schemas import CustomerBehaviorData, CustomerItem
from shared.utils import get_current_timestamp
from vision.dwell_time import calculate_dwell_time
from vision.interaction import detect_interaction

from vision.inventory import manual_regions, shelf_at

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Lazy-loaded singletons
# ──────────────────────────────────────────────
_yolo_model = None
_tracker = None

# Per-track position history: track_id -> list[(cx, cy)]
_track_positions: Dict[str, List[Tuple[float, float]]] = {}

# Track IDs seen in the current frame — used for stale track cleanup
_MAX_STALE_TRACKS = 200

# Inference settings for speed
_INFER_SIZE = 640
_USE_HALF = False
_DEVICE = "cpu"
try:
    import torch
    _USE_HALF = torch.cuda.is_available()
    _DEVICE = 0 if _USE_HALF else "cpu"
except ImportError:
    pass


def _load_person_model():
    """Load the pretrained YOLOv8 person detection model (once)."""
    global _yolo_model
    if _yolo_model is None:
        from ultralytics import YOLO

        model_path = MODEL_PATHS["person"]
        logger.info("Loading person detection model: %s", model_path)
        _yolo_model = YOLO(model_path)
        logger.info("Person detection model loaded successfully.")
    return _yolo_model


def _get_tracker():
    """Initialise a DeepSort tracker (once)."""
    global _tracker
    if _tracker is None:
        from deep_sort_realtime.deepsort_tracker import DeepSort
        _tracker = DeepSort(max_age=30, n_init=3, nn_budget=100)
        logger.info("DeepSort tracker initialised.")
    return _tracker


# ──────────────────────────────────────────────
# Mock data (MOCK_MODE)
# ──────────────────────────────────────────────

def _mock_customers() -> dict:
    """Return hardcoded sample data matching the Customer Behavior Schema."""
    data = CustomerBehaviorData(
        schema_version="1.0",
        timestamp=get_current_timestamp(),
        camera_id=CAMERA_ID,
        customers=[
            CustomerItem(
                customer_id="cust_001",
                shelf_id="shelf_A",
                dwell_time_seconds=8,
                interaction="picked_product",
            ),
            CustomerItem(
                customer_id="cust_002",
                shelf_id="shelf_B",
                dwell_time_seconds=3,
                interaction="none",
            ),
            CustomerItem(
                customer_id="cust_003",
                shelf_id="shelf_C",
                dwell_time_seconds=12,
                interaction="replaced_product",
            ),
        ],
    )
    logger.info("MOCK_MODE: returning hardcoded customer data.")
    return data.model_dump()


# ──────────────────────────────────────────────
# Main detection entry-point
# ──────────────────────────────────────────────

def detect_customers(
    frame: np.ndarray,
    shelf_counts: Dict[str, int] | None = None,
    shelf_regions: List[Dict] | None = None,
    observed_at: float | None = None,
) -> tuple[Dict[str, Any], list]:
    """
    Detect and track customers in a single frame.

    Args:
        frame:         BGR video frame.
        shelf_counts:  {shelf_id: item_count} from the latest inventory
                       detection.  Used to determine pick/replace interactions.

    Returns:
        Tuple of:
        - dict matching the Customer Behavior Schema
        - list of person bounding boxes [{"bbox": [x1,y1,x2,y2], "confidence": float}]
    """
    if shelf_counts is None:
        shelf_counts = {}

    if MOCK_MODE:
        return _mock_customers(), []

    if shelf_regions is None:
        shelf_regions = manual_regions(frame.shape[1], frame.shape[0])

    model = _load_person_model()
    tracker = _get_tracker()

    # ── YOLOv8 person detection ──
    results = model(frame, verbose=False, imgsz=_INFER_SIZE, half=_USE_HALF, device=_DEVICE)

    # Build a list of detections in the format DeepSort expects:
    # Each detection is ([left, top, w, h], confidence, class_name)
    raw_detections: List[Tuple[List[float], float, str]] = []
    person_boxes: list = []  # for display in main.py

    for result in results:
        boxes = result.boxes
        for box in boxes:
            class_id = int(box.cls[0])
            # COCO class 0 == "person"
            if class_id != 0:
                continue
            confidence = float(box.conf[0])
            if confidence < PERSON_CONFIDENCE_THRESHOLD:
                continue
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            w = x2 - x1
            h = y2 - y1
            raw_detections.append(([x1, y1, w, h], confidence, "person"))
            person_boxes.append({"bbox": [x1, y1, x2, y2], "confidence": confidence})

    # ── DeepSort tracking ──
    tracks = tracker.update_tracks(raw_detections, frame=frame, others=list(range(len(person_boxes))))

    customers: List[CustomerItem] = []

    for track in tracks:
        if not track.is_confirmed() or track.time_since_update != 0:
            continue

        track_id = str(track.track_id)
        ltrb = track.to_ltrb()  # [left, top, right, bottom]
        cx = (ltrb[0] + ltrb[2]) / 2
        cy = (ltrb[1] + ltrb[3]) / 2
        position = (cx, cy)

        # Accumulate position history for interaction detection
        if track_id not in _track_positions:
            _track_positions[track_id] = []
        _track_positions[track_id].append(position)

        # Keep history bounded
        _track_positions[track_id] = _track_positions[track_id][-60:]

        # Determine which shelf this person is near
        shelf_id = shelf_at(cx, cy, shelf_regions)

        # Dwell time
        dwell = calculate_dwell_time(track_id, position, shelf_regions, observed_at)

        # Interaction — based on shelf item count changes
        shelf_count = shelf_counts.get(shelf_id, 0)
        interaction = detect_interaction(track_id, shelf_id, shelf_count, dwell)

        customers.append(
            CustomerItem(
                customer_id=f"cust_{track_id}",
                shelf_id=shelf_id,
                dwell_time_seconds=dwell,
                interaction=interaction,
            )
        )
        matched = track.get_det_supplementary()
        if matched is not None:
            person_boxes[matched]["customer"] = customers[-1].model_dump()

    behaviour = CustomerBehaviorData(
        schema_version="1.0",
        timestamp=get_current_timestamp(),
        camera_id=CAMERA_ID,
        customers=customers,
    )

    # Validate via Pydantic and return dict
    validated = CustomerBehaviorData.model_validate(behaviour.model_dump())
    logger.info("Detected %d customers in frame.", len(validated.customers))

    # Clean up stale tracks that are no longer active
    active_ids = {str(t.track_id) for t in tracks if t.is_confirmed()}
    stale_ids = [tid for tid in _track_positions if tid not in active_ids]
    for tid in stale_ids:
        del _track_positions[tid]
    # Hard cap as safety net
    if len(_track_positions) > _MAX_STALE_TRACKS:
        oldest = sorted(_track_positions, key=lambda t: len(_track_positions[t]))[:len(_track_positions) - _MAX_STALE_TRACKS]
        for tid in oldest:
            del _track_positions[tid]

    return validated.model_dump(), person_boxes

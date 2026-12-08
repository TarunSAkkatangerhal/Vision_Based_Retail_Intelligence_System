import json
import logging
import os
from collections import defaultdict
from typing import Dict, Any, List, Optional

import numpy as np

from shared.config import (
    CAMERA_ID,
    LOW_STOCK_THRESHOLD,
    MOCK_MODE,
    SHELF_CONFIG_PATH,
)
from shared.schemas import InventoryData, ProductItem
from shared.utils import get_current_timestamp

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Shelf region mapping — loaded from shelf_config.json
# ──────────────────────────────────────────────
# Fallback used only when the configuration file does not exist.
_DEFAULT_SHELF_REGIONS = {
    "shelf_A": (0, 213),
    "shelf_B": (213, 426),
    "shelf_C": (426, 640),
}

# Full shelf config (loaded from JSON calibration file)
# Each entry: {"name": str, "x_min": int, "y_min": int, "x_max": int, "y_max": int, "expected_products": list}
_SHELF_CONFIG: List[Dict] = []
_calibration_size = (640, 480)

# Simple x-range mapping used by _assign_shelf (legacy compat)
SHELF_REGIONS: Dict[str, tuple] = {}


def _get_config_path() -> str:
    """Return the path to shelf_config.json."""
    return str(SHELF_CONFIG_PATH)


def load_shelf_config() -> None:
    """Load shelf regions from shelf_config.json (created by calibrate_shelves.py)."""
    global SHELF_REGIONS, _SHELF_CONFIG, _calibration_size

    config_path = _get_config_path()
    if os.path.exists(config_path):
        try:
            with open(config_path, "r") as f:
                config = json.load(f)
            _SHELF_CONFIG = config.get("shelves", [])
            _calibration_size = (config.get("frame_width", 640), config.get("frame_height", 480))
            SHELF_REGIONS = {
                s["name"]: (s["x_min"], s["x_max"])
                for s in _SHELF_CONFIG
            }
            logger.info("Loaded %d shelf region(s) from %s", len(SHELF_REGIONS), config_path)
            for s in _SHELF_CONFIG:
                prods = ", ".join(s.get("expected_products", [])) or "(any)"
                logger.info("  %s: (%d,%d)-(%d,%d)  products: %s",
                            s["name"], s["x_min"], s["y_min"], s["x_max"], s["y_max"], prods)
        except (json.JSONDecodeError, KeyError) as exc:
            logger.warning("Failed to parse %s: %s — using defaults.", config_path, exc)
            SHELF_REGIONS = dict(_DEFAULT_SHELF_REGIONS)
            _SHELF_CONFIG = []
    else:
        logger.warning("No shelf_config.json found — using default equal-split regions. "
                       "Run 'python calibrate_shelves.py' to calibrate.")
        SHELF_REGIONS = dict(_DEFAULT_SHELF_REGIONS)
        _SHELF_CONFIG = []


def get_shelf_config() -> List[Dict]:
    """Return the loaded shelf config (full details including expected_products)."""
    return list(_SHELF_CONFIG)


def manual_regions(width: int, height: int) -> List[Dict]:
    shelves = _SHELF_CONFIG or [
        dict(name=name, x_min=left, x_max=right, y_min=0, y_max=480)
        for name, (left, right) in _DEFAULT_SHELF_REGIONS.items()
    ]
    source_w, source_h = _calibration_size if _SHELF_CONFIG else (640, 480)
    return scale_regions(shelves, source_w, source_h, width, height)


def scale_regions(shelves, source_w, source_h, width, height):
    """Map calibration rectangles into the pipeline's processing coordinates."""
    return [
        dict(shelf, shelf_id=shelf["name"],
             x_min=round(shelf["x_min"] * width / source_w),
             x_max=round(shelf["x_max"] * width / source_w),
             y_min=round(shelf["y_min"] * height / source_h),
             y_max=round(shelf["y_max"] * height / source_h))
        for shelf in shelves
    ]


def get_expected_products(shelf_name: str) -> List[str]:
    """Return the expected products for a given shelf (empty list if not configured)."""
    for s in _SHELF_CONFIG:
        if s["name"] == shelf_name:
            return s.get("expected_products", [])
    return []


# Load config at import time
load_shelf_config()

# ──────────────────────────────────────────────
# Shelf state tracking (across frames)
# ──────────────────────────────────────────────
# Previous frame's item count per shelf — used to detect changes
_previous_shelf_counts: Dict[str, int] = {}
_shelf_change_log: List[str] = []
_MAX_CHANGE_LOG = 500


def get_shelf_changes() -> List[str]:
    """Return the list of shelf change events detected so far."""
    return list(_shelf_change_log)


def reset_shelf_tracking() -> None:
    """Clear shelf tracking state (useful for tests)."""
    _previous_shelf_counts.clear()
    _shelf_change_log.clear()


def _assign_shelf(bbox: list[float]) -> str:
    """Return the shelf_id for a detection based on bbox centre point.

    If full calibration data is available (with y ranges), uses both x and y.
    Otherwise falls back to x-range only.
    """
    cx = (bbox[0] + bbox[2]) / 2
    cy = (bbox[1] + bbox[3]) / 2

    # Try full bounding-box match first (calibrated shelves have y ranges)
    if _SHELF_CONFIG:
        matching_shelves = [
            shelf for shelf in _SHELF_CONFIG
            if (shelf["x_min"] <= cx <= shelf["x_max"] and
                shelf["y_min"] <= cy <= shelf["y_max"])
        ]
        if matching_shelves:
            # Overlapping regions are allowed for editing, but a detection
            # belongs to the smallest matching region rather than whichever
            # shelf happened to be saved first.
            shelf = min(
                matching_shelves,
                key=lambda region: (
                    (region["x_max"] - region["x_min"]) *
                    (region["y_max"] - region["y_min"])
                ),
            )
            return shelf["name"]

    # Fallback: x-range only
    for shelf_id, (x_min, x_max) in SHELF_REGIONS.items():
        if x_min <= cx < x_max:
            return shelf_id

    return "shelf_unknown"


# ──────────────────────────────────────────────
# Mock data (used when MOCK_MODE is True)
# ──────────────────────────────────────────────

def _mock_inventory() -> dict:
    """Return hardcoded sample data matching the Inventory Schema."""
    data = InventoryData(
        schema_version="1.0",
        timestamp=get_current_timestamp(),
        camera_id=CAMERA_ID,
        products=[
            ProductItem(
                product_name="product_a",
                shelf_id="shelf_A",
                count=5,
                status="normal",
            ),
            ProductItem(
                product_name="product_b",
                shelf_id="shelf_B",
                count=2,
                status="low_stock",
            ),
            ProductItem(
                product_name="product_c",
                shelf_id="shelf_C",
                count=0,
                status="empty",
            ),
        ],
    )
    logger.info("MOCK_MODE: returning hardcoded inventory data.")
    return data.model_dump()


# ──────────────────────────────────────────────
# Main detection entry-point
# ──────────────────────────────────────────────

def detect_inventory(frame: np.ndarray, detections: Optional[list] = None,
                     shelf_regions: Optional[list] = None) -> Dict[str, Any]:
    """
    Analyse a single frame and return an Inventory Schema dict.

    Also tracks shelf state changes across frames and logs events like
    "item taken from shelf_A" or "shelf_B is now empty".

    When MOCK_MODE is True the function returns hardcoded sample data
    without loading any model.

    Args:
        frame: BGR frame (used only if detections is None).
        detections: Pre-computed product detections list.  If provided,
                    skips calling detect_products() again.
    """
    load_shelf_config()

    if MOCK_MODE:
        return _mock_inventory()

    if detections is None:
        from vision.product_detection import detect_products
        detections = detect_products(frame)

    # ── Group detections by shelf ──
    shelf_total_counts: Dict[str, int] = defaultdict(int)
    shelf_product_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

    regions = manual_regions(frame.shape[1], frame.shape[0]) if shelf_regions is None else shelf_regions
    shelf_ids = [region["shelf_id"] for region in regions]
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        shelf_id = shelf_at((x1 + x2) / 2, (y1 + y2) / 2, regions)
        shelf_product_counts[shelf_id][det["product_name"]] += 1
        shelf_total_counts[shelf_id] += 1

    # Ensure all known shelves appear in counts (even if 0)
    for shelf_id in shelf_ids:
        if shelf_id not in shelf_total_counts:
            shelf_total_counts[shelf_id] = 0

    # ── Detect shelf state changes ──
    timestamp = get_current_timestamp()
    for shelf_id in shelf_ids:
        current_count = shelf_total_counts[shelf_id]
        previous_count = _previous_shelf_counts.get(shelf_id, -1)

        if previous_count == -1:
            # First frame — just record baseline
            pass
        elif current_count < previous_count:
            diff = previous_count - current_count
            event = (f"[{timestamp}] {diff} item(s) TAKEN from {shelf_id} "
                     f"(was {previous_count}, now {current_count})")
            _shelf_change_log.append(event)
            logger.warning(event)
            if current_count == 0:
                event_empty = f"[{timestamp}] {shelf_id} is now EMPTY!"
                _shelf_change_log.append(event_empty)
                logger.warning(event_empty)
        elif current_count > previous_count and previous_count >= 0:
            diff = current_count - previous_count
            event = (f"[{timestamp}] {diff} item(s) PLACED on {shelf_id} "
                     f"(was {previous_count}, now {current_count})")
            _shelf_change_log.append(event)
            logger.info(event)

        _previous_shelf_counts[shelf_id] = current_count

    # Trim change log to prevent unbounded growth
    if len(_shelf_change_log) > _MAX_CHANGE_LOG:
        _shelf_change_log[:] = _shelf_change_log[-_MAX_CHANGE_LOG:]

    # ── Build product list ──
    products: list[ProductItem] = []
    for shelf_id, product_map in shelf_product_counts.items():
        for product_name, count in product_map.items():
            if count == 0:
                status = "empty"
            elif count <= LOW_STOCK_THRESHOLD:
                status = "low_stock"
            else:
                status = "normal"

            products.append(
                ProductItem(
                    product_name=product_name,
                    shelf_id=shelf_id,
                    count=count,
                    status=status,
                )
            )

    # Report shelves with zero items
    if not products:
        for shelf_id in shelf_ids:
            products.append(
                ProductItem(
                    product_name="no_items",
                    shelf_id=shelf_id,
                    count=0,
                    status="empty",
                )
            )
    else:
        # Also add empty entries for shelves that had no detections
        shelves_with_products = {p.shelf_id for p in products}
        for shelf_id in shelf_ids:
            if shelf_id not in shelves_with_products:
                products.append(
                    ProductItem(
                        product_name="no_items",
                        shelf_id=shelf_id,
                        count=0,
                        status="empty",
                    )
                )

    inventory = InventoryData(
        schema_version="1.0",
        timestamp=timestamp,
        camera_id=CAMERA_ID,
        products=products,
    )

    # Validate via Pydantic and return dict
    validated = InventoryData.model_validate(inventory.model_dump())
    total_items = sum(shelf_total_counts.values())
    logger.info("Inventory: %d total items across %d shelves, %d product entries.",
                total_items, len(regions), len(validated.products))
    return validated.model_dump()

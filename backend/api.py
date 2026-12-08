import logging
import base64
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from shared.config import SHELF_CONFIG_PATH

from shared.schemas import (
    CustomerBehaviorData,
    InventoryData,
    PromotionData,
    ShelfConfig,
)
from shared.utils import get_current_timestamp
from backend.database import (
    init_db,
    insert_inventory,
    insert_customers,
    get_promotions,
    get_inventory_logs,
    get_current_inventory,
    get_customer_logs,
    get_shelf_config,
    replace_shelf_config,
    check_health,
    dashboard_cameras,
    dashboard_observations,
)
from backend.promotion_engine import generate_promotions
import json
import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Application lifespan (startup / shutdown)
# ──────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise the database on startup."""
    init_db()
    if not get_shelf_config()["shelves"] and _shelf_config_path.exists():
        try:
            replace_shelf_config(json.loads(_shelf_config_path.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, KeyError) as exc:
            logger.warning("Could not import shelf_config.json: %s", exc)
    logger.info("Backend API started.")
    yield
    logger.info("Backend API shutting down.")


app = FastAPI(title="Retail Intelligence API", version="1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve cropped item images as static files
_taken_items_dir = Path(__file__).resolve().parent.parent / "taken_items"
_taken_items_dir.mkdir(exist_ok=True)
app.mount("/taken_items", StaticFiles(directory=str(_taken_items_dir)), name="taken_items")

_shelf_config_path = SHELF_CONFIG_PATH


# ──────────────────────────────────────────────
# POST /inventory
# ──────────────────────────────────────────────

@app.post("/inventory")
async def post_inventory(data: InventoryData):
    """Accept inventory data and persist it to the database."""
    try:
        records_saved = insert_inventory(data.model_dump())
        logger.info("POST /inventory — saved %d records.", records_saved)
        return {"status": "ok", "records_saved": records_saved}
    except Exception as e:
        logger.error("POST /inventory failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


# ──────────────────────────────────────────────
# POST /customers
# ──────────────────────────────────────────────

@app.post("/customers")
async def post_customers(data: CustomerBehaviorData):
    """Accept customer behaviour data and persist it to the database."""
    try:
        records_saved = insert_customers(data.model_dump())
        logger.info("POST /customers — saved %d records.", records_saved)
        return {"status": "ok", "records_saved": records_saved}
    except Exception as e:
        logger.error("POST /customers failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


# ──────────────────────────────────────────────
# GET /promotions
# ──────────────────────────────────────────────

@app.get("/promotions")
async def get_promotions_endpoint():
    """Generate and return promotion suggestions."""
    try:
        promo_dict = generate_promotions()
        # Validate against Pydantic schema before returning
        validated = PromotionData.model_validate(promo_dict)
        logger.info("GET /promotions — returning %d promotions.", len(validated.promotions))
        return validated.model_dump()
    except ValidationError as e:
        logger.error("GET /promotions validation error: %s", e)
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.error("GET /promotions failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


# ──────────────────────────────────────────────
# GET /inventory/logs
# ──────────────────────────────────────────────

@app.get("/inventory/current")
def current_inventory():
    return get_current_inventory()


@app.get("/dashboard/cameras")
def observed_cameras():
    return dashboard_cameras()


@app.get("/dashboard/observations")
def camera_observations(camera_id: str):
    return dashboard_observations(camera_id)


@app.get("/inventory/logs")
async def get_inventory_logs_endpoint(
    shelf_id: str | None = Query(None),
    limit: int = Query(100, ge=1, le=1000),
):
    """Return recent inventory log entries."""
    try:
        return get_inventory_logs(shelf_id=shelf_id, limit=limit)
    except Exception as e:
        logger.error("GET /inventory/logs failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


# ──────────────────────────────────────────────
# GET /customers/logs
# ──────────────────────────────────────────────

@app.get("/customers/logs")
async def get_customer_logs_endpoint(
    shelf_id: str | None = Query(None),
    limit: int = Query(100, ge=1, le=1000),
):
    """Return recent customer behaviour log entries."""
    try:
        return get_customer_logs(shelf_id=shelf_id, limit=limit)
    except Exception as e:
        logger.error("GET /customers/logs failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


# ──────────────────────────────────────────────
# GET /health
# ──────────────────────────────────────────────

@app.get("/health")
async def health():
    """Return system health status."""
    db_ok = check_health()
    return {"status": "healthy", "db_connected": db_ok}


@app.get("/shelves", response_model=ShelfConfig)
async def get_shelves():
    """Return the shelf layout stored in SQLite."""
    return get_shelf_config()


@app.put("/shelves", response_model=ShelfConfig)
async def update_shelves(data: ShelfConfig):
    """Persist the shelf layout in SQLite and the vision pipeline config file."""
    shelves = data.model_dump()
    names = [shelf["name"] for shelf in shelves["shelves"]]
    if len(names) != len(set(names)):
        raise HTTPException(status_code=422, detail="Shelf names must be unique.")
    for shelf in shelves["shelves"]:
        if shelf["x_max"] <= shelf["x_min"] or shelf["y_max"] <= shelf["y_min"]:
            raise HTTPException(status_code=422, detail="Shelf bounds must have positive size.")

    replace_shelf_config(shelves)
    _shelf_config_path.write_text(json.dumps(shelves, indent=2), encoding="utf-8")
    logger.info("Updated shelf configuration with %d shelves.", len(names))
    return shelves


@app.post("/inventory/scan")
async def scan_inventory_frame(payload: dict):
    """Run an immediate inventory scan for a frame supplied by the dashboard."""
    encoded_frame = payload.get("image_base64")
    if not isinstance(encoded_frame, str):
        raise HTTPException(status_code=422, detail="image_base64 is required.")

    try:
        image_bytes = base64.b64decode(encoded_frame, validate=True)
        frame = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    except (ValueError, TypeError, cv2.error):
        frame = None
    if frame is None:
        raise HTTPException(status_code=422, detail="Invalid image data.")

    from vision.inventory import detect_inventory, scale_regions
    from vision.product_detection import detect_products

    detections = detect_products(frame)
    layout = get_shelf_config()
    regions = scale_regions(layout["shelves"], layout["frame_width"], layout["frame_height"],
                            frame.shape[1], frame.shape[0])
    inventory = detect_inventory(frame, detections=detections, shelf_regions=regions)
    records_saved = insert_inventory(inventory)

    annotated = frame.copy()
    for detection in detections:
        x1, y1, x2, y2 = [int(value) for value in detection["bbox"]]
        label = f'{detection["product_name"]} {detection["confidence"]:.0%}'
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            annotated,
            label,
            (x1, max(y1 - 6, 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
    encoded_annotated = cv2.imencode(".jpg", annotated)[1].tobytes()
    latest_detection_path = _taken_items_dir / "latest_detection.jpg"
    latest_detection_path.write_bytes(encoded_annotated)
    return {
        "status": "ok",
        "records_saved": records_saved,
        "inventory": inventory,
        "annotated_frame_base64": base64.b64encode(encoded_annotated).decode("ascii"),
    }


# ──────────────────────────────────────────────
# Entry point (for direct execution)
# ──────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.api:app", host="0.0.0.0", port=8000, reload=True)

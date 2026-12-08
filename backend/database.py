import logging
import sqlite3
import json
from typing import Any, Dict, List, Optional

from shared.config import DATABASE_PATH

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Database initialisation
# ──────────────────────────────────────────────

def _get_connection() -> sqlite3.Connection:
    """Return a new connection to the SQLite database."""
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create all required tables if they do not already exist."""
    conn = _get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS inventory_logs (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            schema_version  TEXT DEFAULT '1.0',
            timestamp       TEXT NOT NULL,
            camera_id       TEXT NOT NULL,
            product_name    TEXT NOT NULL,
            shelf_id        TEXT NOT NULL,
            count           INTEGER NOT NULL,
            status          TEXT NOT NULL,
            created_at      TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS customer_logs (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            schema_version      TEXT DEFAULT '1.0',
            timestamp           TEXT NOT NULL,
            camera_id           TEXT NOT NULL,
            customer_id         TEXT NOT NULL,
            shelf_id            TEXT NOT NULL,
            dwell_time_seconds  INTEGER NOT NULL,
            interaction         TEXT NOT NULL,
            item_image_path     TEXT DEFAULT NULL,
            created_at          TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Migration: add item_image_path if missing (existing databases)
    try:
        cursor.execute("ALTER TABLE customer_logs ADD COLUMN item_image_path TEXT DEFAULT NULL")
    except sqlite3.OperationalError:
        pass  # column already exists

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS promotions (
            id                INTEGER PRIMARY KEY AUTOINCREMENT,
            shelf_id          TEXT NOT NULL,
            reason            TEXT NOT NULL,
            confidence_score  REAL NOT NULL,
            suggested_action  TEXT NOT NULL,
            generated_at      TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS shelf_config (
            name              TEXT PRIMARY KEY,
            x_min             INTEGER NOT NULL,
            y_min             INTEGER NOT NULL,
            x_max             INTEGER NOT NULL,
            y_max             INTEGER NOT NULL,
            expected_products TEXT NOT NULL DEFAULT '[]',
            frame_width       INTEGER NOT NULL,
            frame_height      INTEGER NOT NULL,
            updated_at        TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # ── Indexes for query performance ──
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_inv_shelf_ts
        ON inventory_logs(shelf_id, timestamp DESC)
    """)
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_cust_shelf_ts
        ON customer_logs(shelf_id, timestamp DESC)
    """)
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_cust_timestamp
        ON customer_logs(timestamp DESC)
    """)
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_inv_timestamp
        ON inventory_logs(timestamp DESC)
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_inv_camera_ts ON inventory_logs(camera_id, timestamp DESC)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_cust_camera_ts ON customer_logs(camera_id, timestamp DESC)")

    conn.commit()
    conn.close()
    logger.info("Database initialised at %s", DATABASE_PATH)


# ──────────────────────────────────────────────
# Insert helpers
# ──────────────────────────────────────────────

def insert_inventory(data: Dict[str, Any]) -> int:
    """
    Insert inventory records from a validated Inventory Schema dict.

    Returns:
        Number of rows inserted.
    """
    conn = _get_connection()
    cursor = conn.cursor()
    rows_inserted = 0

    schema_version = data.get("schema_version", "1.0")
    timestamp = data["timestamp"]
    camera_id = data["camera_id"]

    for product in data["products"]:
        cursor.execute(
            """
            INSERT INTO inventory_logs
                (schema_version, timestamp, camera_id, product_name, shelf_id, count, status)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                schema_version,
                timestamp,
                camera_id,
                product["product_name"],
                product["shelf_id"],
                product["count"],
                product["status"],
            ),
        )
        rows_inserted += 1

    conn.commit()
    conn.close()
    logger.info("Inserted %d inventory records.", rows_inserted)
    return rows_inserted


def insert_customers(data: Dict[str, Any]) -> int:
    """
    Insert customer behaviour records from a validated Customer Behavior Schema dict.

    Returns:
        Number of rows inserted.
    """
    conn = _get_connection()
    cursor = conn.cursor()
    rows_inserted = 0

    schema_version = data.get("schema_version", "1.0")
    timestamp = data["timestamp"]
    camera_id = data["camera_id"]

    for customer in data["customers"]:
        cursor.execute(
            """
            INSERT INTO customer_logs
                (schema_version, timestamp, camera_id, customer_id, shelf_id,
                 dwell_time_seconds, interaction, item_image_path)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                schema_version,
                timestamp,
                camera_id,
                customer["customer_id"],
                customer["shelf_id"],
                customer["dwell_time_seconds"],
                customer["interaction"],
                customer.get("item_image_path"),
            ),
        )
        rows_inserted += 1

    conn.commit()
    conn.close()
    logger.info("Inserted %d customer records.", rows_inserted)
    return rows_inserted


# ──────────────────────────────────────────────
# Query helpers
# ──────────────────────────────────────────────

def get_promotions() -> List[Dict[str, Any]]:
    """Return all rows from the promotions table as a list of dicts."""
    conn = _get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT shelf_id, reason, confidence_score, suggested_action, generated_at "
        "FROM promotions ORDER BY generated_at DESC"
    )
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows


def insert_promotions(promotions: List[Dict[str, Any]]) -> int:
    """
    Insert promotion records into the promotions table.

    Returns:
        Number of rows inserted.
    """
    conn = _get_connection()
    cursor = conn.cursor()
    rows_inserted = 0

    for promo in promotions:
        cursor.execute(
            """
            INSERT INTO promotions
                (shelf_id, reason, confidence_score, suggested_action, generated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                promo["shelf_id"],
                promo["reason"],
                promo["confidence_score"],
                promo["suggested_action"],
                promo.get("generated_at"),
            ),
        )
        rows_inserted += 1

    conn.commit()
    conn.close()
    logger.info("Inserted %d promotion records.", rows_inserted)
    return rows_inserted


def get_current_inventory() -> List[Dict[str, Any]]:
    """Read every row of the latest inventory snapshot for each camera."""
    conn = _get_connection()
    try:
        rows = conn.execute("""
            SELECT i.* FROM inventory_logs AS i
            JOIN (SELECT camera_id, MAX(timestamp) AS timestamp
                  FROM inventory_logs GROUP BY camera_id) AS latest
            USING (camera_id, timestamp)
            ORDER BY i.camera_id, i.shelf_id, i.product_name
        """)
        return [dict(row) for row in rows]
    finally:
        conn.close()


def dashboard_cameras() -> List[str]:
    conn = _get_connection()
    try:
        return [row["camera_id"] for row in conn.execute("""
            SELECT camera_id FROM inventory_logs
            UNION SELECT camera_id FROM customer_logs
            ORDER BY camera_id
        """)]
    finally:
        conn.close()


def dashboard_observations(camera_id: str) -> Dict[str, Any]:
    """Read current stock, whole-frame history and recent tracks at one SQLite snapshot."""
    conn = _get_connection()
    try:
        conn.execute("BEGIN")
        history = [dict(row) for row in conn.execute("""
            SELECT timestamp, SUM(count) AS visible,
                   SUM(CASE WHEN shelf_id = 'shelf_unknown' THEN count ELSE 0 END) AS unassigned
            FROM inventory_logs WHERE camera_id = ?
            GROUP BY timestamp ORDER BY timestamp DESC LIMIT 40
        """, (camera_id,))]
        current = []
        if history:
            current = [dict(row) for row in conn.execute("""
                SELECT shelf_id, product_name, count, status FROM inventory_logs
                WHERE camera_id = ? AND timestamp = ? ORDER BY shelf_id, product_name
            """, (camera_id, history[0]["timestamp"]))]
        customers = [dict(row) for row in conn.execute("""
            SELECT timestamp, customer_id, shelf_id, interaction, dwell_time_seconds, item_image_path
            FROM customer_logs WHERE camera_id = ?
            ORDER BY timestamp DESC, id DESC LIMIT 300
        """, (camera_id,))]
        return {"history": history[::-1], "inventory": current, "customers": customers}
    finally:
        conn.close()


def get_inventory_logs(shelf_id: str | None = None, limit: int = 100) -> List[Dict[str, Any]]:
    """Return recent inventory log entries, optionally filtered by shelf."""
    conn = _get_connection()
    cursor = conn.cursor()
    if shelf_id:
        cursor.execute(
            "SELECT * FROM inventory_logs WHERE shelf_id = ? ORDER BY timestamp DESC LIMIT ?",
            (shelf_id, limit),
        )
    else:
        cursor.execute(
            "SELECT * FROM inventory_logs ORDER BY timestamp DESC LIMIT ?",
            (limit,),
        )
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows


def get_customer_logs(shelf_id: str | None = None, limit: int = 100) -> List[Dict[str, Any]]:
    """Return recent customer behaviour log entries, optionally filtered by shelf."""
    conn = _get_connection()
    cursor = conn.cursor()
    if shelf_id:
        cursor.execute(
            "SELECT * FROM customer_logs WHERE shelf_id = ? ORDER BY timestamp DESC LIMIT ?",
            (shelf_id, limit),
        )
    else:
        cursor.execute(
            "SELECT * FROM customer_logs ORDER BY timestamp DESC LIMIT ?",
            (limit,),
        )
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows


def replace_shelf_config(config: Dict[str, Any]) -> int:
    """Replace the persisted shelf layout and return the number of shelves."""
    conn = _get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM shelf_config")
    for shelf in config["shelves"]:
        cursor.execute(
            """
            INSERT INTO shelf_config
                (name, x_min, y_min, x_max, y_max, expected_products,
                 frame_width, frame_height)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                shelf["name"], shelf["x_min"], shelf["y_min"], shelf["x_max"],
                shelf["y_max"], json.dumps(shelf.get("expected_products", [])),
                config["frame_width"], config["frame_height"],
            ),
        )
    conn.commit()
    conn.close()
    return len(config["shelves"])


def get_shelf_config() -> Dict[str, Any]:
    """Return the persisted shelf layout."""
    conn = _get_connection()
    rows = conn.execute(
        "SELECT * FROM shelf_config ORDER BY name"
    ).fetchall()
    conn.close()
    if not rows:
        return {"shelves": [], "frame_width": 640, "frame_height": 480}
    first = rows[0]
    return {
        "shelves": [
            {
                "name": row["name"],
                "x_min": row["x_min"],
                "y_min": row["y_min"],
                "x_max": row["x_max"],
                "y_max": row["y_max"],
                "expected_products": json.loads(row["expected_products"]),
            }
            for row in rows
        ],
        "frame_width": first["frame_width"],
        "frame_height": first["frame_height"],
    }


def check_health() -> bool:
    """Return True if the database is reachable and the tables exist."""
    try:
        conn = _get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = {row["name"] for row in cursor.fetchall()}
        conn.close()
        required = {"inventory_logs", "customer_logs", "promotions", "shelf_config"}
        return required.issubset(tables)
    except Exception as e:
        logger.error("Health check failed: %s", e)
        return False

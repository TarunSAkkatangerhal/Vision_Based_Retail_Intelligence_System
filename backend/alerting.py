import json
import logging
from typing import Any, Dict, List, Optional

import requests

from shared.config import ALERTS_CONFIG_PATH, ALERTS_WEBHOOK_URL
from shared.schemas import AlertRecord, AlertRule
from shared.utils import get_current_timestamp
from backend.database import insert_alert

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Rule loading
# ──────────────────────────────────────────────

def _load_rules() -> List[AlertRule]:
    """
    Load alert rules from the JSON configuration file.

    Returns an empty list if the file is missing or malformed (logs a warning).
    """
    try:
        with open(ALERTS_CONFIG_PATH, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        rules_raw = raw.get("rules", [])
        rules = [AlertRule(**r) for r in rules_raw]
        logger.info("Loaded %d alert rules from %s.", len(rules), ALERTS_CONFIG_PATH)
        return rules
    except FileNotFoundError:
        logger.warning(
            "Alerts config file not found at %s — no rules loaded.", ALERTS_CONFIG_PATH
        )
        return []
    except (json.JSONDecodeError, Exception) as e:
        logger.warning("Failed to parse alerts config %s: %s", ALERTS_CONFIG_PATH, e)
        return []


# ──────────────────────────────────────────────
# Webhook helper
# ──────────────────────────────────────────────

def _post_webhook(message: str) -> None:
    """
    POST a message payload to the configured webhook URL.

    No-op if ALERTS_WEBHOOK_URL is empty or unset.
    """
    if not ALERTS_WEBHOOK_URL:
        return

    try:
        resp = requests.post(
            ALERTS_WEBHOOK_URL,
            json={"text": message},
            timeout=10,
        )
        resp.raise_for_status()
        logger.info("Webhook delivered to %s (status=%d).", ALERTS_WEBHOOK_URL, resp.status_code)
    except requests.RequestException as e:
        logger.error("Webhook delivery failed for %s: %s", ALERTS_WEBHOOK_URL, e)


# ──────────────────────────────────────────────
# Metric extraction helpers
# ──────────────────────────────────────────────

def _extract_stock_levels(inventory_data: Dict[str, Any]) -> Dict[str, float]:
    """
    Extract per-shelf stock levels from inventory data.

    Returns:
        Dict mapping shelf_id -> total product count on that shelf.
    """
    levels: Dict[str, float] = {}
    products = inventory_data.get("products", [])
    for product in products:
        shelf = product.get("shelf_id", "unknown")
        count = product.get("count", 0)
        levels[shelf] = levels.get(shelf, 0) + count
    return levels


def _extract_dwell_times(customer_data: Dict[str, Any]) -> Dict[str, float]:
    """
    Extract per-shelf average dwell time from customer data.

    Returns:
        Dict mapping shelf_id -> average dwell time in seconds.
    """
    dwell_sums: Dict[str, float] = {}
    dwell_counts: Dict[str, int] = {}
    customers = customer_data.get("customers", [])
    for cust in customers:
        shelf = cust.get("shelf_id", "unknown")
        dwell = cust.get("dwell_time_seconds", 0)
        dwell_sums[shelf] = dwell_sums.get(shelf, 0.0) + dwell
        dwell_counts[shelf] = dwell_counts.get(shelf, 0) + 1

    return {
        shelf: dwell_sums[shelf] / dwell_counts[shelf]
        for shelf in dwell_sums
        if dwell_counts[shelf] > 0
    }


# ──────────────────────────────────────────────
# Condition checker
# ──────────────────────────────────────────────

def _check_condition(value: float, threshold: float, condition: str) -> bool:
    """Evaluate a threshold condition."""
    if condition == "below":
        return value < threshold
    elif condition == "above":
        return value > threshold
    elif condition == "equals":
        return abs(value - threshold) < 1e-6
    else:
        logger.warning("Unknown condition '%s' — skipping.", condition)
        return False


# ──────────────────────────────────────────────
# Main evaluation
# ──────────────────────────────────────────────

def evaluate_alerts(
    inventory_data: Dict[str, Any],
    customer_data: Dict[str, Any],
) -> List[AlertRecord]:
    """
    Evaluate all configured alert rules against current inventory and customer data.

    For each rule that fires:
      1. Inserts an alert into the database.
      2. Optionally sends a webhook notification.

    Returns:
        List of AlertRecord objects for all fired alerts.
    """
    rules = _load_rules()
    if not rules:
        return []

    timestamp = get_current_timestamp()

    # Pre-compute metrics
    stock_levels = _extract_stock_levels(inventory_data) if inventory_data else {}
    dwell_times = _extract_dwell_times(customer_data) if customer_data else {}

    fired: List[AlertRecord] = []

    for rule in rules:
        # Select the metric values to check
        if rule.metric == "stock_level":
            metric_values = stock_levels
        elif rule.metric == "dwell_time":
            metric_values = dwell_times
        else:
            logger.debug("Unknown metric '%s' in rule — skipping.", rule.metric)
            continue

        # If rule targets a specific shelf, only check that one
        if rule.shelf_id:
            shelves_to_check = {rule.shelf_id: metric_values.get(rule.shelf_id)}
        else:
            shelves_to_check = dict(metric_values)

        for shelf_id, value in shelves_to_check.items():
            if value is None:
                continue

            if _check_condition(value, rule.threshold, rule.condition):
                message = (
                    f"Alert: {rule.metric} on shelf {shelf_id} is {value:.2f} "
                    f"({rule.condition} threshold {rule.threshold})"
                )

                # Persist to database
                try:
                    alert_id = insert_alert(
                        timestamp=timestamp,
                        rule_metric=rule.metric,
                        shelf_id=shelf_id,
                        value=value,
                        message=message,
                    )
                except Exception as e:
                    logger.error("Failed to insert alert: %s", e)
                    alert_id = None

                alert_record = AlertRecord(
                    id=alert_id,
                    timestamp=timestamp,
                    rule_metric=rule.metric,
                    shelf_id=shelf_id,
                    value=value,
                    message=message,
                    acknowledged=False,
                )
                fired.append(alert_record)

                # Webhook if configured
                if rule.action == "webhook":
                    _post_webhook(message)

                logger.info("Alert fired: %s", message)

    logger.info("Alert evaluation complete — %d alerts fired.", len(fired))
    return fired

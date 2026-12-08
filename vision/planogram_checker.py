"""
Planogram Compliance Checker  (Phase 1B)
=========================================

Compares live shelf detections against a planogram specification and
produces per-shelf compliance scores with detailed violation reports.

Scoring formula (per shelf):
    40 %  position accuracy  — LCS(actual_order, expected_order) / len(expected)
    30 %  SKU presence       — detected_unique_skus / expected_unique_skus
    30 %  facing-count match — 1 − |actual_facings − expected_facings| / expected_facings

Usage::

    from vision.planogram_checker import check_planogram

    results = check_planogram(detections, shelf_regions)
    for r in results:
        print(r.shelf_id, r.compliance_score, r.violations)
"""

import json
import logging
import os
from typing import Any, Dict, List, Optional

from shared.schemas import PlanogramViolation, ShelfComplianceResult

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Planogram spec — lazy-loaded singleton
# ──────────────────────────────────────────────

_planogram_spec: Optional[Dict[str, Any]] = None
_planogram_loaded: bool = False


def _get_planogram_path() -> str:
    """Return the absolute path to planogram.json in the project root."""
    return os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "planogram.json",
    )


def load_planogram(path: Optional[str] = None) -> Dict[str, Any]:
    """Load (or reload) the planogram specification from disk.

    Args:
        path: Optional explicit path.  Falls back to ``<project_root>/planogram.json``.

    Returns:
        The parsed planogram dict.  An empty ``{"shelves": []}`` dict is
        returned when the file is missing or invalid.
    """
    global _planogram_spec, _planogram_loaded

    planogram_path = path or _get_planogram_path()

    if not os.path.exists(planogram_path):
        logger.warning(
            "Planogram file not found at %s — compliance checks will "
            "return empty results.  Create the file or pass a valid path.",
            planogram_path,
        )
        _planogram_spec = {"shelves": []}
        _planogram_loaded = True
        return _planogram_spec

    try:
        with open(planogram_path, "r", encoding="utf-8") as fh:
            spec = json.load(fh)
        if "shelves" not in spec or not isinstance(spec["shelves"], list):
            raise ValueError("planogram.json must contain a top-level 'shelves' list.")
        _planogram_spec = spec
        _planogram_loaded = True
        logger.info(
            "Loaded planogram with %d shelf spec(s) from %s",
            len(spec["shelves"]),
            planogram_path,
        )
    except (json.JSONDecodeError, ValueError, OSError) as exc:
        logger.error("Failed to load planogram from %s: %s", planogram_path, exc)
        _planogram_spec = {"shelves": []}
        _planogram_loaded = True

    return _planogram_spec


def get_planogram() -> Dict[str, Any]:
    """Return the cached planogram spec, loading it on first access."""
    if not _planogram_loaded:
        load_planogram()
    assert _planogram_spec is not None
    return _planogram_spec


# ──────────────────────────────────────────────
# Longest Common Subsequence (standard DP)
# ──────────────────────────────────────────────

def _lcs_length(seq_a: List[str], seq_b: List[str]) -> int:
    """Return the length of the longest common subsequence of *seq_a* and *seq_b*.

    Uses O(min(m, n)) space via a rolling two-row DP table.
    """
    if not seq_a or not seq_b:
        return 0

    # Ensure seq_b is the shorter sequence for space optimisation
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a

    m, n = len(seq_a), len(seq_b)
    prev = [0] * (n + 1)
    curr = [0] * (n + 1)

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if seq_a[i - 1] == seq_b[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev, curr = curr, [0] * (n + 1)

    return prev[n]


# ──────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────

def _assign_detections_to_shelves(
    detections: List[Dict[str, Any]],
    shelf_regions: List[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    """Group *detections* by shelf using *shelf_regions*.

    A detection is assigned to a shelf when its bounding-box centre falls
    inside the shelf region.  Detections that don't match any shelf are
    silently discarded (they cannot be compliance-checked).

    Args:
        detections: Each dict has ``product_name``, ``bbox`` [x1,y1,x2,y2],
                    ``confidence``.
        shelf_regions: Each dict has ``shelf_id``, ``x_min``, ``x_max``,
                       ``y_min``, ``y_max``.

    Returns:
        Mapping ``{shelf_id: [detection, …]}``.
    """
    shelved: Dict[str, List[Dict[str, Any]]] = {
        sr["shelf_id"]: [] for sr in shelf_regions
    }

    for det in detections:
        bbox = det["bbox"]
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0

        for sr in shelf_regions:
            if (sr["x_min"] <= cx <= sr["x_max"] and
                    sr["y_min"] <= cy <= sr["y_max"]):
                shelved[sr["shelf_id"]].append(det)
                break
        # If no shelf matched we skip the detection — cannot verify compliance

    return shelved


def _check_single_shelf(
    shelf_spec: Dict[str, Any],
    detections: List[Dict[str, Any]],
) -> ShelfComplianceResult:
    """Evaluate compliance for a single shelf.

    Args:
        shelf_spec: One element from ``planogram["shelves"]``.
        detections: Detections already filtered to this shelf.

    Returns:
        A :class:`ShelfComplianceResult` with score and violations.
    """
    shelf_id: str = shelf_spec["shelf_id"]
    expected_order: List[str] = shelf_spec.get("expected_sku_order", [])
    expected_facings: int = shelf_spec.get("expected_facing_count", 0)

    violations: List[PlanogramViolation] = []

    # --- Sort detections left-to-right by x-centre to derive actual order ---
    sorted_dets = sorted(detections, key=lambda d: (d["bbox"][0] + d["bbox"][2]) / 2.0)
    actual_order: List[str] = [d["product_name"] for d in sorted_dets]

    # Unique sets
    expected_set = set(expected_order)
    actual_set = set(actual_order)
    actual_facings = len(actual_order)

    # ── 1. Position accuracy (40 %) — LCS-based ──
    if expected_order:
        lcs_len = _lcs_length(actual_order, expected_order)
        position_accuracy = lcs_len / len(expected_order)

        # Generate wrong_position violations for SKUs present but not in the
        # LCS (i.e. out of expected sequence).
        if lcs_len < len(expected_order):
            # SKUs that are present but possibly misplaced
            for sku in expected_order:
                if sku in actual_set:
                    # Check if its position in actual_order preserves the
                    # expected relative ordering.  A simple heuristic: the
                    # SKU is "wrong position" if removing it would not
                    # reduce the LCS (i.e., it is not contributing to the
                    # longest aligned subsequence).  For simplicity and
                    # clarity we report *all* SKUs present when the LCS is
                    # not perfect — except those at the exact expected
                    # index.
                    expected_idx = expected_order.index(sku)
                    actual_indices = [
                        i for i, s in enumerate(actual_order) if s == sku
                    ]
                    # If none of the actual positions are close to the
                    # expected proportional position, flag it.
                    expected_proportion = (
                        expected_idx / len(expected_order) if len(expected_order) > 1 else 0
                    )
                    flagged = True
                    for ai in actual_indices:
                        actual_proportion = (
                            ai / len(actual_order) if len(actual_order) > 1 else 0
                        )
                        # Allow ±25 % tolerance in relative position
                        if abs(actual_proportion - expected_proportion) <= 0.25:
                            flagged = False
                            break
                    if flagged:
                        violations.append(
                            PlanogramViolation(
                                type="wrong_position",
                                sku=sku,
                                shelf_id=shelf_id,
                                details=(
                                    f"Expected relative position "
                                    f"{expected_proportion:.0%}, found at "
                                    f"indices {actual_indices} in actual "
                                    f"order of length {len(actual_order)}"
                                ),
                            )
                        )
    else:
        position_accuracy = 1.0  # No order defined → perfect by default

    # ── 2. SKU presence (30 %) ──
    missing_skus = expected_set - actual_set
    if expected_set:
        presence_score = (len(expected_set) - len(missing_skus)) / len(expected_set)
    else:
        presence_score = 1.0

    for sku in sorted(missing_skus):
        violations.append(
            PlanogramViolation(
                type="missing_sku",
                sku=sku,
                shelf_id=shelf_id,
                details=f"SKU '{sku}' expected on shelf '{shelf_id}' but not detected",
            )
        )

    # ── 3. Facing count (30 %) ──
    if expected_facings > 0:
        facing_diff = abs(actual_facings - expected_facings)
        facing_score = max(0.0, 1.0 - facing_diff / expected_facings)

        if actual_facings < expected_facings:
            # Report per-SKU low facings where detectable
            for sku in expected_order:
                actual_count = sum(1 for s in actual_order if s == sku)
                if actual_count == 0:
                    continue  # Already covered by missing_sku
                # Expected per-SKU count heuristic: even split
                expected_per_sku = max(1, expected_facings // len(expected_order)) if expected_order else 1
                if actual_count < expected_per_sku:
                    violations.append(
                        PlanogramViolation(
                            type="low_facings",
                            sku=sku,
                            shelf_id=shelf_id,
                            details=(
                                f"Expected ~{expected_per_sku} facings, "
                                f"detected {actual_count}"
                            ),
                        )
                    )
    else:
        facing_score = 1.0

    # ── Composite score ──
    compliance_score = (
        0.40 * position_accuracy
        + 0.30 * presence_score
        + 0.30 * facing_score
    )
    # Clamp to [0, 1]
    compliance_score = max(0.0, min(1.0, compliance_score))

    logger.debug(
        "Shelf %s — pos=%.2f  presence=%.2f  facings=%.2f  → score=%.2f  "
        "(%d violation(s))",
        shelf_id,
        position_accuracy,
        presence_score,
        facing_score,
        compliance_score,
        len(violations),
    )

    return ShelfComplianceResult(
        shelf_id=shelf_id,
        compliance_score=round(compliance_score, 4),
        violations=violations,
    )


# ──────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────

def check_planogram(
    detections: List[Dict[str, Any]],
    shelf_regions: List[Dict[str, Any]],
    planogram_path: Optional[str] = None,
) -> List[ShelfComplianceResult]:
    """Run planogram compliance checks against the current detections.

    This is the main entry-point for the module.

    Args:
        detections: Product detections — each dict must contain
            ``product_name`` (str), ``bbox`` ([x1, y1, x2, y2]),
            ``confidence`` (float).
        shelf_regions: Shelf region definitions — each dict must contain
            ``shelf_id`` (str), ``x_min``, ``x_max``, ``y_min``, ``y_max``
            (all numeric).
        planogram_path: Optional path to a planogram JSON file.  When
            *None*, the default ``<project_root>/planogram.json`` is used.

    Returns:
        A list of :class:`ShelfComplianceResult` — one per shelf defined in
        the planogram.  Shelves in the planogram that have no matching shelf
        region are still evaluated (with an empty detection set).
    """
    planogram = get_planogram() if planogram_path is None else load_planogram(planogram_path)
    shelf_specs = planogram.get("shelves", [])

    if not shelf_specs:
        logger.warning("Planogram has no shelf specs — returning empty results.")
        return []

    # Group detections by shelf
    shelved_dets = _assign_detections_to_shelves(detections, shelf_regions)

    results: List[ShelfComplianceResult] = []
    for spec in shelf_specs:
        sid = spec["shelf_id"]
        dets = shelved_dets.get(sid, [])
        result = _check_single_shelf(spec, dets)
        results.append(result)

    total_violations = sum(len(r.violations) for r in results)
    avg_score = (
        sum(r.compliance_score for r in results) / len(results) if results else 0.0
    )
    logger.info(
        "Planogram check complete — %d shelf(s), avg score %.2f, "
        "%d total violation(s).",
        len(results),
        avg_score,
        total_violations,
    )

    return results

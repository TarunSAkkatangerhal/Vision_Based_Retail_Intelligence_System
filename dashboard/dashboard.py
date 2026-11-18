import logging
import base64
import sys
from pathlib import Path

# Ensure project root is on sys.path so 'shared' package can be imported
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests
import streamlit as st
import cv2
from PIL import Image

from shared.config import API_BASE_URL

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VIDEO_PATH = PROJECT_ROOT / "video" / "videoplayback.mp4"
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


# ──────────────────────────────────────────────
# Page configuration
# ──────────────────────────────────────────────

st.set_page_config(
    page_title="Retail Intelligence Dashboard",
    page_icon="🛒",
    layout="wide",
)

st.title("🛒 Retail Intelligence Dashboard")


def fetch_shelf_config() -> dict | None:
    """Load shelf layout from the backend so the UI has one source of truth."""
    try:
        response = requests.get(f"{API_BASE_URL}/shelves", timeout=5)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        logger.error("Failed to fetch shelf configuration: %s", exc)
        return None


def save_shelf_config(config: dict) -> bool:
    """Save shelf layout through the backend API."""
    try:
        response = requests.put(f"{API_BASE_URL}/shelves", json=config, timeout=5)
        response.raise_for_status()
        return True
    except requests.RequestException as exc:
        logger.error("Failed to save shelf configuration: %s", exc)
        st.error(f"Could not save shelf layout: {exc}")
        return False


def scan_frame(frame) -> bool:
    """Run an immediate inventory scan after a shelf layout change."""
    ok, encoded = cv2.imencode(".jpg", frame)
    if not ok:
        st.error("Could not encode the selected frame for scanning.")
        return False
    try:
        response = requests.post(
            f"{API_BASE_URL}/inventory/scan",
            json={"image_base64": base64.b64encode(encoded.tobytes()).decode("ascii")},
            timeout=120,
        )
        response.raise_for_status()
        result = response.json()
        annotated_frame = result.get("annotated_frame_base64")
        if isinstance(annotated_frame, str):
            st.session_state["last_detection_frame"] = annotated_frame
        return True
    except requests.RequestException as exc:
        logger.error("Failed to scan updated shelf layout: %s", exc)
        st.warning(f"Shelf layout saved, but the immediate inventory scan failed: {exc}")
        return False


def fetch_inventory_logs() -> list:
    """Load recent inventory detections from the backend."""
    try:
        response = requests.get(f"{API_BASE_URL}/inventory/logs", params={"limit": 500}, timeout=5)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        logger.error("Failed to fetch inventory logs: %s", exc)
        return []


def fetch_customer_logs() -> list:
    """Load customer visits recorded by the backend."""
    try:
        response = requests.get(f"{API_BASE_URL}/customers/logs", params={"limit": 1000}, timeout=5)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        logger.error("Failed to fetch customer logs: %s", exc)
        return []


# ──────────────────────────────────────────────
# Shelf layout editor
# ──────────────────────────────────────────────

with st.expander("🗺️ Edit shelf layout", expanded=True):
    from streamlit_drawable_canvas import st_canvas

    st.caption("Draw a shelf rectangle, name it, then click Save. Changes are stored by the backend.")
    shelf_config = fetch_shelf_config()
    if shelf_config is None:
        st.error("Start the backend API before editing shelves.")
    video_files = sorted(
        path for path in (PROJECT_ROOT / "video").iterdir()
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not video_files:
        st.error(f"No supported videos found in {PROJECT_ROOT / 'video'}.")
        cap = None
    else:
        default_index = video_files.index(DEFAULT_VIDEO_PATH) if DEFAULT_VIDEO_PATH in video_files else 0
        selected_video = st.selectbox(
            "Video source",
            video_files,
            index=default_index,
            format_func=lambda path: path.name,
        )
        cap = cv2.VideoCapture(str(selected_video)) if shelf_config else None
    if cap is None or not cap.isOpened():
        if video_files:
            st.error("Could not open the selected video.")
    else:
        total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        frame_number = st.slider(
            "Video frame",
            min_value=0,
            max_value=total_frames - 1,
            value=min(0, total_frames - 1),
            step=1,
            key="shelf_frame_number",
        )
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            st.error("Could not read the selected frame.")
        else:
            frame_height, frame_width = frame.shape[:2]
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            canvas_background = Image.fromarray(frame_rgb)
            st.caption(
                f"Frame {frame_number} ({frame_width}x{frame_height}) — "
                "scroll horizontally if needed, then draw on the full frame"
            )
            drawing_result = st_canvas(
                fill_color="rgba(46, 204, 113, 0.20)",
                stroke_width=2,
                stroke_color="#2ecc71",
                background_image=canvas_background,
                update_streamlit=True,
                height=frame_height,
                width=frame_width,
                drawing_mode="rect",
                key=f"shelf_layout_canvas_{frame_number}",
            )

            existing_names = [shelf["name"] for shelf in shelf_config["shelves"]]
            shelf_name = st.text_input("Shelf name", placeholder="e.g. shelf_A")
            editing_shelf = st.session_state.get("editing_shelf")
            edit_options = ["New shelf"] + existing_names
            edit_index = edit_options.index(editing_shelf) if editing_shelf in existing_names else 0
            edit_name = st.selectbox(
                "Shelf to edit",
                edit_options,
                index=edit_index,
            )
            if st.button("Save shelf", type="primary"):
                objects = drawing_result.json_data.get("objects", []) if drawing_result.json_data else []
                rectangles = [obj for obj in objects if obj.get("type") == "rect"]
                selected_name = shelf_name.strip() if edit_name == "New shelf" else edit_name
                if not selected_name:
                    st.error("Enter a shelf name before saving.")
                elif not rectangles:
                    st.error("Draw a rectangle on the frame first.")
                else:
                    rect = rectangles[-1]
                    x1 = max(0, min(frame_width, round(rect["left"])))
                    y1 = max(0, min(frame_height, round(rect["top"])))
                    x2 = max(0, min(frame_width, round(rect["left"] + rect["width"])))
                    y2 = max(0, min(frame_height, round(rect["top"] + rect["height"])))
                    if x2 <= x1 or y2 <= y1:
                        st.error("The selected rectangle is too small.")
                        st.stop()
                    shelves = [s for s in shelf_config["shelves"] if s["name"] != selected_name]
                    shelves.append({
                        "name": selected_name,
                        "x_min": x1,
                        "y_min": y1,
                        "x_max": x2,
                        "y_max": y2,
                        "expected_products": [],
                    })
                    config = {"shelves": shelves, "frame_width": frame_width, "frame_height": frame_height}
                    if save_shelf_config(config):
                        scan_frame(frame)
                        st.session_state.pop("editing_shelf", None)
                        st.success(f"Saved {selected_name}.")
                        st.rerun()

    st.subheader("Saved shelves")
    saved_shelves = shelf_config["shelves"] if shelf_config else []

    if saved_shelves:
        for index, shelf in enumerate(saved_shelves):
            shelf_col, edit_col, delete_col = st.columns([4, 1, 1])
            shelf_col.write(
                f"**{shelf.get('name', 'Unnamed')}** — "
                f"({shelf.get('x_min')}, {shelf.get('y_min')}) to "
                f"({shelf.get('x_max')}, {shelf.get('y_max')})"
            )
            if edit_col.button("Edit", key=f"edit_shelf_{index}_{shelf.get('name')}"):
                st.session_state["editing_shelf"] = shelf["name"]
                st.rerun()
            if delete_col.button("Remove", key=f"remove_shelf_{index}_{shelf.get('name')}"):
                updated_shelves = saved_shelves[:index] + saved_shelves[index + 1:]
                updated_config = {**shelf_config, "shelves": updated_shelves}
                if save_shelf_config(updated_config):
                    st.success(f"Removed {shelf.get('name', 'shelf')}.")
                    st.rerun()
    else:
        st.info("No shelves saved yet.")


st.header("Shelf status")
st.caption("A shelf is empty when its latest scan has zero items, or no items have been recorded for it.")

configured_shelves = (shelf_config or {}).get("shelves", [])
inventory_logs = fetch_inventory_logs()
latest_by_shelf = {}
for log in inventory_logs:
    shelf_id = log.get("shelf_id")
    timestamp = log.get("timestamp", "")
    if shelf_id and (
        shelf_id not in latest_by_shelf
        or timestamp > latest_by_shelf[shelf_id]["timestamp"]
    ):
        latest_by_shelf[shelf_id] = {"timestamp": timestamp, "logs": [log]}
    elif shelf_id and timestamp == latest_by_shelf[shelf_id]["timestamp"]:
        latest_by_shelf[shelf_id]["logs"].append(log)

if not configured_shelves:
    st.info("Save at least one shelf to see its status.")
elif not inventory_logs:
    st.info("No inventory scan has been received yet.")
else:
    status_columns = st.columns(min(len(configured_shelves), 4))
    for index, shelf in enumerate(configured_shelves):
        shelf_name = shelf["name"]
        latest = latest_by_shelf.get(shelf_name)
        if latest is None:
            status = "EMPTY"
            count_text = "0 item(s)"
        else:
            item_count = sum(max(0, int(log.get("count", 0))) for log in latest["logs"])
            status = "EMPTY" if item_count == 0 else "STOCKED"
            count_text = f"{item_count} item(s)"

        with status_columns[index % len(status_columns)]:
            st.metric(shelf_name, status, count_text)


st.header("Popular shelves")
st.caption("Shelves ranked by popularity.")
customer_logs = fetch_customer_logs()
configured_names = {shelf["name"] for shelf in configured_shelves}
visit_counts = {}
unique_visitors = {}
for log in customer_logs:
    shelf_name = log.get("shelf_id")
    if shelf_name in configured_names:
        unique_visitors.setdefault(shelf_name, set()).add(log.get("customer_id"))

if not customer_logs:
    st.info("No customer activity has been recorded yet.")
else:
    visit_counts = {
        shelf_name: len(visitor_ids)
        for shelf_name, visitor_ids in unique_visitors.items()
    }
    ranked_shelves = sorted(
        ((shelf["name"], visit_counts.get(shelf["name"], 0)) for shelf in configured_shelves),
        key=lambda item: item[1],
        reverse=True,
    )
    for rank, (shelf_name, _) in enumerate(ranked_shelves, start=1):
        st.write(f"**{rank}. {shelf_name}**")

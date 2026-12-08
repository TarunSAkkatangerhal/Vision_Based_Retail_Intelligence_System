import sys
import json
import hashlib
import os
import tempfile
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import cv2
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.config import API_BASE_URL, SHELF_CONFIG_PATH
from dashboard.live_video import LiveMonitor

st.set_page_config(page_title="Shelf Monitor · Retail intelligence", page_icon="▤", layout="wide")
st.html(Path(__file__).with_name("monitor.css"))

UNKNOWN = "shelf_unknown"
STALE_SECONDS = 120
INTERACTIONS = {
    "picked_product": "Pickup inferred",
    "replaced_product": "Put-back inferred",
    "interested_no_buy": "Browsing",
    "none": "No interaction",
}


@st.cache_data(ttl=15, show_spinner=False, max_entries=64)
def read_api(route, camera=None):
    response = requests.get(
        f"{API_BASE_URL}{route}",
        params={"camera_id": camera} if camera is not None else None,
        timeout=4,
    )
    response.raise_for_status()
    return response.json()


def last_available(route, camera=None):
    key = (route, camera)
    saved = st.session_state.setdefault("last_responses", {})
    try:
        data = read_api(route, camera)
    except (requests.RequestException, ValueError):
        return saved.get(key), False
    saved[key] = data
    return data, True


def observed_time(value):
    stamp = pd.to_datetime(value, utc=True, errors="coerce")
    return None if pd.isna(stamp) else stamp.to_pydatetime(warn=False)


def display_time(value):
    stamp = observed_time(value)
    return stamp.astimezone().strftime("%d %b %Y · %H:%M:%S %Z") if stamp else "Time unavailable"


def shelf_name(value):
    return "Outside shelf zones" if value == UNKNOWN else str(value)


def metric_row(items):
    cards = []
    for label, value, detail in items:
        cards.append(f'<div class="reading"><span>{escape(label)}</span>'
                     f'<strong>{escape(str(value))}</strong><small>{escape(detail)}</small></div>')
    st.html('<div class="readings">' + "".join(cards) + '</div>')


def shelf_summary(rows):
    zones = {}
    for row in rows:
        name = row["shelf_id"]
        if name == UNKNOWN:
            continue
        zone = zones.setdefault(name, {"shelf": name, "count": 0, "low": []})
        zone["count"] += row["count"]
        if row["status"] in ("low_stock", "empty") and row["product_name"] != "no_items":
            zone["low"].append(row["product_name"])
    for zone in zones.values():
        zone["state"] = "Empty" if zone["count"] == 0 else "Low stock" if zone["low"] else "Normal"
    order = {"Empty": 0, "Low stock": 1, "Normal": 2}
    return sorted(zones.values(), key=lambda z: (order[z["state"]], z["shelf"]))


def stock_chart(history):
    if len(history) < 2:
        st.info("A stock trend appears after the second inventory snapshot.")
        return
    timestamps = [row["timestamp"] for row in history]
    fig = go.Figure()
    for name, values, color, fill in [
        ("Visible facings", [row["visible"] for row in history], "#14785e", "rgba(20,120,94,.11)"),
        ("Outside zones", [row["unassigned"] for row in history], "#bd732d", None),
    ]:
        fig.add_scatter(x=timestamps, y=values, name=name, mode="lines+markers",
                        line=dict(color=color, width=2.5, dash="solid" if fill else "dot"),
                        marker=dict(size=4), fill="tozeroy" if fill else None, fillcolor=fill)
    fig.update_layout(height=235, margin=dict(l=5, r=10, t=8, b=5),
                      hovermode="x unified", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=-0.26, x=0), font=dict(color="#49605a", size=12))
    fig.update_yaxes(rangemode="tozero", gridcolor="#e1e8e4", zeroline=False)
    fig.update_xaxes(type="date", nticks=5, showgrid=False)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def overview(data):
    rows, history = data["inventory"], data["history"]
    zones = shelf_summary(rows)
    exceptions = [zone for zone in zones if zone["state"] != "Normal"]
    visible = sum(row["count"] for row in rows)
    outside = sum(row["count"] for row in rows if row["shelf_id"] == UNKNOWN)
    coverage = f"{100 * (visible-outside) / visible:.0f}%" if visible else "—"
    metric_row([
        ("Visible facings", visible if history else "—", "Latest inventory snapshot"),
        ("Shelves to inspect", len(exceptions) if history else "—", f"{len(zones)} mapped shelves observed"),
        ("Shelf assignment", coverage, f"{outside} facings outside shelf zones" if history else "Waiting for inventory"),
        ("Customer tracks", len({r["customer_id"] for r in data["customers"]}),
         f"Across {len(data['customers'])} recent observations"),
    ])
    trend, queue = st.columns([1.45, 1], gap="medium")
    with trend.container(border=True):
        st.subheader("Stock trend")
        st.caption(f"Visible facings across the latest {len(history)} inventory snapshots")
        stock_chart(history)
    with queue.container(border=True):
        st.subheader("Inspection queue")
        if not history:
            st.info("Waiting for the first inventory snapshot.")
        elif not exceptions and not outside:
            st.write("No stock exceptions in this snapshot.")
        for zone in exceptions[:5]:
            tone = "empty" if zone["state"] == "Empty" else "low"
            detail = "Verify that the shelf is empty." if not zone["count"] else "Inspect " + ", ".join(zone["low"]) + "."
            st.html(f'<div class="issue"><div><b>{escape(zone["shelf"])}</b>'
                    f'<small>{escape(detail)}</small></div><span class="tag {tone}">{zone["state"]}</span></div>')
        if len(exceptions) > 5:
            st.caption(f"{len(exceptions)-5} additional shelves appear in the table below.")
        if outside:
            st.warning(f"Check calibration. {outside} of {visible} visible facings fall outside mapped shelves.")
    st.subheader("Shelf inventory")
    if not rows:
        st.info("Start the vision pipeline to populate shelf inventory.")
        return
    detail = pd.DataFrame(rows).rename(columns={"shelf_id": "Shelf", "product_name": "Detection label",
                                                "count": "Facings", "status": "Condition"})
    detail["Shelf"] = detail["Shelf"].map(shelf_name)
    detail["Detection label"] = detail["Detection label"].replace({"no_items": "—"})
    detail["Condition"] = detail["Condition"].map({"low_stock": "Low stock", "empty": "Empty", "normal": "Normal"})
    detail.loc[[r["shelf_id"] == UNKNOWN for r in rows], "Condition"] = "Unassigned"
    st.dataframe(detail, hide_index=True, width="stretch")


def engagement(customers):
    st.subheader("Shopper engagement")
    if not customers:
        st.info("No confirmed customer tracks have been recorded for this camera.")
        return
    df = pd.DataFrame(customers)
    st.caption(f"Latest {len(df)} customer observations for this camera")
    choices = sorted(df["shelf_id"].unique())
    selected = st.selectbox("Shelf", [None, *choices], format_func=lambda x: "All shelves" if x is None else shelf_name(x))
    if selected is not None:
        df = df[df["shelf_id"] == selected]
    peaks = df[df["shelf_id"] != UNKNOWN].groupby(["shelf_id", "customer_id"])["dwell_time_seconds"].max()
    metric_row([
        ("Tracked IDs", df["customer_id"].nunique(), "In the selected observations"),
        ("Mean peak dwell", f"{peaks.mean():.1f} s" if len(peaks) else "—", "Maximum per track and mapped shelf"),
        ("Pickup observations", (df["interaction"] == "picked_product").sum(), "Inferred from shelf activity"),
        ("Put-back observations", (df["interaction"] == "replaced_product").sum(), "Inferred from shelf activity"),
    ])
    dwell, activity = st.columns([1.35, 1])
    with dwell.container(border=True):
        st.subheader("Dwell by shelf")
        if len(peaks):
            means = peaks.groupby(level="shelf_id").mean().sort_values()
            fig = go.Figure(go.Bar(y=[str(k) for k in means.index], x=means.values, orientation="h",
                                   marker_color="#14785e", hovertemplate="%{y}: %{x:.1f} s<extra></extra>"))
            fig.update_layout(height=max(170, min(480, 42 * len(means) + 75)),
                              margin=dict(t=8, b=10, l=4, r=14), xaxis_title="Mean peak dwell (seconds)")
            fig.update_yaxes(type="category")
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        else:
            st.caption("No tracks were assigned to mapped shelves.")
    with activity.container(border=True):
        st.subheader("Interaction mix")
        counts = df["interaction"].value_counts()
        for key, label in INTERACTIONS.items():
            count = int(counts.get(key, 0))
            st.progress(count / len(df), text=f"{label} · {count}")


def observation_log(customers):
    st.subheader("Observation log")
    if not customers:
        st.info("No customer observations for this camera.")
        return
    labels = st.multiselect("Interaction filter", list(INTERACTIONS), format_func=INTERACTIONS.get)
    df = pd.DataFrame(customers)
    if labels:
        df = df[df["interaction"].isin(labels)]
    if df.empty:
        st.info("No observations match this filter.")
        return
    view = pd.DataFrame({"Observed": df["timestamp"].map(display_time), "Track": df["customer_id"],
                         "Shelf": df["shelf_id"].map(shelf_name), "Dwell (s)": df["dwell_time_seconds"],
                         "Interaction": df["interaction"].map(INTERACTIONS)})
    st.dataframe(view, hide_index=True, width="stretch")
    images = df[df["item_image_path"].fillna("").astype(bool)].drop_duplicates("item_image_path").head(8)
    if len(images):
        st.subheader("Item snapshots")
        columns = st.columns(min(len(images), 4))
        for i, row in enumerate(images.itertuples()):
            name = Path(row.item_image_path.replace("\\", "/")).name
            url = f"{API_BASE_URL}/taken_items/{quote(name, safe='')}"
            columns[i % len(columns)].image(url, caption=f"{row.shelf_id} · {row.customer_id}")


def suggestions():
    st.subheader("Store-wide suggestions")
    st.caption("Generate a review of stock and engagement across all cameras over the last 24 hours.")
    if st.button("Generate suggestions", icon=":material/auto_awesome:"):
        try:
            response = requests.get(f"{API_BASE_URL}/promotions", timeout=15)
            response.raise_for_status()
            st.session_state.recommendations = response.json()
        except (requests.RequestException, ValueError):
            st.error("Suggestions could not be generated. Check the API connection and retry.")
    result = st.session_state.get("recommendations")
    if result:
        st.caption(f"Generated {display_time(result['generated_at'])}")
        if not result["promotions"]:
            st.info("No shelves met the promotion rules in this window.")
        for row in result["promotions"]:
            with st.container(border=True):
                st.text(row["shelf_id"])
                st.write(row["suggested_action"])


@st.cache_resource
def video_player():
    """Cache the reload-safe video monitor for all local viewers."""
    return LiveMonitor()


def editable_layout(config):
    """Edit rectangular shelf boundaries as percentages of the original view."""
    shelves = []
    if config:
        w, h = config.get("frame_width", 640), config.get("frame_height", 480)
        for item in config["shelves"]:
            shelves.append(dict(Shelf=item["name"], Left=100*item["x_min"]/w, Top=100*item["y_min"]/h,
                                Right=100*item["x_max"]/w, Bottom=100*item["y_max"]/h))
    frame = pd.DataFrame(shelves, columns=["Shelf", "Left", "Top", "Right", "Bottom"])
    st.caption("Add one row per shelf. Coordinates are percentages from the left and top of the video.")
    return st.data_editor(frame, num_rows="dynamic", hide_index=True, key="video_zones",
                          column_config={key: st.column_config.NumberColumn(min_value=0.0, max_value=100.0)
                                         for key in ["Left", "Top", "Right", "Bottom"]})


def checked_layout(table):
    shelves, names = [], set()
    for row in table.itertuples():
        name = str(row.Shelf).strip() if pd.notna(row.Shelf) else ""
        if (not name or name in names or name == UNKNOWN or
                any(pd.isna(v) for v in (row.Left, row.Right, row.Top, row.Bottom)) or
                not (0 <= row.Left < row.Right <= 100 and 0 <= row.Top < row.Bottom <= 100)):
            raise ValueError("Give each shelf a unique name and a rectangle with positive width and height.")
        names.add(name)
        shelves.append(dict(name=name, x_min=row.Left, x_max=row.Right, y_min=row.Top, y_max=row.Bottom,
                            expected_products=[]))
    if not shelves:
        raise ValueError("Add at least one shelf to the map.")
    return dict(frame_width=100, frame_height=100, shelves=shelves)


def preview_layout(source, upload, layout):
    """Show the boundaries on the actual recording while the operator edits the map."""
    import cv2

    key = upload.file_id if upload is not None else source
    cached = st.session_state.get("map_preview")
    if not cached or cached[0] != key:
        with tempfile.TemporaryDirectory(prefix="shelf-preview-") as folder:
            if upload is not None:
                path = Path(folder) / ("input" + Path(upload.name).suffix)
                path.write_bytes(upload.getbuffer())
                source = str(path)
            cap = cv2.VideoCapture(source)
            try:
                ok, frame = cap.read()
            finally:
                cap.release()
        if not ok:
            st.warning("Could not read the first frame for calibration.")
            return
        h, w = frame.shape[:2]
        width = min(960, w)
        cached = (key, cv2.resize(frame, (width, max(1, round(h * width / w)))))
        st.session_state.map_preview = cached
    image = cached[1].copy()
    h, w = image.shape[:2]
    for shelf in layout["shelves"]:
        x, y = round(w * shelf["x_min"] / 100), round(h * shelf["y_min"] / 100)
        cv2.rectangle(image, (x, y), (round(w*shelf["x_max"]/100), round(h*shelf["y_max"]/100)), (0,165,255), 2)
        cv2.putText(image, shelf["name"], (x+2, max(18, y+16)), cv2.FONT_HERSHEY_SIMPLEX, .55, (0,165,255), 2)
    st.image(image, channels="BGR", caption="Shelf boundaries on the first video frame", width="stretch")


@st.fragment(run_every="1s")
def video_readings(job):
    player = video_player()
    status = player.status()
    if status["job"] != job:
        st.rerun()
    st.text(f"{status['phase']} · {status['name']} · {status['camera']}")
    if status["phase"] not in ("Finished", "Stopped", "Failed"):
        if st.button("Stop video", icon=":material/stop:"):
            player.stop(job)
            st.rerun()
    if status["error"]:
        st.error(status["error"])
    if status.get("analyzed") is None:
        if status["phase"] in ("Starting", "Loading detectors"):
            st.info("Preparing the video for playback and loading the product and person models.")
        return
    st.caption(f"Video frame {status['frame']} · Boxes from frame {status['analyzed']}")
    metric_row([("Detected products", status["products"], "Visible facings"),
                ("People detected", status["people"], "Person bounding boxes"),
                ("Confirmed tracks", status["tracks"], "Matched in the analyzed frame"),
                ("Active shelves", len(status["shelves"]), f"{status['outside']} facings outside zones")])
    st.subheader("All active shelves")
    if status["shelves"]:
        st.dataframe(pd.DataFrame(status["shelves"]), hide_index=True, width="stretch")
    else:
        st.caption("No shelf zones available yet.")
    if status["customers"]:
        st.subheader("Customer tracks")
        tracks = pd.DataFrame(status["customers"]).rename(columns={"customer_id": "Track", "shelf_id": "Shelf",
                                          "dwell_time_seconds": "Dwell (s)", "interaction": "Interaction"})
        st.dataframe(tracks[["Track", "Shelf", "Dwell (s)", "Interaction"]], hide_index=True, width="stretch")


def live_video():
    st.title("Live detection")
    player = video_player()
    current = player.status()
    with st.expander("Video input and shelf map", expanded=not current["job"]):
        kind = st.radio("Video source", ["Project video", "Upload video", "Local camera"], horizontal=True)
        upload = None
        source = None
        if kind == "Upload video":
            upload = st.file_uploader("Video file", type=["mp4", "avi", "mov", "mkv", "m4v"])
            name = upload.name if upload else ""
        elif kind == "Local camera":
            source = str(st.number_input("Camera index on this computer", min_value=0, max_value=32, value=0))
            name = f"Camera {source}"
        else:
            choices = sorted(Path(__file__).resolve().parents[1].glob("*.mp4"),
                             key=lambda p: (p.name.lower() not in {"test1.mp4", "test2.mp4", "test3.mp4"}, p.name))
            chosen = st.selectbox("Project recording", choices, format_func=lambda p: p.name)
            source, name = (str(chosen), chosen.name) if chosen else (None, "")
        camera = st.text_input("Camera ID for saved observations", value="dashboard_live", max_chars=64)
        map_dir = Path(__file__).resolve().parents[1] / "camera_maps"
        map_path = map_dir / (hashlib.sha256(camera.strip().encode()).hexdigest() + ".json")
        config_path = map_path if map_path.is_file() else SHELF_CONFIG_PATH
        saved = json.loads(config_path.read_text(encoding="utf-8-sig")) if config_path.is_file() else None
        mode = st.selectbox("Shelf tracking", ["Use saved camera map", "Define shelf rectangles", "Discover from products"], index=0 if saved and saved.get("shelves") else 2)
        layout = saved if mode == "Use saved camera map" else None
        if mode == "Use saved camera map":
            st.caption("Using this camera’s saved map." if map_path.is_file() else "Using the project's default shelf map.")
        if mode == "Define shelf rectangles":
            table = editable_layout(saved)
            try:
                layout = checked_layout(table)
            except ValueError as exc:
                st.warning(str(exc))
            if layout and (upload is not None or (kind == "Project video" and source)):
                preview_layout(source, upload, layout)
            if st.button("Save shelf map for this camera", disabled=not layout or not camera.strip()):
                map_dir.mkdir(exist_ok=True)
                with tempfile.NamedTemporaryFile(mode="w", dir=map_dir, encoding="utf-8", delete=False) as temp:
                    json.dump(layout, temp)
                os.replace(temp.name, map_path)
                st.success(f"Shelf map saved for {camera.strip()}.")
        if mode == "Discover from products":
            st.caption("Discovery groups detected products. Use shelf rectangles to monitor known shelves even when empty.")
        if st.button("Start detection", type="primary", icon=":material/play_arrow:"):
            try:
                if not name or not camera.strip():
                    raise ValueError("Select a video source and enter a camera ID.")
                if mode == "Define shelf rectangles" and layout is None:
                    raise ValueError("Complete the shelf map before starting detection.")
                player.start(source or "", name, camera.strip(), mode == "Discover from products", layout,
                             upload.getbuffer() if upload is not None else None)
            except (ValueError, OSError) as exc:
                st.error(str(exc))
            else:
                st.rerun()
    if current["job"]:
        st.html(f'<img src="{escape(current["url"])}" alt="Annotated retail video" '
                'style="display:block;width:100%;max-height:65vh;object-fit:contain;background:#10201d;border-radius:12px">')
        st.caption("Green boxes show products, blue boxes show people, and orange rectangles mark shelves. "
                   "Video plays on its source clock. Boxes show the latest completed analysis. Confirmed customer IDs appear after repeated observations.")
        video_readings(current["job"])


@st.fragment(run_every="15s")
def monitor(tab):
    cameras, connected = last_available("/dashboard/cameras")
    if cameras is None:
        st.error("The retail API is unavailable. Start the backend and refresh this dashboard.")
        return
    if not cameras:
        if connected:
            st.title("Store overview")
            st.info("Waiting for a camera. Run the vision pipeline to record the first shelf or customer observation.")
        else:
            st.error("The API is unavailable. The last successful check contained no cameras.")
        return
    title, control = st.columns([2.5, 1], vertical_alignment="bottom")
    title.title("Store overview")
    camera = control.selectbox("Camera", cameras)
    data, available = last_available("/dashboard/observations", camera)
    if not connected or not available:
        st.error("API connection interrupted. Available readings are from the last successful refresh.")
    if data is None:
        return
    history = data["history"]
    if history:
        last = history[-1]["timestamp"]
        stamp = observed_time(last)
        age = (datetime.now(timezone.utc) - stamp).total_seconds() if stamp else None
        recent = available and connected and age is not None and 0 <= age <= STALE_SECONDS
        state = "Recent snapshot" if recent else "Historical snapshot"
        st.html(f'<div class="signal"><span class="tag {"fresh" if recent else "low"}">{state}</span>'
                f'<span>Last inventory observation · {escape(display_time(last))}</span></div>')
    else:
        st.caption("This camera has no inventory snapshots yet.")
    if tab == "Engagement":
        engagement(data["customers"])
    elif tab == "Observation log":
        observation_log(data["customers"])
    elif tab == "Suggestions":
        suggestions()
    else:
        overview(data)
    st.caption("Checking for updates every 15 seconds · Inventory older than 2 minutes is shown as historical.")


brand, refresh = st.columns([4, 1], vertical_alignment="center")
with brand:
    st.html('<div class="mast"><span class="mark" aria-hidden="true"><i></i><i></i><i></i></span>'
            '<strong>Shelf Monitor</strong><span class="divider"></span><span>Retail intelligence</span></div>')
if refresh.button("Refresh now", icon=":material/refresh:", width="stretch"):
    read_api.clear()
tab = st.segmented_control("Dashboard view", ["Overview", "Live video", "Engagement", "Observation log", "Suggestions"],
                           default="Overview", selection_mode="single", label_visibility="collapsed")
if tab == "Live video":
    live_video()
else:
    monitor(tab)

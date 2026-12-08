# Vision-Based Retail Intelligence System

A camera or recorded video feeds two models. The inventory model counts visible product facings. YOLOv8n and DeepSORT detect and track people. Both paths assign observations to the same shelf rectangles. FastAPI stores the results in SQLite, and Streamlit shows inventory, dwell, interactions, and rule-based promotion suggestions.

## How a frame becomes a dashboard observation

1. **Capture and timing.** The dashboard worker opens a recording or camera using OpenCV. For recordings, media timestamps provide the clock for playback and dwell measurements. The player can advance while inference works on a sampled frame.
2. **Product detection.** The local inventory checkpoint produces a box and confidence for each visible product facing. Its trained class is `product`. A count of four means four detected facings in view. Occlusion, reflections and camera angle can change that count even when stock stays on the shelf.
3. **Shelf assignment.** Product centres are matched to the active shelf rectangles. A named, calibrated rectangle can report zero facings. Automatic discovery clusters visible products into candidate zones, so a shelf that starts empty needs a manually defined rectangle for reliable coverage.
4. **Customer observations.** The person detector feeds DeepSORT. Repeated observations confirm a track, and its shelf assignments over time supply dwell measurements. Pickup and replacement labels are visual estimates. A track ID identifies a person within a tracking session and has no link to a checkout transaction.
5. **Display and delivery.** The live player draws the latest boxes on the video. A bounded queue sends inventory snapshots and customer observations to FastAPI independently of playback. If delivery fails or the queue fills, history can have gaps even while the video plays.
6. **Storage and reporting.** FastAPI validates the payloads and writes to SQLite. The dashboard reads camera-specific stock and engagement history through the API. On request, the promotion engine evaluates recent store-wide observations and returns suggestions for staff review.

## Run the local demonstration

Use PowerShell in the project root. The existing Python 3.11 environment contains the required packages. For a fresh checkout, create a Python 3.11 virtual environment, install the requirements from each component, and supply the weights and a video separately.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r backend/requirements.txt -r vision/requirements.txt -r dashboard/requirements.txt pytest httpx
```

For the dashboard demo, open two terminals in the project root and start the API first. The third command is an alternative way to process a source from the command line. Run one producer per camera ID to keep its observation history consistent.

| Terminal | Command | What to check |
| --- | --- | --- |
| API | `.\.venv\Scripts\python -m uvicorn backend.api:app --host 127.0.0.1 --port 8000` | Open `http://localhost:8000/health` and check `db_connected`. |
| Dashboard | `.\.venv\Scripts\python -m streamlit run dashboard/dashboard.py --server.address 127.0.0.1` | Open the local URL, select a camera and review its latest snapshot. The dashboard polls every 15 seconds. |
| Optional CLI producer | `.\.venv\Scripts\python main.py test1.mp4 --headless --max-frames 30` | Check successful frames and API failures/drops in the summary. |

For the annotated window, omit `--headless`. For the full clip, omit `--max-frames`. Supply `0` for a webcam. The default database is `backend/retail.db`. For a separate demo history, set `$env:DATABASE_PATH = "backend/demo.db"` in the API terminal before startup. The model files in this workspace are `models/inventory_yolo.pt` and `yolov8n.pt`. Native Python reads environment variables from the shell.

## Play annotated video in the dashboard

1. Start the API and Streamlit on the same computer. Open **Live video**. This view runs the vision pipeline itself.
2. Select **Project video**, **Upload video**, or **Local camera**. Choose a camera ID to group its inventory and customer observations. The local camera index refers to the webcam connected to the computer running Streamlit.
3. To cover every physical shelf, select **Define shelf rectangles** and add a named row for each shelf, including empty shelves. For recordings, check the rectangles against the first-frame preview. Each detected centre belongs to the first rectangle containing it. **Save shelf map for this camera** makes the layout reusable. **Discover from products** estimates zones from visible detections after warm-up.
4. Select **Start detection**. The player shows product and person boxes, confirmed track IDs and shelf boundaries. The table below includes every active shelf and a separate count for products outside the zones. Choose **Stop video** to release the source before switching inputs.

One detection session is shared by local dashboard viewers. The MJPEG player listens on loopback and paces recordings by their source timestamps after detector warm-up. The dashboard shows the source frame number and most recent inference frame because boxes persist between detection passes. For recordings wider than 1280 pixels, the player prepares a temporary display-resolution copy before playback. Camera maps are local to this workspace. Uploaded recordings are processed in a temporary directory and removed when their worker exits.

### Walk through the three project recordings

Select `test1.mp4` under **Project video**, give it the camera ID `test1`, and start detection. Watch the source and inference frame numbers advance, then check that **Overview** shows a new snapshot for that ID. Repeat with `test2.mp4` and `test3.mp4`, using a separate ID and shelf map for each view. Compare the on-screen facing counts with the visible merchandise. The stock weights count generic products, so these clips can demonstrate shelf counts without a SKU catalog.

## API and local data

With the API running, open [FastAPI's interactive documentation](http://127.0.0.1:8000/docs) for request schemas and example calls.

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Check that the API can reach its database. |
| `POST /inventory`, `POST /customers` | Ingest inventory snapshots and tracked customer observations. |
| `GET /inventory/current` | Read the latest complete inventory snapshot per camera. |
| `GET /dashboard/cameras`, `GET /dashboard/observations?camera_id=test1` | List observed cameras and retrieve a selected camera's dashboard data. |
| `GET /inventory/logs`, `GET /customers/logs` | Read historical records. Both accept an optional `shelf_id` and a `limit` from 1 to 1000. |
| `GET /promotions` | Generate store-wide rule-based suggestions from recent observations. |

The [shared configuration](shared/config.py) reads environment variables at process startup. Set them in the PowerShell terminal that launches the relevant component.

| Setting | Default | Used for |
| --- | --- | --- |
| `API_BASE_URL` | `http://localhost:8000` | Address used by API clients |
| `DATABASE_PATH` | `backend/retail.db` | SQLite history opened by the API |
| `CAMERA_ID` | `cam_01` | Default camera identifier |
| `MODEL_INVENTORY`, `MODEL_PERSON` | `models/inventory_yolo.pt`, `yolov8n.pt` | Detector weights |
| `PRODUCT_CONFIDENCE_THRESHOLD`, `PERSON_CONFIDENCE_THRESHOLD` | `0.25`, `0.5` | Minimum detection confidence |
| `PROCESS_EVERY_N_FRAMES` | `5` | Frame sampling interval |
| `SHELF_CONFIG_PATH` | Project-root `shelf_config.json` | Shared manual layout used by the CLI |

## Calibrate and verify

The **Overview** shows visible facings, shelves requiring inspection, assignment coverage, and the latest 40 stock snapshots. A historical badge means the inventory timestamp is more than two minutes old. Inspect calibration when many facings fall outside shelf zones. **Engagement** and **Observation log** use up to 300 recent observations from the selected camera. **Suggestions** runs the existing store-wide promotion rules on demand.

1. Use `python calibrate_shelves.py --source videoplayback.mp4` with the project environment. Draw the actual shelf rectangles and assign meaningful names. Saving updates `shelf_config.json`.
2. Start the pipeline with `--no-auto-shelf` for a repeatable fixed-camera evaluation. Automatic mode uses manual rectangles during clustering warm-up. A detection outside the active rectangles is assigned to `shelf_unknown`.
3. Open `/inventory/current` on the API for the latest complete snapshot per camera. Use `/inventory/logs` and `/customers/logs` for historical observations. A product count represents visible facings. A pickup is an inferred shelf interaction.
4. Run the integration suite and detector benchmark independently.

```powershell
.\.venv\Scripts\python -m pytest integration_test.py -q
.\.venv\Scripts\python -m profiling.benchmark videoplayback.mp4 --samples 10
.\.venv\Scripts\python -m profiling.evaluate_shelves profiling/pilot/session.json --tiling both
```

The benchmark measures processing cost. The shelf evaluation compares predicted counts against the manually labelled pilot frames at different confidence thresholds and tiling settings. Use additional labelled views, including empty shelves, before drawing conclusions about store-wide accuracy.

## Project layout

| Location | Responsibility |
| --- | --- |
| `main.py`, `calibrate_shelves.py` | Run the camera pipeline and calibrate shelf rectangles. |
| `vision/` | Product detection, shelf discovery, inventory assignment, tracking, dwell, interactions, and optional catalog matching. |
| `shared/` | Configuration, observation schemas, timed video input, and API delivery. |
| `backend/` | FastAPI endpoints, SQLite storage, and promotion rules. |
| `dashboard/dashboard.py`, `dashboard/live_video.py` | Streamlit manager views, input controls, background vision worker and annotated MJPEG playback. |
| `camera_maps/`, `shelf_config.json` | Camera-specific layouts saved by the dashboard and the shared calibration file used by the CLI. |
| `taken_items/` | Image crops captured by product disappearance tracking. |
| `dataset/`, `models/`, `profiling/` | Dataset preparation, training scripts, weights, and performance measurement. |
| `dashboard/frontend/`, `docker-compose.yml` | Additional React and container work. Integration gaps are listed in the review. |

See [the project review and evaluation plan](PROJECT_REVIEW.md) for measured results and the final-year demonstration milestones.

# Profiling — Retail Intelligence System
## How to generate a flamegraph

1. Install py-spy:
   ```bash
   pip install py-spy
   ```

2. Run the pipeline with profiling:
   ```bash
   py-spy record -o profiling/flamegraph.svg --pid <PID>
   ```
   Or start directly:
   ```bash
   py-spy record -o profiling/flamegraph.svg -- python main.py test1.mp4
   ```

3. Open `profiling/flamegraph.svg` in a browser to view the interactive flamegraph.

## Key areas to profile:
- `vision/product_detection.py` — YOLO inference + NMS
- `vision/customer_tracking.py` — Re-ID embedding extraction
- `vision/skeleton_tracking.py` — MediaPipe pose estimation
- `backend/api.py` — API response times

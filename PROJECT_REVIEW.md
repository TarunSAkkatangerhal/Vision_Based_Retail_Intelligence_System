# Project review and final demonstration plan

## What the project can demonstrate

The Phase 1 presentation proposes a camera-to-dashboard loop covering stock, engagement, and retail actions. The strongest current demonstration is one fixed camera monitoring calibrated shelves, with visible facing counts and inferred interactions persisted through the API. Use Streamlit and SQLite for this demonstration.

| Area | Finding |
| --- | --- |
| Product detection | The installed inventory checkpoint reports training base `yolov8x.pt` and one class, `product`. The presentation describes YOLOv8n for products. Use the checkpoint metadata when describing the deployed model. The person detector uses `yolov8n.pt`. |
| Shelf localization | Manual calibration and DBSCAN discovery are implemented. Inventory, standard tracking, and overlay now receive the same rectangles. Manual coordinates scale with the processing frame. Automatic IDs need stability checks under occlusion and stock changes. |
| Tracking and dwell | YOLO and DeepSORT run on the available CPU. Recorded video now uses media time for dwell, so inference speed does not alter the measured duration. Identity switches, repeated visits, and track loss still need annotated tests. Skeleton mode requires a compatible MediaPipe setup and pose asset. |
| Interactions | Count changes can result from occlusion or detector noise. Two shoppers near the same shelf create attribution ambiguity. Validate picks and replacements separately. A point-of-sale record would be required to measure purchases. |
| Dashboard and promotion rules | The native dashboard reads current inventory, historical customer observations, and suggestions. Heatmap cells show the maximum observed dwell for a shelf and customer. Low-stock interest uses distinct customer tracks per camera and shelf. Track IDs may repeat across restarts. |
| SKU identification | Detection crops can use the existing CLIP reference catalog. A matched name flows through to inventory. Registration requires the optional CLIP dependency and labeled reference images. Catalog accuracy and look-alike rejection remain unmeasured. |
| Additional components | The React client requests alerts, planogram logs, and WebSocket events that the current API does not expose. The alert and planogram modules reference missing schema/storage definitions. Compose declares PostgreSQL and Redis while the application uses SQLite. These components need integration before a deployment demonstration. |

## Evidence from the slides and workspace

Slide 15 shows 402,028 matched products, 51,060 background false positives, and 27,383 missed products. These imply about **88.7% precision** and **93.6% recall** at that matrix's operating point. The figure does not establish the split, thresholds, SKU identity accuracy, or transfer to the three local videos. The workspace contains the checkpoint and videos, but lacks labeled validation images for reproducing these figures.

The following CPU baseline sampled five evenly spaced frames from each file at 640 × 480 with tiling disabled and a confidence cutoff of 0.35. Timing excludes decoding and resizing. Each median covers the four calls after the first per clip. Host load can affect these small samples. The runtime now honors `PRODUCT_CONFIDENCE_THRESHOLD`, whose default is 0.25. Set it to 0.35 to compare against this baseline.

| Video | Detections on the five frames, in order | Median detector time |
| --- | --- | ---: |
| test1.mp4 | 0, 0, 0, 2, 0 | 4.69 s |
| videotest.mp4 | 0, 2, 1, 0, 0 | 4.62 s |
| videoplayback.mp4 | 19, 10, 16, 7, 0 | 4.68 s |

A separate real replay at 0.25 processed frames 0 and 5 of `videoplayback.mp4` and returned **24 and 27 detections**. The API accepted both inventory and customer payloads with zero delivery failures or queue drops. Under the supplied calibration, 18 and 20 detections respectively fell outside the shelf rectangles. Recalibrate before interpreting shelf-level stock. The clip segment produced no confirmed customer tracks. A separate test customer observation exercised the populated Streamlit views.

## Next steps in delivery order

**Shelf-count pilot completed.** Three manually counted frames from the opening 0.4 seconds of `videoplayback.mp4` cover two small shelf regions. Full-frame detection at confidence 0.25 gave the lowest mean absolute error in this pilot, 0.33 visible facings per shelf observation, with four of six counts exact. Median warmed detector time was 4.69 seconds on the local CPU. Tiling at the same threshold increased the median to 37.94 seconds and the error to 0.50. All six reference counts are positive. Stockout recall still needs labeled empty-shelf examples. The camera moves later in this recording, so restrict this pilot map to the labeled segment.

Review [the independent frame counts](profiling/pilot/reference.jpg), [the session labels](profiling/pilot/session.json), and [all four measured configurations](profiling/pilot/results.json). Reproduce the comparison from the project root with `python -m profiling.evaluate_shelves profiling/pilot/session.json --tiling both`. Additional sessions use the same manifest format. A zero count labels a visible, empty region. Omit a shelf from a frame when its contents cannot be determined. Evaluate a separate fixed-camera recording before choosing production settings.

| Milestone | Work | Evidence to bring to review |
| --- | --- | --- |
| 1. Establish ground truth | Fix one camera view, calibrate shelves, then record empty, stocked, partly occluded, and restocked shelves. Include one-shopper and two-shopper pick, put-back, and browse sequences. Label boxes, visible counts, track IDs, entry/exit times, and event times. Split by recording session before augmentation. | A held-out session, annotation guide, shelf map, and example failure frames. |
| 2. Choose the detector operating point | Run the same held-out frames with the installed model, a smaller retail-trained checkpoint if available, and tiling on/off. Sweep confidence. Record hardware, resolution, weights, and stride. | Precision, recall, mAP50–95, per-shelf count MAE, stockout precision/recall, median and p95 latency. Select the fastest configuration that meets agreed stockout recall and false-alarm limits. |
| 3. Validate behavior and shelf alerts | Score dwell against video timestamps, inspect ID switches, and match inferred events to labeled events using a declared time tolerance. Require persistent low stock across samples before alerting. Test recovery after restock and suppress duplicate alerts. | Dwell MAE, pickup and replacement precision/recall, false alerts per shelf-hour, detection delay, and examples of ambiguous interactions. |
| 4. Evaluate SKU identification | Register several views of each pilot SKU under store lighting. Reserve different packs, dates, and visually similar unregistered items for testing. Select the similarity cutoff on development data. | Per-SKU confusion matrix, accepted-match accuracy, unknown rejection rate, and a matched SKU appearing in inventory. Align planogram IDs with the calibrated shelves and catalog. |
| 5. Package the final demonstration | Replay a held-out scenario through the chosen dashboard. Verify backlog handling, delivery failures, restart behavior, and suggestion history. For a React delivery, implement and test its missing API contracts first. | One repeatable launch procedure, a recording, benchmark tables with settings, and a slide that identifies measured results and remaining limitations. |
